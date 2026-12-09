"""Study-2 model: typed corpus index, probe encoders, and the witness-program interval energy.

Energy of interval I=(s, length) of video v for query q:

    E(q, v, I) = sum_a sum_m alpha_m * gamma[a, m] * W[a, m](v, I)          (witness terms)
               + sum_{t in I} in_q(v, t) + start_q(v, s) + end_q(v, e) + len_q(|I|)    (segment terms)

    W[a, m](v, I) = (1/beta_m) * log sum_r rho[a, m, r] * mean_{t in win_r(I)} exp(beta_m * sim_m(a, v, t))

win_in(I) = I, win_pre(I) = the `delta` clips before I, win_post(I) = the `delta` clips after I, win_video(I) = all of v.
gamma (channel gates) and rho (layout distribution) are functions of the probe; nothing here reads a label.
All window means come from prefix sums, so every lattice interval of every video is scored exactly.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from .data import CHANNELS, FEATURE_DIM, LAYOUTS, lattice_seconds
from .lattice import LENGTHS


@dataclass
class Config:
    clip_name: str = 'openai/clip-vit-base-patch32'
    sent_name: str = 'BAAI/bge-base-en-v1.5'
    d_b: int = 256
    d_h: int = 512
    ctx_layers: int = 2
    dropout: float = 0.1
    delta: int = 4
    channels: tuple = CHANNELS
    layouts: tuple = LAYOUTS           # layouts available to the holistic probe
    probe_layouts: tuple = LAYOUTS     # layouts available to all other probes; ('video',) = conventional late interaction
    use_slowfast: bool = True
    learn_typing: bool = True          # False: gates/layouts come from priors only (no learned typing network)
    use_holistic_terms: bool = True
    loc_normalize: bool = False        # True: segment terms form log P(interval | query, video), a distribution within each video
    detach_boundary: bool = False      # True: the boundary stream reads the index vectors without sending gradients into them
    normalize_evidence: bool = False   # True: per channel, probe weights sum to one (an average of witnesses, not a sum)
    probe_dropout: float = 0.0         # training only: probability of dropping each assertion probe of a query
    evidence_budget: tuple = ()        # (visual, subtitle, speaker): cap on the summed gate mass of one query per channel
    alpha_init: tuple = (40.0, 30.0, 15.0)
    beta_init: tuple = (60.0, 30.0, 30.0)
    max_text_len: int = 48
    refine: bool = True

    def to_json(self):
        return asdict(self)


def sinusoid(length: int, dim: int, device) -> torch.Tensor:
    pos = torch.arange(length, device=device)[:, None].float()
    div = torch.exp(torch.arange(0, dim, 2, device=device).float() * (-math.log(10000.0) / dim))
    out = torch.zeros(length, dim, device=device)
    out[:, 0::2] = torch.sin(pos * div)
    out[:, 1::2] = torch.cos(pos * div)
    return out


def encoder(dim: int, layers: int, dropout: float) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(dim, 8, dim * 2, dropout, activation='gelu', batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


class S2Model(nn.Module):
    def __init__(self, cfg: Config, speaker_name_emb: torch.Tensor):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer, CLIPTextModelWithProjection, CLIPTokenizerFast
        self.cfg = cfg
        self.clip_tok = CLIPTokenizerFast.from_pretrained(cfg.clip_name, revision='3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268')
        self.clip_text = CLIPTextModelWithProjection.from_pretrained(cfg.clip_name, revision='3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268')
        self.sent_tok = AutoTokenizer.from_pretrained(cfg.sent_name, revision='a5beb1e3e68b9ab74eb54cfd186867f64f240e1a')
        self.sent = AutoModel.from_pretrained(cfg.sent_name, revision='a5beb1e3e68b9ab74eb54cfd186867f64f240e1a')
        d_v, d_s = self.clip_text.config.projection_dim, self.sent.config.hidden_size
        self.d_v, self.d_s = d_v, d_s
        # ---- corpus side
        self.v_clip = nn.Linear(512, d_v, bias=False)
        self.v_sf = nn.Linear(1024, d_v)
        self.v_ctx = encoder(d_v, cfg.ctx_layers, cfg.dropout)
        self.v_gate = nn.Parameter(torch.zeros(1))
        self.s_proj = nn.Linear(768, d_s, bias=False)
        self.s_none = nn.Parameter(torch.randn(d_s) / math.sqrt(d_s))   # direction for clips without subtitles (must not be 0: it is normalised)
        self.s_ctx = encoder(d_s, cfg.ctx_layers, cfg.dropout)
        self.s_gate = nn.Parameter(torch.zeros(1))
        self.p_vid = nn.Linear(d_s, d_s, bias=False)
        self.p_qry = nn.Linear(d_s, d_s, bias=False)
        self.register_buffer('name_emb', speaker_name_emb.float(), persistent=False)
        self.b_in = nn.Linear(d_v + 2 * d_s, cfg.d_b)
        self.b_ctx = encoder(cfg.d_b, 2, cfg.dropout)
        self.b_norm = nn.LayerNorm(cfg.d_b)
        # ---- query side
        self.q_hol = nn.Sequential(nn.Linear(d_v + d_s, cfg.d_h), nn.GELU(), nn.Linear(cfg.d_h, cfg.d_h), nn.GELU())
        self.u_heads = nn.Linear(cfg.d_h, 3 * cfg.d_b)
        self.u_bias = nn.Parameter(torch.tensor([-2.0, 0.0, 0.0]))   # inside logit starts at the base rate (~12% of clips are inside)
        self.len_head = nn.Linear(cfg.d_h, len(LENGTHS))
        self.typing = nn.Sequential(nn.Linear(d_v + d_s + cfg.d_h + FEATURE_DIM, 512), nn.GELU(), nn.Linear(512, len(CHANNELS) * (1 + len(LAYOUTS))))
        self.refine_head = nn.Sequential(nn.Linear(2 * cfg.d_b + cfg.d_h, 256), nn.GELU(), nn.Linear(256, 2))
        # per-clip inside / start / end logits from similarity curves and query-conditioned clip features
        self.edge = nn.Sequential(nn.Conv1d(3 * len(CHANNELS), 64, 5, padding=2), nn.GELU(), nn.Conv1d(64, 64, 5, padding=2), nn.GELU(),
                                  nn.Conv1d(64, 3, 3, padding=1))
        self.track_scale = nn.Parameter(torch.full((2 * len(CHANNELS),), 10.0))
        self.log_alpha = nn.Parameter(torch.tensor([math.log(a) for a in cfg.alpha_init]))
        self.log_beta = nn.Parameter(torch.tensor([math.log(b) for b in cfg.beta_init]))
        self.register_buffer('lengths', torch.tensor(LENGTHS), persistent=False)
        layout_ok = torch.tensor([name in cfg.layouts for name in LAYOUTS])
        self.register_buffer('layout_ok', layout_ok, persistent=False)
        self.register_buffer('probe_layout_ok', torch.tensor([name in cfg.probe_layouts for name in LAYOUTS]), persistent=False)
        channel_ok = torch.tensor([float(name in cfg.channels) for name in CHANNELS])
        self.register_buffer('channel_ok', channel_ok, persistent=False)
        self._init()

    def _init(self):
        # Start as the zero-shot system: identity projections, no context mixing, no holistic terms.
        for lin in (self.v_clip, self.s_proj, self.p_vid, self.p_qry):
            nn.init.eye_(lin.weight)
        nn.init.zeros_(self.v_sf.weight)
        nn.init.zeros_(self.v_sf.bias)
        for lin in (self.len_head, self.typing[-1], self.refine_head[-1], self.edge[-1]):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    # ------------------------------------------------------------------ parameter groups
    def boundary_parameters(self):
        """Parameters of the localisation path (clipped separately so its losses cannot starve the retrieval path)."""
        mods = (self.b_in, self.b_ctx, self.b_norm, self.edge, self.q_hol, self.u_heads, self.len_head, self.refine_head)
        return [p for m in mods for p in m.parameters()] + [self.track_scale, self.u_bias]

    def param_groups(self, lr_text: float, lr_new: float, weight_decay: float):
        text = list(self.clip_text.parameters()) + list(self.sent.parameters())
        text_ids = {id(p) for p in text}
        new = [p for p in self.parameters() if id(p) not in text_ids]
        scales = [self.log_alpha, self.log_beta, self.v_gate, self.s_gate, self.u_bias, self.s_none, self.track_scale]
        scale_ids = {id(p) for p in scales}
        return [{'params': text, 'lr': lr_text, 'weight_decay': weight_decay},
                {'params': [p for p in new if id(p) not in scale_ids], 'lr': lr_new, 'weight_decay': weight_decay},
                {'params': scales, 'lr': lr_new, 'weight_decay': 0.0}]

    # ------------------------------------------------------------------ corpus index
    def index_videos(self, batch: dict) -> dict:
        valid = batch['valid']
        b, t = valid.shape
        pad = ~valid
        with torch.autocast('cuda', dtype=torch.float16, enabled=valid.is_cuda):
            v0 = self.v_clip(batch['clip'].float())
            if self.cfg.use_slowfast and 'sf' in batch:
                v0 = v0 + self.v_sf(batch['sf'].float())
            v = v0 + self.v_gate * self.v_ctx(v0 + sinusoid(t, self.d_v, valid.device)[None], src_key_padding_mask=pad)
            s0 = torch.where(batch['sub_has'][..., None], self.s_proj(batch['sub'].float()), self.s_none[None, None].expand(b, t, -1).to(v0.dtype))
            s = s0 + self.s_gate * self.s_ctx(s0 + sinusoid(t, self.d_s, valid.device)[None], src_key_padding_mask=pad)
            names = self.name_emb[batch['spk']].sum(2)
            p = self.p_vid(names)
            feats = torch.cat([v, s, p.to(v.dtype)], dim=-1)
            bnd = self.b_in(feats.detach() if self.cfg.detach_boundary else feats)
            bnd = self.b_norm(bnd + self.b_ctx(bnd + sinusoid(t, self.cfg.d_b, valid.device)[None], src_key_padding_mask=pad))
        has_speaker = (batch['spk'][..., 0] > 0)[..., None]
        g_p = torch.where(has_speaker, F.normalize(p.float(), dim=-1, eps=1e-4), torch.zeros_like(p.float()))
        return {'gV': F.normalize(v.float(), dim=-1, eps=1e-4), 'gS': F.normalize(s.float(), dim=-1, eps=1e-4), 'gP': g_p,
                'gB': bnd.float(), 'valid': valid, 'T': batch['T'], 'full_T': batch['full_T'], 'duration': batch['duration']}

    # ------------------------------------------------------------------ query program encoding
    def encode_texts(self, texts: list[str], words: torch.Tensor | None = None):
        """Pooled probe embeddings. With `words` [W, 4] = (text index, slot, char start, char end) also returns contextual
        word embeddings (mean of the token states overlapping each word) from both towers."""
        device = self.log_alpha.device
        want = words is not None
        ct = self.clip_tok(texts, padding=True, truncation=True, max_length=min(self.cfg.max_text_len, 77), return_tensors='pt',
                           return_offsets_mapping=want)
        st = self.sent_tok(texts, padding=True, truncation=True, max_length=self.cfg.max_text_len, return_tensors='pt',
                           return_offsets_mapping=want)
        off_c = ct.pop('offset_mapping').to(device) if want else None
        off_s = st.pop('offset_mapping').to(device) if want else None
        ct, st = ct.to(device), st.to(device)
        with torch.autocast('cuda', dtype=torch.float16, enabled=device.type == 'cuda'):
            out_c = self.clip_text(**ct)
            out_s = self.sent(**st)
            f_v, f_s = out_c.text_embeds, out_s.last_hidden_state[:, 0]
            tok_v = self.clip_text.text_projection(out_c.last_hidden_state) if want else None
        f_v, f_s = F.normalize(f_v.float(), dim=-1), F.normalize(f_s.float(), dim=-1)
        if not want:
            return f_v, f_s

        def pool(states, offsets):
            q = words[:, 0]
            o = offsets[q]                                                    # [W, Lt, 2]
            mask = (o[..., 0] < words[:, 3, None]) & (o[..., 1] > words[:, 2, None]) & (o[..., 1] > o[..., 0])
            mask = mask.float()
            pooled = torch.einsum('wl,wld->wd', mask, states.float()[q]) / mask.sum(1, keepdim=True).clamp(min=1)
            return F.normalize(pooled, dim=-1, eps=1e-4)

        return f_v, f_s, pool(tok_v, off_c), pool(out_s.last_hidden_state, off_s)

    def encode_queries(self, qb: dict) -> dict:
        b, a = qb['n_queries'], qb['a_max']
        if 'words' in qb:
            f_v, f_s, w_v, w_s = self.encode_texts(qb['texts'], qb['words'])
            fV = f_v.new_zeros(b * a, self.d_v).index_copy(0, qb['slots'], f_v).index_copy(0, qb['words'][:, 1], w_v).view(b, a, -1)
            fS = f_s.new_zeros(b * a, self.d_s).index_copy(0, qb['slots'], f_s).index_copy(0, qb['words'][:, 1], w_s).view(b, a, -1)
        else:
            f_v, f_s = self.encode_texts(qb['texts'])
            fV = f_v.new_zeros(b * a, self.d_v).index_copy(0, qb['slots'], f_v).view(b, a, -1)
            fS = f_s.new_zeros(b * a, self.d_s).index_copy(0, qb['slots'], f_s).view(b, a, -1)
        hol_in = torch.cat([fV[:, 0], fS[:, 0]], dim=-1)
        q_h = self.q_hol(hol_in.detach() if self.cfg.detach_boundary else hol_in)
        n_c, n_l = len(CHANNELS), len(LAYOUTS)
        if self.cfg.learn_typing:
            raw = self.typing(torch.cat([fV, fS, q_h[:, None].expand(b, a, -1), qb['feat']], dim=-1))
        else:
            raw = fV.new_zeros(b, a, n_c * (1 + n_l))
        gate_logit = raw[..., :n_c] + qb['ch_prior']
        gamma = torch.sigmoid(gate_logit) * qb['mask'] * qb['present'][..., None] * self.channel_ok
        if self.training and self.cfg.probe_dropout > 0 and a > 2:
            keep = (torch.rand(b, a - 2, device=gamma.device) >= self.cfg.probe_dropout).to(gamma.dtype)
            gamma = torch.cat([gamma[:, :2], gamma[:, 2:] * keep[..., None]], dim=1)
        if self.cfg.evidence_budget:
            # Evidence is still summed over typed assertions, but its total per channel cannot exceed a fixed budget:
            # gates above the budget are scaled down proportionally, so gate growth cannot inflate the evidence scale.
            budget = gamma.new_tensor(self.cfg.evidence_budget)
            gamma = gamma * torch.clamp(budget / gamma.sum(dim=1, keepdim=True).clamp(min=1e-6), max=1.0)
        if self.cfg.normalize_evidence:
            # Witnesses of one query are strongly dependent (the same clips support the name, the object and the whole
            # sentence). Summing them counts that evidence several times; a convex combination per channel does not.
            gamma = gamma / gamma.sum(dim=1, keepdim=True).clamp(min=1e-6)
        scale = getattr(self, 'eval_probe_scale', 1.0)
        if not self.training and scale != 1.0:      # diagnostic only: rescale the evidence weight of all non-whole-query probes
            gamma = torch.cat([gamma[:, :2], gamma[:, 2:] * scale], dim=1)
        lay_logit = raw[..., n_c:].view(b, a, n_c, n_l) + qb['lay_prior'][:, :, None, :]
        allowed = self.probe_layout_ok[None, None, None, :].expand(b, a, n_c, n_l).clone()
        allowed[:, 0] = self.layout_ok
        lay_logit = lay_logit.masked_fill(~allowed, float('-inf'))
        rho = torch.softmax(lay_logit, dim=-1)
        u = self.u_heads(q_h).view(b, 3, -1)
        return {'fV': fV, 'fS': fS, 'fP': F.normalize(self.p_qry(fS), dim=-1), 'gamma': gamma, 'rho': rho, 'q_h': q_h,
                'u_in': u[:, 0], 'u_start': u[:, 1], 'u_end': u[:, 2], 'len_logits': self.len_head(q_h), 'present': qb['present']}

    # ------------------------------------------------------------------ exact interval energy
    def energy(self, Q: dict, V: dict, return_parts: bool = False, return_tracks: bool = False, return_bound: bool = False):
        valid = V['valid']
        bv, t = valid.shape
        device = valid.device
        lens = self.lengths
        ar = torch.arange(t, device=device)
        idx_end = (ar[:, None] + lens[None, :]).clamp(max=t)                  # [T, L] exclusive end
        n_cum = F.pad(valid.float().cumsum(-1), (1, 0))                        # [Bv, T+1]
        cnt_in = (n_cum[:, idx_end] - n_cum[:, :t, None]).clamp(min=1)         # [Bv, T, L]
        lo = (ar - self.cfg.delta).clamp(min=0)
        cnt_pre = (n_cum[:, ar] - n_cum[:, lo]).clamp(min=1)                   # [Bv, T]
        hi = (idx_end + self.cfg.delta).clamp(max=t)
        cnt_post = (n_cum[:, hi] - n_cum[:, idx_end]).clamp(min=1)             # [Bv, T, L]
        cnt_vid = n_cum[:, t].clamp(min=1)                                     # [Bv]
        bq = Q['present'].shape[0]
        energy = valid.new_zeros(bq, bv, t, len(LENGTHS), dtype=torch.float32)
        parts = {}
        alpha, beta = self.log_alpha.exp(), self.log_beta.exp()
        use = {name: (name in self.cfg.layouts or name in self.cfg.probe_layouts) for name in LAYOUTS}
        curves = [energy.new_zeros(bq, bv, t) for _ in range(2 * len(CHANNELS))]
        witness_bound = energy.new_zeros(bq, bv)
        for m, (name, fk, gk) in enumerate(zip(CHANNELS, ('fV', 'fS', 'fP'), ('gV', 'gS', 'gP'))):
            if name not in self.cfg.channels:
                continue
            sim = torch.einsum('qad,vtd->qavt', Q[fk], V[gk])                  # [Bq, A, Bv, T]
            # reference = best clip of the same video (detached): keeps exp() in range; added back after the log
            ref = sim.masked_fill(~valid[None, None], -2.0).amax(dim=3, keepdim=True).detach()   # [Bq, A, Bv, 1]
            x = torch.exp(beta[m] * (sim - ref)) * valid[None, None]
            c_all = F.pad(x.double().cumsum(-1), (1, 0))                       # [Bq, A, Bv, T+1], float64 against cancellation
            if return_bound:   # a witness is a soft maximum over a window, so it never exceeds the best clip of the video
                witness_bound = witness_bound + torch.einsum('qa,qav->qv', alpha[m] * Q['gamma'][:, :, m], ref[..., 0])
            # similarity curves for the edge detector: whole query, and the gated mean of the other probes
            curves[2 * m] = sim[:, 0]
            if sim.shape[1] > 1:
                w_probe = (Q['gamma'][:, 1:, m] * Q['rho'][:, 1:, m, 0])           # [Bq, A-1]
                curves[2 * m + 1] = torch.einsum('qa,qavt->qvt', w_probe, sim[:, 1:]) / w_probe.sum(1).clamp(min=1e-6)[:, None, None]
            channel_total = None
            def term_fn(c, rho, weight, ref_a, beta_m, on=(True, True, True, True)):
                # `on[r]` is False when no query in this slot gives layout r any weight: the term is exactly zero and is skipped
                mix = 0.0
                if use['in'] and on[0]:
                    mix = mix + rho[:, 0, None, None, None] * ((c[..., idx_end] - c[..., :t, None]).float() / cnt_in[None])
                if use['pre'] and on[1]:
                    a_pre = (c[..., ar] - c[..., lo]).float() / cnt_pre[None]
                    mix = mix + (rho[:, 1, None, None] * a_pre)[..., None]
                if use['post'] and on[2]:
                    mix = mix + rho[:, 2, None, None, None] * ((c[..., hi] - c[..., idx_end]).float() / cnt_post[None])
                if use['video'] and on[3]:
                    a_vid = c[..., t].float() / cnt_vid[None]
                    mix = mix + (rho[:, 3, None] * a_vid)[..., None, None]
                witness = torch.log(mix.clamp(min=0) + 1e-12) / beta_m + ref_a[..., None]   # [Bq, Bv, T|1, L|1]
                return weight[:, None, None, None] * witness

            for a in range(sim.shape[1]):                                      # one probe slot at a time: bounded memory
                weight = alpha[m] * Q['gamma'][:, a, m]                        # [Bq]
                active = torch.nonzero(weight > 0, as_tuple=False)[:, 0]       # queries that have an open probe in this slot
                if active.numel() == 0:
                    continue
                rho_slot = Q['rho'][active, a, m]
                on = tuple(bool((rho_slot[:, r] > 0).any()) for r in range(rho_slot.shape[1]))
                args = (c_all[active, a], rho_slot, weight[active], ref[active, a], beta[m])
                if self.training and torch.is_grad_enabled():
                    term = torch.utils.checkpoint.checkpoint(term_fn, *args, on, use_reentrant=False)
                else:
                    term = term_fn(*args, on)
                if term.dim() == 4 and (term.shape[2] == 1 or term.shape[3] == 1):
                    term = term.expand(-1, -1, t, len(LENGTHS))
                if active.numel() < bq:                                        # scatter the active rows back
                    term = term.new_zeros(bq, *term.shape[1:]).index_add(0, active, term)
                channel_total = term if channel_total is None else channel_total + term
            if channel_total is not None:
                energy = energy + channel_total
                if return_parts:
                    parts[name] = channel_total
        tracks = None
        if self.cfg.use_holistic_terms:
            tracks = self.clip_tracks(Q, V, curves)                            # inside, start, end logits [Bq, Bv, T]
            inside, start, end = tracks
            ci = F.pad((inside * valid[None]).double().cumsum(-1), (1, 0))
            sum_in = (ci[..., idx_end] - ci[..., :t, None]).float()            # SUM of per-clip logits: extending over relevant clips pays
            hol = sum_in + start[..., None] + end[..., (idx_end - 1).clamp(min=0)] + Q['len_logits'][:, None, None, :]
            if self.cfg.loc_normalize:
                # localisation distribution inside the video: decides WHERE, cannot decide WHICH video (sums to one per video)
                ok = ((ar[None, :, None] + lens[None, None, :]) <= V['T'][:, None, None])[None]
                hol = hol.masked_fill(~ok, float('-inf'))
                hol = hol - torch.logsumexp(hol.flatten(2), dim=2)[..., None, None]
            energy = energy + hol
            if return_parts:
                parts['holistic'] = hol
            if return_bound:
                ok = ((ar[None, :, None] + lens[None, None, :]) <= V['T'][:, None, None])[None]
                witness_bound = witness_bound + hol.masked_fill(~ok, float('-inf')).flatten(2).amax(dim=2)
        lat_valid = (idx_end[None] <= V['T'][:, None, None]) & ((ar[None, :, None] + lens[None, None, :]) <= V['T'][:, None, None])
        energy = energy.masked_fill(~lat_valid[None], float('-inf'))
        if return_parts:
            return energy, lat_valid, parts
        if return_tracks:
            return energy, lat_valid, tracks
        if return_bound:
            # Proven upper bound on max_I E(q, v, I): max of a sum <= sum of maxima; witness terms <= their best clip
            # (+ the 1e-12 inside the log, bounded by 1e-12 / beta per term, absorbed by the 1e-4 slack).
            return energy, lat_valid, witness_bound + 1e-4
        return energy, lat_valid

    def clip_tracks(self, Q: dict, V: dict, curves: list):
        """Per-clip inside / start / end logits for every (query, video) pair.

        Inputs to a small temporal conv: mean-centred similarity curves (whole query and gated probe mean, per channel)
        and three query-conditioned projections of the boundary features. Curve-based edge detection follows XML's ConvSE.
        """
        valid = V['valid']
        bq, (bv, t) = Q['present'].shape[0], valid.shape
        n = valid.float().sum(1).clamp(min=1)[None, :, None]
        feats = []
        for k, curve in enumerate(curves):
            if self.cfg.detach_boundary:
                curve = curve.detach()
            centred = (curve - (curve * valid[None]).sum(-1, keepdim=True) / n) * valid[None]
            feats.append(self.track_scale[k] * centred)
        u = torch.stack([Q['u_in'], Q['u_start'], Q['u_end']], dim=1)          # [Bq, 3, d_b]
        proj = torch.einsum('qkd,vtd->qvkt', u, V['gB']) * valid[None, :, None]
        x = torch.cat([torch.stack(feats, dim=2), proj], dim=2)                # [Bq, Bv, 9, T]
        out = self.edge(x.flatten(0, 1)).view(bq, bv, 3, t) + self.u_bias[None, None, :, None]
        # start / end terms are log-probabilities over the clips of one video: they place the boundaries but cannot make
        # one video look better than another by an arbitrary offset. Video-level evidence lives in the witness terms and
        # in the inside logits, which are supervised on wrong videos as well.
        pad = ~valid[None]
        start = torch.log_softmax(out[:, :, 1].masked_fill(pad, -1e4), dim=-1)
        end = torch.log_softmax(out[:, :, 2].masked_fill(pad, -1e4), dim=-1)
        return out[:, :, 0], start, end

    # ------------------------------------------------------------------ sub-clip refinement
    def refine(self, q_h: torch.Tensor, g_b: torch.Tensor, start_idx: torch.Tensor, end_idx: torch.Tensor) -> torch.Tensor:
        """q_h [N, d_h]; g_b [N, T, d_b]; indices [N]. Returns offsets in seconds [N, 2] within (-3, 3)."""
        rows = torch.arange(g_b.shape[0], device=g_b.device)
        feats = torch.cat([g_b[rows, start_idx], g_b[rows, end_idx], q_h], dim=-1)
        return 3.0 * torch.tanh(self.refine_head(feats))


def positive_mask(V: dict, ts: torch.Tensor, threshold: float = 0.7):
    """IoU of every lattice interval of each query's own video with its ground-truth span (training / evaluation only).

    Returns (pos [B, T, L] bool, iou [B, T, L], start [B,T,1], end [B,T,L]). If no interval reaches the threshold the
    best-IoU interval(s) are the positives.
    """
    t = V['valid'].shape[1]
    start, end, valid = lattice_seconds(V['T'], V['full_T'], V['duration'], t)
    gs, ge = ts[:, 0][:, None, None], ts[:, 1][:, None, None]
    inter = (torch.minimum(end, ge) - torch.maximum(start, gs)).clamp(min=0)
    union = (end - start) + (ge - gs) - inter
    iou = torch.where(valid, inter / union.clamp(min=1e-6), torch.zeros_like(inter))
    best = iou.flatten(1).amax(dim=1)[:, None, None]
    pos = valid & ((iou >= threshold) | (iou >= best - 1e-6))
    return pos, iou, start, end
