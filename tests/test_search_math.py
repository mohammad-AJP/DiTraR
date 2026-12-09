"""Mathematical properties of the lattice, the exact interval energy, NMS and the evaluator."""
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from s2.data import CHANNELS, LAYOUTS, lattice_seconds  # noqa: E402
from s2.lattice import LENGTHS, clip_end_time, interval_seconds, lattice_times  # noqa: E402
from s2.model import Config, S2Model, positive_mask  # noqa: E402
from s2.search import temporal_nms  # noqa: E402
from ditrar.evaluation import evaluate_predictions, temporal_iou  # noqa: E402


def stub(cfg: Config):
    """An object with exactly the attributes S2Model.energy reads; no pretrained weights are loaded."""
    m = types.SimpleNamespace()
    m.cfg = cfg
    m.lengths = torch.tensor(LENGTHS)
    m.log_alpha = torch.tensor([math.log(a) for a in (3.0, 2.0, 1.5)])
    m.log_beta = torch.tensor([math.log(b) for b in (12.0, 9.0, 7.0)])
    m.u_bias = torch.tensor([0.1, -0.2, 0.3])
    m.training = False
    torch.manual_seed(7)
    m.edge = torch.nn.Sequential(torch.nn.Conv1d(9, 8, 5, padding=2), torch.nn.GELU(), torch.nn.Conv1d(8, 3, 3, padding=1))
    m.track_scale = torch.full((6,), 10.0)
    m.energy = types.MethodType(S2Model.energy, m)
    m.clip_tracks = types.MethodType(S2Model.clip_tracks, m)
    return m


def curves_for(model, Q, V):
    """Similarity curves exactly as energy() builds them (whole query; gated mean of the other probes)."""
    out = []
    for m_i, (fk, gk) in enumerate((('fV', 'gV'), ('fS', 'gS'), ('fP', 'gP'))):
        sim = torch.einsum('qad,vtd->qavt', Q[fk], V[gk])
        w = Q['gamma'][:, 1:, m_i] * Q['rho'][:, 1:, m_i, 0]
        out += [sim[:, 0], torch.einsum('qa,qavt->qvt', w, sim[:, 1:]) / w.sum(1).clamp(min=1e-6)[:, None, None]]
    return out


def random_inputs(seed=0, bq=3, a=3, bv=4, t=11, d=6, layouts=LAYOUTS):
    g = torch.Generator().manual_seed(seed)
    lengths = torch.tensor([t, t - 3, t - 5, 2][:bv])
    valid = torch.arange(t)[None] < lengths[:, None]
    norm = lambda x: torch.nn.functional.normalize(x, dim=-1)  # noqa: E731
    V = {'valid': valid, 'T': lengths, 'full_T': lengths, 'duration': lengths.float() * 1.5,
         'gV': norm(torch.randn(bv, t, d, generator=g)), 'gS': norm(torch.randn(bv, t, d, generator=g)),
         'gP': norm(torch.randn(bv, t, d, generator=g)), 'gB': torch.randn(bv, t, 5, generator=g)}
    rho = torch.rand(bq, a, len(CHANNELS), len(LAYOUTS), generator=g)
    keep = torch.tensor([name in layouts for name in LAYOUTS])
    rho = rho * keep
    rho = rho / rho.sum(-1, keepdim=True)
    present = torch.ones(bq, a, dtype=torch.bool)
    present[0, 2] = False
    gamma = torch.rand(bq, a, len(CHANNELS), generator=g) * present[..., None]
    Q = {'fV': norm(torch.randn(bq, a, d, generator=g)), 'fS': norm(torch.randn(bq, a, d, generator=g)),
         'fP': norm(torch.randn(bq, a, d, generator=g)), 'gamma': gamma, 'rho': rho, 'present': present,
         'u_in': torch.randn(bq, 5, generator=g), 'u_start': torch.randn(bq, 5, generator=g), 'u_end': torch.randn(bq, 5, generator=g),
         'len_logits': torch.randn(bq, len(LENGTHS), generator=g)}
    return Q, V


def brute_force(model, Q, V, layouts):
    cfg = model.cfg
    alpha, beta = model.log_alpha.exp(), model.log_beta.exp()
    bq, a_n = Q['present'].shape
    bv, t = V['valid'].shape
    out = torch.full((bq, bv, t, len(LENGTHS)), float('-inf'))
    with torch.no_grad():
        inside_all, start_all, end_all = model.clip_tracks(Q, V, curves_for(model, Q, V))
    for q in range(bq):
        for v in range(bv):
            n = int(V['T'][v])
            for s in range(n):
                for j, length in enumerate(LENGTHS):
                    e = s + length
                    if e > n:
                        continue
                    total = 0.0
                    for m, (fk, gk) in enumerate((('fV', 'gV'), ('fS', 'gS'), ('fP', 'gP'))):
                        for a in range(a_n):
                            w = float(alpha[m] * Q['gamma'][q, a, m])
                            if w == 0:
                                continue
                            sim = (V[gk][v, :n] @ Q[fk][q, a]).double()
                            x = torch.exp(beta[m].double() * sim)
                            windows = {'in': x[s:e], 'pre': x[max(0, s - cfg.delta):s], 'post': x[e:min(n, e + cfg.delta)], 'video': x}
                            mix = 0.0
                            for r, name in enumerate(LAYOUTS):
                                if name in layouts and len(windows[name]):
                                    mix += float(Q['rho'][q, a, m, r]) * float(windows[name].mean())
                            total += w * math.log(mix) / float(beta[m])
                    total += float(inside_all[q, v, s:e].sum()) + float(start_all[q, v, s]) + float(end_all[q, v, e - 1])
                    total += float(Q['len_logits'][q, j])
                    out[q, v, s, j] = total
    return out


@pytest.mark.parametrize('layouts', [LAYOUTS, ('in',), ('in', 'video'), ('video',)])
def test_energy_matches_brute_force(layouts):
    cfg = Config(layouts=layouts, probe_layouts=layouts, delta=2)
    model = stub(cfg)
    Q, V = random_inputs(layouts=layouts)
    with torch.no_grad():
        fast, lat_valid = model.energy(Q, V)
    slow = brute_force(model, Q, V, layouts)
    assert torch.equal(torch.isfinite(fast), torch.isfinite(slow)), 'same set of valid intervals'
    assert torch.equal(torch.isfinite(fast), lat_valid[None].expand_as(fast))
    finite = torch.isfinite(slow)
    assert torch.allclose(fast[finite], slow[finite].float(), atol=5e-4), float((fast[finite] - slow[finite]).abs().max())


def test_video_layout_is_constant_within_a_video():
    """With only the 'video' layout a witness term cannot tell intervals of one video apart: it is conventional late interaction."""
    cfg = Config(layouts=('video',), probe_layouts=('video',), use_holistic_terms=False)
    model = stub(cfg)
    Q, V = random_inputs(layouts=('video',))
    energy, valid = model.energy(Q, V)
    for v in range(energy.shape[1]):
        vals = energy[0, v][valid[v]]
        assert float(vals.max() - vals.min()) < 1e-5


def test_in_layout_ignores_clips_outside_the_interval():
    cfg = Config(layouts=('in',), probe_layouts=('in',), use_holistic_terms=False)
    model = stub(cfg)
    Q, V = random_inputs(layouts=('in',))
    base, _ = model.energy(Q, V)
    torch.manual_seed(1)
    V2 = dict(V)
    for key in ('gV', 'gS', 'gP'):
        changed = V[key].clone()
        changed[0, 6:] = torch.nn.functional.normalize(torch.randn_like(changed[0, 6:]), dim=-1)
        V2[key] = changed
    moved, _ = model.energy(Q, V2)
    inside_first_six = torch.tensor([[s + length <= 6 for length in LENGTHS] for s in range(base.shape[2])])
    # equal up to float32 rounding (energies are O(10); the per-video reference changes the rounding path, not the value)
    assert torch.allclose(base[:, 0][:, inside_first_six], moved[:, 0][:, inside_first_six], atol=1e-4)
    outside = ~inside_first_six & torch.isfinite(base[0, 0])
    assert float((base[:, 0][:, outside] - moved[:, 0][:, outside]).abs().max()) > 1e-2


def test_pre_and_post_layouts_are_time_mirrors():
    cfg_pre = Config(layouts=('pre',), probe_layouts=('pre',), use_holistic_terms=False, delta=2)
    cfg_post = Config(layouts=('post',), probe_layouts=('post',), use_holistic_terms=False, delta=2)
    Q, V = random_inputs(bv=1, layouts=('pre',))
    Q['rho'] = torch.zeros_like(Q['rho'])
    Q['rho'][..., 1] = 1.0
    e_pre, valid = stub(cfg_pre).energy(Q, V)
    Vr = {k: (v.flip(1) if k.startswith('g') else v) for k, v in V.items()}
    Qr = dict(Q)
    Qr['rho'] = torch.zeros_like(Q['rho'])
    Qr['rho'][..., 2] = 1.0
    e_post, _ = stub(cfg_post).energy(Qr, Vr)
    t = int(V['T'][0])
    for s in range(1, t):
        for j, length in enumerate(LENGTHS):
            if s + length <= t - 1:
                mirrored_start = t - (s + length)
                assert abs(float(e_pre[0, 0, s, j] - e_post[0, 0, mirrored_start, j])) < 1e-4


def test_lattice_torch_matches_numpy_and_timestamp_convention():
    cases = [(40, 61.03), (41, 61.03), (30, 75.0), (5, 7.4), (128, 250.0)]
    for n, dur in cases:
        start, end, valid = lattice_times(n, dur)
        ts, te, tv = lattice_seconds(torch.tensor([n]), torch.tensor([n]), torch.tensor([dur]), n)
        assert np.array_equal(valid, tv[0].numpy())
        assert np.allclose(end[valid], te[0].numpy()[valid], atol=1e-5)
        assert np.allclose(start[valid], ts[0].expand(-1, len(LENGTHS)).numpy()[valid], atol=1e-5)
    assert interval_seconds(2, 3, 40, 61.03) == (3.0, 7.5), 'clip t covers [1.5 t, 1.5 (t+1))'
    assert clip_end_time(40, 40, 60.8) == pytest.approx(60.8), 'last clip is extended to the duration'
    assert clip_end_time(30, 30, 75.0) == pytest.approx(45.0), 'truncated features do not claim the unseen tail'


def test_positive_mask_uses_iou_threshold_then_best():
    V = {'valid': torch.ones(2, 20, dtype=torch.bool), 'T': torch.tensor([20, 20]), 'full_T': torch.tensor([20, 20]), 'duration': torch.tensor([30.0, 30.0])}
    ts = torch.tensor([[3.0, 9.0], [0.2, 0.5]])
    pos, iou, start, end = positive_mask(V, ts, 0.7)
    assert bool(pos[0, 2, 3]) and float(iou[0, 2, 3]) == pytest.approx(1.0)       # clips 2..5 = [3.0, 9.0]
    assert float(iou[0][pos[0]].min()) >= 0.7
    assert int(pos[1].sum()) == 1 and bool(pos[1, 0, 0]), 'a 0.3 s moment has no IoU>=0.7 interval; the best one is the positive'
    assert float(iou[1, 0, 0]) == pytest.approx(0.3 / 1.5)


def test_temporal_iou_and_wrong_video_wrong_time():
    assert temporal_iou((0, 10), (5, 15)) == pytest.approx(5 / 15)
    assert temporal_iou((0, 10), (10, 20)) == 0.0
    assert temporal_iou((5, 5), (0, 10)) == 0.0
    truth = [{'desc_id': 1, 'vid_name': 'vidA', 'ts': [10.0, 20.0], 'desc': 'x', 'type': 'v'}]

    def r1(pred):
        return evaluate_predictions({'1': pred}, truth)['full']['R1@0.5']

    assert r1([['vidA', 10.0, 20.0, 1.0]]) == 100.0
    assert r1([['vidB', 10.0, 20.0, 1.0]]) == 0.0, 'perfect time in the wrong video is a miss'
    assert r1([['vidA', 40.0, 50.0, 1.0]]) == 0.0, 'right video at the wrong time is a miss'
    assert r1([['vidA', 10.0, 31.0, 1.0]]) == 0.0, 'IoU 10/21 < 0.5'
    assert r1([['vidB', 10.0, 20.0, 2.0], ['vidA', 10.0, 20.0, 1.0]]) == 0.0, 'ranking is by score: the hit is at rank 2'
    full = evaluate_predictions({'1': [['vidB', 10.0, 20.0, 2.0], ['vidA', 10.0, 20.0, 1.0]]}, truth)['full']
    assert full['R5@0.5'] == 100.0 and full['R1@0.7'] == 0.0
    assert evaluate_predictions({}, truth)['full']['R100@0.5'] == 0.0, 'a query without predictions counts as a miss'


def test_nms_keeps_other_videos_and_drops_overlaps():
    cands = np.array([[0, 10.0, 20.0, 9.0], [0, 11.0, 20.0, 8.0], [1, 10.0, 20.0, 7.0], [0, 30.0, 40.0, 6.0], [0, 10.0, 26.0, 5.0]])
    kept = temporal_nms(cands, 0.7, 100)
    assert [tuple(r[:1]) for r in kept] == [(0.0,), (1.0,), (0.0,), (0.0,)]
    assert kept[:, 3].tolist() == [9.0, 7.0, 6.0, 5.0], 'identical span in another video survives; 0.9-IoU duplicate is removed'
    assert len(temporal_nms(cands, 0.7, 2)) == 2
