"""Independent full-corpus moment search.

The corpus index is built from video inputs only. A query is scored against every lattice interval of every indexed
video with the exact energy of model.py; no candidate list from any other system is read anywhere in this module.
Ground truth is used only in `diagnostics` (after ranking) and by the evaluator.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from .data import lattice_seconds
from .lattice import LENGTHS

N_LEN = len(LENGTHS)


@torch.no_grad()
def build_index(model, corpus, video_ids: list[str], chunk: int = 256) -> dict:
    """Encode videos into typed per-clip index vectors. Videos are grouped by length to limit padding."""
    start = time.time()
    order = sorted(range(len(video_ids)), key=lambda i: int(corpus.T[corpus.vid2i[video_ids[i]]]))
    chunks, names, n_bytes = [], [], 0
    for lo in range(0, len(order), chunk):
        part = [video_ids[i] for i in order[lo:lo + chunk]]
        idx = torch.tensor([corpus.vid2i[v] for v in part], device=corpus.device)
        V = model.index_videos(corpus.batch(idx))
        V = {k: (v.half() if v.is_floating_point() and k.startswith('g') else v) for k, v in V.items()}
        n_bytes += sum(v.numel() * v.element_size() for k, v in V.items() if k.startswith('g'))
        chunks.append(V)
        names.extend(part)
    return {'chunks': chunks, 'videos': names, 'vid2pos': {v: i for i, v in enumerate(names)}, 'chunk_size': chunk,
            'build_seconds': time.time() - start, 'index_bytes': n_bytes, 'n_clips': int(sum(int(c['T'].sum()) for c in chunks))}


def temporal_nms(cands: np.ndarray, threshold: float, keep: int) -> np.ndarray:
    """cands rows: (video_pos, start, end, score), sorted by descending score. Greedy within-video suppression."""
    kept = []
    by_video = {}
    for row in cands:
        vid = int(row[0])
        prev = by_video.get(vid)
        if prev:
            arr = np.asarray(prev)
            inter = np.clip(np.minimum(arr[:, 1], row[2]) - np.maximum(arr[:, 0], row[1]), 0, None)
            union = (arr[:, 1] - arr[:, 0]) + (row[2] - row[1]) - inter
            if (inter / np.maximum(union, 1e-9) > threshold).any():
                continue
        by_video.setdefault(vid, []).append((row[1], row[2]))
        kept.append(row)
        if len(kept) >= keep:
            break
    return np.asarray(kept).reshape(-1, 4)


@torch.no_grad()
def search(model, index: dict, queryset, query_batch: int = 16, pre_nms: int = 600, nms: float = 0.7, keep: int = 100,
           per_chunk: int = 300, per_video: int = 20, refine: bool = True, collect: bool = True, limit: int | None = None) -> dict:
    """Exhaustive search. Every lattice interval of every indexed video is scored; `per_video` only limits how many
    intervals of one video enter the ranked list (a single video has >1,000 lattice intervals)."""
    device = index['chunks'][0]['valid'].device
    n_videos = len(index['videos'])
    n_queries = len(queryset) if limit is None else min(limit, len(queryset))
    predictions, video_rank, top_videos, latencies = {}, {}, {}, []
    typing = []
    chunk_bases = np.cumsum([0] + [c['valid'].shape[0] for c in index['chunks']])
    times = [lattice_seconds(c['T'], c['full_T'], c['duration'], c['valid'].shape[1]) for c in index['chunks']]
    for lo in range(0, n_queries, query_batch):
        qb = queryset.collate(range(lo, min(lo + query_batch, n_queries)), device=device)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        tick = time.time()
        Q = model.encode_queries(qb)
        bq = qb['n_queries']
        top_scores, top_meta = [], []
        video_best = torch.full((bq, n_videos), float('-inf'), device=device)
        for ci, V in enumerate(index['chunks']):
            Vf = {k: (v.float() if v.is_floating_point() else v) for k, v in V.items()}
            energy, _ = model.energy(Q, Vf)
            bv, t = V['valid'].shape
            per_vid_score, per_vid_pos = energy.flatten(2).topk(min(per_video, t * N_LEN), dim=2)   # [Bq, Bv, m]
            m = per_vid_score.shape[2]
            k = min(per_chunk, bv * m)
            score, flat_pos = per_vid_score.flatten(1).topk(k, dim=1)
            v_local = flat_pos // m
            pos = per_vid_pos.flatten(1).gather(1, flat_pos)
            s_idx = pos // N_LEN
            l_idx = pos % N_LEN
            start_s, end_s, _ = times[ci]
            st = start_s[v_local, s_idx, 0]
            ed = end_s[v_local, s_idx, l_idx]
            if refine and model.cfg.refine:
                e_idx = (s_idx + model.lengths[l_idx] - 1).clamp(max=t - 1)
                q_h = Q['q_h'][:, None].expand(bq, k, -1).reshape(bq * k, -1)
                g_b = Vf['gB'][v_local.reshape(-1)]
                delta = model.refine(q_h, g_b, s_idx.reshape(-1), e_idx.reshape(-1)).view(bq, k, 2)
                dur = V['duration'][v_local]
                st2 = (st + delta[..., 0]).clamp(min=0)
                ed2 = torch.minimum(ed + delta[..., 1], torch.maximum(dur, ed))
                ok = ed2 > st2 + 0.2
                st, ed = torch.where(ok, st2, st), torch.where(ok, ed2, ed)
            top_scores.append(score)
            top_meta.append(torch.stack([(v_local + int(chunk_bases[ci])).float(), st, ed], dim=-1))
            video_best[:, int(chunk_bases[ci]):int(chunk_bases[ci + 1])] = per_vid_score[..., 0]
        scores = torch.cat(top_scores, dim=1)
        meta = torch.cat(top_meta, dim=1)
        k = min(pre_nms, scores.shape[1])
        best, order = scores.topk(k, dim=1)
        meta = torch.gather(meta, 1, order[..., None].expand(-1, -1, 3))
        if device.type == 'cuda':
            torch.cuda.synchronize()
        latencies.append((time.time() - tick) / bq)
        cands = torch.cat([meta, best[..., None]], dim=-1).double().cpu().numpy()
        finite = np.isfinite(cands[..., 3])
        ranks = labelled_video_ranks(video_best, [index['vid2pos'].get(v, -1) for v in qb['videos']])
        top_score, top_pos = video_best.topk(min(20, n_videos), dim=1)
        top_score, top_pos = top_score.cpu().numpy(), top_pos.cpu().numpy()
        if collect:
            typing.append((Q['gamma'].cpu().numpy(), Q['rho'].cpu().numpy()))
        for i, desc_id in enumerate(qb['desc_ids']):
            kept = temporal_nms(cands[i][finite[i]], nms, keep)
            predictions[str(desc_id)] = [[index['videos'][int(r[0])], float(r[1]), float(r[2]), float(r[3])] for r in kept]
            video_rank[str(desc_id)] = int(ranks[i])
            top_videos[str(desc_id)] = [[index['videos'][int(p)], float(sc)] for p, sc in zip(top_pos[i], top_score[i])]
    return {'predictions': predictions, 'video_rank': video_rank, 'top_videos': top_videos, 'latency_seconds_per_query': float(np.mean(latencies)),
            'typing': typing, 'n_queries': n_queries, 'n_videos': n_videos}


def labelled_video_ranks(video_best: torch.Tensor, positions: list[int]) -> torch.Tensor:
    """Post-hoc diagnostic only: rank of the labelled video's best interval. A video absent from the index ranks last + 1."""
    pos = torch.tensor(positions, device=video_best.device)
    found = pos >= 0
    own = video_best.gather(1, pos.clamp(min=0)[:, None])
    ranks = (video_best > own).sum(1) + 1
    return torch.where(found, ranks, torch.full_like(ranks, video_best.shape[1] + 1))


def video_recall(video_rank: dict, ks=(1, 5, 10, 100)) -> dict:
    ranks = np.asarray(list(video_rank.values()))
    return {f'VR@{k}': float(100 * (ranks <= k).mean()) for k in ks}
