"""Exact energy ensemble of the four published witness-interval scorers."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from s2.paths import ROOT, CACHE, RUNS, MANIFESTS, WORK, RESULTS
from . import analysis as an
from s2.data import Corpus, QuerySet, lattice_seconds
from s2.lattice import LENGTHS
from s2.model import Config, S2Model
from s2.search import build_index, temporal_nms
from s2.train import load_config
from .evaluation import load_predictions_jsonl, save_predictions_jsonl
HERE = ROOT

N_LEN = len(LENGTHS)


def log(msg: str) -> None:
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def load_member(run: str):
    path = HERE / 'configs' / f'{run}.json'
    cfg = load_config(str(path))
    model_cfg = Config(**{**cfg['model'], **{k: tuple(v) for k, v in cfg['model'].items() if isinstance(v, list)}})
    model = S2Model(model_cfg, torch.from_numpy(np.load(CACHE / 'speaker_name_emb.npy').astype(np.float32))).cuda()
    run_dir = RUNS / run
    assert (run_dir / 'TRAINING_COMPLETE').exists(), f'{run} has not finished training'
    ckpt = sorted((run_dir / 'ckpt').glob('epoch_*.pt'))[-1]
    state = torch.load(ckpt, map_location='cpu', weights_only=False)
    # Optimizer state in a locally trained checkpoint is not needed for inference.
    model.load_state_dict(state['model'], strict=True)
    model.eval()
    return model, cfg, {'run': run, 'config': str(path.relative_to(ROOT)), 'checkpoint': ckpt.name, 'epoch': int(state['epoch'])}


@torch.no_grad()
def run(cohort: str, members: list[str], subsets: dict, limit: int | None = None) -> dict:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    ids = json.load(open(MANIFESTS / 'split_ids.json'))[cohort]
    corpus = Corpus(sorted(ids['videos']))
    models, cfgs, infos, querysets, indexes = [], [], [], [], []
    for name in members:
        model, cfg, info = load_member(name)
        qs = QuerySet(cohort, cfg['parser_mode'], cfg['max_probes'], cfg['use_parser_priors'], limit=limit, video_probe=cfg['video_probe'])
        models.append(model), cfgs.append(cfg), infos.append(info), querysets.append(qs)
        indexes.append(build_index(model, corpus, qs.videos))
    assert all(ix['videos'] == indexes[0]['videos'] for ix in indexes) and all([it['desc_id'] for it in qs.items] == [it['desc_id'] for it in querysets[0].items] for qs in querysets)
    ev = cfgs[0]['eval']
    videos = indexes[0]['videos']
    chunks = indexes[0]['chunks']
    chunk_bases = np.cumsum([0] + [c['valid'].shape[0] for c in chunks])
    times = [lattice_seconds(c['T'], c['full_T'], c['duration'], c['valid'].shape[1]) for c in chunks]
    n_queries = len(querysets[0])
    preds = {name: {} for name in subsets}
    seconds = 0.0
    spreads = []
    for lo in range(0, n_queries, ev['query_batch']):
        idx = range(lo, min(lo + ev['query_batch'], n_queries))
        torch.cuda.synchronize()
        tick = time.time()
        qbs = [qs.collate(idx, device='cuda') for qs in querysets]
        Qs = [m.encode_queries(qb) for m, qb in zip(models, qbs)]
        bq = qbs[0]['n_queries']
        top = {name: ([], []) for name in subsets}
        base_video_best, base_video_spreads = [], []
        for ci in range(len(chunks)):
            Vs = [{k: (v.float() if v.is_floating_point() else v) for k, v in ix['chunks'][ci].items()} for ix in indexes]
            energies = [m.energy(Q, V)[0] for m, Q, V in zip(models, Qs, Vs)]
            # Same original 20 intervals of the top video used by the archived pool.
            base_scores = energies[0].flatten(2).topk(min(ev['per_video'], energies[0].shape[2] * N_LEN), dim=2).values
            base_video_best.append(base_scores[..., 0])
            # NumPy float64 std(ddof=0) matches the original analysis exactly.
            bs = base_scores.double().cpu().numpy()
            base_video_spreads.append(np.nanstd(np.where(np.isfinite(bs), bs, np.nan), axis=-1))
            bv, t = chunks[ci]['valid'].shape
            start_s, end_s, _ = times[ci]
            for name, members_idx in subsets.items():
                energy = energies[members_idx[0]] if len(members_idx) == 1 else torch.stack([energies[k] for k in members_idx]).mean(0)
                per_vid_score, per_vid_pos = energy.flatten(2).topk(min(ev['per_video'], t * N_LEN), dim=2)
                m = per_vid_score.shape[2]
                k = min(300, bv * m)
                score, flat_pos = per_vid_score.flatten(1).topk(k, dim=1)
                v_local = flat_pos // m
                pos = per_vid_pos.flatten(1).gather(1, flat_pos)
                s_idx, l_idx = pos // N_LEN, pos % N_LEN
                st, ed = start_s[v_local, s_idx, 0], end_s[v_local, s_idx, l_idx]
                e_idx = (s_idx + models[0].lengths[l_idx] - 1).clamp(max=t - 1)
                delta = 0
                for j in members_idx:
                    q_h = Qs[j]['q_h'][:, None].expand(bq, k, -1).reshape(bq * k, -1)
                    delta = delta + models[j].refine(q_h, Vs[j]['gB'][v_local.reshape(-1)], s_idx.reshape(-1), e_idx.reshape(-1)).view(bq, k, 2) / len(members_idx)
                dur = chunks[ci]['duration'][v_local]
                st2 = (st + delta[..., 0]).clamp(min=0)
                ed2 = torch.minimum(ed + delta[..., 1], torch.maximum(dur, ed))
                ok = ed2 > st2 + 0.2
                st, ed = torch.where(ok, st2, st), torch.where(ok, ed2, ed)
                top[name][0].append(score)
                top[name][1].append(torch.stack([(v_local + int(chunk_bases[ci])).float(), st, ed], dim=-1))
            del energies
        best_video = torch.cat(base_video_best, dim=1).topk(min(100, len(videos)), dim=1).indices[:, 0].cpu().numpy()
        batch_spreads = np.concatenate(base_video_spreads, axis=1)
        spreads.extend(batch_spreads[np.arange(bq), best_video].tolist())
        torch.cuda.synchronize()
        seconds += time.time() - tick
        for name in subsets:
            scores, meta = torch.cat(top[name][0], dim=1), torch.cat(top[name][1], dim=1)
            best, order = scores.topk(min(ev['pre_nms'], scores.shape[1]), dim=1)
            meta = torch.gather(meta, 1, order[..., None].expand(-1, -1, 3))
            cands = torch.cat([meta, best[..., None]], dim=-1).double().cpu().numpy()
            for i, desc_id in enumerate(qbs[0]['desc_ids']):
                kept = temporal_nms(cands[i][np.isfinite(cands[i][:, 3])], ev['nms'], ev['keep'])
                preds[name][str(desc_id)] = [[videos[int(r[0])], float(r[1]), float(r[2]), float(r[3])] for r in kept]
        if (lo // ev['query_batch']) % 40 == 0:
            log(f'{cohort}: {min(lo + ev["query_batch"], n_queries)}/{n_queries} queries')
    return {'preds': preds, 'members': infos, 'seconds_per_query_all_members_and_subsets': seconds / n_queries, 'n_queries': n_queries, 'n_videos': len(videos), 'energy_unit_u': float(np.median(spreads))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--cohort', required=True, choices=['dev_select', 'dev_confirm', 'official_val'])
    ap.add_argument('--members', nargs='+')
    ap.add_argument('--limit', type=int)
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    if args.limit and not args.tag:
        ap.error('--limit requires --tag to keep smoke outputs separate from full-cohort predictions')
    prefix = 'val' if args.cohort == 'official_val' else 'dev'
    names = args.members or [f'{prefix}_{x}' for x in ('program', 'seed', 'ordinary', 'whole')]
    subsets = {n: (i,) for i, n in enumerate(names)}
    for i in range(1, len(names)):
        subsets[f'{names[0]}+{names[i]}'] = (0, i)
    for k in range(3, len(names) + 1):
        subsets['ENS' + str(k) + ':' + '+'.join(names[:k])] = tuple(range(k))
    out = run(args.cohort, names, subsets, args.limit)
    preds = out['preds']
    (WORK).mkdir(exist_ok=True)
    (RESULTS).mkdir(exist_ok=True)
    suffix = f'__{args.tag}' if args.tag else ''
    for name, p in preds.items():
        if '+' in name:
            save_predictions_jsonl(WORK / f'ensemble_{args.cohort}__{name.split(":")[0].replace("+", "_")}{suffix}.jsonl', p)
    save_predictions_jsonl(WORK / f'baseline_{args.cohort}{suffix}.jsonl', preds[names[0]])
    an.write_json(WORK / f'energy_unit_{args.cohort}{suffix}.json', {'energy_unit_u': out['energy_unit_u'], 'n_queries': out['n_queries']})
    # ---- labels from here on
    desc_ids = [int(k) for k in preds[names[0]]]
    records = an.load_records(args.cohort, desc_ids)
    base = preds[names[0]]
    result = {'cohort': args.cohort, 'members': out['members'], 'n_queries': out['n_queries'], 'n_videos': out['n_videos'],
              'weights': 'equal (mean energy); nothing tuned', 'subsets': {}}
    for name, p in preds.items():
        cell = {'metrics': an.subset_metrics(p, records)}
        if name != names[0]:
            cell['minus_base'] = an.paired(base, p, records)
        result['subsets'][name] = cell
    result['seconds_per_query_all_members_and_subsets'] = out['seconds_per_query_all_members_and_subsets']
    an.write_json(RESULTS / f'ensemble_{args.cohort}{suffix}.json', result)
    print(f'{args.cohort}: {out["n_queries"]} queries')
    print(f'{"subset":58s}  all R1@.5  R1@.7   VR@1 | v R1@.5  R1@.7 | vt R1@.5 R1@.7 | R10@.5 R100@.5 | minus base R1@.5 / R1@.7 [95%]')
    for name, cell in result['subsets'].items():
        m = cell['metrics']
        delta = ''
        if 'minus_base' in cell:
            p = cell['minus_base']['all']
            delta = '   '.join(f'{p[k]["delta_b_minus_a_pp"]:+.2f} [{p[k]["ci95_pp"][0]:+.2f}, {p[k]["ci95_pp"][1]:+.2f}]' for k in ('R1@0.5', 'R1@0.7'))
        print(f'{name[:58]:58s}  {m["all"]["R1@0.5"]:8.2f} {m["all"]["R1@0.7"]:6.2f} {m["all"]["VR@1"]:6.2f} | {m["v"]["R1@0.5"]:6.2f} {m["v"]["R1@0.7"]:6.2f} | '
              f'{m["vt"]["R1@0.5"]:6.2f} {m["vt"]["R1@0.7"]:6.2f} | {m["all"]["R10@0.5"]:6.2f} {m["all"]["R100@0.5"]:6.2f} | {delta}')


if __name__ == '__main__':
    main()
