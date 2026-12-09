"""Training and evaluation of one registered study-2 variant.

Usage (always through the mandatory interpreter):
    python3 -m s2.train --config configs/<name>.json            # train (resumes from the last epoch checkpoint)
    python3 -m s2.train --config ... --eval-only --cohorts official_val
Stages are idempotent: a completed epoch or evaluation is skipped on relaunch.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import Corpus, QuerySet
from .model import Config, S2Model, positive_mask
from .paths import CACHE, MANIFESTS, RUNS, ROOT, OFFICIAL_TRAIN, OFFICIAL_VAL, atomic_write_json, load_jsonl
from .search import build_index, search, video_recall

sys.path.insert(0, str(ROOT / 'src'))
from ditrar.evaluation import evaluate_predictions, save_predictions_jsonl  # shared evaluator of the repository

DEFAULTS = {
    'name': None, 'seed': 2027, 'train_cohort': 'train_fit', 'eval_cohorts': ['dev_select'], 'parser_mode': 'program',
    'use_parser_priors': True, 'epochs': 6, 'batch': 64, 'p_same_show': 0.75, 'lr_text': 1.5e-5, 'lr_new': 3e-4,
    'weight_decay': 0.01, 'warmup_steps': 300, 'grad_clip': 1.0, 'lambda_m2q': 0.5, 'lambda_refine': 1.0, 'lambda_clip': 1.0, 'lambda_neg_clip': 1.0, 'separate_clip': False, 'monitor_limit': None, 'pos_iou': 0.7,
    'max_probes': 10, 'video_probe': True, 'model': {}, 'eval': {'query_batch': 16, 'pre_nms': 600, 'nms': 0.7, 'keep': 100, 'per_video': 20}, 'max_steps': None,
    'eval_limit': None, 'train_limit': None,
}


def log(msg: str) -> None:
    print(f'[{time.strftime("%Y-%m-%dT%H:%M:%S")}] {msg}', flush=True)


def load_config(path: str) -> dict:
    cfg = dict(DEFAULTS)
    user = json.load(open(path))
    for key, value in user.items():
        if key not in cfg:
            raise KeyError(f'unknown config key {key}')
        cfg[key] = {**cfg[key], **value} if isinstance(cfg[key], dict) else value
    cfg['name'] = cfg['name'] or Path(path).stem
    return cfg


class BatchSampler:
    """Unique videos per batch (one query each). A share of batches draws all videos from one show: hard negatives."""

    def __init__(self, queryset: QuerySet, corpus: Corpus, batch: int, p_same_show: float, seed: int):
        self.qs, self.batch, self.p = queryset, batch, p_same_show
        self.rng = random.Random(seed)
        self.videos = sorted(queryset.by_video)
        self.by_show = {}
        for v in self.videos:
            self.by_show.setdefault(corpus.shows[corpus.vid2i[v]], []).append(v)
        self.show_names = sorted(self.by_show)
        self.show_weights = [len(self.by_show[s]) for s in self.show_names]
        self.pointer = {v: 0 for v in self.videos}
        self.order = {v: self.rng.sample(queryset.by_video[v], len(queryset.by_video[v])) for v in self.videos}
        self.steps_per_epoch = len(queryset) // batch

    def draw(self) -> list[int]:
        if self.rng.random() < self.p:
            show = self.rng.choices(self.show_names, weights=self.show_weights)[0]
            pool = self.by_show[show]
        else:
            pool = self.videos
        videos = self.rng.sample(pool, min(self.batch, len(pool)))
        out = []
        for v in videos:
            k = self.pointer[v]
            out.append(self.order[v][k % len(self.order[v])])
            self.pointer[v] = k + 1
        return out


def step_loss(model: S2Model, corpus: Corpus, queryset: QuerySet, indices: list[int], cfg: dict):
    qb = queryset.collate(indices, device=corpus.device)
    vid = torch.tensor([corpus.vid2i[v] for v in qb['videos']], device=corpus.device)
    V = model.index_videos(corpus.batch(vid))
    Q = model.encode_queries(qb)
    energy, _, tracks = model.energy(Q, V, return_tracks=True)          # [B, B, T, L]; query i belongs to video i
    pos, iou, start, end = positive_mask(V, qb['ts'], cfg['pos_iou'])
    b = energy.shape[0]
    log_z = torch.logsumexp(energy.flatten(1), dim=1)
    match = torch.logsumexp(energy.masked_fill(~pos[None], float('-inf')).flatten(2), dim=2)   # [query j, video i]
    target = torch.arange(b, device=energy.device)
    loss_q2m = (log_z - match.diagonal()).mean()
    loss_m2q = F.cross_entropy(match.t(), target)
    stats = {'q2m': loss_q2m.item(), 'm2q': loss_m2q.item()}
    total = loss_q2m + cfg['lambda_m2q'] * loss_m2q
    if model.cfg.refine and cfg['lambda_refine'] > 0:
        t = energy.shape[2]
        soft = (iou >= 0.5) | pos
        pick = torch.multinomial(soft.flatten(1).float(), 1)[:, 0]
        s_idx, l_idx = pick // iou.shape[2], pick % iou.shape[2]
        e_idx = (s_idx + model.lengths[l_idx] - 1).clamp(max=t - 1)
        rows = torch.arange(b, device=energy.device)
        delta = model.refine(Q['q_h'], V['gB'], s_idx, e_idx)
        goal = torch.stack([qb['ts'][:, 0] - start[rows, s_idx, 0], qb['ts'][:, 1] - end[rows, s_idx, l_idx]], dim=1).clamp(-3, 3)
        loss_ref = F.smooth_l1_loss(delta, goal)
        total = total + cfg['lambda_refine'] * loss_ref
        stats['refine'] = loss_ref.item()
    if tracks is not None and cfg['lambda_clip'] > 0:
        valid = V['valid']
        t = valid.shape[1]
        inside, start_l, end_l = (x[target, target] for x in tracks)        # own video only: [B, T]
        grid = torch.arange(t, device=valid.device)[None].float() * 1.5
        overlap = (torch.minimum(grid + 1.5, qb['ts'][:, 1:2]) - torch.maximum(grid, qb['ts'][:, 0:1])).clamp(min=0)
        label = ((overlap >= 0.75) | (overlap >= 0.5 * (qb['ts'][:, 1:2] - qb['ts'][:, 0:1]))).float()
        bce = F.binary_cross_entropy_with_logits(inside, label, reduction='none')
        loss_in = (bce * valid).sum() / valid.sum()
        last = (V['T'] - 1).clamp(min=0)
        s_tgt = torch.minimum((qb['ts'][:, 0] / 1.5).floor().long().clamp(min=0), last)
        e_tgt = torch.minimum(((qb['ts'][:, 1] / 1.5).ceil().long() - 1).clamp(min=0), last)
        e_tgt = torch.maximum(e_tgt, s_tgt)
        loss_se = F.nll_loss(start_l, s_tgt) + F.nll_loss(end_l, e_tgt)     # tracks are already log-probabilities over clips
        # clips of every other video in the batch are outside the moment: keeps inside logits comparable across videos
        off = ~torch.eye(b, dtype=torch.bool, device=valid.device)
        neg = F.softplus(tracks[0]) * valid[None] * off[..., None]
        loss_neg = neg.sum() / (valid[None] * off[..., None]).sum().clamp(min=1)
        total = total + cfg['lambda_clip'] * (loss_in + 0.5 * loss_se + cfg['lambda_neg_clip'] * loss_neg)
        stats['clip'] = loss_in.item()
        stats['edge'] = loss_se.item()
        stats['neg'] = loss_neg.item()
    with torch.no_grad():
        own = energy[target, target]
        top = own.flatten(1).argmax(1)
        stats['svmr_iou'] = float(iou.flatten(1)[target, top].mean())
        stats['video_acc'] = float((energy.flatten(2).amax(2).argmax(1) == target).float().mean())
    return total, stats


def evaluate(model: S2Model, corpus: Corpus, cfg: dict, cohort: str, run_dir: Path, tag: str = 'final') -> dict:
    out_path = run_dir / f'metrics_{cohort}_{tag}.json'
    if out_path.exists():
        return json.load(open(out_path))
    model.eval()
    queryset = QuerySet(cohort, cfg['parser_mode'], cfg['max_probes'], cfg['use_parser_priors'], limit=cfg['eval_limit'], video_probe=cfg['video_probe'],
                        mask_kinds=tuple(cfg.get('eval_mask_kinds', ())))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    index = build_index(model, corpus, queryset.videos)
    tick = time.time()
    result = search(model, index, queryset, **cfg['eval'])
    seconds = time.time() - tick
    records = {r['desc_id']: r for r in load_jsonl(OFFICIAL_VAL if cohort == 'official_val' else OFFICIAL_TRAIN)}
    wanted = [records[it['desc_id']] for it in queryset.items]
    metrics = evaluate_predictions(result['predictions'], wanted)
    by_type = {}
    for qtype in ('v', 't', 'vt'):
        subset = [r for r in wanted if r['type'] == qtype]
        by_type[qtype] = evaluate_predictions({str(r['desc_id']): result['predictions'][str(r['desc_id'])] for r in subset}, subset)['full']
    summary = {'cohort': cohort, 'config': cfg['name'], 'vcmr': metrics, 'vcmr_by_type': by_type, 'video_retrieval': video_recall(result['video_rank']),
               'cost': {'corpus_videos': result['n_videos'], 'corpus_clips': index['n_clips'], 'index_build_seconds': index['build_seconds'],
                        'index_bytes': index['index_bytes'], 'search_seconds_total': seconds,
                        'search_seconds_per_query_gpu_batched': result['latency_seconds_per_query'],
                        'lattice_intervals_scored_per_query': int(sum(int(c['valid'].shape[0] * c['valid'].shape[1]) for c in index['chunks']) * len(model.lengths)),
                        'peak_gpu_bytes': int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None},
               'protocol': {**cfg['eval'], 'candidate_source': 'own exhaustive lattice search over every corpus video'}}
    save_predictions_jsonl(run_dir / f'predictions_{cohort}_{tag}.jsonl', result['predictions'])
    atomic_write_json(run_dir / f'video_rank_{cohort}_{tag}.json', result['video_rank'], indent=None)
    atomic_write_json(run_dir / f'top_videos_{cohort}_{tag}.json', result['top_videos'], indent=None)   # our own video ranking (input of stage R)
    if result['typing']:
        gamma = np.concatenate([np.pad(g, ((0, 0), (0, cfg['max_probes'] - g.shape[1]), (0, 0))) for g, _ in result['typing']])
        rho = np.concatenate([np.pad(r, ((0, 0), (0, cfg['max_probes'] - r.shape[1]), (0, 0), (0, 0))) for _, r in result['typing']])
        np.savez_compressed(run_dir / f'typing_{cohort}_{tag}.npz', gamma=gamma.astype(np.float16), rho=rho.astype(np.float16),
                            desc_ids=np.asarray([it['desc_id'] for it in queryset.items]))
    atomic_write_json(out_path, summary)
    model.train()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--eval-only', action='store_true')
    parser.add_argument('--cohorts', nargs='*')
    parser.add_argument('--mask-kinds', nargs='*', default=[], help='diagnostic: close these probe kinds at inference')
    parser.add_argument('--tag', default='final')
    parser.add_argument('--no-refine', action='store_true', help='diagnostic: report lattice boundaries without sub-clip refinement')
    parser.add_argument('--query-batch', type=int, help='evaluation batch size (speed/memory only)')
    parser.add_argument('--probe-scale', type=float, default=1.0, help='diagnostic: multiply assertion-probe gates at inference')
    parser.add_argument('--eval-channels', nargs='*', help='diagnostic: evidence channels left open at inference')
    parser.add_argument('--eval-layouts', nargs='*', help='diagnostic: layouts available to every probe at inference')
    args = parser.parse_args()
    cfg = load_config(args.config)
    cfg['eval_mask_kinds'] = list(args.mask_kinds)
    if args.no_refine:
        cfg['eval'] = {**cfg['eval'], 'refine': False}
    if args.query_batch:
        cfg['eval'] = {**cfg['eval'], 'query_batch': args.query_batch}
    opened = []
    if os.environ.get('S2_AUDIT_FILES'):       # record every file this process opens (runtime proof of input independence)
        def hook(event, hook_args):
            if event == 'open' and isinstance(hook_args[0], (str, bytes, os.PathLike)):
                opened.append(os.fsdecode(hook_args[0]))
        sys.addaudithook(hook)
    run_dir = RUNS / cfg['name']
    (run_dir / 'ckpt').mkdir(parents=True, exist_ok=True)
    lock = open(run_dir / 'run.lock', 'w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log(f'another process holds the lock for {cfg["name"]}; exiting')
        return
    os.environ.setdefault('HF_HOME', str(CACHE / 'hf'))
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    torch.manual_seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    random.seed(cfg['seed'])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    status_path = run_dir / 'status.json'

    def status(**kw):
        atomic_write_json(status_path, {'name': cfg['name'], 'pid': os.getpid(), 'updated': time.strftime('%Y-%m-%dT%H:%M:%S'), **kw})

    status(state='loading')
    if args.tag == 'final':
        atomic_write_json(run_dir / 'config_resolved.json', cfg)
    cohorts = args.cohorts or cfg['eval_cohorts']
    ids = json.load(open(MANIFESTS / 'split_ids.json'))
    needed = set()
    for cohort in ([] if args.eval_only else [cfg['train_cohort']]) + list(cohorts):
        needed.update(ids[cohort]['videos'])
    model_cfg = Config(**{**cfg['model'], **{k: tuple(v) for k, v in cfg['model'].items() if isinstance(v, list)}})
    if args.eval_channels:
        model_cfg.channels = tuple(args.eval_channels)
    if args.eval_layouts:
        model_cfg.layouts = model_cfg.probe_layouts = tuple(args.eval_layouts)
    corpus = Corpus(sorted(needed), use_slowfast=model_cfg.use_slowfast)
    log(f'corpus: {len(corpus.videos)} videos, {corpus.n_rows} clips on GPU')
    model = S2Model(model_cfg, torch.from_numpy(np.load(CACHE / 'speaker_name_emb.npy').astype(np.float32))).cuda()
    model.eval_probe_scale = args.probe_scale
    done_marker = run_dir / 'TRAINING_COMPLETE'
    ckpts = sorted((run_dir / 'ckpt').glob('epoch_*.pt'))
    start_epoch = 0
    state = None
    if ckpts:
        state = torch.load(ckpts[-1], map_location='cuda', weights_only=False)
        model.load_state_dict(state['model'], strict=False)
        start_epoch = state['epoch']
        log(f'resumed from {ckpts[-1].name}')
    if not args.eval_only and not done_marker.exists():
        queryset = QuerySet(cfg['train_cohort'], cfg['parser_mode'], cfg['max_probes'], cfg['use_parser_priors'], limit=cfg['train_limit'], video_probe=cfg['video_probe'])
        sampler = BatchSampler(queryset, corpus, cfg['batch'], cfg['p_same_show'], cfg['seed'])
        total_steps = cfg['max_steps'] or cfg['epochs'] * sampler.steps_per_epoch
        optim = torch.optim.AdamW(model.param_groups(cfg['lr_text'], cfg['lr_new'], cfg['weight_decay']))
        base_lrs = [g['lr'] for g in optim.param_groups]
        scaler = torch.amp.GradScaler('cuda')
        step = 0
        if state is not None:
            optim.load_state_dict(state['optim'])
            step = state['step']
            sampler.rng.setstate(state['sampler_rng'])
            sampler.pointer = state['sampler_pointer']
        model.train()
        history = json.load(open(run_dir / 'history.json')) if (run_dir / 'history.json').exists() else []
        t0 = time.time()
        for epoch in range(start_epoch, cfg['epochs']):
            agg = {}
            for _ in range(sampler.steps_per_epoch):
                if step >= total_steps:
                    break
                lr_scale = min(1.0, (step + 1) / cfg['warmup_steps']) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / total_steps)))
                for group, base in zip(optim.param_groups, base_lrs):
                    group['lr'] = base * lr_scale
                loss, stats = step_loss(model, corpus, queryset, sampler.draw(), cfg)
                if not torch.isfinite(loss):
                    raise RuntimeError(f'non-finite loss at step {step}: {stats}')
                optim.zero_grad(set_to_none=True)
                loss.backward()
                if cfg['separate_clip']:
                    boundary = model.boundary_parameters()
                    boundary_ids = {id(p) for p in boundary}
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if id(p) not in boundary_ids], cfg['grad_clip'])
                    torch.nn.utils.clip_grad_norm_(boundary, cfg['grad_clip'])
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
                optim.step()
                step += 1
                for k, v in stats.items():
                    agg[k] = agg.get(k, 0.0) + v
                agg['n'] = agg.get('n', 0) + 1
                if step % 100 == 0:
                    mean = {k: round(v / agg['n'], 4) for k, v in agg.items() if k != 'n'}
                    log(f'epoch {epoch + 1} step {step}/{total_steps} {mean} | {(time.time() - t0) / max(step - (state["step"] if state else 0), 1):.3f}s/step '
                        f'| gpu {torch.cuda.max_memory_allocated() / 2 ** 30:.1f}GB')
                    status(state='training', epoch=epoch + 1, step=step, total_steps=total_steps, **mean)
            mean = {k: v / max(agg.get('n', 1), 1) for k, v in agg.items() if k != 'n'}
            history.append({'epoch': epoch + 1, 'step': step, **mean, 'alpha': model.log_alpha.exp().tolist(), 'beta': model.log_beta.exp().tolist(),
                            'elapsed_seconds': time.time() - t0})
            atomic_write_json(run_dir / 'history.json', history)
            tmp = run_dir / 'ckpt' / f'epoch_{epoch + 1:02d}.pt.part'
            torch.save({'model': model.state_dict(), 'optim': optim.state_dict(), 'epoch': epoch + 1, 'step': step,
                        'sampler_rng': sampler.rng.getstate(), 'sampler_pointer': sampler.pointer}, tmp)
            os.replace(tmp, run_dir / 'ckpt' / f'epoch_{epoch + 1:02d}.pt')
            for old in sorted((run_dir / 'ckpt').glob('epoch_*.pt'))[:-1]:
                old.unlink()
            log(f'epoch {epoch + 1} complete: {mean}')
            if cfg['monitor_limit']:      # development monitoring on a fixed subset of the first evaluation cohort
                mon = evaluate(model, corpus, {**cfg, 'eval_limit': cfg['monitor_limit']}, cfg['eval_cohorts'][0], run_dir, tag=f'ep{epoch + 1:02d}')
                log(f'monitor epoch {epoch + 1}: R1@0.5 {mon["vcmr"]["full"]["R1@0.5"]:.2f} R1@0.7 {mon["vcmr"]["full"]["R1@0.7"]:.2f} '
                    f'VR@1 {mon["video_retrieval"]["VR@1"]:.2f} VR@10 {mon["video_retrieval"]["VR@10"]:.2f}')
            if step >= total_steps:
                break
        atomic_write_json(run_dir / 'train_summary.json', {'steps': step, 'train_seconds': time.time() - t0, 'history': history,
                                                           'peak_gpu_bytes': int(torch.cuda.max_memory_allocated()),
                                                           'parameters': sum(p.numel() for p in model.parameters())})
        done_marker.write_text(time.strftime('%Y-%m-%dT%H:%M:%S'))
    for cohort in cohorts:
        status(state=f'evaluating {cohort}')
        summary = evaluate(model, corpus, cfg, cohort, run_dir, tag=args.tag)
        log(f'{cohort}: VCMR {json.dumps({k: round(v, 2) for k, v in summary["vcmr"]["full"].items() if k != "n_queries"})} '
            f'VR {json.dumps({k: round(v, 2) for k, v in summary["video_retrieval"].items()})}')
    status(state='complete')
    if os.environ.get('S2_AUDIT_FILES'):
        import re
        from .paths import BASELINE_INPUT_PATTERN
        forbidden = re.compile(BASELINE_INPUT_PATTERN, re.I)
        data_files = sorted({os.path.abspath(f) for f in opened if str(ROOT) in os.path.abspath(f) and '/hf/' not in f and '__pycache__' not in f
                             and not f.endswith('.py')})
        atomic_write_json(run_dir / f'file_access_audit_{args.tag}.json', {
            'files_opened_total': len(opened), 'project_data_files_opened': data_files,
            'forbidden_pattern': forbidden.pattern, 'forbidden_files_opened': sorted({f for f in opened if forbidden.search(f)}),
            'note': 'Python audit hook on every open() during this evaluation. An empty forbidden list means no baseline candidate list, '
                    'baseline prediction, baseline checkpoint or CONQUER/HERO release file was read.'})
    if args.tag == 'final':
        (run_dir / 'RUN_COMPLETE').write_text(time.strftime('%Y-%m-%dT%H:%M:%S'))


if __name__ == '__main__':
    main()
