"""Export candidate videos, select the verifier weight, and evaluate final predictions."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from s2.paths import ROOT, WORK, RESULTS
from . import analysis as an
from .evaluation import load_predictions_jsonl, save_predictions_jsonl
HERE = ROOT
CONFIGS = ROOT / 'configs'
def base_run(cohort):
    return 'val_program' if cohort == 'official_val' else 'dev_program'

LAMBDAS = (0.25, 0.5, 1.0, 2.0)                # four configurations, no more
TOP_VIDEOS = 10
CLIP = 4.0
RULE = 'on dev_select: largest mean of the two overall R@1 (IoU 0.5 and 0.7) of ENS+LLM; ties: smaller weight; the same weight is used for A+LLM'



def ens_file(cohort: str) -> Path:
    """Prediction file of the ensemble subset frozen on dev_select (stage `choose`)."""
    subset = json.load(open(CONFIGS / 'ensemble_choice.json'))['subset']
    return WORK / f'ensemble_{cohort}__{subset}.jsonl'


def stage_choose() -> None:
    """Freeze the ensemble size on dev_select: the ENS-k subset with the largest mean overall R@1 (IoU 0.5 and 0.7)."""
    res = json.load(open(RESULTS / 'ensemble_dev_select.json'))['subsets']
    cands = {name.split(':')[0]: 0.5 * (cell['metrics']['all']['R1@0.5'] + cell['metrics']['all']['R1@0.7']) for name, cell in res.items() if name.startswith('ENS')}
    best = max(sorted(cands), key=lambda k: cands[k])
    full = next(name for name in res if name.startswith(best + ':'))
    json.dump({'subset': best, 'members': full.split(':')[1].split('+'), 'chosen_on': 'dev_select', 'mean_R1_by_subset': cands,
               'rule': 'largest mean of overall R@1 at IoU 0.5 and 0.7 among the growing ensembles; equal weights, nothing else tuned'},
              open(CONFIGS / 'ensemble_choice.json', 'w'), indent=1)
    print('ensemble frozen on dev_select:', best, cands)


def distinct_videos(rows, k):
    out = []
    for r in rows:
        if r[0] not in out:
            out.append(r[0])
            if len(out) == k:
                break
    return out


def stage_export(cohorts) -> None:
    for cohort in cohorts:
        a = load_predictions_jsonl(WORK / f'baseline_{cohort}.jsonl')
        e = load_predictions_jsonl(ens_file(cohort))
        records = {str(r['desc_id']): r for r in an.load_records(cohort, [int(k) for k in a])}   # query text only
        queries = []
        for q in a:
            vids = distinct_videos(a[q], TOP_VIDEOS)
            vids += [v for v in distinct_videos(e[q], TOP_VIDEOS) if v not in vids]
            queries.append({'desc_id': int(q), 'text': ' '.join(records[q]['desc'].split()), 'videos': vids})
        json.dump({'cohort': cohort, 'ensemble_file': ens_file(cohort).name, 'queries': queries}, open(WORK / f'selector_input_{cohort}.json', 'w'))
        print(f'{cohort}: {len(queries)} queries, {sum(len(q["videos"]) for q in queries)} (query, video) pairs, mean {np.mean([len(q["videos"]) for q in queries]):.2f} videos per query')


def stage_export_base(cohort: str) -> None:
    """Label-free: the baseline's top-10 videos alone, so their reading can start before the ensemble exists.
    The full list (stage `export`) is a superset; llm_read.py reuses these readings and reads only the rest."""
    a = load_predictions_jsonl(WORK / f'baseline_{cohort}.jsonl')
    records = {str(r['desc_id']): r for r in an.load_records(cohort, [int(k) for k in a])}   # query text only
    queries = [{'desc_id': int(q), 'text': ' '.join(records[q]['desc'].split()), 'videos': distinct_videos(a[q], TOP_VIDEOS)} for q in a]
    json.dump({'cohort': cohort, 'part': 'baseline top videos', 'queries': queries}, open(WORK / f'selector_input_{cohort}_partA.json', 'w'))
    print(f'{cohort} part A: {len(queries)} queries, {sum(len(q["videos"]) for q in queries)} (query, video) pairs')


def load(cohort: str):
    a = load_predictions_jsonl(WORK / f'baseline_{cohort}.jsonl')
    e = load_predictions_jsonl(ens_file(cohort))
    llm = {}
    for desc_id, video, p, st, ed in json.load(open(WORK / f'llm_{cohort}.json'))['rows']:
        llm[(str(desc_id), video)] = min(CLIP, max(-CLIP, math.log(max(p, 1e-6) / max(1 - p, 1e-6))))
    needed={(q,v) for q in a for v in set(distinct_videos(a[q],TOP_VIDEOS)+distinct_videos(e[q],TOP_VIDEOS))}
    missing=needed-set(llm)
    if missing:
        raise ValueError(f'{len(missing)} candidate readings are missing; regenerate readings for these model predictions.')
    unit = json.load(open(WORK / f'energy_unit_{cohort}.json'))['energy_unit_u']
    records = an.load_records(cohort, [int(k) for k in a])
    return a, e, llm, unit, records


def rerank(preds: dict, llm: dict, w: float) -> dict:
    out = {}
    for q, rows in preds.items():
        scored = [[r[0], r[1], r[2], r[3] + w * llm.get((q, r[0]), -CLIP)] for r in rows]
        out[q] = sorted(scored, key=lambda r: -r[3])
    return out


def evaluate(a, e, llm, unit, records, lam: float) -> dict:
    systems = {'A': a, 'ENS': e, 'A+LLM': rerank(a, llm, lam * unit), 'ENS+LLM': rerank(e, llm, lam * unit)}
    out = {'lambda': lam, 'energy_unit_u': unit, 'metrics': {name: an.subset_metrics(p, records) for name, p in systems.items()}, 'paired': {}}
    for base, other in (('A', 'ENS'), ('A', 'A+LLM'), ('A', 'ENS+LLM'), ('ENS', 'ENS+LLM')):
        out['paired'][f'{other}_minus_{base}'] = an.paired(systems[base], systems[other], records, metrics=((1, 0.5), (1, 0.7), (10, 0.5), (100, 0.5)))
    return out


def show(res: dict) -> None:
    print(f'{"system":9s}  all R1@.5  R1@.7   VR@1 | v R1@.5  R1@.7  VR@1 | t R1@.5  R1@.7  VR@1 | vt R1@.5 R1@.7  VR@1 | R10@.5 R100@.5')
    for name, m in res['metrics'].items():
        print(f'{name:9s}  ' + ' | '.join(f'{m[g]["R1@0.5"]:7.2f} {m[g]["R1@0.7"]:6.2f} {m[g]["VR@1"]:6.2f}' for g in ('all', 'v', 't', 'vt')) + f' | {m["all"]["R10@0.5"]:6.2f} {m["all"]["R100@0.5"]:6.2f}')
    for name, p in res['paired'].items():
        print(f'  {name:18s} ' + '   '.join(f'{g} ' + ' / '.join(f'{p[g][k]["delta_b_minus_a_pp"]:+.2f} [{p[g][k]["ci95_pp"][0]:+.2f}, {p[g][k]["ci95_pp"][1]:+.2f}]' for k in ('R1@0.5', 'R1@0.7')) for g in ('all', 'v')))


def stage_develop() -> None:
    a, e, llm, unit, records = load('dev_select')
    table = [evaluate(a, e, llm, unit, records, lam) for lam in LAMBDAS]
    key = lambda r: 0.5 * (r['metrics']['ENS+LLM']['all']['R1@0.5'] + r['metrics']['ENS+LLM']['all']['R1@0.7'])   # noqa: E731
    best = sorted(table, key=lambda r: (-round(key(r), 9), r['lambda']))[0]
    RESULTS.mkdir(exist_ok=True)
    json.dump({'frozen_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'developed_on': 'dev_select', 'lambdas_tried': list(LAMBDAS),
               'selection_rule': RULE, 'selected_lambda': best['lambda'], 'top_videos_read': TOP_VIDEOS, 'logit_clip': CLIP,
               'reader': 'Qwen/Qwen3.5-27B, bundled grouped transcript reader, original prompt', 'ensemble_file': ens_file('dev_select').name},
              open(CONFIGS / 'selector_frozen.json', 'w'), indent=1)
    an.write_json(RESULTS / 'selector_dev_select.json', {'configurations': table, 'selected_lambda': best['lambda'], 'rule': RULE})
    for row in table:
        print(f'=== dev_select  lambda {row["lambda"]}' + ('   <== selected' if row is best else ''))
        show(row)


def stage_confirm(cohort: str = 'dev_confirm') -> None:
    frozen = json.load(open(CONFIGS / 'selector_frozen.json'))
    a, e, llm, unit, records = load(cohort)
    res = evaluate(a, e, llm, unit, records, frozen['selected_lambda'])
    save_predictions_jsonl(WORK / f"ditrar_{cohort}.jsonl", rerank(e, llm, frozen["selected_lambda"] * unit))
    an.write_json(RESULTS / f'selector_{cohort}.json', res)
    print(f'=== {cohort}  frozen lambda {frozen["selected_lambda"]}')
    show(res)


if __name__ == '__main__':
    WORK.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    stage = sys.argv[1]
    if stage == 'choose':
        stage_choose()
    elif stage == 'export':
        stage_export(sys.argv[2:])
    elif stage == 'export_base':
        stage_export_base(sys.argv[2])
    elif stage == 'develop':
        stage_develop()
    elif stage == 'confirm':
        stage_confirm(*sys.argv[2:3])
    else:
        raise SystemExit(__doc__)
