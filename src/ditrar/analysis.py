"""Metrics and paired, video-cluster bootstrap comparisons for the final system."""
import json
from pathlib import Path
import numpy as np
from s2.paths import OFFICIAL_TRAIN, OFFICIAL_VAL, load_jsonl
from .evaluation import evaluate_predictions, paired_bootstrap, temporal_iou
def load_records(cohort: str, desc_ids) -> list[dict]:
    rows = load_jsonl(OFFICIAL_VAL if cohort == 'official_val' else OFFICIAL_TRAIN)
    by_id = {r['desc_id']: r for r in rows}
    return [by_id[d] for d in desc_ids]


def subset_metrics(predictions: dict, records: list[dict]) -> dict:
    out = {}
    groups = {'all': records, 'v': [r for r in records if r['type'] == 'v'], 't': [r for r in records if r['type'] == 't'],
              'vt': [r for r in records if r['type'] == 'vt']}
    for name, recs in groups.items():
        preds = {str(r['desc_id']): predictions[str(r['desc_id'])] for r in recs}
        m = evaluate_predictions(preds, recs, ranks=(1, 5, 10, 100))['full']
        top_video = np.mean([bool(preds[str(r['desc_id'])]) and preds[str(r['desc_id'])][0][0] == r['vid_name'] for r in recs])
        out[name] = {**m, 'VR@1': 100.0 * float(top_video)}
    return out


def paired(pred_a: dict, pred_b: dict, records: list[dict], metrics=((1, 0.5), (1, 0.7), (10, 0.5), (10, 0.7), (100, 0.5), (100, 0.7))) -> dict:
    """B minus A with video-clustered paired bootstrap intervals, overall and by annotated query type."""
    out = {}
    for name, recs in {'all': records, 'v': [r for r in records if r['type'] == 'v'], 't': [r for r in records if r['type'] == 't'],
                       'vt': [r for r in records if r['type'] == 'vt']}.items():
        pa = {str(r['desc_id']): pred_a[str(r['desc_id'])] for r in recs}
        pb = {str(r['desc_id']): pred_b[str(r['desc_id'])] for r in recs}
        out[name] = {f'R{k}@{t:g}': paired_bootstrap(pa, pb, recs, rank=k, tiou=t) for k, t in metrics}
    return out


def top_prediction_outcome(predictions: dict, records: list[dict]) -> dict:
    vid_ok = np.array([bool(predictions[str(r['desc_id'])]) and predictions[str(r['desc_id'])][0][0] == r['vid_name'] for r in records])
    iou = np.array([temporal_iou(predictions[str(r['desc_id'])][0][1:3], r['ts']) if ok else 0.0 for r, ok in zip(records, vid_ok)])
    return {'video': vid_ok, 'iou': iou, 'hit05': iou >= 0.5, 'hit07': iou >= 0.7}


def strip_private(obj):
    if isinstance(obj, dict):
        return {k: strip_private(v) for k, v in obj.items() if not k.startswith('_')}
    return obj


def write_json(path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as handle:
        json.dump(strip_private(obj), handle, indent=1)
