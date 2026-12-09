"""Portable DiTraR input, output, and cache locations."""
from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
S2 = ROOT
TVR = Path(os.environ.get('DITRAR_DATA', str(ROOT / 'data/tvr'))).resolve()
CACHE = Path(os.environ.get('DITRAR_CACHE', str(ROOT / 'cache'))).resolve()
MANIFESTS = ROOT / 'manifests'
RUNS = Path(os.environ.get('DITRAR_RUNS', str(ROOT / 'runs'))).resolve()
WORK = Path(os.environ.get('DITRAR_WORK', str(ROOT / 'work'))).resolve()
RESULTS = Path(os.environ.get('DITRAR_RESULTS', str(ROOT / 'results'))).resolve()
DOCS = ROOT / 'docs'
LOGS = ROOT / 'logs'
EXT = TVR
os.environ.setdefault('HF_HOME', str(CACHE / 'hf'))
os.environ.setdefault('STANZA_RESOURCES_DIR', str(CACHE / 'stanza_resources'))
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

# Names of inputs that study-2 indexing, training and inference must never read (used only by the runtime file audit).
BASELINE_INPUT_PATTERN = r'top100_hero|train_select100|top2000|reference_results|first_stage_trained_model|demul|tvr_feature_release'

CLIP_SECONDS = 1.5  # nominal TVR/HERO feature stride; verified in the audit, not assumed elsewhere

OFFICIAL_TRAIN = TVR / 'official_train.jsonl'
OFFICIAL_VAL = TVR / 'official_val.jsonl'
VIDEO2DUR = TVR / 'video2dur_idx.json'
SUBTITLES = EXT / 'tvqa_preprocessed_subtitles.jsonl'


def load_jsonl(path) -> list[dict]:
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def atomic_write_json(path, obj, indent=1) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + '.', suffix='.part')
    with os.fdopen(fd, 'w') as handle:
        json.dump(obj, handle, indent=indent, allow_nan=False)
    os.replace(tmp, path)
    os.chmod(path, 0o644)


def atomic_write_text(path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + '.', suffix='.part')
    with os.fdopen(fd, 'w') as handle:
        handle.write(text)
    os.replace(tmp, path)
    os.chmod(path, 0o644)


_EP = re.compile(r'^(?:(?P<show>[a-z]+)_)?(?P<ep>s\d+e\d+(?:-\d+)?)_seg\d+_clip_\d+$')


def episode_id(video_id: str) -> str:
    """Source-episode key: everything before `_seg`. Clips of one episode must share a split."""
    return video_id.split('_seg', 1)[0]


def show_id(video_id: str) -> str:
    match = _EP.match(video_id)
    if match is None:
        return 'unparsed'
    return match.group('show') or 'bbt'  # The Big Bang Theory clips carry no show prefix in TVQA/TVR


def clip_index(video_id: str) -> int:
    return int(video_id.rsplit('_clip_', 1)[1])
