"""Guards against ground-truth leakage and against any dependence on baseline-generated candidates."""
import copy
import inspect
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

S2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(S2 / 'src'))
import s2.data as data_module  # noqa: E402
import s2.model as model_module  # noqa: E402
import s2.search as search_module  # noqa: E402

FORBIDDEN = re.compile(r'top100_hero|train_select100|reference_results|predictions_\d+_before_nms|first_stage_trained_model|demul', re.I)


def test_no_inference_module_reads_baseline_candidates():
    for path in sorted((S2 / 'src' / 's2').rglob('*.py')):
        if path.name == 'paths.py':
            continue  # only defines the BASELINE directory constant used by the evaluation-time comparison script
        hits = [line for line in path.read_text().splitlines() if FORBIDDEN.search(line) and not line.strip().startswith('#')]
        assert not hits, f'{path.name} mentions a baseline candidate source: {hits[:2]}'


def test_corpus_and_index_never_touch_annotations():
    for fn in (data_module.Corpus.__init__, data_module.Corpus.batch, search_module.build_index, model_module.S2Model.index_videos):
        source = inspect.getsource(fn)
        assert 'OFFICIAL' not in source and "'ts'" not in source and 'desc_id' not in source, fn.__qualname__
    search_source = inspect.getsource(search_module.search)
    uses = [line.strip() for line in search_source.splitlines() if "qb['videos']" in line or "qb['ts']" in line]
    assert len(uses) == 1 and uses[0].startswith('ranks ='), 'ground-truth video identity may only feed the post-hoc rank diagnostic'


@pytest.mark.skipif(not torch.cuda.is_available() or not os.environ.get('DITRAR_GPU_TESTS'), reason='set DITRAR_GPU_TESTS=1 after preprocessing on a CUDA host')
def test_predictions_do_not_depend_on_ground_truth_and_are_deterministic():
    os.environ.setdefault('HF_HOME', str(S2 / 'cache' / 'hf'))
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    from s2.data import Corpus, QuerySet
    from s2.model import Config, S2Model
    from s2.paths import CACHE
    from s2.search import build_index, search
    torch.manual_seed(0)
    queries = QuerySet('dev_select', 'program', limit=24)
    videos = queries.videos[:200] + sorted({it['video'] for it in queries.items})
    videos = sorted(set(videos))
    corpus = Corpus(videos)
    model = S2Model(Config(), torch.from_numpy(np.load(CACHE / 'speaker_name_emb.npy').astype(np.float32))).cuda().eval()
    index = build_index(model, corpus, videos)
    first = search(model, index, queries, query_batch=8)
    again = search(model, index, queries, query_batch=8)
    assert first['predictions'] == again['predictions'], 'search must be deterministic'
    tampered = copy.copy(queries)
    tampered.items = [dict(it) for it in queries.items]
    rotated = [it['video'] for it in queries.items][1:] + [queries.items[0]['video']]
    for it, wrong_video in zip(tampered.items, rotated):
        it['video'] = wrong_video
        it['ts'] = (0.0, 1.0)
    changed = search(model, index, tampered, query_batch=8)
    assert first['predictions'] == changed['predictions'], 'changing the labels must not change a single prediction'
    assert first['video_rank'] != changed['video_rank'], 'only the post-hoc diagnostic may see the labels'
    for preds in first['predictions'].values():
        assert preds and all(np.isfinite(p[3]) and p[2] > p[1] >= 0 for p in preds)
        assert all(a[3] >= b[3] for a, b in zip(preds, preds[1:])), 'predictions are ranked by score'
        assert len({p[0] for p in preds}) > 1, 'a ranked list spans several corpus videos'
