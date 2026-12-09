"""Regression checks for behavior needed when removing the research workspace dependencies."""
import json
from pathlib import Path
import numpy as np
from ditrar.selector import rerank, distinct_videos
from ditrar.transcript import render_script
from s2.train import load_config
from s2.paths import ROOT


def test_verifier_preserves_candidates_and_boundaries():
    preds={'1':[['v1',1.,3.,4.],['v2',5.,8.,3.],['v3',2.,4.,2.]]}
    out=rerank(preds,{('1','v1'):-2.,('1','v2'):3.},1.)
    assert out['1'][0][:3]==['v2',5.,8.]
    assert sorted(tuple(r[:3]) for r in out['1'])==sorted(tuple(r[:3]) for r in preds['1'])
    assert out['1'][-1][3]==-2. # unread video's logit is -4
    assert preds['1'][0][3]==4. # inputs are not modified


def test_export_preserves_first_occurrence_video_order():
    assert distinct_videos([['b',0,1,9],['b',1,2,8],['a',0,1,7],['c',0,1,6]],2)==['b','a']


def test_transcript_gaps_and_unknown_speaker():
    assert render_script([dict(start=3.,end=5.,speaker=None,line='Hello')],8.) == (
        '[0.0-3.0] (no dialogue)\n[3.0-5.0] ?: Hello\n[5.0-8.0] (no dialogue)')


def test_frozen_configs_match_final_members():
    for split in ('dev','val'):
        cfgs=[load_config(str(ROOT/'configs'/f'{split}_{m}.json')) for m in ('program','seed','ordinary','whole')]
        assert [c['seed'] for c in cfgs]==[2027,2028,2027,2027]
        assert [c['parser_mode'] for c in cfgs]==['program','program','ordinary','holistic']
        assert all(c['epochs']==8 for c in cfgs)
        assert all(c['train_cohort']==('train_fit' if split=='dev' else 'official_train_full') for c in cfgs)
        assert all(c['eval']['per_video']==20 and c['eval']['pre_nms']==600 and c['eval']['nms']==0.7 for c in cfgs)
    assert json.loads((ROOT/'configs/selector_frozen.json').read_text())['selected_lambda']==1.0


def test_development_splits_are_disjoint_by_episode():
    splits=json.loads((ROOT/'manifests/split_ids.json').read_text())
    sets=[{v.split('_seg')[0] for v in splits[c]['videos']} for c in ('train_fit','dev_select','dev_confirm')]
    assert not sets[0]&sets[1] and not sets[0]&sets[2] and not sets[1]&sets[2]
    assert len(splits['official_val']['desc_ids'])==10895
