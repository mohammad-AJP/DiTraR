"""Compare generated final metrics with the recorded run; differences are reported, not hidden."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from s2.paths import ROOT,RESULTS
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--cohort',choices=['dev_confirm','official_val'],default='official_val')
a=p.parse_args()
name=f'selector_{a.cohort}.json'
expected=json.loads((ROOT/'expected_results'/name).read_text())
actual=json.loads((RESULTS/name).read_text())
for system in ('A','ENS','A+LLM','ENS+LLM'):
    for key in ('R1@0.5','R1@0.7','R10@0.5','R100@0.5','VR@1'):
        e=expected['metrics'][system]['all'][key];v=actual['metrics'][system]['all'][key]
        print(f'{system:8s} {key:10s} expected={e:.6f} actual={v:.6f} delta={v-e:+.6f}')
