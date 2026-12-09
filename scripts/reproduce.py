"""Run final search, transcript verification and evaluation with frozen settings."""
import argparse, os, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from s2.paths import WORK

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cohort',choices=['dev_select','dev_confirm','official_val'],default='official_val')
    p.add_argument('--verifier-python',type=Path,help='Python from the separate verifier environment.')
    p.add_argument('--reuse-readings',action='store_true',help='Use the published saved verifier probabilities.')
    p.add_argument('--skip-search',action='store_true',help='Use complete existing search outputs.')
    p.add_argument('--tune',action='store_true',help='Re-select ensemble size and verifier weight on Dev-Tune only.')
    a=p.parse_args()
    if a.tune and a.cohort!='dev_select': p.error('--tune is allowed only on dev_select')
    if not a.reuse_readings and not a.verifier_python: p.error('Supply --verifier-python or --reuse-readings')
    if a.reuse_readings and not (WORK/f'llm_{a.cohort}.json').exists(): p.error('Saved readings missing: extract the artifact bundle first.')
    def run(module,*args,python=sys.executable):
        subprocess.run([str(python),'-m',module,*args],cwd=ROOT,check=True)
    if not a.skip_search: run('ditrar.ensemble','--cohort',a.cohort)
    for name in (f'baseline_{a.cohort}.jsonl',f'energy_unit_{a.cohort}.json'):
        if not (WORK/name).exists(): p.error(f'Missing search output: {WORK/name}')
    if a.tune: run('ditrar.selector','choose')
    run('ditrar.selector','export',a.cohort)
    if not a.reuse_readings:
        # The reported validation run read baseline candidates first, then the remaining
        # ensemble candidates. Preserve those groups: other queries share each LLM prompt.
        if a.cohort=='official_val':
            run('ditrar.selector','export_base',a.cohort)
            run('ditrar.verify',a.cohort+'_partA',python=a.verifier_python)
        run('ditrar.verify',a.cohort,python=a.verifier_python)
    if a.tune: run('ditrar.selector','develop')
    else: run('ditrar.selector','confirm',a.cohort)
if __name__=='__main__': main()
