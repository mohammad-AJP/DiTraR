"""Train the four development or full-training ensemble members using frozen settings."""
import argparse, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--split', choices=['dev','val','all'], default='all')
a=p.parse_args()
for split in (['dev','val'] if a.split=='all' else [a.split]):
    for member in ('program','seed','ordinary','whole'):
        subprocess.run([sys.executable,'-m','s2.train','--config',str(ROOT/'configs'/f'{split}_{member}.json')],check=True)
