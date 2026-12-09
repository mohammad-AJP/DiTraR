"""Build the input caches. With a checkpoint bundle, preserve its matching preprocessing assets."""
import argparse, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from s2.paths import ROOT, CACHE

def run(name):
    subprocess.run([sys.executable, str(ROOT / 'scripts' / name)], check=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--from-scratch', action='store_true', help='Require a fresh cache, fit PCA, encode subtitles and parse all queries.')
    args=p.parse_args()
    if args.from_scratch and any((CACHE/n).exists() for n in ('sf_pca_basis.pt','sub_text.f16','programs_train.jsonl')):
        p.error('Use an empty DITRAR_CACHE directory for --from-scratch; existing artifacts are never overwritten.')
    if not args.from_scratch:
        required=('sf_pca_basis.pt','sub_text.f16','sub_text.index.json','sub_text_has.npy','sub_speaker_ids.npy','speaker_name_emb.npy','programs_train.jsonl','programs_val.jsonl','programs_ordinary_train.jsonl','programs_ordinary_val.jsonl')
        missing=[n for n in required if not (CACHE/n).is_file()]
        if missing: p.error('Extract the matching artifact bundle before preparation. Missing: '+', '.join(missing))
    CACHE.mkdir(parents=True, exist_ok=True)
    run('build_features.py')
    if not (CACHE/'sf_pca.f16').exists(): run('build_visual_index.py')
    text_files=('sub_text.f16','sub_text.index.json','sub_text_has.npy','sub_speaker_ids.npy','speaker_name_emb.npy')
    if not all((CACHE/n).exists() for n in text_files):
        if not args.from_scratch:
            p.error('Checkpoint preprocessing assets missing. Extract the artifact bundle first, or use --from-scratch with an empty cache.')
        run('build_text_index.py')
    program_files=('programs_train.jsonl','programs_val.jsonl','programs_ordinary_train.jsonl','programs_ordinary_val.jsonl')
    if not all((CACHE/n).exists() for n in program_files):
        if not args.from_scratch: p.error('Checkpoint query programs missing; extract the artifact bundle first.')
        run('run_ud_parse.py'); run('build_programs.py')
    print('Input caches ready:',CACHE)
if __name__=='__main__': main()
