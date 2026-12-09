"""Maintainer utility: export final weights and matching preprocessing assets outside Git.

Run in the retrieval environment against the original research workspace. No model
weights are added to the source repository. The output archive extracts into a
DiTraR checkout (runs/, cache/, work/).
"""
import argparse, hashlib, io, json, tarfile, tempfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
CACHE_FILES=(
    'sf_pca_basis.pt','speaker_name_emb.npy','sub_text.f16','sub_text.index.json',
    'sub_text_has.npy','sub_speaker_ids.npy','name_lexicon.json',
    'programs_train.jsonl','programs_val.jsonl',
    'programs_ordinary_train.jsonl','programs_ordinary_val.jsonl',
)

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8<<20),b''): h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True,type=Path,help='Original VCMR-Semantic-Search-2027 workspace.')
    p.add_argument('--output',required=True,type=Path,help='Output .tar archive (outside the Git source tree).')
    p.add_argument('--validation-only',action='store_true',help='Only four full-training models and validation readings.')
    a=p.parse_args()
    if a.output.exists(): p.error('Output exists; choose a new archive path.')
    mapping=json.loads((ROOT/'manifests/run_names.json').read_text())
    if a.validation_only: mapping={k:v for k,v in mapping.items() if v.startswith('val_')}
    base=a.source/'experiments/joint_visual_moment_search'
    extra=a.source/'experiments/new_approach_check/work'
    cohorts=['official_val'] if a.validation_only else ['dev_select','dev_confirm','official_val']
    sources=[]
    for name in CACHE_FILES: sources.append((base/'cache'/name,'cache/'+name))
    for c in cohorts:
        sources.append((extra/f'llm_{c}.json',f'work/llm_{c}.json'))
        sources.append((extra/f'ensemble_{c}__ENS4.jsonl',f'work/ensemble_{c}__ENS4.jsonl'))
        old='f3_P3_program' if c=='official_val' else 'a3_P3_program'
        sources.append((base/'work'/f'{old}__{c}'/'predictions_A.jsonl',f'work/baseline_{c}.jsonl'))
    sources.append((extra/'llm_official_val_partA.json','work/llm_official_val_partA.json'))
    checkpoints={old:base/'s2_runs'/old/'ckpt/epoch_08.pt' for old in mapping}
    missing=[str(p) for p in [*checkpoints.values(),*(p for p,_ in sources)] if not p.is_file()]
    if missing: p.error('Missing inputs:\n'+'\n'.join(missing))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    manifest={}
    with tarfile.open(a.output,'w') as archive, tempfile.TemporaryDirectory(prefix='ditrar-export-') as temp:
        temp=Path(temp)
        def add(path,name):
            manifest[name]={'sha256':sha256(path),'bytes':path.stat().st_size}
            archive.add(path,arcname=name,recursive=False)
        def add_json(name,obj):
            payload=json.dumps(obj,indent=2).encode();info=tarfile.TarInfo(name);info.size=len(payload)
            archive.addfile(info,io.BytesIO(payload))
        for old,new in mapping.items():
            # Original research checkpoints are trusted local inputs. Drop optimizer
            # state so each downloadable scorer contains only inference weights.
            state=torch.load(checkpoints[old],map_location='cpu',weights_only=False,mmap=True)
            path=temp/f'{new}.pt';torch.save({'model':state['model'],'epoch':state['epoch']},path)
            add(path,f'runs/{new}/ckpt/epoch_08.pt')
            marker=temp/'TRAINING_COMPLETE';marker.write_text('Published epoch-8 inference weights; retrain in a fresh DITRAR_RUNS directory.\n')
            add(marker,f'runs/{new}/TRAINING_COMPLETE')
            del state
            path.unlink()
            print('Exported',new,flush=True)
        for path,name in sources: add(path,name)
        for c in cohorts:
            report=json.loads((a.source/'experiments/new_approach_check/results'/f'selector_{c}.json').read_text()) if c!='dev_select' else None
            if report is None:
                report=json.loads((a.source/'experiments/new_approach_check/results/selector_dev_select.json').read_text())['configurations'][0]
            add_json(f'work/energy_unit_{c}.json',{'energy_unit_u':report['energy_unit_u'],'source':'published single-scorer interval energies'})
        add_json('artifact_manifest.json',manifest)
    digest=sha256(a.output)
    a.output.with_name(a.output.name+'.sha256').write_text(digest+'  '+a.output.name+'\n')
    print('Upload both:',a.output,a.output.with_name(a.output.name+'.sha256'))
if __name__=='__main__': main()
