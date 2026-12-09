"""Download official TVR annotations/subtitles and optionally the two released feature archives."""
import argparse, hashlib, json, subprocess, sys, tarfile, urllib.request, zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from s2.paths import TVR, ROOT
ANN='https://raw.githubusercontent.com/jayleicn/TVRetrieval/master/data/'
FILES={'official_train.jsonl':'tvr_train_release.jsonl','official_val.jsonl':'tvr_val_release.jsonl',
       'video2dur_idx.json':'tvr_video2dur_idx.json','tvqa_preprocessed_subtitles.jsonl':'tvqa_preprocessed_subtitles.jsonl'}
ARCHIVES={'tvr.zip':'1RVG3qIy-nf9XdalMw8wpmWNSPcnOAaNK','tvr_feature_release.tar.gz':'1DFnMNH-oi6-cZbl1coXqa_KjtsIsObxG'}
def safe_zip(z,dest):
    for info in z.infolist():
        if not (dest/info.filename).resolve().is_relative_to(dest.resolve()): raise ValueError('Unsafe archive path')
        if (info.external_attr>>16)&0o170000==0o120000: raise ValueError('Archive symlink is not allowed')
    z.extractall(dest)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features',action='store_true',help='Also download and extract both large feature archives.')
    a=p.parse_args(); TVR.mkdir(parents=True,exist_ok=True)
    for name,remote in FILES.items():
        dest=TVR/name
        if not dest.exists():
            temp=dest.with_suffix(dest.suffix+'.part');urllib.request.urlretrieve(ANN+remote,temp);temp.replace(dest)
    for name,expected in [('official_train.jsonl',87175),('official_val.jsonl',10895)]:
        with open(TVR/name) as f: count=sum(bool(line.strip()) for line in f)
        if count!=expected: raise ValueError(f'{name}: expected {expected} records, found {count}')
    expected=json.loads((ROOT/'manifests/data_checksums.json').read_text())
    for name,info in expected.items():
        digest=hashlib.sha256((TVR/name).read_bytes()).hexdigest()
        if digest!=info['sha256']: raise ValueError(f'Input checksum mismatch: {name}; use the recorded source version.')
    if a.features:
        folder=ROOT/'downloads';folder.mkdir(exist_ok=True)
        for name,file_id in ARCHIVES.items():
            archive=folder/name
            marker=TVR/('.'+name+'.extracted')
            if marker.exists(): continue
            subprocess.run([sys.executable,'-m','gdown','--no-cookies','--continue',file_id,'-O',str(archive)],check=True)
            if name.endswith('.zip'):
                dest=TVR/'mssl';dest.mkdir(exist_ok=True)
                with zipfile.ZipFile(archive) as z: safe_zip(z,dest)
            else:
                with tarfile.open(archive) as t: t.extractall(TVR,filter='data')
            marker.touch()
    print('Data directory:',TVR)
    for needed in ('mssl/FeatureData/new_clip_vit_32_tvr_vid_features.hdf5','tvr_feature_release/video_feature/resnet_slowfast_1.5/data.mdb'):
        print(('OK      ' if (TVR/needed).exists() else 'MISSING ')+needed)
if __name__=='__main__': main()
