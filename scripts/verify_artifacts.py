"""Verify every checkpoint/preprocessing file against the downloaded artifact manifest."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
manifest=json.loads((ROOT/'artifact_manifest.json').read_text())
for name,info in manifest.items():
    path=(ROOT/name).resolve()
    if not path.is_relative_to(ROOT): raise ValueError(f'Invalid manifest path: {name}')
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    if path.stat().st_size!=info['bytes'] or h.hexdigest()!=info['sha256']:
        raise ValueError(f'Artifact mismatch: {name}')
    print('OK',name,flush=True)
print('All artifact checks passed.')
