"""Offline visual index: L2-normalised CLIP rows and a PCA-compressed ResNet+SlowFast store.

PCA is fitted on train_fit videos only (no labels, no dev/val rows) and applied to every row. Each part (ResNet 2048,
SlowFast 2304) is L2-normalised, centred and rotated to 512 dimensions; the two are concatenated (1024-d).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from s2.paths import CACHE, MANIFESTS, atomic_write_json

PARTS = ((0, 2048), (2048, 4352))
KEEP = 512
CHUNK = 20000


def main() -> None:
    start = time.time()
    meta = json.load(open(CACHE / 'resnet_slowfast.index.json'))
    index, rows = meta['index'], meta['rows']
    assert index == json.load(open(CACHE / 'clip_video.index.json'))['index'], 'visual stores must share row offsets'
    fit_videos = set(json.load(open(MANIFESTS / 'split_ids.json'))['train_fit']['videos'])
    fit_mask = np.zeros(rows, dtype=bool)
    for video, (offset, n) in index.items():
        if video in fit_videos:
            fit_mask[offset:offset + n] = True
    source = np.memmap(CACHE / 'resnet_slowfast.f16', dtype=np.float16, mode='r', shape=(rows, 4352))
    basis_path = CACHE / 'sf_pca_basis.pt'
    if basis_path.exists():
        print('Applying the saved PCA basis; not refitting.')
        saved = torch.load(basis_path, map_location='cuda', weights_only=True)
        bases, means = saved['bases'], saved['means']
        count, explained = 0, [None, None]
    else:
        sums = [torch.zeros(b - a, dtype=torch.float64, device='cuda') for a, b in PARTS]
        outer = [torch.zeros(b - a, b - a, dtype=torch.float64, device='cuda') for a, b in PARTS]
        count = 0
        for lo in range(0, rows, CHUNK):
            block = torch.from_numpy(np.ascontiguousarray(source[lo:lo + CHUNK])).cuda().float()
            keep = torch.from_numpy(fit_mask[lo:lo + CHUNK]).cuda()
            block = block[keep][::2]
            count += block.shape[0]
            for k, (a, b) in enumerate(PARTS):
                part = torch.nn.functional.normalize(block[:, a:b], dim=-1).double()
                sums[k] += part.sum(0)
                outer[k] += part.T @ part
            if lo % (CHUNK * 10) == 0:
                print(f'covariance pass {lo}/{rows} {time.time() - start:.0f}s', flush=True)
        bases, means, explained = [], [], []
        for k in range(2):
            mean = sums[k] / count
            cov = outer[k] / count - torch.outer(mean, mean)
            values, vectors = torch.linalg.eigh(cov)
            order = torch.argsort(values, descending=True)[:KEEP]
            bases.append(vectors[:, order].float())
            means.append(mean.float())
            explained.append(float(values[order].sum() / values.clamp(min=0).sum()))
    tmp = CACHE / 'sf_pca.f16.part'
    with open(tmp, 'wb') as handle:
        for lo in range(0, rows, CHUNK):
            block = torch.from_numpy(np.ascontiguousarray(source[lo:lo + CHUNK])).cuda().float()
            out = [(torch.nn.functional.normalize(block[:, a:b], dim=-1) - means[k]) @ bases[k] for k, (a, b) in enumerate(PARTS)]
            handle.write(torch.cat(out, dim=1).half().cpu().numpy().tobytes())
    os.replace(tmp, CACHE / 'sf_pca.f16')
    torch.save({'bases': [b.cpu() for b in bases], 'means': [m.cpu() for m in means]}, CACHE / 'sf_pca_basis.pt')
    atomic_write_json(CACHE / 'sf_pca.index.json', {'dim': 2 * KEEP, 'rows': rows, 'dtype': 'float16', 'fit_rows': count,
                                                    'fit_on': 'train_fit videos, every second clip', 'explained_variance': {'resnet': explained[0], 'slowfast': explained[1]},
                                                    'seconds': round(time.time() - start, 1)})
    print('done', explained, round(time.time() - start, 1), flush=True)


if __name__ == '__main__':
    main()
