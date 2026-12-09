"""Offline corpus text index: per-clip subtitle embeddings, per-clip speaker ids, speaker-name embeddings.

Encoder: BAAI/bge-base-en-v1.5 (attributed infrastructure), frozen for the corpus side. Rows are aligned with the
visual caches (same per-video offsets), so clip t of a video is row offset+t in every store.
"""
from __future__ import annotations

import collections
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from s2.paths import CACHE, CLIP_SECONDS, SUBTITLES, atomic_write_json, load_jsonl
from s2.parser.names import speaker_of

os.environ.setdefault('HF_HOME', str(CACHE / 'hf'))
MODEL = 'BAAI/bge-base-en-v1.5'
MAX_SPEAKERS_PER_CLIP = 4


@torch.no_grad()
def encode(texts, tokenizer, model, batch=512, max_length=64):
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float16)
    order = np.argsort([len(t) for t in texts])
    for i in range(0, len(texts), batch):
        idx = order[i:i + batch]
        tok = tokenizer([texts[j] for j in idx], padding=True, truncation=True, max_length=max_length, return_tensors='pt').to('cuda')
        with torch.autocast('cuda', dtype=torch.float16):
            hidden = model(**tok).last_hidden_state[:, 0]
        out[idx] = torch.nn.functional.normalize(hidden.float(), dim=-1).cpu().numpy().astype(np.float16)
    return out


def main() -> None:
    from transformers import AutoModel, AutoTokenizer
    index = json.load(open(CACHE / 'clip_video.index.json'))['index']
    total = json.load(open(CACHE / 'clip_video.index.json'))['rows']
    subs = {row['vid_name']: row['sub'] for row in load_jsonl(SUBTITLES) if row['vid_name'] in index}
    start = time.time()
    lines, owners = [], []
    speaker_counts = collections.Counter()
    parsed = {}
    for video in index:
        items = []
        for line in subs[video]:
            name = speaker_of(line['text'])
            tokens = [t.lower() for t in name.replace('.', ' ').split()] if name else []
            for t in tokens:
                speaker_counts[t] += 1
            items.append((float(line['start']), float(line['end']), tokens, ' '.join(line['text'].split())))
        parsed[video] = items
    vocab = ['<none>'] + sorted(t for t, n in speaker_counts.items() if n >= 3 and t not in ('unkname',) and len(t) > 1)
    speaker_id = {t: i for i, t in enumerate(vocab)}
    for video, items in parsed.items():
        for item in items:
            owners.append(video)
            lines.append(item[3])
    print(f'{len(lines)} subtitle lines, {len(vocab) - 1} speaker tokens', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision='a5beb1e3e68b9ab74eb54cfd186867f64f240e1a')
    model = AutoModel.from_pretrained(MODEL, revision='a5beb1e3e68b9ab74eb54cfd186867f64f240e1a').cuda().eval()
    line_emb = encode(lines, tokenizer, model)
    print(f'encoded lines in {time.time() - start:.0f}s', flush=True)
    name_emb = encode([v if v != '<none>' else 'nobody' for v in vocab], tokenizer, model, max_length=8)
    name_emb[0] = 0
    dim = line_emb.shape[1]
    clip_emb = np.zeros((total, dim), dtype=np.float16)
    clip_has = np.zeros(total, dtype=bool)
    clip_spk = np.zeros((total, MAX_SPEAKERS_PER_CLIP), dtype=np.int16)
    cursor = 0
    lines_beyond = 0
    for video, items in parsed.items():
        offset, n = index[video]
        acc = np.zeros((n, dim), dtype=np.float32)
        cnt = np.zeros(n, dtype=np.int32)
        spk = [[] for _ in range(n)]
        for k, (st, ed, tokens, _) in enumerate(items):
            a = int(st // CLIP_SECONDS)
            b = int(max(ed - 1e-6, st) // CLIP_SECONDS)
            if a >= n:
                lines_beyond += 1
                continue
            for t in range(max(a, 0), min(b, n - 1) + 1):
                acc[t] += line_emb[cursor + k].astype(np.float32)
                cnt[t] += 1
                for token in tokens:
                    sid = speaker_id.get(token)
                    if sid and sid not in spk[t] and len(spk[t]) < MAX_SPEAKERS_PER_CLIP:
                        spk[t].append(sid)
        cursor += len(items)
        has = cnt > 0
        acc[has] /= np.linalg.norm(acc[has], axis=1, keepdims=True) + 1e-6
        clip_emb[offset:offset + n] = acc.astype(np.float16)
        clip_has[offset:offset + n] = has
        for t in range(n):
            clip_spk[offset + t, :len(spk[t])] = spk[t]
    tmp = CACHE / 'sub_text.f16.part'
    clip_emb.tofile(tmp)
    os.replace(tmp, CACHE / 'sub_text.f16')
    np.save(CACHE / 'sub_text_has.npy', clip_has)
    np.save(CACHE / 'sub_speaker_ids.npy', clip_spk)
    np.save(CACHE / 'speaker_name_emb.npy', name_emb)
    atomic_write_json(CACHE / 'sub_text.index.json', {
        'model': MODEL, 'dim': int(dim), 'rows': int(total), 'pooling': 'CLS, L2-normalised; clip vector = normalised mean of overlapping lines',
        'speaker_vocab': vocab, 'lines': len(lines), 'lines_starting_after_last_feature': lines_beyond,
        'fraction_clips_with_subtitle': float(clip_has.mean()), 'fraction_clips_with_named_speaker': float((clip_spk[:, 0] > 0).mean()),
        'seconds': round(time.time() - start, 1)})
    print('done', json.dumps({'clips_with_sub': float(clip_has.mean()), 'clips_with_speaker': float((clip_spk[:, 0] > 0).mean()),
                              'seconds': round(time.time() - start, 1)}), flush=True)


if __name__ == '__main__':
    main()
