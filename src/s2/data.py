"""Corpus tensors and query sets for study 2.

`Corpus` holds the searchable index inputs for a fixed list of videos on the GPU. It never sees annotations.
`QuerySet` holds queries, their probes and (for training / evaluation only) their ground-truth moments.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch

from .lattice import LENGTHS
from .paths import CACHE, CLIP_SECONDS, MANIFESTS, OFFICIAL_TRAIN, OFFICIAL_VAL, VIDEO2DUR, load_jsonl, show_id

T_CAP = 128
CHANNELS = ('visual', 'speech', 'speaker')
LAYOUTS = ('in', 'pre', 'post', 'video')
KINDS = ('holistic', 'hvideo', 'event', 'speech', 'content', 'participant', 'description', 'object', 'place', 'triple', 'chunk', 'word')
ROLES = ('speaker', 'addressee', 'agent', 'patient', 'recipient', 'mentioned', 'comitative')
CLASSES = ('speech', 'state', 'transition', 'activity', 'state|transition')
MARKERS = ('after', 'before', 'while', 'as', 'when', 'until', 'once', 'other')
LAYOUT_TAGS = ('in', 'pre', 'post', 'in|pre', 'in|video', 'none')
FLAGS = ('negated', 'irrealis', 'reported', 'named')
FEATURE_DIM = len(KINDS) + len(ROLES) + len(CLASSES) + len(MARKERS) + len(LAYOUT_TAGS) + len(FLAGS)

# Parser-supplied priors (logits). Rows: probe kind; columns: visual, speech, speaker.
CHANNEL_PRIOR = {'holistic': (1.0, 0.0, -1.0), 'event': (1.0, -1.0, -2.0), 'speech': (-1.0, 1.0, 0.0), 'content': (0.0, 1.0, -2.0),
                 'participant': (0.0, -1.0, 1.0), 'description': (1.0, -2.0, -3.0), 'object': (1.0, -2.0, -3.0), 'place': (1.0, -2.0, -3.0)}
# columns: in, pre, post, video
LAYOUT_PRIOR = {'in': (1.0, -1.0, -1.0, 0.0), 'pre': (0.0, 2.0, -2.0, 0.0), 'post': (0.0, -2.0, 2.0, 0.0), 'in|pre': (0.5, 0.5, -2.0, 0.0),
                'in|video': (0.0, -1.0, -1.0, 1.0), 'none': (0.0, 0.0, 0.0, 0.0)}


def probe_tensors(probe: dict, use_parser_priors: bool):
    """Feature vector, structural channel mask and prior logits of one probe.

    Structural constraints (proposed parser only): a negated assertion is never searched as positive evidence; reported
    speech content cannot be witnessed visually; a probe whose layout is 'none' is not searched.
    """
    feat = np.zeros(FEATURE_DIM, dtype=np.float32)
    feat[KINDS.index(probe['kind'])] = 1.0
    mask = np.ones(len(CHANNELS), dtype=np.float32)
    ch_prior = np.zeros(len(CHANNELS), dtype=np.float32)
    lay_prior = np.zeros(len(LAYOUTS), dtype=np.float32)
    if probe['kind'] == 'hvideo':        # whole query witnessed anywhere in the video: video-level evidence, shared by all variants
        lay_prior[:] = (-1e4, -1e4, -1e4, 0.0)
        return feat, mask, ch_prior, lay_prior
    if not use_parser_priors or probe['kind'] in ('triple', 'chunk', 'word'):
        return feat, mask, ch_prior, lay_prior
    base = len(KINDS)
    for role in probe.get('roles', []):
        if role in ROLES:
            feat[base + ROLES.index(role)] = 1.0
    base += len(ROLES)
    if probe.get('class') in CLASSES:
        feat[base + CLASSES.index(probe['class'])] = 1.0
    base += len(CLASSES)
    if probe.get('marker'):
        feat[base + (MARKERS.index(probe['marker']) if probe['marker'] in MARKERS else MARKERS.index('other'))] = 1.0
    base += len(MARKERS)
    layout = probe.get('layout', 'in')
    feat[base + (LAYOUT_TAGS.index(layout) if layout in LAYOUT_TAGS else 0)] = 1.0
    base += len(LAYOUT_TAGS)
    for k, flag in enumerate(FLAGS):
        feat[base + k] = float(bool(probe.get(flag)))
    ch_prior[:] = CHANNEL_PRIOR.get(probe['kind'], (0.0, 0.0, 0.0))
    lay_prior[:] = LAYOUT_PRIOR.get(layout, LAYOUT_PRIOR['in'])
    if probe.get('negated') or layout == 'none':
        mask[:] = 0.0
    if probe.get('reported'):
        mask[0] = 0.0
    return feat, mask, ch_prior, lay_prior


class Corpus:
    def __init__(self, videos: list[str], device: str = 'cuda', use_slowfast: bool = True):
        meta = json.load(open(CACHE / 'clip_video.index.json'))
        index, rows = meta['index'], meta['rows']
        durations = {v: d[0] for table in json.load(open(VIDEO2DUR)).values() for v, d in table.items()}
        self.videos = list(videos)
        self.vid2i = {v: i for i, v in enumerate(self.videos)}
        self.device = device
        src_rows, offsets, lengths = [], [], []
        cursor = 0
        for video in self.videos:
            offset, n = index[video]
            n_kept = min(n, T_CAP)
            src_rows.append(np.arange(offset, offset + n_kept))
            offsets.append(cursor)
            lengths.append(n_kept)
            cursor += n_kept
        src = np.concatenate(src_rows)
        self.n_rows = cursor
        self.offsets = torch.tensor(offsets, device=device)
        self.T = torch.tensor(lengths, device=device)
        self.full_T = torch.tensor([index[v][1] for v in self.videos], device=device)
        self.duration = torch.tensor([durations[v] for v in self.videos], device=device, dtype=torch.float32)
        self.shows = [show_id(v) for v in self.videos]

        def load(name, dim, dtype=np.float16):
            mm = np.memmap(CACHE / name, dtype=dtype, mode='r', shape=(rows, dim))
            out = np.empty((cursor + 1, dim), dtype=dtype)
            out[:cursor] = mm[src]
            out[cursor] = 0
            return torch.from_numpy(out).to(device)

        clip = load('clip_video.f16', 512).float()
        self.clip = torch.nn.functional.normalize(clip, dim=-1).half()
        self.clip[cursor] = 0
        del clip
        self.sf = load('sf_pca.f16', 1024) if use_slowfast else None
        self.sub = load('sub_text.f16', 768)
        has = np.load(CACHE / 'sub_text_has.npy')
        spk = np.load(CACHE / 'sub_speaker_ids.npy')
        self.sub_has = torch.from_numpy(np.concatenate([has[src], [False]])).to(device)
        self.spk = torch.from_numpy(np.concatenate([spk[src], np.zeros((1, spk.shape[1]), spk.dtype)]).astype(np.int64)).to(device)

    def batch(self, video_idx: torch.Tensor) -> dict:
        lengths = self.T[video_idx]
        t_max = int(lengths.max())
        grid = torch.arange(t_max, device=self.device)[None, :]
        valid = grid < lengths[:, None]
        rows = torch.where(valid, self.offsets[video_idx][:, None] + grid, torch.full_like(grid, self.n_rows))
        out = {'valid': valid, 'T': lengths, 'full_T': self.full_T[video_idx], 'duration': self.duration[video_idx],
               'clip': self.clip[rows], 'sub': self.sub[rows], 'sub_has': self.sub_has[rows] & valid, 'spk': self.spk[rows]}
        if self.sf is not None:
            out['sf'] = self.sf[rows]
        return out


def lattice_seconds(lengths_t: torch.Tensor, full_t: torch.Tensor, duration: torch.Tensor, t_max: int):
    """Torch version of lattice.lattice_times for a batch. Returns start [B,T,1], end [B,T,L], valid [B,T,L]."""
    device = lengths_t.device
    b = lengths_t.shape[0]
    starts = torch.arange(t_max, device=device)[None, :, None]
    lens = torch.tensor(LENGTHS, device=device)[None, None, :]
    end_excl = (starts + lens).expand(b, t_max, len(LENGTHS))
    valid = (end_excl <= lengths_t[:, None, None]) & (starts < lengths_t[:, None, None])
    n = full_t[:, None, None].float()
    dur = duration[:, None, None]
    tail = torch.where(dur - CLIP_SECONDS * n < CLIP_SECONDS, dur, CLIP_SECONDS * n)
    end = torch.where(end_excl >= full_t[:, None, None], tail.expand(b, t_max, len(LENGTHS)), CLIP_SECONDS * end_excl.float())
    end = torch.minimum(end, torch.maximum(dur, CLIP_SECONDS * n))
    start = (CLIP_SECONDS * starts.float()).expand(b, t_max, 1)
    return start, end, valid


WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'\-]*")
STOPWORDS = {'a', 'an', 'the', 'of', 'to', 'and', 'in', 'on', 'at', 'is', 'are', 'was', 'were', 'be', 'been', 'his', 'her', 'their', 'its',
             'he', 'she', 'they', 'it', 'him', 'them', 'that', 'this', 'as', 'with', 'for', 'by', 'from', 'up', 'out', 'then', 'while',
             'when', 'who', 'which', 'has', 'have', 'had', 'do', 'does', 'did', 'so', 'but', 'or', 'into', 'onto', 'over', 'about', 's'}


def word_probes(text: str, limit: int):
    """Control units without any parser: content words of the query, with character spans."""
    out = []
    for match in WORD.finditer(text):
        if match.group(0).lower() in STOPWORDS:
            continue
        out.append({'kind': 'word', 'text': match.group(0), 'layout': 'in', 'span': [match.start(), match.end()]})
        if len(out) >= limit:
            break
    return out


class QuerySet:
    """Queries of one cohort.

    `mode`: 'program' (proposed parser), 'ordinary' (control parser), 'holistic' (whole query),
    'word' (content words, contextual token states), 'wordsa' (content words, each encoded standalone).
    """

    def __init__(self, cohort: str, mode: str = 'program', max_probes: int = 10, use_parser_priors: bool = True, limit: int | None = None,
                 video_probe: bool = True, mask_kinds: tuple = ()):
        ids = json.load(open(MANIFESTS / 'split_ids.json'))[cohort]
        source = 'val' if cohort == 'official_val' else 'train'
        records = {r['desc_id']: r for r in load_jsonl(OFFICIAL_VAL if source == 'val' else OFFICIAL_TRAIN)}
        wanted = set(ids['desc_ids'])
        programs = {}
        if mode in ('program', 'ordinary'):
            name = f'programs_{source}.jsonl' if mode == 'program' else f'programs_ordinary_{source}.jsonl'
            with open(CACHE / name) as handle:
                for line in handle:
                    row = json.loads(line)
                    if row['desc_id'] in wanted:
                        programs[row['desc_id']] = row['probes']
        self.cohort, self.mode, self.max_probes = cohort, mode, max_probes
        self.videos = ids['videos']
        self.items = []
        for desc_id in ids['desc_ids'][:limit]:
            rec = records[desc_id]
            text = ' '.join(rec['desc'].split())
            head = [{'kind': 'holistic', 'text': text, 'layout': 'in'}]
            if video_probe:
                head.append({'kind': 'hvideo', 'text': text, 'layout': 'video'})
            if mode == 'holistic':
                probes = head
            elif mode in ('word', 'wordsa'):
                probes = head + word_probes(text, max_probes - len(head))
            else:
                probes = head[:1] + head[1:] + programs[desc_id][1:]
                probes = probes[:max_probes]
            packed = [probe_tensors(p, use_parser_priors and mode == 'program') for p in probes]
            for k, p in enumerate(probes):       # diagnostic only: close every channel of the listed probe kinds at inference
                if p['kind'] in mask_kinds:
                    packed[k][1][:] = 0.0
            self.items.append({'desc_id': desc_id, 'video': rec['vid_name'], 'ts': (float(rec['ts'][0]), float(rec['ts'][1])),
                               'duration': float(rec['duration']), 'type': rec['type'], 'text': text,
                               'probe_texts': [p['text'] for p in probes], 'probe_kinds': [p['kind'] for p in probes],
                               'probe_spans': [p.get('span') for p in probes],
                               'feat': np.stack([p[0] for p in packed]), 'mask': np.stack([p[1] for p in packed]),
                               'ch_prior': np.stack([p[2] for p in packed]), 'lay_prior': np.stack([p[3] for p in packed])})
        self.by_video = {}
        for i, item in enumerate(self.items):
            self.by_video.setdefault(item['video'], []).append(i)

    def __len__(self):
        return len(self.items)

    def collate(self, indices, device='cuda') -> dict:
        items = [self.items[i] for i in indices]
        a_max = max(len(it['probe_texts']) for it in items)
        b = len(items)
        feat = torch.zeros(b, a_max, FEATURE_DIM)
        mask = torch.zeros(b, a_max, len(CHANNELS))
        present = torch.zeros(b, a_max, dtype=torch.bool)
        ch_prior = torch.zeros(b, a_max, len(CHANNELS))
        lay_prior = torch.zeros(b, a_max, len(LAYOUTS))
        texts, slots, words = [], [], []
        contextual = self.mode == 'word'
        for i, it in enumerate(items):
            n = len(it['probe_texts'])
            feat[i, :n] = torch.from_numpy(it['feat'])
            mask[i, :n] = torch.from_numpy(it['mask'])
            ch_prior[i, :n] = torch.from_numpy(it['ch_prior'])
            lay_prior[i, :n] = torch.from_numpy(it['lay_prior'])
            present[i, :n] = True
            for a, text in enumerate(it['probe_texts']):
                if contextual and it['probe_kinds'][a] == 'word':
                    words.append((i, i * a_max + a, it['probe_spans'][a][0], it['probe_spans'][a][1]))
                    continue
                texts.append(text)
                slots.append(i * a_max + a)
        extra = {'words': torch.tensor(words, device=device, dtype=torch.long).view(-1, 4)} if contextual else {}
        return {**extra, 'texts': texts, 'slots': torch.tensor(slots, device=device), 'n_queries': b, 'a_max': a_max, 'feat': feat.to(device),
                'mask': mask.to(device), 'present': present.to(device), 'ch_prior': ch_prior.to(device), 'lay_prior': lay_prior.to(device),
                'desc_ids': [it['desc_id'] for it in items], 'videos': [it['video'] for it in items],
                'ts': torch.tensor([it['ts'] for it in items], device=device, dtype=torch.float32)}
