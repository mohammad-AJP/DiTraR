"""Corpus-derived participant lexicon.

Source of evidence (no moment labels involved):
  * speaker prefixes of the official TVQA/TVR subtitle text ("House : ..."), i.e. the searchable corpus itself;
  * capitalisation and pronoun co-occurrence statistics in *training* query text.
The lexicon serves two purposes: (1) protecting character names from the dependency parser, which otherwise
reads "Thirteen hands Foreman a file" as numeral/noun/verb; (2) a pronoun-gender prior for coreference.
"""
from __future__ import annotations

import collections
import json
import re
from pathlib import Path

from ..paths import CACHE, OFFICIAL_TRAIN, SUBTITLES, VIDEO2DUR, atomic_write_json, load_jsonl

LEXICON_PATH = CACHE / 'name_lexicon.json'
TOKEN = re.compile(r"[A-Za-z][A-Za-z']*")
TITLES = {'dr', 'dr.', 'mr', 'mr.', 'mrs', 'mrs.', 'ms', 'ms.', 'miss', 'detective', 'captain', 'professor', 'officer', 'agent',
          'nurse', 'judge', 'senator', 'sergeant', 'lieutenant', 'chief', 'aunt', 'uncle', 'father', 'sister', 'coach'}
# Speaker labels that are descriptions rather than names; never treated as a protected name.
NOT_NAMES = {'all', 'both', 'man', 'woman', 'men', 'women', 'guy', 'girl', 'boy', 'lady', 'kid', 'everyone', 'everybody', 'someone',
             'voice', 'doctor', 'nurse', 'waiter', 'waitress', 'tv', 'radio', 'announcer', 'narrator', 'crowd', 'audience', 'the',
             'a', 'an', 'and', 'he', 'she', 'they', 'it', 'unkname', 'together', 'others', 'girls', 'guys', 'boys', 'mom', 'dad',
             'mother', 'father', 'patient', 'student', 'teacher', 'reporter', 'driver', 'cop', 'police', 'officer', 'clerk',
             'receptionist', 'bartender', 'customer', 'director', 'host', 'singer', 'woman\'s', 'man\'s', 'computer', 'phone',
             'machine', 'operator', 'kids', 'people', 'person', 'baby', 'child', 'children', 'husband', 'wife', 'son', 'daughter',
             'brother', 'sister', 'friend', 'friends', 'boss', 'in', 'on', 'at', 'to', 'of', 'is', 'as', 'when', 'while', 'after',
             'before', 'then', 'two', 'three', 'one', 'his', 'her', 'their', 'no', 'yes', 'oh', 'okay', 'well', 'so', 'what',
             'who', 'i', 'you', 'we', 'me', 'my', 'your', 'this', 'that', 'there', 'here', 'now', 'video', 'scene', 'someone\'s',
             'asian', 'american', 'african', 'indian', 'chinese', 'french', 'italian', 'english', 'british', 'german', 'mexican',
             'japanese', 'russian', 'spanish', 'christmas', 'thanksgiving', 'halloween', 'god', 'english', 'tv\'s', 'monday',
             'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday', 'new', 'york', 'central', 'perk', 'er', 'or',
             'mri', 'ct', 'iv', 'id', 'cd', 'dvd', 'pc', 'fbi', 'cia', 'nypd', 'dna', 'ok', 'santa', 'jewish', 'catholic'}
MALE = {'he', 'him', 'his', 'himself'}
FEMALE = {'she', 'her', 'hers', 'herself'}


def speaker_of(line_text: str) -> str | None:
    head, sep, _ = line_text.partition(' : ')
    head = head.strip()
    if not sep or not head or len(head.split()) > 3 or not head[:1].isupper():
        return None
    return head


def build_lexicon(min_speaker_lines: int = 3, min_capitalised_queries: int = 2) -> dict:
    dur_idx = json.load(open(VIDEO2DUR))
    corpus_videos = {v for split in ('train', 'val') for v in dur_idx[split]}
    speaker_counts = collections.Counter()
    for row in load_jsonl(SUBTITLES):
        if row['vid_name'] not in corpus_videos:
            continue
        for line in row['sub']:
            name = speaker_of(line['text'])
            if name:
                for token in name.replace('.', ' ').split():
                    speaker_counts[token.lower()] += 1
    train = load_jsonl(OFFICIAL_TRAIN)
    cap_mid, cap_any, lower_any = collections.Counter(), collections.Counter(), collections.Counter()
    for row in train:
        for i, match in enumerate(TOKEN.finditer(row['desc'])):
            token = match.group(0)
            base = token[:-2] if token.endswith("'s") else token
            key = base.lower()
            if base[:1].isupper():
                cap_any[key] += 1
                if i > 0:
                    cap_mid[key] += 1
            else:
                lower_any[key] += 1
    names = {}
    for key in set(speaker_counts) | set(cap_mid):
        if key in NOT_NAMES or key in TITLES or len(key) < 2:
            continue
        spk, mid, low, anyc = speaker_counts[key], cap_mid[key], lower_any[key], cap_any[key]
        # A name is something the corpus labels as a speaker, or that queries capitalise mid-sentence far more often
        # than they write it in lower case.
        from_speaker = spk >= min_speaker_lines and anyc >= 1 and anyc >= low
        from_queries = mid >= min_capitalised_queries and mid >= 4 * max(low, 1) / 2 and mid >= 2 * low
        if from_speaker or from_queries:
            names[key] = {'speaker_lines': spk, 'query_capitalised': anyc, 'query_capitalised_mid_sentence': mid, 'query_lowercase': low}
    # pronoun gender prior from single-name training queries (text only)
    gender = collections.defaultdict(lambda: [0, 0])
    for row in train:
        tokens = [m.group(0) for m in TOKEN.finditer(row['desc'])]
        present = {(t[:-2] if t.endswith("'s") else t).lower() for t in tokens if t[:1].isupper()} & set(names)
        if len(present) != 1:
            continue
        lowered = {t.lower() for t in tokens}
        name = next(iter(present))
        gender[name][0] += bool(lowered & MALE)
        gender[name][1] += bool(lowered & FEMALE)
    for name, (m, f) in gender.items():
        total = m + f
        names[name]['pronoun_counts'] = {'male': m, 'female': f}
        names[name]['gender'] = 'm' if total >= 3 and m >= 0.75 * total else 'f' if total >= 3 and f >= 0.75 * total else None
    for info in names.values():
        info.setdefault('gender', None)
    lexicon = {'provenance': 'subtitle speaker prefixes (train+val corpus videos) and training-query capitalisation/pronoun statistics; '
                             'no temporal labels, no validation query text',
               'n_names': len(names), 'names': dict(sorted(names.items()))}
    atomic_write_json(LEXICON_PATH, lexicon)
    return lexicon


_CACHE = None


def load_lexicon() -> dict:
    global _CACHE
    if _CACHE is None:
        if not Path(LEXICON_PATH).exists():
            build_lexicon()
        _CACHE = json.load(open(LEXICON_PATH))['names']
    return _CACHE
