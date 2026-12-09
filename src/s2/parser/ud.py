"""Dependency-parse infrastructure (Stanza, UD v2). Attributed tool, not a contribution of this study.

Names found in the corpus lexicon are swapped for neutral placeholder names before parsing and mapped back by
character offsets afterwards, so every token keeps an exact span in the ORIGINAL query string.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from ..paths import CACHE
from .names import TITLES, load_lexicon

PLACEHOLDERS = ['John', 'Mary', 'Peter', 'Susan', 'David', 'Linda', 'Robert', 'Karen', 'Michael', 'Sarah', 'James', 'Emma',
                'Daniel', 'Laura', 'Thomas', 'Anna']
WORD = re.compile(r"[A-Za-z][A-Za-z]*")
PARSE_DIR = CACHE / 'parses'


def protect_names(text: str, lexicon: dict | None = None):
    """Return (parse_text, segments, names) where segments map parse_text offsets back to original offsets.

    segments: list of (parse_start, parse_end, orig_start, orig_end, original_surface or None).
    """
    lexicon = load_lexicon() if lexicon is None else lexicon
    out, segments, names, cursor, assigned = [], [], [], 0, {}
    position = 0
    for match in WORD.finditer(text):
        token = match.group(0)
        key = token.lower()
        if not token[:1].isupper() or key not in lexicon:
            continue
        # sentence-initial capitalised common words: require the lexicon to prefer the capitalised reading
        info = lexicon[key]
        if match.start() == 0 and info['query_lowercase'] > info['query_capitalised']:
            continue
        if key not in assigned:
            if len(assigned) >= len(PLACEHOLDERS):
                continue
            assigned[key] = PLACEHOLDERS[len(assigned)]
        before = text[cursor:match.start()]
        if before:
            segments.append((position, position + len(before), cursor, match.start(), None))
            out.append(before)
            position += len(before)
        placeholder = assigned[key]
        segments.append((position, position + len(placeholder), match.start(), match.end(), token))
        out.append(placeholder)
        position += len(placeholder)
        cursor = match.end()
        names.append({'name': key, 'span': [match.start(), match.end()]})
    tail = text[cursor:]
    if tail:
        segments.append((position, position + len(tail), cursor, len(text), None))
        out.append(tail)
    return ''.join(out), segments, names


def map_span(segments, start: int, end: int):
    """Map a [start, end) span of the parse text to the original text. Returns (orig_start, orig_end, surface_override)."""
    for p0, p1, o0, o1, surface in segments:
        if p0 <= start and end <= p1:
            if surface is not None:
                return o0, o1, surface
            return o0 + (start - p0), o0 + (end - p0), None
    # span straddles segments (e.g. tokeniser kept "John's" together): map endpoints separately
    o_start = o_end = None
    for p0, p1, o0, o1, surface in segments:
        if o_start is None and p0 <= start < p1:
            o_start = o0 if surface is not None else o0 + (start - p0)
        if p0 < end <= p1:
            o_end = o1 if surface is not None else o0 + (end - p0)
    return o_start, o_end, None


class UDParser:
    def __init__(self, use_gpu: bool = True):
        import stanza
        resources = os.environ.get('STANZA_RESOURCES_DIR', str(CACHE / 'stanza_resources'))
        os.environ.setdefault('HF_HOME', str(CACHE / 'hf'))
        self.nlp = stanza.Pipeline('en', dir=resources, processors='tokenize,mwt,pos,lemma,depparse', package='default_accurate',
                                   tokenize_no_ssplit=True, use_gpu=use_gpu, verbose=False,
                                   download_method=stanza.DownloadMethod.REUSE_RESOURCES)
        self.version = stanza.__version__

    def parse(self, texts: list[str], batch: int = 512) -> list[dict]:
        results = []
        for offset in range(0, len(texts), batch):
            chunk = texts[offset:offset + batch]
            prepared = [protect_names(t) for t in chunk]
            # Stanza splits documents on blank lines when tokenize_no_ssplit=True; queries never contain blank lines.
            joined = '\n\n'.join(p[0].replace('\n', ' ') if p[0].strip() else 'x' for p in prepared)
            doc = self.nlp(joined)
            assert len(doc.sentences) == len(chunk), (len(doc.sentences), len(chunk))
            base = 0
            for text, (parse_text, segments, names), sentence in zip(chunk, prepared, doc.sentences):
                words = []
                for word in sentence.words:
                    # words inside a multi-word token ("don't" -> do + n't) carry no offsets; use the parent token span
                    holder = word if word.start_char is not None else word.parent
                    start = holder.start_char - base
                    end = holder.end_char - base
                    o0, o1, surface = map_span(segments, start, end)
                    original = text[o0:o1] if o0 is not None and o1 is not None else word.text
                    is_name = surface is not None or any(n['span'] == [o0, o1] for n in names)
                    words.append({'i': word.id, 'text': original, 'lemma': original.lower() if is_name else (word.lemma or word.text).lower(),
                                  'upos': 'PROPN' if is_name else word.upos, 'xpos': word.xpos, 'feats': word.feats or '',
                                  'head': word.head, 'deprel': word.deprel, 'start': o0, 'end': o1, 'name': bool(is_name)})
                results.append({'text': text, 'words': words, 'protected_names': names})
                base += len(parse_text.replace('\n', ' ') if parse_text.strip() else 'x') + 2
        return results


def cache_path(split: str) -> Path:
    return PARSE_DIR / f'ud_{split}.jsonl'


def load_cached(split: str) -> dict[str, dict]:
    with open(cache_path(split)) as handle:
        return {str(row['desc_id']): row for row in map(json.loads, handle)}
