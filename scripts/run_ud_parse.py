"""Cache UD parses for every official train/val query (infrastructure step; resumable per split)."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from s2.paths import OFFICIAL_TRAIN, OFFICIAL_VAL, load_jsonl
from s2.parser.names import build_lexicon
from s2.parser.ud import PARSE_DIR, UDParser, cache_path


def main() -> None:
    PARSE_DIR.mkdir(parents=True, exist_ok=True)
    lexicon = build_lexicon()
    print('name lexicon:', lexicon['n_names'], flush=True)
    parser = None
    for split, path in (('val', OFFICIAL_VAL), ('train', OFFICIAL_TRAIN)):
        target = cache_path(split)
        if target.exists():
            print(split, 'cached', flush=True)
            continue
        rows = load_jsonl(path)
        if parser is None:
            parser = UDParser()
        start = time.time()
        tmp = str(target) + '.part'
        with open(tmp, 'w') as handle:
            for offset in range(0, len(rows), 2048):
                chunk = rows[offset:offset + 2048]
                parsed = parser.parse([r['desc'] for r in chunk])
                for row, result in zip(chunk, parsed):
                    result['desc_id'] = row['desc_id']
                    handle.write(json.dumps(result) + '\n')
                print(f'{split} {offset + len(chunk)}/{len(rows)} {time.time() - start:.0f}s', flush=True)
        os.replace(tmp, target)
    print('done', flush=True)


if __name__ == '__main__':
    main()
