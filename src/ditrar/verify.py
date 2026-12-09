"""Read exported candidate transcripts with the original grouped Qwen verifier."""
import json
import os
import sys
import time
from pathlib import Path

from s2.paths import ROOT, WORK, CACHE
from . import reader as G
from .transcript import render_script, load_durations, load_subtitles
HERE = ROOT
MODEL = 'Qwen/Qwen3.5-27B'
G.OUT = str(CACHE / 'llm_reader')
os.makedirs(G.OUT, exist_ok=True)


def main():
    subs, durd = load_subtitles(), load_durations()
    for cohort in sys.argv[1:]:
        data = json.load(open(WORK / f'selector_input_{cohort}.json'))
        videos = sorted({v for q in data['queries'] for v in q['videos']})
        vi = {v: i for i, v in enumerate(videos)}
        scripts = {i: render_script(subs.get(v, []), durd[v]) for v, i in vi.items()}
        durs = {i: durd[v] for v, i in vi.items()}
        queries = [q['text'] for q in data['queries']]
        pairs = [(qi, vi[v]) for qi, q in enumerate(data['queries']) for v in q['videos']]
        tick = time.time()
        known = {}
        prior = WORK / f'llm_{cohort}_partA.json'   # readings done earlier for a subset of the pairs
        if prior.exists():
            known = {(int(r[0]), r[1]): tuple(r[2:]) for r in json.load(open(prior))['rows']}
        keys = [(data['queries'][qi]['desc_id'], videos[v]) for qi, v in pairs]
        todo = [k for k, key in enumerate(keys) if key not in known]
        print(f'{cohort}: {len(pairs) - len(todo)} pairs already read, {len(todo)} to read', flush=True)
        got = G.read_grouped([pairs[k] for k in todo], scripts, durs, queries, model=MODEL, tag=f'{cohort}_selector' + ('_rest' if known else ''), G=8) if todo else []
        res = [known.get(key) for key in keys]
        for k, r in zip(todo, got):
            res[k] = r
        out = {'cohort': cohort, 'model': MODEL, 'pairs': len(pairs), 'seconds': round(time.time() - tick, 1),
               'rows': [[data['queries'][qi]['desc_id'], videos[v], float(r[0]), float(r[1]), float(r[2])] for (qi, v), r in zip(pairs, res)]}
        json.dump(out, open(WORK / f'llm_{cohort}.json', 'w'))
        print(f'{cohort}: {len(pairs)} pairs over {len(videos)} videos in {out["seconds"]}s', flush=True)


if __name__ == '__main__':
    main()
