"""Build typed and ordinary probes using the published fixed development splits."""
import collections, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from s2.paths import CACHE, atomic_write_json
from s2.parser.semantics import build_program, ordinary_program
from s2.parser.ud import cache_path
def programs() -> dict:
    stats = {}
    for split in ('val', 'train'):
        rows = [json.loads(line) for line in open(cache_path(split))]
        counters = collections.Counter()
        kinds = collections.Counter()
        n_probes = []
        with open(CACHE / f'programs_{split}.jsonl.part', 'w') as full, open(CACHE / f'programs_ordinary_{split}.jsonl.part', 'w') as plain:
            for ud in rows:
                program = build_program(ud)
                program['desc_id'] = ud['desc_id']
                full.write(json.dumps(program) + '\n')
                control = ordinary_program(ud)
                control['desc_id'] = ud['desc_id']
                plain.write(json.dumps(control) + '\n')
                n_probes.append(len(program['probes']) - 1)
                for probe in program['probes']:
                    kinds[probe['kind']] += 1
                    counters['probes_negated'] += probe['negated']
                    counters['probes_reported'] += probe['reported']
                    counters['probes_irrealis'] += probe['irrealis']
                    counters[f'layout:{probe["layout"]}'] += 1
                counters['queries'] += 1
                counters['queries_with_pronoun_ambiguity'] += any(a['type'] == 'pronoun' for a in program['ambiguities'])
                counters['queries_with_attachment_ambiguity'] += any(a['type'] == 'attachment' for a in program['ambiguities'])
                counters['queries_with_unsupported_construct'] += bool(program['unsupported'])
                counters['queries_with_negated_event'] += any(e['negated'] for e in program['events'])
                counters['queries_with_context_event'] += any(p['layout'] in ('pre', 'post', 'in|pre') for p in program['probes'])
                counters['queries_with_reported_content'] += any(p['kind'] == 'content' for p in program['probes'])
                counters['queries_with_temporal_relation'] += bool(program['temporal'])
                counters['queries_with_no_event'] += not program['events']
                counters['queries_holistic_only'] += len(program['probes']) == 1
                counters['queries_with_dropped_probe_candidates'] += program['n_probe_candidates_dropped'] > 0
                counters['wear_relations'] += sum(r['type'] == 'wear' for r in program['relations'])
                counters['unresolved_pronouns'] += sum('no antecedent' in u['construct'] for u in program['unsupported'])
        for name in (f'programs_{split}.jsonl', f'programs_ordinary_{split}.jsonl'):
            (CACHE / (name + '.part')).replace(CACHE / name)
        stats[split] = {'counts': dict(counters), 'probe_kinds': dict(kinds),
                        'mean_probes_excluding_holistic': sum(n_probes) / len(n_probes),
                        'probe_count_histogram': dict(sorted(collections.Counter(n_probes).items()))}
        print(split, json.dumps(stats[split])[:600], flush=True)
    return stats



if __name__ == '__main__':
    atomic_write_json(CACHE / 'program_statistics.json', programs())
