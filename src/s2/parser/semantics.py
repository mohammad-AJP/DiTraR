"""Witness-program construction (study-2 parser, symbolic layer).

Input: a UD parse with exact character spans (infrastructure, see ud.py).
Output: a *witness program* -- entities, events with role-labelled arguments, owned attributes, entity relations,
temporal relations between events, explicit ambiguity/unsupported records, and the list of typed *probes* that the
corpus search will try to witness. Every item carries provenance spans into the original query string.

What this layer deliberately does NOT do: it never invents an event that has no predicate in the query, never
asserts visual identity, and never resolves a pronoun silently when two antecedents survive the constraints.
"""
from __future__ import annotations

from collections import defaultdict

from . import lexicon as L
from .names import TITLES, load_lexicon

MAX_PROBES = 8
QUANTITY_HEADS = {'lot', 'lots', 'bunch', 'couple', 'pair', 'piece', 'pieces', 'kind', 'type', 'sort', 'number', 'handful', 'bit',
                  'plenty', 'rest', 'part', 'some', 'most', 'none', 'few', 'majority', 'variety', 'series', 'amount'}
NP_DEPS = {'det', 'amod', 'compound', 'nummod', 'flat', 'nmod:poss', 'det:predet', 'flat:name', 'nmod:desc'}
MODALS_IRREALIS = {'would', 'could', 'might', 'may', 'should'}
REL_PRON = {'who', 'that', 'which', 'whom', 'whose'}
DIRECTION = {'right', 'left', 'front', 'back', 'side', 'bottom', 'middle', 'center', 'centre', 'way', 'direction',
             'distance', 'background', 'foreground', 'edge', 'end', 'rest', 'time', 'moment', 'while', 'turn', 'bit', 'second'}


def base(rel: str) -> str:
    return rel.split(':', 1)[0]


class Program:
    def __init__(self, ud: dict, names: dict | None = None):
        self.text = ud['text']
        self.words = ud['words']
        self.W = {w['i']: w for w in self.words}
        self.kids = defaultdict(list)
        for w in self.words:
            self.kids[w['head']].append(w)
        self.names = load_lexicon() if names is None else names
        self.entities, self.events, self.relations, self.temporal = [], [], [], []
        self.ambiguities, self.unsupported, self.probes = [], [], []
        self.ent_of_word, self.ev_of_word, self.pron = {}, {}, {}
        self._build()

    # ------------------------------------------------------------------ helpers
    def children(self, w, *rels, exact=False):
        return [c for c in self.kids[w['i']] if (c['deprel'] in rels) or (not exact and base(c['deprel']) in rels)]

    def subtree(self, w, stop=lambda c: False):
        out, stack = [], [w]
        while stack:
            node = stack.pop()
            out.append(node)
            for c in self.kids[node['i']]:
                if not stop(c):
                    stack.append(c)
        return sorted(out, key=lambda x: x['i'])

    def span_text(self, tokens):
        tokens = sorted(tokens, key=lambda x: x['i'])
        if not tokens:
            return '', [0, 0]
        start, end = tokens[0]['start'], tokens[-1]['end']
        contiguous = all(b['i'] - a['i'] == 1 for a, b in zip(tokens, tokens[1:]))
        if contiguous and start is not None and end is not None:
            return self.text[start:end], [start, end]
        text = ''
        for prev, tok in zip([None] + tokens[:-1], tokens):
            glue = '' if prev is None or (prev['end'] == tok['start']) else ' '
            text += glue + tok['text']
        return text, [start, end]

    def is_pred(self, w):
        if w['upos'] == 'VERB' and base(w['deprel']) not in ('amod', 'compound', 'flat', 'fixed', 'case', 'mark', 'aux', 'cop'):
            return True
        if self.children(w, 'cop'):
            return True
        # verbless small clause introduced by "with": "with a mug in her hands"
        if w['upos'] != 'VERB' and base(w['deprel']) == 'advcl' and self.children(w, 'nsubj'):
            return True
        return False

    def prep_of(self, w):
        parts = []
        for c in self.children(w, 'case', 'mark'):
            parts.append(c['lemma'])
            parts.extend(f['lemma'] for f in self.children(c, 'fixed'))
        return '_'.join(parts)

    # ------------------------------------------------------------------ entities
    def _is_nominal(self, w):
        if base(w['deprel']) in ('compound', 'flat', 'fixed', 'amod', 'case', 'mark', 'det', 'cc', 'punct', 'aux', 'cop'):
            return False
        if w['deprel'] == 'nmod:desc':  # title attached to a name: "Dr. House", "Mrs. Cooper"
            return False
        if w['upos'] in ('NOUN', 'PROPN'):
            return True
        if w['upos'] == 'PRON' and w['lemma'] in L.INDEFINITE and base(w['deprel']) in ('nsubj', 'obj', 'iobj', 'obl', 'nmod', 'conj', 'root'):
            return True
        if w['upos'] == 'NUM' and base(w['deprel']) in ('nsubj', 'obj', 'iobj'):
            return True
        return False

    def _np_tokens(self, w):
        tokens = [w]
        for c in self.kids[w['i']]:
            rel = c['deprel']
            if rel in NP_DEPS or base(rel) in ('det', 'amod', 'compound', 'nummod', 'flat'):
                if c['upos'] == 'PRON' and c['lemma'] in REL_PRON:
                    continue
                tokens.extend(self.subtree(c, stop=lambda x: base(x['deprel']) in ('acl', 'advcl', 'punct', 'appos')))
        return sorted(tokens, key=lambda x: x['i'])

    def _title_name(self, w):
        """'Dr. O'shea' / 'Mrs Cooper': a title word heading a name is one named entity, not a separate object."""
        if w['lemma'].strip('.') not in TITLES:
            return []
        return [c for c in self.kids[w['i']] if base(c['deprel']) in ('flat', 'appos', 'compound', 'nmod', 'conj') and c['deprel'] != 'nmod:poss'
                and (c.get('name') or c['upos'] == 'PROPN') and not self.children(c, 'case') and abs(c['i'] - w['i']) <= 2
                and base(c['deprel']) != 'conj']

    def _make_entities(self):
        absorbed = set()
        for w in self.words:
            if w['lemma'] in QUANTITY_HEADS and self._is_nominal(w):
                for c in self.children(w, 'nmod'):
                    if self.prep_of(c) == 'of' and c['upos'] in ('NOUN', 'PROPN'):
                        absorbed.add(c['i'])
                        break
            for c in self._title_name(w):
                absorbed.add(c['i'])
        for w in self.words:
            if not self._is_nominal(w) or w['i'] in absorbed:
                continue
            sem = w
            of_child = None
            if w['lemma'] in QUANTITY_HEADS:
                for c in self.children(w, 'nmod'):
                    if self.prep_of(c) == 'of' and c['upos'] in ('NOUN', 'PROPN'):
                        of_child = c
                        break
            np_tokens = self._np_tokens(w)
            titled = self._title_name(w)
            for c in titled:
                np_tokens = sorted({t['i']: t for t in np_tokens + self._np_tokens(c)}.values(), key=lambda x: x['i'])
            # containers keep their content inside the noun phrase: "a glass of red wine"
            contained = [c for c in self.children(w, 'nmod') if self.prep_of(c) == 'of' and c is not of_child and c['upos'] in ('NOUN', 'PROPN')
                         and not (c.get('name') or c['upos'] == 'PROPN')]
            for c in contained:
                np_tokens = sorted({t['i']: t for t in np_tokens + self.subtree(c, stop=lambda x: base(x['deprel']) in ('acl', 'advcl', 'punct'))}.values(),
                                   key=lambda x: x['i'])
            if of_child is not None:
                np_tokens = sorted({t['i']: t for t in np_tokens + self.subtree(of_child, stop=lambda x: base(x['deprel']) in ('acl', 'advcl', 'punct'))}.values(),
                                   key=lambda x: x['i'])
                sem = of_child
            text, span = self.span_text(np_tokens)
            name_tokens = [t for t in np_tokens if t.get('name') or (t['upos'] == 'PROPN' and t['lemma'].strip('.') not in TITLES)]
            appos = [c for c in self.children(w, 'appos') if (c.get('name') or c['upos'] == 'PROPN') and c not in titled]
            lemma = sem['lemma']
            if titled:
                kind = 'named'
                lemma = titled[0]['lemma']
            elif name_tokens and (w.get('name') or w['upos'] == 'PROPN'):
                kind = 'named'
            elif lemma in DIRECTION:
                kind = 'direction'
            elif lemma in L.PERSON:
                kind = 'person'
            elif lemma in L.BODY:
                kind = 'bodypart'
            elif lemma in L.CLOTHING:
                kind = 'clothing'
            elif lemma in L.PLACE:
                kind = 'place'
            elif w['upos'] == 'PRON':
                kind = 'person' if lemma in ('someone', 'somebody', 'anyone', 'everyone', 'everybody', 'nobody') else 'object'
            else:
                kind = 'object'
            attributes = []
            for c in self.kids[w['i']]:
                rel = base(c['deprel'])
                if rel == 'amod':
                    for a in [c] + self.children(c, 'conj'):
                        # "dark haired woman": the modifier of the adjective belongs to the attribute phrase
                        toks = self.subtree(a, stop=lambda x: base(x['deprel']) in ('conj', 'cc', 'punct', 'acl', 'advcl'))
                        atext, aspan = self.span_text(toks)
                        attributes.append({'type': 'attribute', 'text': atext, 'lemma': '_'.join(t['lemma'] for t in toks), 'span': aspan})
                elif rel == 'compound' and not c.get('name') and c['lemma'].strip('.') not in TITLES:
                    attributes.append({'type': 'modifier', 'text': c['text'], 'lemma': c['lemma'], 'span': [c['start'], c['end']]})
                elif rel == 'nummod' or (rel == 'det' and c['lemma'] in ('both', 'all', 'several', 'many', 'some', 'no', 'each', 'every', 'another')):
                    kind_attr = 'negation' if c['lemma'] == 'no' else 'count'
                    attributes.append({'type': kind_attr, 'text': c['text'], 'lemma': c['lemma'], 'span': [c['start'], c['end']]})
            if w['lemma'] in QUANTITY_HEADS and of_child is not None:
                attributes.append({'type': 'count', 'text': w['text'], 'lemma': w['lemma'], 'span': [w['start'], w['end']]})
            plural = 'Number=Plur' in (sem['feats'] or '') or lemma in L.PLURAL_PERSON
            gender = None
            canonical = [t['lemma'] for t in name_tokens] + [a['lemma'] for a in appos]
            for key in canonical:
                gender = gender or (self.names.get(key) or {}).get('gender')
            if lemma in L.MALE_NOUNS or any(a['lemma'] == 'male' for a in attributes):
                gender = 'm'
            if lemma in L.FEMALE_NOUNS or any(a['lemma'] == 'female' for a in attributes):
                gender = 'f'
            entity = {'id': f'e{len(self.entities) + 1}', 'head': w['i'], 'lemma': lemma, 'text': text, 'span': span, 'kind': kind,
                      'names': canonical, 'attributes': attributes, 'plural': bool(plural), 'gender': gender, 'possessor': None,
                      'mentions': [span], 'group': None, 'roles': [], 'description_events': [], 'inside_np_of': None,
                      'contained_words': [c['i'] for c in contained]}
            for c in titled:
                self.ent_of_word[c['i']] = entity
            if appos:
                entity['alias_spans'] = [[a['start'], a['end']] for a in appos]
                if kind != 'named':
                    entity['kind'] = 'named_description'
            self.entities.append(entity)
            self.ent_of_word[w['i']] = entity
            if of_child is not None:
                self.ent_of_word[of_child['i']] = entity
            for a in appos:
                self.ent_of_word[a['i']] = entity
        # appositive names are aliases of their head, never separate entities
        drop = set()
        for e in self.entities:
            w = self.W[e['head']]
            if base(w['deprel']) == 'appos' and self.ent_of_word.get(w['i']) is not e:
                drop.add(e['id'])
        self.entities = [e for e in self.entities if e['id'] not in drop]
        for e in self.entities:
            for wi in e['contained_words']:
                inner = self.ent_of_word.get(wi)
                if inner is not None and inner is not e:
                    inner['inside_np_of'] = e['id']
        # coordination groups: "Ross and Rachel"
        for e in self.entities:
            w = self.W[e['head']]
            members = [e] + [self.ent_of_word[c['i']] for c in self.children(w, 'conj') if c['i'] in self.ent_of_word]
            if len(members) > 1 and all(m['kind'] in ('named', 'person', 'named_description') for m in members):
                gid = 'g' + e['id'][1:]
                for m in members:
                    m['group'] = gid

    def ent(self, w):
        return self.ent_of_word.get(w['i'])

    # ------------------------------------------------------------------ events
    def _event_class(self, lemma, particle, w, has_content):
        pred = lemma + ('_' + particle if particle else '')
        progressive = w['xpos'] == 'VBG'
        if (lemma in L.SPEECH or pred in L.SPEECH) and (lemma not in L.SPEECH_NEEDS_CONTENT or has_content):
            return 'speech'
        if lemma in L.POSTURE:
            directional = particle in ('up', 'down') or any(c['lemma'] in ('up', 'down') for c in self.children(w, 'advmod'))
            if directional:
                return 'transition'
            if progressive:
                return 'state'
            return 'state|transition'
        if lemma in L.STATIVE or self.children(w, 'cop'):
            return 'state'
        if lemma in L.TRANSITION or pred in L.TRANSITION or particle in L.TRANSITION_PARTICLES:
            return 'transition'
        return 'activity'

    def _make_events(self):
        preds = [w for w in self.words if self.is_pred(w)]
        for w in preds:
            cop = self.children(w, 'cop')
            verbless = w['upos'] != 'VERB' and not cop
            lemma = 'be' if cop else ('with' if verbless else w['lemma'])
            particle = next((c['lemma'] for c in self.children(w, 'compound:prt', exact=True)), None)
            content = [c for c in self.children(w, 'ccomp', 'xcomp') if self.is_pred(c)]
            topic = [c for c in self.children(w, 'obl', 'nmod') if self.prep_of(c) in ('about', 'regarding', 'concerning')]
            cls = self._event_class(lemma, particle, w, bool(content or topic))
            negators = [c for c in self.children(w, 'advmod') if c['lemma'] in L.NEGATORS or c['text'].lower() in L.NEGATORS]
            aux = [c['lemma'] for c in self.children(w, 'aux')]
            event = {'id': f'v{len(self.events) + 1}', 'head': w['i'], 'lemma': lemma, 'particle': particle,
                     'pred': lemma + ('_' + particle if particle else ''), 'span': [w['start'], w['end']], 'class': cls,
                     'negated': bool(negators), 'negation_spans': [[c['start'], c['end']] for c in negators],
                     'irrealis': 'modal' if set(aux) & MODALS_IRREALIS else None, 'progressive': w['xpos'] == 'VBG',
                     'passive': bool(self.children(w, 'aux:pass', exact=True) or self.children(w, 'nsubj:pass', exact=True)),
                     'args': [], 'clause': None, 'marker': None, 'marker_span': None, 'parent': None, 'layout': 'in',
                     'aspect': None, 'inherited_agent': False, 'complement': None, 'marker_words': []}
            if cop and w['upos'] in ('ADJ', 'ADV'):
                event['complement'] = {'text': w['text'], 'span': [w['start'], w['end']]}
            self.events.append(event)
            self.ev_of_word[w['i']] = event
        for event in self.events:
            self._attach_args(event)
        for event in self.events:
            self._clause_role(event)
        for event in sorted(self.events, key=lambda e: self._depth(self.W[e['head']])):
            self._inherit_agent(event)

    def _depth(self, w):
        depth = 0
        while w['head'] != 0 and depth < 100:
            w = self.W[w['head']]
            depth += 1
        return depth

    def _add_arg(self, event, role, w, prep=None):
        entity = self.ent(w)
        arg = {'role': role, 'entity': entity['id'] if entity else None, 'word': w['i'], 'span': [w['start'], w['end']], 'prep': prep,
               'pronoun': w['lemma'] if (w['upos'] == 'PRON' and w['lemma'] in L.PERSONAL) else None}
        event['args'].append(arg)
        # distribute over coordinated nominals: "Ross and Rachel talk"
        for c in self.children(w, 'conj'):
            if self.ent(c) is not None and self.ent(c) is not entity:
                event['args'].append({'role': role, 'entity': self.ent(c)['id'], 'word': c['i'], 'span': [c['start'], c['end']],
                                      'prep': prep, 'pronoun': None})

    def _attach_args(self, event):
        w = self.W[event['head']]
        cop = bool(self.children(w, 'cop'))
        verbless = event['lemma'] == 'with'
        if cop and w['upos'] in ('NOUN', 'PROPN', 'PRON', 'NUM') and self.ent(w) is not None:
            prep = self.prep_of(w)
            self._add_arg(event, L.PREP_ROLE.get(prep.split('_')[0], 'location') if prep else 'isa', w, prep or None)
        if verbless and self.ent(w) is not None:
            prep = self.prep_of(w).replace('with_', '').replace('with', '')
            self._add_arg(event, 'location', w, prep or None)
        for c in self.kids[w['i']]:
            rel, b = c['deprel'], base(c['deprel'])
            nominal_like = self.ent(c) is not None or (c['upos'] == 'PRON' and c['lemma'] in L.PERSONAL)
            if b == 'nsubj' and nominal_like:
                has_object = any(base(o['deprel']) == 'obj' for o in self.kids[w['i']])
                passive_role = 'recipient' if (rel == 'nsubj:pass' and has_object) else 'patient'
                self._add_arg(event, passive_role if rel == 'nsubj:pass' or verbless else 'agent', c)
            elif b == 'obj' and nominal_like:
                self._add_arg(event, 'patient', c)
            elif b == 'iobj' and nominal_like:
                self._add_arg(event, 'recipient', c)
            elif b == 'obl' and nominal_like:
                prep = self.prep_of(c)
                first = prep.split('_')[0] if prep else ''
                if rel == 'obl:agent' or (first == 'by' and event['passive']):
                    role = 'agent'
                else:
                    role = L.PREP_ROLE.get(first, 'oblique') if prep else 'oblique'
                    if prep in ('next_to', 'in_front_of', 'on_top_of'):
                        role = 'location'
                    if prep in ('out_of',):
                        role = 'source'
                ent = self.ent(c)
                person = (ent and ent['kind'] in ('named', 'person', 'named_description')) or (c['upos'] == 'PRON' and c['lemma'] not in L.NEUTER_PRON)
                if role == 'goal' and first == 'to' and person and (event['class'] == 'speech' or event['lemma'] in ('give', 'hand', 'pass', 'show', 'offer', 'bring', 'send', 'throw', 'toss')):
                    role = 'recipient'
                if role == 'with':
                    role = 'comitative' if person else 'instrument'
                self._add_arg(event, role, c, prep or None)

    def _clause_role(self, event):
        w = self.W[event['head']]
        rel, b = w['deprel'], base(w['deprel'])
        head = self.W.get(w['head'])
        parent = self.ev_of_word.get(w['head']) if head else None
        event['parent'] = parent['id'] if parent else None
        marks = self.children(w, 'mark')
        # the tagger sometimes labels "when"/"once" as an adverb of the subordinate verb rather than a marker
        marks += [c for c in self.children(w, 'advmod') if c['lemma'] in ('when', 'once', 'whenever', 'while') and c['i'] < w['i']]
        mark = marks[0] if marks else None
        event['marker_words'] = [m['i'] for m in marks]
        mark_lemma = (mark['lemma'] if mark else None)
        if mark is not None:
            fixed = [f['lemma'] for f in self.children(mark, 'fixed')]
            if fixed:
                mark_lemma = '_'.join([mark['lemma']] + fixed)
        if b == 'root':
            event['clause'] = 'main'
        elif b == 'conj' and parent is not None:
            event['clause'] = 'coordinated'
        elif b == 'parataxis':
            event['clause'] = 'main'
        elif b == 'advcl':
            if event['lemma'] == 'with' or mark_lemma == 'with':
                event['clause'] = 'absolute'
            elif mark_lemma in L.MARKERS:
                event['clause'] = 'subordinate'
                event['marker'] = mark_lemma
                event['marker_span'] = [mark['start'], mark['end']]
            elif mark_lemma == 'to' or 'VerbForm=Inf' in (w['feats'] or ''):
                event['clause'] = 'purpose'
                event['irrealis'] = event['irrealis'] or 'purpose'
            elif mark_lemma == 'without':
                event['clause'] = 'subordinate'
                event['negated'] = True
                event['negation_spans'].append([mark['start'], mark['end']])
                event['marker'] = 'without'
                event['marker_span'] = [mark['start'], mark['end']]
            elif mark_lemma is None:
                event['clause'] = 'participial'
            else:
                event['clause'] = 'subordinate'
                event['marker'] = mark_lemma
                event['marker_span'] = [mark['start'], mark['end']]
                self.unsupported.append({'construct': f'subordinator "{mark_lemma}" has no temporal reading in the lexicon',
                                         'span': [mark['start'], mark['end']]})
        elif b == 'acl':
            event['clause'] = 'descriptive'
        elif b in ('ccomp', 'xcomp', 'csubj'):
            gov = parent
            if gov is None:
                event['clause'] = 'main'
            elif gov['class'] == 'speech' or gov['lemma'] in L.COGNITION:
                event['clause'] = 'reported'
            elif b == 'xcomp' and (gov['lemma'] in L.ASPECTUAL or gov['pred'] in L.ASPECTUAL):
                event['clause'] = 'chain'
                event['aspect'] = gov['pred']
                if gov['lemma'] in L.NEG_ASPECT and gov['lemma'] != 'stop':
                    event['negated'] = True
                    event['negation_spans'].append(gov['span'])
                if gov['negated']:
                    event['negated'] = True
                    event['negation_spans'].extend(gov['negation_spans'])
                gov['is_aspect_of'] = event['id']
            elif gov['lemma'] in L.PERCEPTION or gov['lemma'] in L.OBJECT_CONTROL:
                event['clause'] = 'embedded'
            else:
                event['clause'] = 'purpose' if mark_lemma == 'to' else 'embedded'
                if mark_lemma == 'to':
                    event['irrealis'] = event['irrealis'] or 'purpose'
        else:
            event['clause'] = 'other'

    def _agent(self, event):
        return next((a for a in event['args'] if a['role'] == 'agent'), None)

    def _inherit_agent(self, event):
        if self._agent(event) is not None or event['passive'] and any(a['role'] == 'patient' for a in event['args']):
            return
        w = self.W[event['head']]
        b = base(w['deprel'])
        parent = self.ev_of_word.get(w['head'])
        source = None
        if b == 'acl':
            noun = self.W[w['head']]
            if self.ent(noun) is None:
                return
            rel_pron = [c for c in self.kids[w['i']] if c['upos'] == 'PRON' and c['lemma'] in REL_PRON]
            own_subject = [c for c in self.children(w, 'nsubj') if c not in rel_pron]
            role = 'patient' if (w['xpos'] == 'VBN' and not self.children(w, 'aux')) or own_subject or any(base(c['deprel']) == 'obj' for c in rel_pron) else 'agent'
            if event['lemma'] == 'be':
                role = 'agent'
            event['args'].insert(0, {'role': role, 'entity': self.ent(noun)['id'], 'word': noun['i'], 'span': [noun['start'], noun['end']],
                                     'prep': None, 'pronoun': None, 'inherited': 'modified noun'})
            self.ent(noun)['description_events'].append(event['id'])
            return
        if parent is None:
            return
        if b == 'xcomp' and parent['lemma'] in L.OBJECT_CONTROL:
            source = next((a for a in parent['args'] if a['role'] in ('recipient', 'patient') and (a['entity'] or a['pronoun'])), None)
        if source is None:
            source = self._agent(parent)
            if source is None and parent['passive']:
                source = next((a for a in parent['args'] if a['role'] == 'patient'), None)
        if source is None:
            return
        for arg in [a for a in parent['args'] if a['role'] == source['role']] if b != 'xcomp' or source['role'] == 'agent' else [source]:
            copy = dict(arg)
            copy['role'] = 'agent'
            copy['inherited'] = f'{b} of {parent["id"]}'
            event['args'].insert(0, copy)
        event['inherited_agent'] = True

    # ------------------------------------------------------------------ coreference
    def _gov_event(self, w):
        node = w
        for _ in range(50):
            if node['i'] in self.ev_of_word and node is not w:
                return self.ev_of_word[node['i']]
            if node['head'] == 0:
                return self.ev_of_word.get(node['i']) if node is not w else None
            node = self.W[node['head']]
        return None

    def _resolve_pronouns(self):
        people = [e for e in self.entities if e['kind'] in ('named', 'person', 'named_description')]
        for w in self.words:
            lemma = w['text'].lower()
            if w['upos'] != 'PRON' or lemma not in L.PERSONAL:
                continue
            possessive = w['deprel'] == 'nmod:poss'
            gov = self._gov_event(w)
            if lemma in L.NEUTER_PRON:
                pool = [e for e in self.entities if e['kind'] not in ('named', 'person', 'named_description') and e['span'][1] <= w['start']]
                want_plural, want_gender = False, None
            else:
                pool = [e for e in people if e['span'][1] <= w['start']]
                want_plural = lemma in L.PLURAL_PRON
                want_gender = 'm' if lemma in L.MALE_PRON else 'f' if lemma in L.FEMALE_PRON else None
            candidates = []
            for e in pool:
                if want_gender and e['gender'] and e['gender'] != want_gender:
                    continue
                if lemma not in L.NEUTER_PRON and not want_plural and e['plural']:
                    continue
                candidates.append(e)
            record = {'word': w['i'], 'span': [w['start'], w['end']], 'pronoun': lemma, 'resolved': None, 'confident': False, 'rule': None}
            if want_plural:
                groups = defaultdict(list)
                for e in pool:
                    if e['group']:
                        groups[e['group']].append(e['id'])
                plural_entities = [e for e in pool if e['plural']]
                options = [ids for ids in groups.values()] + [[e['id']] for e in plural_entities]
                if len(options) == 1:
                    record.update(resolved=options[0], confident=True, rule='only plural antecedent')
                elif len(options) > 1:
                    record.update(resolved=options[-1], confident=False, rule='most recent plural antecedent')
                    self.ambiguities.append({'type': 'pronoun', 'span': record['span'], 'candidates': options, 'chosen': options[-1]})
                elif len(pool) >= 2:
                    record.update(resolved=[e['id'] for e in pool], confident=False, rule='all prior participants')
                self.pron[w['i']] = record
                continue
            gov_agent_ids = {a['entity'] for a in gov['args'] if a['role'] == 'agent' and a['entity']} if gov else set()
            if lemma in L.REFLEXIVE:
                hit = [e for e in candidates if e['id'] in gov_agent_ids]
                if hit:
                    record.update(resolved=[hit[0]['id']], confident=True, rule='reflexive binds to clause agent')
                    self.pron[w['i']] = record
                    continue
            is_direct_arg = gov is not None and any(a['word'] == w['i'] and a['role'] != 'agent' for a in gov['args'])
            if is_direct_arg and not possessive:
                candidates = [e for e in candidates if e['id'] not in gov_agent_ids]  # binding principle B
            if not candidates:
                record['rule'] = 'no antecedent in query'
                self.unsupported.append({'construct': f'pronoun "{w["text"]}" has no antecedent inside the query', 'span': record['span']})
            elif len(candidates) == 1:
                record.update(resolved=[candidates[0]['id']], confident=True, rule='single compatible antecedent')
            else:
                main_agents = [a['entity'] for ev in self.events if ev['clause'] in ('main',) for a in ev['args'] if a['role'] == 'agent' and a['entity']]
                is_subject = base(w['deprel']) == 'nsubj'
                reported = gov is not None and gov['clause'] == 'reported'
                preferred = None
                if possessive and gov_agent_ids & {e['id'] for e in candidates}:
                    preferred = next(e for e in candidates if e['id'] in gov_agent_ids)
                    rule = 'possessive prefers clause agent'
                elif not reported and main_agents and main_agents[0] in {e['id'] for e in candidates}:
                    preferred = next(e for e in candidates if e['id'] == main_agents[0])
                    rule = 'prefers main-clause agent'
                else:
                    preferred = candidates[-1]
                    rule = 'most recent compatible antecedent' + (' (reported clause: speaker/addressee both possible)' if reported else '')
                record.update(resolved=[preferred['id']], confident=False, rule=rule)
                self.ambiguities.append({'type': 'pronoun', 'span': record['span'], 'pronoun': lemma,
                                         'candidates': [[e['id']] for e in candidates], 'chosen': [preferred['id']], 'rule': rule})
            self.pron[w['i']] = record
        # fill argument slots and possessors
        for event in self.events:
            for arg in event['args']:
                if arg['pronoun'] and arg['word'] in self.pron:
                    rec = self.pron[arg['word']]
                    arg['entity'] = rec['resolved'][0] if rec['resolved'] and len(rec['resolved']) == 1 else None
                    arg['entities'] = rec['resolved']
                    arg['coref_confident'] = rec['confident']
        by_id = {e['id']: e for e in self.entities}
        for e in self.entities:
            w = self.W[e['head']]
            for c in self.children(w, 'nmod:poss', exact=True):
                if c['i'] in self.pron and self.pron[c['i']]['resolved']:
                    e['possessor'] = self.pron[c['i']]['resolved'][0]
                    e['possessor_confident'] = self.pron[c['i']]['confident']
                elif self.ent(c) is not None:
                    e['possessor'] = self.ent(c)['id']
                    e['possessor_confident'] = True
        for rec in self.pron.values():
            if rec['resolved'] and rec['confident']:
                for eid in rec['resolved']:
                    by_id[eid]['mentions'].append(rec['span'])

    # ------------------------------------------------------------------ relations
    def _make_relations(self):
        by_id = {e['id']: e for e in self.entities}
        for e in self.entities:
            if e['possessor']:
                self.relations.append({'type': 'possess', 'a': e['possessor'], 'b': e['id'], 'span': e['span'], 'source': 'possessive'})
            w = self.W[e['head']]
            for c in self.children(w, 'nmod'):
                other = self.ent(c)
                prep = self.prep_of(c)
                if other is None or other is e or c['deprel'] in ('nmod:poss', 'nmod:desc') or not prep:
                    continue
                if prep == 'of' and e['lemma'] in QUANTITY_HEADS:
                    continue
                if prep in ('in', 'with') and other['kind'] == 'clothing' and e['kind'] in ('named', 'person', 'named_description'):
                    rtype = 'wear'
                elif prep == 'with':
                    rtype = 'have'
                else:
                    rtype = prep
                self.relations.append({'type': rtype, 'a': e['id'], 'b': other['id'], 'span': [min(e['span'][0], other['span'][0]), max(e['span'][1], other['span'][1])],
                                       'source': f'nominal modifier "{prep}"'})
        for event in self.events:
            agents = [a['entity'] for a in event['args'] if a['role'] == 'agent' and a['entity']]
            for arg in event['args']:
                other = by_id.get(arg['entity']) if arg['entity'] else None
                if other is None:
                    continue
                first = (arg['prep'] or '').split('_')[0]
                # "standing in a black suit": the parser attaches the PP to the verb; clothing after "in" is worn, not a location
                if first == 'in' and other['kind'] == 'clothing' and arg['role'] in ('location', 'oblique'):
                    arg['role'] = 'attire'
                    for agent in agents:
                        self.relations.append({'type': 'wear', 'a': agent, 'b': other['id'], 'span': arg['span'], 'event': event['id'],
                                               'source': '"in" + clothing noun reinterpreted as wearing'})
                    self.ambiguities.append({'type': 'attachment', 'span': other['span'], 'readings': ['wear(agent, clothing)', 'location(event, clothing)'],
                                             'chosen': 'wear(agent, clothing)', 'rule': 'clothing lexicon'})
                elif arg['role'] == 'instrument':
                    for agent in agents:
                        self.relations.append({'type': 'have', 'a': agent, 'b': other['id'], 'span': arg['span'], 'event': event['id'],
                                               'source': '"with" + non-person noun'})
                    patients = [a for a in event['args'] if a['role'] == 'patient' and a['entity'] and a['word'] < arg['word']]
                    if patients:
                        self.ambiguities.append({'type': 'attachment', 'span': other['span'],
                                                 'readings': [f'have({agents[0] if agents else "?"}, {other["id"]})', f'have({patients[-1]["entity"]}, {other["id"]})'],
                                                 'chosen': f'have({agents[0] if agents else "?"}, {other["id"]})', 'rule': 'verb attachment from dependency parse'})
            if event['lemma'] in ('wear', 'dress') and agents:
                for arg in event['args']:
                    if arg['role'] == 'patient' and arg['entity']:
                        for agent in agents:
                            self.relations.append({'type': 'wear', 'a': agent, 'b': arg['entity'], 'span': event['span'], 'event': event['id'], 'source': 'verb'})
            if event['clause'] == 'absolute':  # "with a mug in her hands"
                parent = next((e for e in self.events if e['id'] == event['parent']), None)
                holders = [a['entity'] for a in (parent['args'] if parent else []) if a['role'] == 'agent' and a['entity']]
                for arg in event['args']:
                    if arg['role'] == 'patient' and arg['entity']:
                        for holder in holders:
                            self.relations.append({'type': 'have', 'a': holder, 'b': arg['entity'], 'span': arg['span'], 'event': event['id'],
                                                   'source': '"with" absolute clause'})

    def _make_temporal(self):
        by_id = {e['id']: e for e in self.events}
        for event in self.events:
            parent = by_id.get(event['parent'])
            # inherit subordinate status through coordination inside a subordinate clause
            if event['clause'] == 'coordinated' and parent is not None:
                event['layout'] = parent['layout']
                event['context_of'] = parent.get('context_of')
                if parent['clause'] in ('subordinate', 'reported', 'purpose', 'descriptive', 'absolute', 'chain', 'embedded', 'participial'):
                    event['inherited_clause'] = parent.get('inherited_clause', parent['clause'])
                    event['marker'] = event['marker'] or parent['marker']
                w = self.W[event['head']]
                then = [c for c in self.kids[w['i']] if c['lemma'] == 'then' and base(c['deprel']) in ('advmod', 'cc')]
                rel = 'then' if then else 'and'
                self.temporal.append({'type': rel, 'a': parent['id'], 'b': event['id'],
                                      'span': [then[0]['start'], then[0]['end']] if then else next(([c['start'], c['end']] for c in self.children(w, 'cc')), None),
                                      'note': 'a precedes b' if then else 'order not asserted by "and"'})
            if event['clause'] == 'subordinate' and parent is not None and event['marker'] in L.MARKERS:
                relation, layout = L.MARKERS[event['marker']]
                event['layout'] = layout
                event['context_of'] = parent['id']
                self.temporal.append({'type': relation, 'a': event['id'], 'b': parent['id'], 'span': event['marker_span'],
                                      'note': {'before': 'a ends before b starts', 'after': 'a starts after b ends', 'overlap': 'a and b overlap',
                                               'anchor': 'b happens at the time of a', 'ends_at': 'b lasts until a'}.get(relation, relation)})
                if relation in ('condition', 'cause', 'concession', 'result'):
                    self.unsupported.append({'construct': f'"{event["marker"]}" clause: {relation} is not temporally grounded', 'span': event['marker_span']})
            if event['clause'] == 'participial' and parent is not None:
                self.temporal.append({'type': 'overlap', 'a': event['id'], 'b': parent['id'], 'span': event['span'], 'note': 'participial clause'})
            if event['clause'] == 'reported':
                event['layout'] = 'none'
            if event['marker'] == 'without':
                event['layout'] = 'none'
        # propagate "reported" downwards: anything inside reported speech is not an asserted visual event
        changed = True
        while changed:
            changed = False
            for event in self.events:
                parent = by_id.get(event['parent'])
                if parent is not None and (parent['clause'] == 'reported' or parent.get('inherited_clause') == 'reported') \
                        and event['clause'] != 'reported' and event.get('inherited_clause') != 'reported':
                    event['inherited_clause'] = 'reported'
                    event['layout'] = 'none'
                    changed = True

    # ------------------------------------------------------------------ verbalisation and probes
    def _short(self, entity):
        if entity['kind'] == 'named':
            head = self.W[entity['head']]
            toks = [t for t in self._np_tokens(head) if t.get('name') or t['upos'] == 'PROPN']
            return self.span_text(toks)[0] or entity['text']
        text = entity['text']
        lowered = text.lower()
        for article in ('a ', 'an '):
            if lowered.startswith(article):
                return 'the ' + text[len(article):]
        return text

    def _clause_tokens(self, event, include_content):
        w = self.W[event['head']]

        def stop(c):
            b = base(c['deprel'])
            if b in ('punct', 'cc', 'mark') and c['head'] == w['i']:
                return True
            if c['i'] in event['marker_words']:
                return True
            if c['i'] in self.ev_of_word and c['head'] == w['i']:
                child = self.ev_of_word[c['i']]
                if child['clause'] in ('chain',):
                    return False
                if child['clause'] in ('reported', 'embedded', 'purpose') and include_content:
                    return False
                return True
            if b in ('advcl', 'parataxis') and c['head'] == w['i']:
                return True
            return False

        tokens = self.subtree(w, stop=stop)
        # an aspectual governor ("tries to reassure") is verbalised together with its chained verb
        return [t for t in tokens if base(t['deprel']) != 'punct' or t['text'] in ("'", "-")]

    def _verbalise(self, event, include_content=True):
        by_id = {e['id']: e for e in self.entities}
        tokens = self._clause_tokens(event, include_content)
        if not tokens:
            return '', []
        pieces, spans = [], [[tokens[0]['start'], tokens[-1]['end']]]
        agent_args = [a for a in event['args'] if a['role'] == 'agent']
        inherited = [a for a in agent_args if a.get('inherited')]
        if inherited and not any(a['word'] in {t['i'] for t in tokens} for a in agent_args):
            subject = ' and '.join(self._short(by_id[a['entity']]) for a in inherited if a['entity'])
            if subject:
                pieces.append(subject)
        if event['clause'] == 'absolute':
            pieces.append((pieces.pop() + ' with') if pieces else 'with')
        prev = None
        for tok in tokens:
            text = tok['text']
            rec = self.pron.get(tok['i'])
            gov = self._gov_event(tok)
            in_report = gov is not None and (gov['clause'] == 'reported' or gov.get('inherited_clause') == 'reported') and gov is not event
            if rec and rec['resolved'] and rec['confident'] and tok['deprel'] != 'nmod:poss' and tok['text'].lower() not in L.REFLEXIVE and not in_report:
                text = ' and '.join(self._short(by_id[i]) for i in rec['resolved'])
            if tok['upos'] == 'PRON' and tok['lemma'] in REL_PRON and base(tok['deprel']) in ('nsubj', 'obj') and tok['head'] == event['head']:
                continue
            glue = '' if prev is None and not pieces else (' ' if prev is None or prev['end'] != tok['start'] else '')
            pieces.append(glue + text if pieces else text)
            prev = tok
        text = ''.join(p if p.startswith(' ') or i == 0 else (' ' + p if not pieces[i - 1].endswith(' ') and i == 1 and inherited else p)
                       for i, p in enumerate(pieces))
        return ' '.join(text.split()), spans

    def _make_probes(self):
        by_id = {e['id']: e for e in self.entities}
        probes = [{'kind': 'holistic', 'text': ' '.join(self.text.split()), 'spans': [[0, len(self.text)]], 'layout': 'in', 'entities': [],
                   'event': None, 'roles': [], 'class': None, 'marker': None, 'negated': False, 'irrealis': False, 'reported': False,
                   'named': False}]
        seen = {probes[0]['text'].lower().rstrip('. ')}

        def add(kind, text, spans, **extra):
            key = text.lower().strip().rstrip('. ')
            if not key or key in seen or len(key) < 2:
                return
            seen.add(key)
            probe = {'kind': kind, 'text': text.strip(), 'spans': spans, 'layout': 'in', 'entities': [], 'event': None, 'roles': [],
                     'class': None, 'marker': None, 'negated': False, 'irrealis': False, 'reported': False, 'named': False}
            probe.update(extra)
            probes.append(probe)

        entity_roles = defaultdict(set)
        for event in self.events:
            for arg in event['args']:
                for eid in ([arg['entity']] if arg['entity'] else []):
                    role = arg['role']
                    if event['class'] == 'speech' and role == 'agent':
                        role = 'speaker'
                    if event['class'] == 'speech' and role in ('recipient', 'patient', 'goal') and by_id[eid]['kind'] in ('named', 'person', 'named_description'):
                        role = 'addressee'
                    if event['clause'] == 'reported' or event.get('inherited_clause') == 'reported':
                        role = 'mentioned'
                    entity_roles[eid].add(role)
        for e in self.entities:
            e['roles'] = sorted(entity_roles[e['id']])

        def effective(event):
            return event.get('inherited_clause') or event['clause']

        ordered = [ev for ev in self.events if effective(ev) in ('main', 'coordinated', 'embedded')]
        ordered += [ev for ev in self.events if effective(ev) in ('participial', 'subordinate', 'purpose', 'absolute')]
        buckets = {'event': [], 'context': [], 'content': [], 'participant': [], 'description': [], 'object': [], 'place': []}
        for event in ordered:
            eff = effective(event)
            if eff == 'chain':
                continue
            # the governor of a chain carries the verbalisation ("tries to reassure Leonard")
            holder = event
            text, spans = self._verbalise(holder)
            if event['clause'] == 'chain':
                continue
            chained = next((ev for ev in self.events if ev.get('aspect') and ev['parent'] == event['id'] and ev['clause'] == 'chain'), None)
            sem = chained or event
            entities = sorted({a['entity'] for a in sem['args'] + event['args'] if a['entity']})
            kind = 'speech' if sem['class'] == 'speech' else 'event'
            layout = event['layout']
            bucket = 'event' if eff in ('main', 'coordinated', 'embedded', 'participial', 'absolute') else 'context'
            extra = dict(layout=layout, entities=entities, event=sem['id'], **{'class': sem['class']}, marker=event['marker'],
                         negated=bool(sem['negated'] or event['negated']), irrealis=bool(sem['irrealis'] or event['irrealis']),
                         reported=False, clause=eff)
            if text:
                buckets[bucket].append((kind, text, spans, extra))
            if sem['class'] == 'speech':
                w = self.W[sem['head']]
                parts = [c for c in self.children(w, 'ccomp', 'xcomp') if c['i'] in self.ev_of_word]
                parts += [c for c in self.children(w, 'obl', 'nmod') if self.prep_of(c) in ('about', 'regarding', 'concerning')]
                for c in parts:
                    toks = [t for t in self.subtree(c) if base(t['deprel']) not in ('punct',) and not (t['head'] == c['i'] and base(t['deprel']) in ('mark', 'case'))]
                    ctext, cspan = self.span_text(toks)
                    if len(ctext.split()) >= 2:
                        buckets['content'].append(('content', ctext, [cspan], dict(layout=layout, entities=[], event=sem['id'], **{'class': 'speech'},
                                                                                marker=event['marker'], reported=True, clause='reported')))
        for e in self.entities:
            roles = e['roles']
            if e['kind'] == 'named':
                buckets['participant'].append(('participant', self._short(e), [e['span']], dict(entities=[e['id']], roles=roles, named=True)))
            elif e['kind'] in ('person', 'named_description'):
                desc_tokens = self._np_tokens(self.W[e['head']])
                for c in self.kids[e['head']]:
                    b = base(c['deprel'])
                    if b == 'acl' or (b == 'nmod' and c['deprel'] != 'nmod:poss'):
                        desc_tokens += [t for t in self.subtree(c) if base(t['deprel']) != 'punct']
                    if b == 'appos':
                        desc_tokens += [c]
                desc_tokens = sorted({t['i']: t for t in desc_tokens}.values(), key=lambda x: x['i'])
                text, span = self.span_text(desc_tokens)
                attire = [by_id[r['b']] for r in self.relations if r['type'] == 'wear' and r['a'] == e['id'] and by_id[r['b']]['head'] not in {t['i'] for t in desc_tokens}]
                if attire:
                    text = text + ' wearing ' + ' and '.join(a['text'] for a in attire)
                informative = e['attributes'] or len(desc_tokens) > len(self._np_tokens(self.W[e['head']])) or attire or e['kind'] == 'named_description'
                if informative or e['lemma'] not in ('someone', 'somebody', 'everyone', 'people'):
                    buckets['description'].append(('description', text, [span], dict(entities=[e['id']], roles=roles, named=e['kind'] == 'named_description')))
            elif e['kind'] in ('object', 'clothing'):
                if self.W[e['head']]['upos'] == 'PRON' or e['inside_np_of']:
                    continue
                buckets['object'].append(('object', e['text'], [e['span']], dict(entities=[e['id']], roles=roles)))
            elif e['kind'] == 'place':
                buckets['place'].append(('place', e['text'], [e['span']], dict(entities=[e['id']], roles=roles, layout='in|video')))
        order = ['event', 'participant', 'context', 'content', 'description', 'object', 'place']
        quota = {'event': 3, 'participant': 3, 'context': 2, 'content': 1, 'description': 2, 'object': 3, 'place': 1}
        for name in order:
            for item in buckets[name][:quota[name]]:
                if len(probes) - 1 >= MAX_PROBES:
                    break
                add(item[0], item[1], item[2], **item[3])
        dropped = sum(max(0, len(buckets[n]) - quota[n]) for n in order)
        for i, probe in enumerate(probes):
            probe['id'] = f'p{i}'
        self.probes = probes
        self.n_probe_candidates_dropped = dropped

    # ------------------------------------------------------------------ driver
    def _build(self):
        self._make_entities()
        self._make_events()
        self._resolve_pronouns()
        self._make_relations()
        self._make_temporal()
        for w in self.words:
            if w['lemma'] == 'or' and w['upos'] == 'CCONJ':
                self.unsupported.append({'construct': 'disjunction "or": alternatives are recorded but both branches are searched as written',
                                         'span': [w['start'], w['end']]})
            if w['text'] == '?':
                self.unsupported.append({'construct': 'interrogative query', 'span': [w['start'], w['end']]})
        self._make_probes()

    def predicates(self) -> list[str]:
        """Human-readable logical form. I = target interval; C<k> = context interval of a subordinate event."""
        out = []
        for e in self.entities:
            head = e['names'][0] if e['kind'] == 'named' and e['names'] else e['lemma']
            out.append(f'{"name" if e["kind"] == "named" else e["kind"]}:{head}({e["id"]})')
            for a in e['attributes']:
                out.append(f'{a["lemma"]}({e["id"]})' if a['type'] in ('attribute', 'modifier') else f'{a["type"]}[{a["lemma"]}]({e["id"]})')
        for r in self.relations:
            out.append(f'{r["type"]}({r["a"]}, {r["b"]}{", I" if r["type"] in ("wear", "have") else ""})')
        context_index = {}
        for ev in self.events:
            if 'is_aspect_of' in ev:
                continue
            eff = ev.get('inherited_clause') or ev['clause']
            if eff == 'reported':
                interval = 'REPORTED'
            elif ev['layout'] == 'in' or eff in ('main', 'coordinated', 'participial', 'descriptive', 'absolute', 'embedded'):
                interval = 'I'
            else:
                interval = context_index.setdefault(ev['id'], f'C{len(context_index) + 1}')
            args = ', '.join(f'{a["role"]}={a["entity"] or ("/".join(a.get("entities") or []) or "?" + (a["pronoun"] or ""))}' for a in ev['args'])
            flags = ''.join([' NOT' if ev['negated'] else '', f' [{ev["irrealis"]}]' if ev['irrealis'] else '',
                             f' [aspect:{ev["aspect"]}]' if ev['aspect'] else ''])
            comp = f' {ev["complement"]["text"]}' if ev['complement'] else ''
            out.append(f'{ev["class"]}:{ev["pred"]}{comp}({args}; {interval}){flags}')
        for t in self.temporal:
            out.append(f'{t["type"]}({t["a"]}, {t["b"]})')
        return out

    def to_dict(self) -> dict:
        return {'text': self.text, 'entities': self.entities, 'events': self.events, 'relations': self.relations, 'temporal': self.temporal,
                'ambiguities': self.ambiguities, 'unsupported': self.unsupported, 'probes': self.probes,
                'n_probe_candidates_dropped': self.n_probe_candidates_dropped, 'predicates': self.predicates()}


def build_program(ud: dict, names: dict | None = None) -> dict:
    return Program(ud, names).to_dict()


def ordinary_program(ud: dict) -> dict:
    """Control: a conventional parser read-out. Subject-verb-object triples and noun chunks taken straight from the
    dependency tree: no coreference, no subject inheritance, no relation reinterpretation, no temporal layout, no typing."""
    words = ud['words']
    kids = defaultdict(list)
    for w in words:
        kids[w['head']].append(w)
    text = ud['text']
    probes = [{'id': 'p0', 'kind': 'holistic', 'text': ' '.join(text.split()), 'spans': [[0, len(text)]], 'layout': 'in'}]
    seen = {probes[0]['text'].lower().rstrip('. ')}

    def add(kind, toks):
        toks = sorted(toks, key=lambda x: x['i'])
        phrase = ' '.join(t['text'] for t in toks)
        key = phrase.lower()
        if key and key not in seen and len(probes) - 1 < MAX_PROBES:
            seen.add(key)
            probes.append({'id': f'p{len(probes)}', 'kind': kind, 'text': phrase, 'spans': [[toks[0]['start'], toks[-1]['end']]], 'layout': 'in'})

    def chunk(w):
        return [w] + [c for c in kids[w['i']] if base(c['deprel']) in ('det', 'amod', 'compound', 'nummod', 'flat')]

    for w in words:
        if w['upos'] == 'VERB':
            subj = [c for c in kids[w['i']] if base(c['deprel']) == 'nsubj']
            obj = [c for c in kids[w['i']] if base(c['deprel']) in ('obj', 'iobj')]
            prt = [c for c in kids[w['i']] if c['deprel'] == 'compound:prt']
            toks = [w] + prt
            for s in subj:
                toks += chunk(s)
            for o in obj:
                toks += chunk(o)
            if len(toks) > 1:
                add('triple', toks)
    for w in words:
        if w['upos'] in ('NOUN', 'PROPN') and base(w['deprel']) not in ('compound', 'flat'):
            add('chunk', chunk(w))
    return {'text': text, 'probes': probes}
