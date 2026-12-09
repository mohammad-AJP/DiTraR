"""Parser behaviour on hand-written minimal pairs.

Provenance: sentences and expected properties were authored for this study. They are diagnostics of intended behaviour,
NOT independent human gold annotation, and passing them is not a parser accuracy estimate.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from s2.data import probe_tensors  # noqa: E402
from s2.parser.semantics import build_program, ordinary_program  # noqa: E402

FIXTURE = json.load(open(Path(__file__).parent / 'fixtures' / 'ud_examples.json'))['parses']
UD = {p['text']: p for p in FIXTURE}


def prog(text):
    return build_program(UD[text])


def entity(program, lemma):
    return next(e for e in program['entities'] if e['lemma'] == lemma or lemma in e['names'])


def event(program, lemma):
    return next(e for e in program['events'] if e['lemma'] == lemma)


def role(ev, name):
    return [a['entity'] for a in ev['args'] if a['role'] == name]


def test_user_example_black_suit():
    p = prog('A man standing in a black suit.')
    man, suit = entity(p, 'man'), entity(p, 'suit')
    assert [a['lemma'] for a in suit['attributes']] == ['black']
    assert man['attributes'] == []
    assert any(r['type'] == 'wear' and r['a'] == man['id'] and r['b'] == suit['id'] for r in p['relations'])
    stand = event(p, 'stand')
    assert stand['class'] == 'state' and role(stand, 'agent') == [man['id']]
    assert not role(stand, 'location'), 'a suit is worn, not a location'
    assert any(a['type'] == 'attachment' for a in p['ambiguities']), 'the rejected reading must stay visible'


def test_attribute_ownership_minimal_pair():
    a = prog('A man in a black suit talks to a woman.')
    b = prog('A black man in a suit talks to a woman.')
    assert [x['lemma'] for x in entity(a, 'suit')['attributes']] == ['black'] and entity(a, 'man')['attributes'] == []
    assert [x['lemma'] for x in entity(b, 'man')['attributes']] == ['black'] and entity(b, 'suit')['attributes'] == []
    assert {p['text'] for p in a['probes']} != {p['text'] for p in b['probes']}


def test_user_example_transition_and_order():
    p = prog('A man stands up after closing a door.')
    up, close = event(p, 'stand'), event(p, 'close')
    assert up['pred'] == 'stand_up' and up['class'] == 'transition' and up['clause'] == 'main'
    assert close['clause'] == 'subordinate' and close['layout'] == 'pre'
    assert {'type': 'before', 'a': close['id'], 'b': up['id']}.items() <= next(t for t in p['temporal'] if t['type'] == 'before').items()
    assert role(close, 'agent') == role(up, 'agent'), 'subject of the participial clause is inherited, not invented'
    assert len(p['events']) == 2, 'no extra actions'


def test_role_reversal():
    a, b = prog('Sheldon hands Penny a cup.'), prog('Penny hands Sheldon a cup.')
    ea, eb = event(a, 'hand'), event(b, 'hand')
    assert role(ea, 'agent') == [entity(a, 'sheldon')['id']] and role(ea, 'recipient') == [entity(a, 'penny')['id']]
    assert role(eb, 'agent') == [entity(b, 'penny')['id']] and role(eb, 'recipient') == [entity(b, 'sheldon')['id']]
    c = prog('Sheldon is handed a cup by Penny.')
    ec = event(c, 'hand')
    assert role(ec, 'agent') == [entity(c, 'penny')['id']] and role(ec, 'recipient') == [entity(c, 'sheldon')['id']]


def test_temporal_order_reversal():
    after = prog('Raj stands up and walks away after Sheldon insults him.')
    before = prog('Raj stands up and walks away before Sheldon insults him.')
    ia, ib = event(after, 'insult'), event(before, 'insult')
    assert ia['layout'] == 'pre' and ib['layout'] == 'post'
    assert any(t['type'] == 'before' and t['a'] == ia['id'] for t in after['temporal'])
    assert any(t['type'] == 'after' and t['a'] == ib['id'] for t in before['temporal'])
    assert event(after, 'walk')['layout'] == 'in' and event(after, 'stand')['layout'] == 'in'


def test_then_order_is_recorded_not_collapsed():
    a = prog('Monica closes the door and then sits on the couch.')
    b = prog('Monica sits on the couch and then closes the door.')
    ta = next(t for t in a['temporal'] if t['type'] == 'then')
    tb = next(t for t in b['temporal'] if t['type'] == 'then')
    assert ta['a'] == event(a, 'close')['id'] and ta['b'] == event(a, 'sit')['id']
    assert tb['a'] == event(b, 'sit')['id'] and tb['b'] == event(b, 'close')['id']


def test_state_versus_transition():
    assert event(prog('House sits down at his desk.'), 'sit')['class'] == 'transition'
    assert event(prog('House is sitting at his desk.'), 'sit')['class'] == 'state'
    assert event(prog('House sits at his desk.'), 'sit')['class'] == 'state|transition', 'bare posture verb stays explicitly undecided'


def test_negation_is_not_searched_as_positive_evidence():
    neg, pos = prog('Penny does not take the money from Sheldon.'), prog('Penny takes the money from Sheldon.')
    assert event(neg, 'take')['negated'] and not event(pos, 'take')['negated']
    p = prog('Leonard leaves without closing the door.')
    close = event(p, 'close')
    assert close['negated'] and not event(p, 'leave')['negated']
    probe = next(x for x in p['probes'] if x.get('event') == close['id'])
    _, mask, _, _ = probe_tensors(probe, use_parser_priors=True)
    assert mask.sum() == 0, 'a negated assertion must have every evidence channel closed'
    fail = prog('Chandler tries to open the door but fails to turn the key.')
    assert event(fail, 'turn')['negated'] and not event(fail, 'open')['negated'] and event(fail, 'open')['aspect'] == 'try'


def test_pronoun_ambiguity_is_explicit():
    p = prog('Sheldon tells Leonard he is wrong.')
    amb = [a for a in p['ambiguities'] if a['type'] == 'pronoun']
    assert len(amb) == 1 and len(amb[0]['candidates']) == 2
    content = next(x for x in p['probes'] if x['kind'] == 'content')
    assert 'he' in content['text'].split(), 'an unresolved pronoun is left as written in the probe'


def test_pronoun_resolved_by_constraints():
    p = prog('Raj stands up and walks away after Sheldon insults him.')
    insult = event(p, 'insult')
    assert role(insult, 'patient') == [entity(p, 'raj')['id']], 'object pronoun cannot be the subject of its own clause'
    assert any(x['text'] == 'Sheldon insults Raj' for x in p['probes'])
    q = prog('House tells Cameron he just came in because Cuddy would be in trouble without him.')
    assert role(event(q, 'come'), 'agent') == [entity(q, 'house')['id']], 'gender prior removes the female antecedent'
    assert not [a for a in q['ambiguities'] if a['type'] == 'pronoun']


def test_reported_speech_is_not_a_visual_event():
    p = prog('Sheldon says he bought a train.')
    buy = event(p, 'buy')
    assert buy['clause'] == 'reported'
    content = next(x for x in p['probes'] if x['kind'] == 'content')
    _, mask, prior, _ = probe_tensors(content, use_parser_priors=True)
    assert mask[0] == 0 and mask[1] == 1, 'reported content: visual channel closed, speech channel open'
    assert not any(x['kind'] == 'event' and x.get('event') == buy['id'] for x in p['probes'])


def test_names_survive_the_dependency_parser():
    p = prog('Thirteen hands Foreman a file while Chase watches.')
    hand = event(p, 'hand')
    assert role(hand, 'agent') == [entity(p, 'thirteen')['id']] and role(hand, 'recipient') == [entity(p, 'foreman')['id']]
    assert role(event(p, 'watch'), 'agent') == [entity(p, 'chase')['id']]
    q = prog('Dr. House rides the elevator leaving Dr. Wilson behind.')
    assert [e['kind'] for e in q['entities'] if e['names']] == ['named', 'named']
    assert not any(e['lemma'].startswith('dr') for e in q['entities']), 'a title is part of a name, not an object'


def test_until_and_counts_and_groups():
    p = prog('Joey waits until Chandler leaves the room.')
    assert event(p, 'leave')['layout'] == 'post' and any(t['type'] == 'ends_at' for t in p['temporal'])
    q = prog('Two men in white coats walk past a woman holding a red folder.')
    men = entity(q, 'man')
    assert any(a['type'] == 'count' and a['lemma'] == 'two' for a in men['attributes'])
    assert [a['lemma'] for a in entity(q, 'folder')['attributes']] == ['red']
    assert role(event(q, 'hold'), 'agent') == [entity(q, 'woman')['id']], 'participle attaches to the noun it modifies'
    r = prog('Ross and Rachel hug while they are in the kitchen.')
    assert sorted(role(event(r, 'hug'), 'agent')) == sorted([entity(r, 'ross')['id'], entity(r, 'rachel')['id']])


@pytest.mark.parametrize('ud', FIXTURE, ids=lambda u: u['text'][:40])
def test_provenance_and_no_hallucination(ud):
    p = build_program(ud)
    text = ud['text']
    predicates = sum(1 for w in ud['words'] if w['upos'] == 'VERB' or any(c['head'] == w['i'] and c['deprel'] == 'cop' for c in ud['words'])
                     or (w['deprel'].startswith('advcl') and w['upos'] != 'VERB'))
    assert len(p['events']) <= predicates, 'every event needs a predicate in the query'
    for e in p['entities']:
        assert 0 <= e['span'][0] < e['span'][1] <= len(text)
        assert text[e['span'][0]:e['span'][1]].strip(), 'entity span must point at query text'
    for ev in p['events']:
        assert text[ev['span'][0]:ev['span'][1]] == ud['words'][ev['head'] - 1]['text']
    assert p['probes'][0]['kind'] == 'holistic' and p['probes'][0]['text'] == ' '.join(text.split())
    for probe in p['probes']:
        for start, end in probe['spans']:
            assert 0 <= start < end <= len(text)
    control = ordinary_program(ud)
    assert control['probes'][0]['kind'] == 'holistic'
    assert all(x['kind'] in ('holistic', 'triple', 'chunk') for x in control['probes'])
