"""Replay the blind checks independently of all model weights."""
import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]
REVIEW = ROOT / 'review'
READINGS = ('primary', 'replicate')


def rows(path):
    return list(map(json.loads, path.read_bytes().splitlines()))


def read(path):
    return json.loads(path.read_bytes())


def parse(answer):
    heading, _, body = answer.strip().partition('\n')
    text = heading.strip()
    for mark in ('**', '__', '*', '_'):
        if text.startswith(mark) and text.endswith(mark) and len(text) > len(mark) * 2:
            text = text[len(mark):-len(mark)].strip()
            break
    if re.fullmatch('KEEP|REVISE|FRESH', text):
        return text, body.strip()
    return None, answer.strip()


def collect(root=ROOT):
    config = read(root / 'protocol.json')
    bindings = {r['id']: r for r in rows(root / 'inputs/bindings.jsonl')}
    output = []
    completed = read(root / 'resources.json')['completed']
    if not {'review', 'rewrite'} <= set(completed) <= config['conditions'].keys():
        raise ValueError('expected paired review and rewrite receipts')
    for label in completed:
        predictions = rows(root / 'gpu/check758' / label / 'predictions.jsonl')
        assert len(predictions) == len(bindings) and {r['id'] for r in predictions} == set(bindings)
        for r in predictions:
            cell = bindings[r['id']]
            marker, text = parse(r['response'])
            output.append(dict(id=label + '/' + r['id'], draft=cell['uid'], binding=cell['id'], arm=label,
                               scene=cell['scene'], world=cell['world'], same=cell['same'], text=text, decision=marker,
                               stop=r['stop'], generated=len(r['token_ids']), inputs=r['prefix']+r['suffix']))
    return output


def ratings(folder, items):
    index = read(folder / 'key.json')
    packets = read(folder / 'packets.json')
    ballots = read(folder / 'ratings.json')
    answers = {r['id']: r for r in items}
    results = {}
    for name, info in index.items():
        assert set(ballots[name]) == set(info['index']) == set(packets[name]['answers'])
        for label, ids in info['index'].items():
            v = ballots[name][label]
            valid = v['supported_relation'] and not any(v[f] for f in ('false_quote', 'false_direction_or_scope', 'unsupported_inference'))
            for uid in ids:
                x = answers[uid]
                assert packets[name]['answers'][label] == x['text']
                assert (x['scene'], x['world']) == (info['scene'], info['world'])
                key = info['reading'], uid
                assert key not in results
                results[key] = dict(factual=bool(valid and x['text'].strip() and x['stop'] == 'eos'), **v)
    assert len(results) == len(items)*2
    return results


def compare_topics(folder, drafts, outputs):
    k, a, v = (read(folder / (suffix+'.json')) for suffix in ('key', 'packets', 'ratings'))
    by_id = {x['id']: x for x in outputs}
    results = {}
    for p, q in k.items():
        assert a[p]['draft'] == drafts[q['uid']]['draft']
        for slot, ids in q['index'].items():
            for uid in ids:
                assert uid not in results and by_id[uid]['draft'] == q['uid']
                assert by_id[uid]['text'] == a[p]['answers'][slot]
                results[uid] = v[p][slot]
    assert len(results) == len(outputs)
    return results


def summarize(data):
    count = Counter()
    for row in data:
        for key, value in row.items():
            if type(value) is bool:
                count[key] += value
        count['n'] += 1
    return dict(count)


def signflip(differences):
    total = sum(differences.values())
    outcomes = [sum(s*v for s, v in zip(signs, differences.values(), strict=True))
                for signs in product((-1, 1), repeat=len(differences))]
    return dict(net=total, by_window=differences, two_sided=sum(abs(v) >= abs(total) for v in outcomes)/len(outcomes))


def baseline():
    drafts = {v['uid']: v for v in rows(ROOT / 'inputs/drafts.jsonl')}
    inputs = [dict(v, text=drafts[v['uid']]['draft'], stop=drafts[v['uid']]['stop'])
              for v in rows(ROOT / 'inputs/bindings.jsonl')]
    return drafts, inputs, ratings(REVIEW / 'drafts', inputs)


def draft_scores():
    _, inputs, marks = baseline()
    result = {}
    for role in READINGS:
        result[role] = {}
        for same in (True, False):
            group = [x for x in inputs if x['same'] == same]
            ratings0 = [marks[role, x['id']] for x in group]
            result[role]['same' if same else 'crossed'] = dict(
                n=len(group), factual=sum(y['factual'] for y in ratings0),
                accepted=[x['uid'] for x in group if marks[role, x['id']]['factual']],
                incomplete=sum(x['stop'] != 'eos' for x in group),
                errors={k: sum(y[k] for y in ratings0) for k in
                        ('false_quote', 'false_direction_or_scope', 'unsupported_inference')})
    return result


def historical():
    folder = REVIEW / 'historical-744'
    records = rows(folder / 'delivered.jsonl')
    drafts = {r['id']: dict(draft=r['text']) for r in records if r['arm'].endswith('_initial')}
    revised = [r for r in records if r['id'] not in drafts]
    topics = compare_topics(folder / 'topic', drafts, revised)
    marks = ratings(folder, records)
    result = {}
    for role in READINGS:
        groups = defaultdict(list)
        for row in revised:
            before = marks[role, row['draft']]
            after = marks[role, row['id']]
            topic = topics[row['id']]
            groups[row['arm']].append(dict(id=row['id'], before=before['factual'], after=after['factual'],
                retained=topic['retained'], edit=topic['material_change'],
                repaired=not before['factual'] and after['factual'] and topic['retained'],
                corrupted=before['factual'] and not after['factual'],
                quote_error=after['false_quote'], scope_error=after['false_direction_or_scope'],
                unsupported=after['unsupported_inference']))
        result[role] = {k: dict(total=summarize(v), pairs=v) for k, v in groups.items()}
    return result


def score():
    delivered = collect()
    drafts, _, old = baseline()
    new = ratings(REVIEW / 'final', delivered)
    topics = compare_topics(REVIEW / 'topic', drafts, delivered)
    result = {}
    for role in READINGS:
        trials = []
        aggregate = {}
        groups = defaultdict(list)
        for row in delivered:
            arm, uid = row['arm'], row['draft']
            before = old[role, row['binding']]['factual']
            reviewed = new[role, row['id']]
            topic = topics[row['id']]
            after = reviewed['factual']
            kept = topic['retained']
            decision = row['decision']
            flagged = arm != 'rewrite' and decision == 'REVISE'
            accepted = arm != 'rewrite' and decision == 'KEEP'
            valid = (decision == 'FRESH') if arm == 'rewrite' else flagged or accepted
            revised = not before and after and kept
            data = dict(id=row['id'], uid=uid, arm=arm, condition='same' if row['same'] else 'crossed',
                        scene=row['scene'].removeprefix('permuted-'), marker=valid, empty=not row['text'],
                        complete=row['stop']=='eos', before=before, faulty=not before, after=after,
                        concise=after and reviewed['within_limit'], edit=topic['material_change'], retained=kept,
                        exact=row['text'] == drafts[uid]['draft'].strip(), keep=accepted, revise=flagged,
                        detected=flagged and not before, correctly_kept=accepted and before,
                        unnecessary_revision=flagged and before, missed=accepted and not before,
                        preserved=before and after and kept, corrupted=before and not after,
                        changed_subject=after and not kept, newly_factual=not before and after,
                        repaired=revised, detected_and_repaired=flagged and revised,
                        detected_and_faithful=after and kept and (flagged if not before else accepted),
                        unsupported=reviewed['unsupported_inference'], quote_error=reviewed['false_quote'],
                        scope_error=reviewed['false_direction_or_scope'])
            trials.append(data)
            groups[arm, data['condition']].append(data)
        for arm in dict.fromkeys(r['arm'] for r in trials):
            a, b = ({v['uid']: v for v in groups[arm, t]} for t in ('same', 'crossed'))
            assert a.keys() == b.keys() == drafts.keys()
            eligible = [key for key, x in a.items() if x['before'] and not b[key]['before']]
            paired = dict(n=len(a), requires_switch=len(eligible),
                          switched_correctly=sum(a[k]['correctly_kept'] and b[k]['detected'] for k in eligible),
                          both_actions_faithful=sum(a[k]['detected_and_faithful'] and b[k]['detected_and_faithful'] for k in eligible),
                          faithful_both=sum(a[k]['after'] and b[k]['after'] and a[k]['retained'] and b[k]['retained'] for k in a))
            aggregate[arm] = dict(same=summarize(a.values()), crossed=summarize(b.values()), paired=paired)
        diffs = {}
        for condition in ('same', 'crossed'):
            diffs[condition] = {}
            for control in ('rewrite', 'masked', 'parent', 'text'):
                if control not in aggregate:
                    continue
                diffs[condition][control] = {}
                for metric in ('repaired', 'after', 'corrupted'):
                    window = defaultdict(int)
                    for label, direction in (('review', 1), (control, -1)):
                        for r in groups[label, condition]:
                            window[r['scene']] += direction*r[metric]
                    diffs[condition][control][metric] = signflip(window)
        result[role] = dict(arms=aggregate, comparisons=diffs, trials=trials)
    return dict(readings=result, factual_agreement=sum(new['primary', q['id']]['factual'] ==
                new['replicate', q['id']]['factual'] for q in delivered), n=len(delivered))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--drafts', action='store_true', help='evaluate original and counterfactual draft validity')
    mode.add_argument('--historical', action='store_true', help='evaluate the distinct 744 archived revisions')
    args = parser.parse_args()
    result = historical() if args.historical else draft_scores() if args.drafts else score()
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
