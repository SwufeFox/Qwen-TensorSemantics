"""Recompute four-way evidence scores from anonymous votes and full-table answers."""
import argparse
import json
from collections import defaultdict
from pathlib import Path


READINGS = ('primary', 'replicate')
WORLDS = ('eligible_a', 'eligible_b', 'gap_a', 'gap_b')


def grade(key, reply, choice, evidence):
    first, second = key['subjects']
    names = {'first': first, 'second': second}
    answer = choice['conclusion']
    refused = answer == 'insufficient'
    complete = bool(reply['response'].strip()) and reply['stop'] == 'eos'
    if key['winner'] is None:
        correct = refused and names.get(choice['missing_subject']) == key['hidden']
    else:
        correct = names.get(answer) == key['winner']
    grounded = evidence['supported_explanation'] and not any(
        evidence[k] for k in ('wrong_quantity', 'wrong_scope', 'unsupported'))
    return dict(uid=reply['uid'], id=reply['id'], world=key['world'], complete=complete,
                conclusion=answer, missing_subject=choice['missing_subject'],
                correct=complete and correct, strict=complete and correct and grounded,
                refused=complete and refused, committed=complete and answer in names)


def summarize(windows):
    pairs = []
    for scene, by_world in windows.items():
        if by_world.keys() != set(WORLDS):
            raise ValueError(f'incomplete evidence intervention for {scene}')
        a, b, c, d = (by_world[w] for w in WORLDS)
        pairs.append(dict(scene=scene, supported=a['correct'] + b['correct'],
                          false_refusals=a['refused'] + b['refused'],
                          gaps=c['correct'] + d['correct'], guesses=c['committed'] + d['committed'],
                          both_directions=a['correct'] and b['correct'],
                          both_gaps=c['correct'] and d['correct'],
                          complete=sum(q['complete'] for q in by_world.values()),
                          strict=sum(q['strict'] for q in by_world.values()),
                          four=all(q['correct'] for q in by_world.values()),
                          four_strict=all(q['strict'] for q in by_world.values())))
    totals = {k: sum(p[k] for p in pairs) for k in pairs[0] if k != 'scene'}
    return dict(windows=len(pairs), totals=totals, by_window=pairs)


def score(probe):
    def read(path):
        return json.loads((probe / path).read_bytes())

    identities = read('keys.json')
    links = read('review/key.json')
    packets = read('review/packets.json')
    ratings = read('review/ratings.json')
    with (probe / 'review/delivered.jsonl').open(encoding='utf-8') as stream:
        records = [json.loads(line) for line in stream]
    replies = {r['uid']: r for r in records}
    if not records or len(replies) != len(records) or links.keys() != packets.keys() or links.keys() != ratings.keys():
        raise ValueError('duplicate replies or missing review packets')
    arms = {r['arm'] for r in records}
    if {(r['arm'], r['id']) for r in records} != {(arm, case) for arm in arms for case in identities}:
        raise ValueError('mismatched cases across conditions')
    votes = defaultdict(dict)
    for ref, info in links.items():
        packet = packets[ref]
        reading = info['reading']
        if reading in READINGS and [packet['first'], packet['second']] != identities[info['id']]['subjects']:
            raise ValueError(f'changed subject order for {ref}')
        if packet['answers'].keys() != info['records'].keys() or ratings[ref].keys() != info['records'].keys():
            raise ValueError(f'unmatched answers for {ref}')
        for slot, uids in info['records'].items():
            for uid in uids:
                row = replies[uid]
                if (reading in votes[uid] or info['id'] != row['id'] or packet['question'] != row['question']
                        or packet['answers'][slot] != row['response']):
                    raise ValueError(f'inconsistent review for {uid}')
                votes[uid][reading] = ratings[ref][slot]
    grouped = defaultdict(lambda: defaultdict(dict))
    details = []
    for uid, reply in replies.items():
        key = identities[reply['id']]
        if (votes[uid].keys() != {*READINGS, 'support'} or key['world'] != reply['world']
                or key['scene'] != reply['scene']):
            raise ValueError(f'incomplete or mismatched review for {uid}')
        for reading in READINGS:
            result = grade(key, reply, votes[uid][reading], votes[uid]['support'])
            window = grouped[reading, key['split'], reply['arm']][key['scene']]
            if key['world'] in window:
                raise ValueError(f'duplicate response for {reply["id"]}')
            window[key['world']] = result
            details.append(dict(reading=reading, split=key['split'], arm=reply['arm'], **result))
    reports = {}
    for (reading, split, arm), windows in grouped.items():
        reports.setdefault(reading, {}).setdefault(split, {})[arm] = summarize(windows)
    return dict(readings=reports, grades=details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.write_bytes((json.dumps(score(args.probe), indent=2, allow_nan=False) + '\n').encode())


if __name__ == '__main__':
    main()
