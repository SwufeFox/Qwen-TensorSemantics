"""Join blind direction extraction to independent evidence checks for natural continuations."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys


def score(directory):
    def read(file):
        return json.loads((directory / file).read_bytes())

    keys, packets, ratings = read('key.json'), read('packets.json'), read('ratings.json')
    assert keys.keys() == packets.keys() == ratings.keys()
    records = {x['uid']: x for x in map(json.loads, (directory / 'delivered.jsonl').read_bytes().splitlines())}
    results = defaultdict(dict)
    for tag, key in keys.items():
        packet = packets[tag]
        mode = key['kind']
        assert (mode == 'verify') == ('table' in packet)
        assert key['index'].keys() == packet['answers'].keys() == ratings[tag].keys()
        for label, uids in key['index'].items():
            item = ratings[tag][label]
            for uid in uids:
                x = records[uid]
                assert packet['answers'][label] == x['completion'] and mode not in results[uid]
                if mode == 'verify':
                    assert (x['scene'], x['world']) == (key['scene'], key['world'])
                else:
                    assert (item['direction'] == 'indeterminate') == (item['mode'] == 'none')
                results[uid][mode] = item
    assert set(records) == set(results)
    counts = defaultdict(Counter)
    by_arm = defaultdict(dict)
    rows = []
    for uid, x in records.items():
        answer, truth = results[uid]['extract'], results[uid]['verify']
        natural = x['stop'] == 'eos'
        valid = natural and answer['direction'] == x['correct']
        faithful = valid and not any(truth[k] for k in ('false_quote', 'false_scope_or_relation', 'unsupported_inference'))
        measures = dict(natural=natural, explicit=answer['mode'] == 'explicit', implied=answer['mode'] == 'implied',
                        indeterminate=answer['mode'] == 'none', direct_correct=valid and answer['mode'] == 'explicit',
                        inferred_correct=valid and answer['mode'] == 'implied', direction_correct=valid, faithful=faithful,
                        fully_supported=faithful and truth['factual_evidence_for_both'], **{k: v for k, v in truth.items()
                                                                                         if k != 'explanation'})
        counts[x['arm']].update(measures)
        counts[x['arm']]['n'] += 1
        index = x['scene'], x['world'], x['task']
        assert index not in by_arm[x['arm']]
        by_arm[x['arm']][index] = measures
        rows.append(dict(uid=uid, arm=x['arm'], scene=x['scene'], world=x['world'], task=x['task'],
                         actual=answer['direction'], gold=x['correct'], **measures))
    paired = {}
    for arm, obs in by_arm.items():
        windows = sorted({s for s, _, _ in obs})
        assert len(obs) == 4 * len(windows)
        paired[arm] = {}
        for field in ('direct_correct', 'direction_correct', 'faithful', 'fully_supported'):
            by_scene = {}
            for scene in windows:
                grid = [[obs[scene, world, task][field] for world in ('original', 'changed')]
                        for task in ('forward', 'reverse')]
                by_scene[scene] = dict(correct=sum(map(sum, grid)), both_data=sum(map(all, grid)),
                                       both_subjects=sum(map(all, zip(*grid))), all_four=all(map(all, grid)))
            paired[arm][field] = dict(windows=by_scene, **{k: sum(x[k] for x in by_scene.values())
                                                         for k in ('correct', 'both_data', 'both_subjects', 'all_four')})
    return dict(totals=counts, paired=paired, readings=rows)


if __name__ == '__main__':
    folder = Path(__file__).resolve().parents[2] / 'review' / ('interior' if '--interior' in sys.argv else 'prefix')
    print(json.dumps(score(folder), indent=2, allow_nan=False))
