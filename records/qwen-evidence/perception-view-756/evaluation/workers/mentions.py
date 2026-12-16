"""Trace names mentioned in the native answers back to their full labeled trajectories."""
from collections import Counter
import json
from pathlib import Path
import re
import sys


def read_rows(path):
    return map(json.loads, path.read_bytes().splitlines())


def score(root):
    panel = json.loads((root / 'panel/enrollment.json').read_bytes())
    objects = {(r['scene'], r['world']): r['obj'] for r in read_rows(root / 'panel/test.objects.jsonl')}
    answers = {(r['arm'], r['scene'], r['world']): r for r in read_rows(root / 'review/delivered.jsonl')}
    arms = sorted({k[0] for k in answers})
    readings = []
    summary = {}
    for arm in arms:
        counts = Counter()
        for scene in panel['nominal_reorders']:
            original = objects[scene, 'original']
            source = dict(zip(original['axes'][0]['labels'], original['values'], strict=True))
            assert len({json.dumps(v) for v in source.values()}) == len(source)
            donor = panel['windows'][scene]['trajectory_donor']
            pattern = r'(?<!\w)(?:' + '|'.join(map(re.escape, source)) + r')(?!\w)'
            tracks = []
            ids = []
            for view in (scene, 'permuted-' + scene):
                for world in ('original', 'changed'):
                    obj = objects[view, world]
                    reply = answers[arm, view, world]
                    labels = obj['axes'][0]['labels']
                    mapping = {k: k for k in labels} if world == 'original' else donor
                    assert set(labels) == set(mapping) == set(source)
                    assert obj['values'] == [source[mapping[k]] for k in labels]
                    mentions = set(re.findall(pattern, reply['response']))
                    counts['with_names'] += bool(mentions)
                    counts['reports'] += 1
                    tracks.append(dict(label=mentions, position={labels.index(k) for k in mentions},
                                       trajectory={mapping[k] for k in mentions}))
                    ids.append(reply['uid'])
            overlap = []
            for test, subset in [('order', (0, 2)), ('order', (1, 3)), ('values', (0, 1)),
                                 ('values', (2, 3)), ('four', (0, 1, 2, 3))]:
                common = {k: sorted(set.intersection(*(tracks[i][k] for i in subset))) for k in tracks[0]}
                for k, values in common.items():
                    counts[test + '_' + k] += bool(values)
                counts[test + '_n'] += 1
                overlap.append(dict(test=test, indices=subset, common=common))
            readings.append(dict(arm=arm, scene=scene, ids=ids, overlap=overlap,
                                 tracks=[{k: sorted(v) for k, v in t.items()} for t in tracks]))
        summary[arm] = counts
    return dict(summary=summary, records=readings)


if __name__ == '__main__':
    print(json.dumps(score(Path(sys.argv[1])), indent=2))
