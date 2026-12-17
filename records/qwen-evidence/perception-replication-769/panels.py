"""No window search. Take the next 20 observations and repeat the 762 intervention."""
from collections import Counter
import csv
from datetime import datetime
from hashlib import sha256
from itertools import pairwise
import json
from pathlib import Path
import runpy
from statistics import correlation, mean
from itertools import combinations

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'perception-interior-762'
source = runpy.run_path(str(SOURCE / 'panels.py'))
structure = runpy.run_path(str(SOURCE / 'structure.py'))


def build():
    cfg = json.loads((ROOT / 'protocol.json').read_bytes())
    assert all(sha256(Path(p).read_bytes()).hexdigest() == h for p, h in cfg['sha256'].items())
    obj = source['treasury']('real', SOURCE / 'data/real.csv')
    with (SOURCE / 'data/real.csv').open(encoding='utf-8-sig', newline='') as f:
        reader = csv.reader(f)
        assert next(reader)[1:] == obj['axes'][0]['labels']
        rows = sorted((datetime.strptime(day, '%m/%d/%Y').date().isoformat(), list(map(source['cell'], v)))
                      for day, *v in reader)
    start, end = cfg['indices']
    assert [d for d, _ in rows[:start]] == obj['axes'][1]['labels']
    dates, cols = zip(*rows[start:end], strict=True)
    assert len(set(dates)) == 20 and dates[0] > rows[start-1][0]
    obj['axes'][1]['labels'] = list(dates)
    obj['values'] = list(map(list, zip(*cols, strict=True)))
    altered = [source['permute']('real', i, v)[0] for i, v in enumerate(obj['values'])]
    return dict(original=obj, interior=dict(obj, values=altered))


def audit(tables):
    facts = {}
    for world, obj in tables.items():
        profile = structure['rate_summary'](obj, True)
        data = obj['values']
        movements = [[b-a for a, b in pairwise(row)] for row in data]
        sequences = Counter(tuple(sum(y < x for y in col) for x in col) for col in zip(*data, strict=True))
        facts[world] = dict(synchrony=mean(correlation(x,y) for x,y in combinations(movements, 2)),
                            smoothness=profile['mean_adjacent_time_step'], rank_stability=profile['full_trough_order'],
                            modal_days=max(sequences.values()), trough=profile['days_at_low'],
                            above_5y_10y=sum(x > y for x, y in zip(data[0], data[2], strict=True)),
                            per_maturity_abs_change=[mean(map(abs, row)) for row in movements], profile=profile)
    a, b = facts['original'], facts['interior']
    def favored(key):
        x, y = a[key], b[key]
        if x == y:
            return None
        return 'original' if (x > y) != (key == 'smoothness') else 'interior'
    key = {k: favored(k) for k in ('synchrony', 'smoothness', 'rank_stability', 'trough', 'modal_days')}
    if key['modal_days'] not in (None, key['rank_stability']):
        key['rank_stability'] = None
    x, y = (v['profile']['all_column_values'] for v in (a, b))
    return dict(facts=facts, stronger=key, unchanged=[d for d in x if x[d] == y[d]],
                changed=sum(va != vb for d in x for va, vb in zip(x[d], y[d], strict=True)),
                common_permutation=sorted(x.values()) == sorted(y.values()))


if __name__ == '__main__':
    print(json.dumps(audit(build()), indent=2, ensure_ascii=False, allow_nan=False))
