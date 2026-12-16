"""Numerical cross-checks for reviewers only. Never used to construct an API request."""
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent


def fmt(x):
    text = format(round(x, 5), 'f')
    return text.rstrip('0').rstrip('.') if '.' in text else text


def signs(xs):
    return [sum(v < 0 for v in xs), xs.count(0), sum(v > 0 for v in xs)]


def summary(xs):
    return dict(n=len(xs), minus_zero_plus=signs(xs), low=fmt(min(xs)), high=fmt(max(xs)),
                mean=fmt(mean(xs)), median=fmt(median(xs)))


def checks(obj):
    industry, dates = (a['labels'] for a in obj['axes'])
    values = obj['values']
    assert len(industry) == len(values) and all(len(r) == len(dates) for r in values)
    columns = dict(zip(dates, zip(*values, strict=True), strict=True))
    if obj['kind'] == 'set':
        result = {key: summary([x for cell in col for x in cell]) for key, col in columns.items()}
        for fn in (mean, median):
            pairs = [(fn(a), fn(b)) for a, b in values]
            result[fn.__name__ + '_by_industry'] = dict(
                minus_zero_plus_per_week=[signs(col) for col in zip(*pairs, strict=True)],
                down_equal_up=signs([b - a for a, b in pairs]),
                first_then_second={name: [fmt(a), fmt(b)] for name, (a, b) in zip(industry, pairs, strict=True)})
        return result
    result = {key: summary(col) for key, col in columns.items()}
    if dates[0].startswith('['):
        grouped = {}
        for key, col in columns.items():
            date, field = json.loads(key)
            grouped.setdefault(date, {})[field] = col
        totals = Counter()
        for date, fields in grouped.items():
            pairs = list(zip(fields['F'], fields['G'], strict=True))
            metrics = dict(both_negative=sum(max(f, g) < 0 for f, g in pairs),
                           both_positive=sum(min(f, g) > 0 for f, g in pairs),
                           opposite_sign=sum(f * g < 0 for f, g in pairs),
                           has_zero=sum(f * g == 0 for f, g in pairs),
                           F_less=sum(f < g for f, g in pairs), equal=sum(f == g for f, g in pairs),
                           F_greater=sum(f > g for f, g in pairs))
            totals.update(metrics)
            result[date] = metrics
        result['all_pairs'] = dict(totals, same_nonzero=totals['both_negative'] + totals['both_positive'])
    return result


def tables():
    plan = json.loads((HERE / 'protocol.json').read_bytes())
    src = json.loads(Path(plan['source']).read_bytes())
    keep = {(v['scene'], v['world']) for v in plan['bindings']}
    panels = {}
    for line in (Path(src['source']) / 'test.objects.jsonl').read_bytes().splitlines():
        rec = json.loads(line, parse_float=Decimal, parse_int=Decimal)
        key = rec['scene'], rec['world']
        if key in keep:
            panels[key] = rec['obj']
    assert set(panels) == keep
    return panels


def inventory():
    panels = tables()
    report = {}
    for scene, world in panels:
        if scene.startswith('permuted-') or world != 'original':
            continue
        flat = []
        for which in ('original', 'changed'):
            obj, other = (panels[p + scene, which] for p in ('', 'permuted-'))
            assert obj['axes'][1] == other['axes'][1] and obj['field'] == other['field']
            by_name = lambda v: dict(zip(v['axes'][0]['labels'], v['values'], strict=True))
            assert by_name(obj) == by_name(other)
            # For a multiset only order statistics have a common ordering across assignments.
            flat.append([x for row in obj['values'] for c in row for x in (sorted(c) if isinstance(c, list) else [c])])
        pairs = list(zip(*flat, strict=True))
        sign = lambda x: (x > 0) - (x < 0)
        report[scene] = dict(positions=len(pairs), changed=sum(a != b for a, b in pairs),
                             sign_changed=sum(sign(a) != sign(b) for a, b in pairs))
    return report


if __name__ == '__main__':
    print(json.dumps(dict(interventions=inventory(), checks={s + '/' + w: checks(v)
                    for (s, w), v in tables().items() if not s.startswith('permuted-')}), indent=2))
