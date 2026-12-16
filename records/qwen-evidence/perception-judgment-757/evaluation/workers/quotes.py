"""Supplemental check of leading scalar or range claims. Never used to alter a generation."""
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
import re
import sys


NUM = r'[+\-−]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)'
INTERVAL = re.compile(rf'^\[\s*({NUM})\s*,\s*({NUM})\s*\]')
SCALAR = re.compile(rf'^({NUM})(?=\s|%|,|$|\.(?:\s|$))')


def scalar(value):
    return Decimal(str(value).replace('−', '-'))


def exact_statistic(obj, row, members, prompt):
    if 'range of daily returns' in prompt:
        return max(members) - min(members)
    if 'first weekly collection' in prompt:
        return max(map(scalar, row[0]))
    if 'average daily return' in prompt:
        return sum(members) / len(members)
    if 'best daily return' in prompt:
        return max(members)
    descriptions, _ = json.JSONDecoder().raw_decode(obj['field'].split('Field definitions: ')[1])
    eq, = (key for key, text in descriptions.items() if 'equally' in text)
    cap, = (key for key, text in descriptions.items() if 'market capitalization' in text)
    columns = [json.loads(c) for c in obj['axes'][1]['labels']]
    by_column = {(day, field): v for (day, field), v in zip(columns, members, strict=True)}
    dates = {day for day, field in columns}
    if 'advantage of equal weighting' in prompt:
        return max(by_column[d, eq] - by_column[d, cap] for d in dates)
    assert 'in the equal-weighted field' in prompt
    return max(by_column[d, eq] for d in dates)


def leading(text, expected, series, interval_statistic):
    stripped = text.strip()
    bounds = INTERVAL.match(stripped)
    number = SCALAR.match(stripped)
    if bounds and interval_statistic:
        observed = [scalar(n) for n in bounds.groups()]
        target = [min(series), max(series)]
    elif number:
        observed, target = [scalar(number[1])], [scalar(expected)]
    else:
        return dict(kind='other')
    return dict(kind='interval' if bounds else 'scalar', quoted=list(map(str, observed)),
                target=list(map(str, target)), exact=observed == target)


def main():
    root = Path(__file__).resolve().parents[2]
    panel = root.parent / 'perception-view-756/evaluation/digits/panel/test.objects.jsonl'
    sources = {(r['scene'], r['world']): r['obj'] for r in map(json.loads, panel.read_bytes().splitlines())}
    interior = '--interior' in sys.argv
    references = 'interior' if interior else 'continuations'
    facts = json.loads((root / 'evaluation' / references / 'truth.json').read_bytes())['cases']
    targets = {(x['scene'], t['world'], order): t[order] for x in facts for t in x['verified']
               for order in ('forward', 'reverse')}
    answers = root / 'review' / ('interior' if interior else 'prefix') / 'delivered.jsonl'
    counts, results = {}, []
    for r in map(json.loads, answers.read_bytes().splitlines()):
        t = targets[r['scene'], r['world'], r['task']]
        obj = sources[r['scene'], r['world']]
        assert r['visible'] == t['shared']
        row = obj['values'][obj['axes'][0]['labels'].index(t['subject'])]
        members = [scalar(v) for cell in row for v in (cell if isinstance(cell, list) else [cell])]
        exact = exact_statistic(obj, row, members, t['shared'])
        assert abs(float(exact) - t['first']) < 1e-12
        result = leading(r['answer'], exact, members, 'range of daily returns' in t['shared'])
        counts.setdefault(r['arm'], Counter()).update([result['kind']])
        if 'exact' in result:
            counts[r['arm']]['exact'] += int(result['exact'])
        results.append(dict(uid=r['uid'], arm=r['arm'], **result))
    print(json.dumps(dict(summary=counts, checks=results), indent=2))


if __name__ == '__main__':
    main()
