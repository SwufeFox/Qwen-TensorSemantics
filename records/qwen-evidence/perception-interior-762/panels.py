"""Rebuild observed and internally permuted tables from the signed source extracts."""
from collections import Counter, defaultdict
import csv
from datetime import date, datetime
from decimal import Decimal
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'


def cell(s):
    return None if s.strip() in {'', '-99.99', '-999'} else float(Decimal(s.strip()))


def treasury(name, path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        header, *records = csv.reader(f)
    assert header[0] == 'Date'
    dates = sorted((datetime.strptime(row[0], '%m/%d/%Y').date(), list(map(cell, row[1:])))
                   for row in records if row)
    selected = dates[:20]
    labels = header[1:]
    assert len({d for d, _ in selected}) == 20 and len(set(labels)) == len(labels)
    assert all(len(v) == len(labels) for _, v in selected)
    field = 'U.S. Treasury daily par ' + ('real yield (inflation-indexed)' if name == 'real' else 'nominal yield')
    return dict(kind='matrix', field=field, unit='percent per year',
                axes=[dict(name='maturity', type='ordinal', labels=labels),
                      dict(name='date', type='temporal', labels=[d.isoformat() for d, _ in selected])],
                values=list(map(list, zip(*(v for _, v in selected), strict=True))))


def industry(path):
    rows = list(map(json.loads, path.read_bytes().splitlines()))
    labels = rows[0]['columns']
    assert len(set(labels)) == 30 and all(t['columns'] == labels for t in rows)
    assert [x['date'] for x in rows] == sorted(set(x['date'] for x in rows))
    weeks = [list(group) for _, group in groupby(rows, key=lambda x: date.fromisoformat(x['date']).isocalendar()[:2])]
    assert len(weeks) == 8 and all(len(x['raw_cells']) == len(labels) for x in rows)
    values = [[[cell(x['raw_cells'][i]) for x in week] for week in weeks] for i in range(len(labels))]
    return dict(kind='set', unit='percentage points',
                field='Daily value-weighted industry portfolio returns. Each cell is an unordered collection of daily returns within a trading week. The column date is the last trading date of the week, not the date of each member.',
                axes=[dict(name='industry', type='nominal', labels=labels),
                      dict(name='week ending', type='temporal', labels=[w[-1]['date'] for w in weeks])], values=values)


def members(c):
    return tuple(c) if isinstance(c, list) else (c,)


def permute(name, row_index, row):
    observed = [v for c in row for v in members(c) if v is not None]
    if not observed:
        return list(row), set(range(len(row)))
    extremes = {min(observed), max(observed)}
    anchored = {0, len(row)-1}
    observed_indices = [i for i, c in enumerate(row) if any(v is not None for v in members(c))]
    anchored.update((observed_indices[0], observed_indices[-1]))
    anchored.update(i for i, c in enumerate(row) if any(v is None or v in extremes for v in members(c)))
    buckets = defaultdict(list)
    for i, c in enumerate(row):
        if i not in anchored:
            buckets[len(members(c))].append(i)
    changed = list(row)
    for indices in buckets.values():
        order = sorted(indices, key=lambda i: sha256(f'762/{name}/{row_index}/{i}'.encode()).digest())
        for dst, src in zip(order, order[1:] + order[:1], strict=True):
            changed[dst] = row[src]
    assert all(row[i] == changed[i] for i in anchored)
    assert Counter(map(members, row)) == Counter(map(members, changed))
    assert all(tuple(v is None for v in members(a)) == tuple(v is None for v in members(b))
               for a, b in zip(row, changed, strict=True))
    return changed, anchored


def build():
    sources = json.loads((DATA / 'sources.json').read_bytes())
    results, counts = [], {}
    for scene in ('real', 'nominal', 'industry'):
        spec = sources[scene]
        path = DATA / spec['file']
        assert sha256(path.read_bytes()).hexdigest() == spec['sha256']
        obj = industry(path) if scene == 'industry' else treasury(scene, path)
        changes, locked = zip(*(permute(scene, i, row) for i, row in enumerate(obj['values'])), strict=True)
        original = [c for row in obj['values'] for c in row]
        modified = [c for row in changes for c in row]
        scalars = [v for c in original for v in members(c)]
        counts[scene] = dict(shape=[len(changes), len(changes[0])], cells=len(original),
            changed_cells=sum(a != b for a, b in zip(original, modified, strict=True)),
            anchored=sum(map(len, locked)), observations=len(scalars) - scalars.count(None),
            missing=scalars.count(None), zeros=scalars.count(0), members_per_column=[len(members(v)) for v in changes[0]])
        assert counts[scene]['changed_cells'] > 0
        for world, panel in [('original', obj), ('interior', dict(obj, values=list(changes)))]:
            results.append(dict(scene=scene, world=world, obj=panel))
    return results, counts


if __name__ == '__main__':
    objects, counts = build()
    (DATA / 'objects.jsonl').write_bytes(b''.join((json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n').encode() for r in objects))
    (DATA / 'audit.json').write_bytes((json.dumps(counts, indent=2) + '\n').encode())
    print(json.dumps(counts))
