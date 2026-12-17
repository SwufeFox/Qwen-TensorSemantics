"""Independent summaries for factual checks. The model serving process never imports this file."""
from itertools import combinations, pairwise
import json
from math import sqrt
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent


def members(v):
    return v if isinstance(v, list) else [v]


def present(cells):
    return [v for cell in cells for v in members(cell) if v is not None]


def profile(cells):
    all_values = [v for c in cells for v in members(c)]
    v = present(cells)
    if not v:
        return dict(n=0, missing=len(all_values))
    return dict(n=len(v), missing=len(all_values)-len(v), low=min(v), high=max(v), mean=round(mean(v), 5),
                median=round(median(v), 5), negative=sum(x < 0 for x in v), zero=v.count(0),
                positive=sum(x > 0 for x in v))


def center(v):
    data = present([v])
    return median(data) if data else None


def changes(row):
    return [round(y-x, 7) if x is not None and y is not None else None for x, y in pairwise(row)]


def correlation(a, b):
    paired = [(x, y) for x, y in zip(a, b, strict=True) if x is not None and y is not None]
    if len(paired) < 2:
        return None
    x0, y0 = map(mean, zip(*paired))
    xy = sum((x-x0)*(y-y0) for x, y in paired)
    den = sqrt(sum((x-x0)**2 for x, y in paired) * sum((y-y0)**2 for x, y in paired))
    return xy / den if den else None


def movement(series):
    paired = [changes(row) for row in series]
    deltas = present(paired)
    corrs = [r for x, y in combinations(paired, 2) if (r := correlation(x, y)) is not None]
    if not deltas:
        return None
    return dict(comparable_changes=len(deltas), mean_absolute_change=round(mean(map(abs, deltas)), 5),
                positive=sum(x > 0 for x in deltas), flat=deltas.count(0), negative=sum(x < 0 for x in deltas),
                mean_pairwise_change_correlation=round(mean(corrs), 5) if corrs else None,
                correlated_pairs=len(corrs))


def evidence(obj):
    labels, dates = (axis['labels'] for axis in obj['axes'])
    data = obj['values']
    grid = [[center(cell) for cell in row] for row in data]
    assert len(grid) == len(labels) and all(len(row) == len(dates) for row in grid)
    weekly = obj['kind'] == 'set'
    rows, columns = {}, {}
    for label, raw, points in zip(labels, data, grid, strict=True):
        rows[label] = profile(raw)
        if points and rows[label]['n']:
            series = [(v, d) for d, v in zip(dates, points, strict=True) if v is not None]
            rows[label].update(minimum_cell_center=min(series)[0], maximum_cell_center=max(series)[0],
                               center_down_up_unchanged=[sum((v > 0)-(v < 0) == k for v in changes(points) if v is not None)
                                                         for k in (-1, 1, 0)])
    series = list(zip(*grid, strict=True))
    for i, (date, raw) in enumerate(zip(dates, zip(*data, strict=True), strict=True)):
        stats = profile(raw)
        stats['positive_centers'] = sum(v is not None and v > 0 for v in series[i])
        stats['negative_centers'] = sum(v is not None and v < 0 for v in series[i])
        if i:
            differences = [b - a for a, b in zip(series[i-1], series[i], strict=True) if a is not None and b is not None]
            stats['rows_down_flat_up_vs_previous'] = [sum((v > 0)-(v < 0) == k for v in differences) for k in (-1, 0, 1)]
        columns[date] = stats
    matrix = dict(cell_center='median of unordered observed members' if weekly else 'entry',
                  adjacent_date_movements=movement(grid),
                  all_observations=profile([c for row in data for c in row]), columns=columns, rows=rows)
    if not weekly:
        matrix['adjacent_maturity_movements'] = movement(series)
    return matrix


if __name__ == '__main__':
    tables = [json.loads(line) for line in (ROOT / 'data/objects.jsonl').read_bytes().splitlines()]
    print(json.dumps({t['scene'] + '/' + t['world']: evidence(t['obj']) for t in tables},
                     ensure_ascii=False, allow_nan=False, indent=2))
