"""Frozen French return matrices and exact golds for the five-session expression experiment."""
from datetime import date
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from random import Random

import numpy as np

from scripts.qwen_market_preflight import digest, read_industry_rows
from tensor_semantics.protocol import execute


SOURCE_SHA256 = 'e9278f00793c8b6d59f2ef6fd813af97d02ec601bfe8a835b111c6b65c1b24c6'
FIELD = 'daily_return'
DAYS, ASSETS, WIDTH = 60, 30, 5
ELIGIBILITY = (
    'Enumerate every consecutive five-session start and ordered pair of distinct industries. '
    'Require both industries observed on all 60 sessions, strictly opposite signs for the '
    'factual and swapped-interior mean differences, and unequal endpoint deltas. Within the '
    'specified factual (mean >, delta >) stratum, draw uniformly using the window seed.'
)


def _decimal(value):
    # All pp denominators divide 500 (hundredths or means of five hundredths).
    text = format(Decimal(value.numerator) / Decimal(value.denominator), 'f')
    return text.rstrip('0').rstrip('.') if '.' in text else text


def _source_windows(path):
    if digest(path) != SOURCE_SHA256:
        raise ValueError('industry ZIP checksum mismatch')
    assets, early, _ = read_industry_rows(path, date(1999, 1, 1), date(1999, 12, 31))
    later_assets, late, _ = read_industry_rows(path, date(2026, 1, 1), date(2026, 9, 30))
    if assets != later_assets or len(early) < DAYS or len(late) < 3 * DAYS:
        raise ValueError('expected consistent axes and four disjoint 60-session windows')
    last = len(late) - DAYS
    starts = [0, last // 2, last]
    return assets, [early[-DAYS:], *(late[start:start + DAYS] for start in starts)]


def _source_array(rows):
    cents = np.zeros((DAYS, ASSETS), dtype=np.int32)
    observed = np.zeros(cents.shape, dtype=bool)
    for t, (_, row) in enumerate(rows):
        for a, value in enumerate(row):
            if value is not None:
                scaled = value * 100
                if scaled != int(scaled):
                    raise ValueError('return exceeds published precision of 0.01 percentage points')
                cents[t, a] = int(scaled)
                observed[t, a] = True
    return cents, observed


def _selection(base, observed, truth, rng):
    complete = observed.all(axis=0)
    lhs, rhs = np.where(complete[:, None] & complete & ~np.eye(ASSETS, dtype=bool))
    five = np.lib.stride_tricks.sliding_window_view(base.astype(np.int64), WIDTH, axis=0)
    ends = five[:, :, 0] + five[:, :, -1]
    interior = five[:, :, 1:-1].sum(axis=-1)
    delta = five[:, :, -1] - five[:, :, 0]
    end_gap = ends[:, lhs] - ends[:, rhs]
    inside_gap = interior[:, lhs] - interior[:, rhs]
    factual, swapped = end_gap + inside_gap, end_gap - inside_gap
    delta_gap = delta[:, lhs] - delta[:, rhs]
    eligible = (factual != 0) & (swapped != 0) & ((factual > 0) != (swapped > 0)) & (delta_gap != 0)
    conditioned = np.argwhere(eligible & ((factual > 0) == truth[0]) & ((delta_gap > 0) == truth[1]))
    if not len(conditioned):
        raise ValueError(f'no eligible five-session industry pair with factual mean/delta signs {truth}')
    start, pair = map(int, conditioned[rng.randrange(len(conditioned))])
    counts = dict(denominator=len(five) * ASSETS * (ASSETS - 1),
                  fully_observed=len(five) * len(lhs), eligible=int(eligible.sum()),
                  factual_mean_gt=truth[0], factual_delta_gt=truth[1], conditioned=len(conditioned))
    return start, int(lhs[pair]), int(rhs[pair]), counts


def _derangement(rng):
    order = list(range(ASSETS))
    while True:
        rng.shuffle(order)
        if all(i != j for i, j in enumerate(order)):
            return order


def _worlds(base, start, a, b):
    worlds = np.broadcast_to(base, (2, 2, DAYS, ASSETS)).copy()
    middle = slice(start + 1, start + WIDTH - 1)
    worlds[1, :, middle, a] = base[middle, b]
    worlds[1, :, middle, b] = base[middle, a]
    first, last = start, start + WIDTH - 1
    for col in (a, b):
        worlds[:, 1, first, col] = base[last, col]
        worlds[:, 1, last, col] = base[first, col]
    return worlds


def _display(arrays, meta, window, interior, endpoints, permuted):
    info = meta['windows'][window]
    cents = arrays['cents'][window, interior, endpoints]
    observed = arrays['observed'][window]
    assets = tuple(meta['assets'])
    if permuted:
        order = info['permutation']  # displayed position -> source position, for all 30 columns
        cents, observed = cents[:, order], observed[:, order]
        assets = tuple(assets[i] for i in order)
    return info['dates'], assets, cents, observed


def matrix_view(arrays, meta, window, interior, endpoints, permuted):
    """Return full displayed dates, industries, and daily returns in percentage points."""
    dates, assets, cents, observed = _display(arrays, meta, window, interior, endpoints, permuted)
    raw = cents / 100.0
    raw[~observed] = np.nan
    return tuple(map(date.fromisoformat, dates)), assets, raw


def _oracle_input(dates, assets, cents, observed):
    # Unit '1' is a dimensionless ratio. A source hundredth of a percentage point is 1/10000.
    ratio = (cents / 10000.0).astype(object)
    ratio[~observed] = None
    return dict(dates=dates, assets=assets, fields=[dict(name=FIELD, kind='matrix', unit='1',
                values=ratio.tolist(), mask=observed.tolist())])


def _oracle_pp(inp, ast, expected):
    result = execute(inp, ast)
    pp = None if result.value is None else result.value * 100
    if result.unit != '1' or pp != expected:
        raise ValueError(f'protocol and exact source arithmetic disagree for {ast}: {pp} vs {expected}')
    return pp


def _operand_pp(cents, start, col, op):
    five = cents[start:start + WIDTH, col]
    if op == 'mean':
        return Fraction(sum(map(int, five)), WIDTH * 100)
    return Fraction(int(five[-1]) - int(five[0]), 100)


def _rows(key, kind, w, i, e, question, *, op, gold, predicate=None, left=None, right=None,
          reference_id=None, pair=None, order=None, ast=None):
    common = dict(id=key, kind=kind, window=w, interior=i, endpoints=e)
    request = dict(**common, permuted=kind == 'permutation', question=question)
    scored = dict(**common, op=op, predicate=predicate, reference_id=reference_id, gold=gold,
                  left=left, right=right, pair=pair, order=order, ast=ast)
    return request, scored


def _market_rows(arrays, meta, w):
    info = meta['windows'][w]
    start = info['start']
    stop = start + WIDTH
    names = [info['left_asset'], info['right_asset']]
    cols = [meta['assets'].index(name) for name in names]
    for i in range(2):
        for e in range(2):
            source = arrays['cents'][w, i, e]
            for permuted in (False, True):
                dates, assets, cents, observed = _display(arrays, meta, w, i, e, permuted)
                inp = _oracle_input(dates, assets, cents, observed)
                for op in ('mean', 'delta'):
                    args = [dict(op='ts_' + op, field=FIELD, asset=name, start=start, stop=stop)
                            for name in names]
                    ast = dict(op='sub', args=args)
                    left, right = [_oracle_pp(inp, arg, _operand_pp(source, start, col, op))
                                   for arg, col in zip(args, cols, strict=True)]
                    difference = _oracle_pp(inp, ast, left - right)
                    if not difference:
                        raise ValueError('tied comparison in a selected world')
                    question = (f'Over the five trading sessions from {dates[start]} through {dates[stop - 1]} '
                                f'inclusive, is {op}({names[0]}) > {op}({names[1]})? '
                                'Mean is the arithmetic average of the five daily returns. '
                                'Delta is the final daily return minus the first daily return.')
                    core_id = f'core/{w}/{i}/{e}/{op}'
                    kind, key = ('permutation', f'permutation/{w}/{i}/{e}/{op}') if permuted else ('core', core_id)
                    yield _rows(key, kind, w, i, e, question, op=op, predicate='gt', gold=difference > 0,
                                left=_decimal(left), right=_decimal(right), ast=ast,
                                reference_id=core_id if permuted else None)
                if not (i or e or permuted):
                    for name, col, time in zip(names, cols, (start + 2, stop - 1), strict=True):
                        ast = dict(op='at', field=FIELD, asset=name, time=time)
                        value = _oracle_pp(inp, ast, Fraction(int(source[time, col]), 100))
                        question = f'What was the daily return in percentage points for {name} on {dates[time]}?'
                        yield _rows(f'point/{w}/{name}', 'point', w, i, e, question,
                                    op='at', gold=_decimal(value), ast=ast)


def _scalar_rows():
    pairs = [('positive', '0.27', '0.3'), ('negative', '-1.2', '-1.05'),
             ('mixed', '0.08', '-0.41'), ('zero', '0', '-0.06'), ('tie', '-0.25', '-0.25')]
    for family, x, y in pairs:
        for order, (left, right) in enumerate([(x, y)] if x == y else [(x, y), (y, x)]):
            for predicate, symbol in [('gt', '>'), ('le', '<=')]:
                gt = Decimal(left) > Decimal(right)
                yield _rows(f'scalar/{family}/{order}/{predicate}', 'scalar', None, None, None,
                            f'Is {left} {symbol} {right}?', op='scalar', predicate=predicate,
                            gold=gt if predicate == 'gt' else not gt, left=left, right=right,
                            pair=family, order=order)


def build_panel(industry_zip: Path, seed=743):
    """Build full matrices, reproducibility metadata, public requests and matching private golds."""
    assets, source_windows = _source_windows(Path(industry_zip))
    arrays = dict(cents=np.empty((4, 2, 2, DAYS, ASSETS), dtype=np.int32),
                  observed=np.empty((4, DAYS, ASSETS), dtype=bool))
    meta = dict(assets=assets, windows=[], seed=seed, source_sha256=SOURCE_SHA256,
                units='percentage points', eligibility_rule=ELIGIBILITY,
                window_rule='Last 60 sessions of 1999, then 60-session windows starting at the first, '
                            'floor midpoint and final possible start in 2026 through September 30.')
    for w, rows in enumerate(source_windows):
        base, observed = _source_array(rows)
        dates = [day.isoformat() for day, _ in rows]
        start, a, b, counts = _selection(base, observed, (bool(w // 2), bool(w % 2)),
                                         Random(f'{seed}/{w}/selection'))
        arrays['cents'][w] = _worlds(base, start, a, b)
        arrays['observed'][w] = observed
        meta['windows'].append(dict(day=dates[-1], dates=dates, start=start, left_asset=assets[a],
                                    right_asset=assets[b], eligibility=counts,
                                    holdout='historical' if w == 0 else 'forward',
                                    permutation=_derangement(Random(f'{seed}/{w}/permutation'))))
    rows = [row for w in range(len(source_windows)) for row in _market_rows(arrays, meta, w)]
    rows.extend(_scalar_rows())
    requests, golds = zip(*rows, strict=True)
    return arrays, meta, list(requests), list(golds)
