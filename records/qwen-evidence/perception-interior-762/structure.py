"""Recompute the reported axis-wide checks independently of automatic reviews."""
from hashlib import sha256
from itertools import pairwise
import json
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent


def rate_summary(obj, real):
    labels, dates = (a['labels'] for a in obj['axes'])
    rows = dict(zip(labels, obj['values'], strict=True))
    present = {k: v for k, v in rows.items() if any(x is not None for x in v)}
    assert all(None not in row for row in present.values())
    cols = list(zip(*present.values(), strict=True))
    lo, hi = list(present)[0], list(present)[-1]
    events = {}
    for i, (day, v) in enumerate(zip(dates, cols, strict=True)):
        low = [k for k in present if rows[k][i] == min(v)]
        high = [k for k in present if rows[k][i] == max(v)]
        signs = [] if i == 0 else [(b > a) - (b < a) for a, b in zip(cols[i-1], v, strict=True)]
        events[day] = dict(low=low, high=high, spread=round(max(v)-min(v), 4),
                           unanimous=bool(signs) and (min(signs) > 0 or max(signs) < 0),
                           both_directions=-1 in signs and 1 in signs)
    turn = '10 YR' if real else '1 Yr'
    head = '20 YR' if real else '20 Yr'
    long_end = list(zip(rows[head], rows[hi], strict=True))
    summary = dict(dates=len(cols), unavailable=[k for k in rows if k not in present],
                   low_tenor=turn, days_at_low=sum(turn in d['low'] for d in events.values()),
                   days_all_moving_together=sum(x['unanimous'] for x in events.values()),
                   days_mixing_directions=sum(x['both_directions'] for x in events.values()),
                   higher_20_than_30=sum(a > b for a, b in long_end), equal_20_and_30=sum(a == b for a, b in long_end),
                   lower_20_than_30=sum(a < b for a, b in long_end),
                   days_tenor_sequence_in_ascending_order=sum(all(a <= b for a, b in pairwise(col)) for col in cols),
                   first_last={k: [v[0], v[-1]] for k, v in present.items()},
                   mean_spread=round(mean(x['spread'] for x in events.values()), 5),
                   mean_adjacent_time_step=round(mean(abs(y-x) for v in present.values() for x,y in pairwise(v)), 6),
                   dates_long_above_short=sum(a > b for a,b in zip(rows[hi], rows[lo], strict=True)),
                   per_date=events)
    summary['all_column_values'] = {day: list(c) for day, c in zip(dates, cols, strict=True)}
    summary['observed_row_order'] = list(present)
    summary['max_dates'] = {k: [day for day, x in zip(dates, row, strict=True) if x == max(row)]
                            for k, row in present.items()}
    if real:
        summary['full_trough_order'] = sum(a > b > c < d < e for a,b,c,d,e in cols)
        summary['ten_year_daily_increases'] = sum(a < b for a,b in pairwise(rows[turn]))
        summary['ten_year_daily_decreases'] = sum(a > b for a,b in pairwise(rows[turn]))
    return summary


def weekly_summary(obj):
    sectors, weeks = (a['labels'] for a in obj['axes'])
    values = obj['values']
    by_week = {}
    for day, bags in zip(weeks, zip(*values, strict=True), strict=True):
        assert len({len(b) for b in bags}) == 1
        all_returns = [x for bag in bags for x in bag if x is not None]
        by_week[day] = dict(bag_size=len(bags[0]), observations=len(all_returns),
                            mixed_sign_bags=sum(min(b) < 0 < max(b) for b in bags),
                            bags_max_at_least_1_5=sum(max(b) >= 1.5 for b in bags),
                            minimum=min(all_returns), maximum=max(all_returns),
                            mean_without_games=round(mean(mean(b) for label, b in zip(sectors, bags, strict=True)
                                                          if label != 'Games'), 5),
                            negative=sum(x < 0 for x in all_returns), positive=sum(x > 0 for x in all_returns),
                            zeros=all_returns.count(0), median_positive=sum(median(b) > 0 for b in bags),
                            mean=round(mean(all_returns), 5),
                            extreme_industries=[s for s, bag in zip(sectors, bags, strict=True)
                                                if min(all_returns) in bag or max(all_returns) in bag])
    return dict(sectors=len(sectors), weeks=by_week)


def audit():
    data = ROOT / 'data/objects.jsonl'
    assert sha256(data.read_bytes()).hexdigest() == json.loads((ROOT / 'protocol.json').read_bytes())['input_sha256'][data.name]
    result = {}
    for t in map(json.loads, data.read_bytes().splitlines()):
        obj = t['obj']
        stats = weekly_summary(obj) if obj['kind'] == 'set' else rate_summary(obj, t['scene'] == 'real')
        result[t['scene'] + '/' + t['world']] = stats
    for scene in ('real', 'nominal'):
        a, b = (result[scene + '/' + w]['all_column_values'] for w in ('original', 'interior'))
        result[scene + '/paired'] = dict(unchanged_dates=[date for date, v in a.items() if v == b[date]],
            common_date_permutation_possible=sorted(a.values()) == sorted(b.values()))
    return result


if __name__ == '__main__':
    print(json.dumps(audit(), ensure_ascii=False, allow_nan=False, indent=2))
