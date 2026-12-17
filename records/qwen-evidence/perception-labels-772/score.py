"""Pair 772 relabels with exactly the same 769 dates and physical input positions."""
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent
shared = runpy.run_path(str(ROOT.parent / 'perception-qwen27-771/score.py'))
prev = runpy.run_path(str(shared['PREV'] / 'score.py'))


def score():
    values = shared['verify'](ROOT)
    latest = shared['decisions'](ROOT, values)
    reference = prev['score']()['by_condition']
    records = {}
    for v in values:
        name, world = v['condition'], v['world']
        old = reference['date-' + name][world]
        row = records.setdefault(name, {}).setdefault(world, {})
        row['AB'] = dict(old, original_label='A' if world == 'original_first' else 'B')
        row['BA'] = latest[v['id']]
        assert row['AB']['original_label'] != row['BA']['original_label']
    contrasts = {}
    for name, orders in records.items():
        observed = [(world, data) for world, views in orders.items() for data in views.values()]
        assert len(observed) == 4
        by_position = {w: sum(d['whole'] for world, d in observed if world == w) for w in orders}
        by_title = {a: sum(d['whole'] for _, d in observed if d['original_label'] == a) for a in 'AB'}
        contrasts[name] = dict(by_position=by_position, by_original_title=by_title,
                               both_orders={t: all(q[t]['whole'] for q in orders.values()) for t in ('AB', 'BA')})
    return dict(records=records, contrasts=contrasts, eos=sum(v['stop'] == 'eos' for v in values),
                generation_seconds=sum(v['seconds'] for v in values))


if __name__ == '__main__':
    print(json.dumps(score(), indent=2, ensure_ascii=False, allow_nan=False))
