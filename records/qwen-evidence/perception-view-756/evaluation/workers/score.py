"""Replay the two diagnostics from raw per-token scores, with no model dependency."""
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean


def grouped(rows, key):
    result = defaultdict(list)
    for row in rows:
        result[row[key]].append(row)
    return result


def continuations(rows):
    result = {}
    for arm, predictions in grouped(rows, 'arm').items():
        result[arm] = {}
        for task, examples in grouped(predictions, 'task').items():
            scenes = {}
            for scene, grid in grouped(examples, 'scene').items():
                assert len(grid) == 4 and len({tuple(t['options']) for t in grid}) == 1
                assert len({t['shared'] for t in grid}) == 1
                by_layout = []
                for layout in (0, 1):
                    subset = sorted((v for v in grid if v['layout'] == layout), key=lambda v: v['world'])
                    assert [v['world'] for v in subset] == [0, 1]
                    gaps = [v['option_logits'][i] - v['option_logits'][1-i] for i, v in enumerate(subset)]
                    by_layout.append(dict(margins=gaps, response=fmean(gaps), both=min(gaps) > 0,
                                          native=sum(v['top1'] == v['options'][i] for i, v in enumerate(subset))))
                scenes[scene] = dict(layouts=by_layout, four=all(v['both'] for v in by_layout),
                                     both_positive=all(v['response'] > 0 for v in by_layout))
            layouts = [item for row in scenes.values() for item in row['layouts']]
            result[arm][task] = dict(windows=len(scenes), by_window=scenes,
                response=fmean(t['response'] for t in layouts), positive=sum(t['response'] > 0 for t in layouts),
                positive_both_orders=sum(q['both_positive'] for q in scenes.values()),
                correct=sum(g > 0 for v in layouts for g in v['margins']),
                ties=sum(g == 0 for v in layouts for g in v['margins']),
                both=sum(t['both'] for t in layouts), four=sum(q['four'] for q in scenes.values()),
                native=sum(v['native'] for v in layouts))
    return result


def histories(records):
    result = {}
    for arm, rows in grouped(records, 'arm').items():
        assert len(rows) == len({r['id'] for r in rows}) == 24
        denominators = {r['id']: len(r['types']) for r in rows}
        parts = {}
        for kind in ('all', 'name', 'digit', 'other'):
            by_window = defaultdict(list)
            for row in rows:
                n = denominators[row['id']]
                positions = [i for i, k in enumerate(row['types']) if k == kind or kind == 'all']
                def contribution(x):
                    assert len(x) == n
                    return sum(x[i] for i in positions) / n
                values = dict(count=len(positions), entropy=contribution(row['entropy']), source_nll=contribution(row['nll']))
                for change in ('order', 'values'):
                    for key, series in row[change].items():
                        values[change + '_' + key] = contribution(series)
                values['margin'] = values['values_nll_delta'] - values['order_nll_delta']
                by_window[row['scene'].removeprefix('permuted-')].append(values)
            assert len(by_window) == 6 and all(len(v) == 4 for v in by_window.values())
            def summarize(data):
                return {k: (sum if k == 'count' else fmean)(r[k] for r in data) for k in data[0]}
            windows = {k: summarize(v) for k, v in by_window.items()}
            parts[kind] = dict(**summarize(list(windows.values())), by_window=windows)
        result[arm] = parts
    return result


def paired_order(scores):
    result = {}
    for arm, variants in scores.items():
        direct, reverse = (variants[name]['by_window'] for name in ('forward', 'reverse'))
        assert direct.keys() == reverse.keys()
        windows = {}
        for scene, row in direct.items():
            other = reverse[scene]
            same_object = [(m, n) for a, b in zip(row['layouts'], other['layouts'], strict=True)
                           for m, n in zip(a['margins'], b['margins'], strict=True)]
            windows[scene] = dict(strict_eight=row['four'] and other['four'],
                                  responsive_both=row['both_positive'] and other['both_positive'],
                                  correct_both_orders=sum(a > 0 and b > 0 for a, b in same_object),
                                  same_word=sum(a * b < 0 for a, b in same_object),
                                  ties=sum(a == 0 or b == 0 for a, b in same_object))
        result[arm] = dict(by_window=windows, **{k: sum(w[k] for w in windows.values())
                                                for k in next(iter(windows.values()))})
    return result


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[2]
    def read(name):
        return json.loads((root / 'gpu' / 'transfer756' / (name + '.json')).read_bytes())
    groups = json.loads((root / 'evaluation/digits/enrollment.json').read_bytes())['by_window']
    digit_rows = read('digits')['choices'] + read('digits-text')['choices']
    order_rows = read('both')['choices'] + read('both-text')['choices']
    eligible = {s for s, q in groups.items() if q['reason'] == 'ok'}
    assert {r['scene'] for r in digit_rows} == {r['scene'] for r in order_rows} == eligible
    controlled = digit_rows + order_rows
    for row in controlled:
        if row['arm'] != 'masked' or row['world'] != 0:
            continue
        other, = (r for r in controlled if r['world'] == 1 and
                  all(r[k] == row[k] for k in ('arm', 'task', 'scene', 'layout')))
        assert row['option_logits'] == other['option_logits'] and row['top1'] == other['top1']
    cohorts = {str(n): continuations([r for r in digit_rows if groups[r['scene']]['prior'] == n])
               for n in (755, 756)}
    orders = continuations(order_rows)
    for scene in eligible:
        options = {r['task']: r['options'] for r in controlled if r['scene'] == scene}
        assert options['relation'] == options['forward'] == options['reverse'][::-1]
    scores = dict(continuations=continuations(read('continuations')['choices'] + read('text')['choices']),
                  digits=continuations(digit_rows), digits_by_cohort=cohorts,
                  both_subjects=orders, subject_reversal=paired_order(orders),
                  history=histories(read('history')['records']),
                  aggregation='Positive means average correct-minus-alternative logit across both assignments > 0. Both requires each margin positive, four requires both layouts. Each history has equal weight. Span contributions divide by full continuation length, so parts sum to the full effect. Count denotes tokens.')
    print(json.dumps(scores, indent=2, allow_nan=False))
