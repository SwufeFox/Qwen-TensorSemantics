"""Reuse the 763 contrast key and keep axis order, presentation order and seed separate."""
from hashlib import sha256
import json
from pathlib import Path
import runpy
from statistics import correlation, mean, pstdev

ROOT = Path(__file__).resolve().parent
PAIR = ROOT.parent / 'perception-compare-763'
OUT = ROOT / 'output'
previous = runpy.run_path(str(PAIR / 'score.py'))
read, rows, digest = previous['read'], previous['rows'], previous['digest']


def verify():
    plan = read(ROOT / 'protocol.json')
    for key in ('baseline', 'rule', 'source'):
        assert digest(Path(plan[key])) == plan[key + '_sha256']
    cfg, _ = previous['program']()
    assert cfg['question'] == plan['question']
    base = read(Path(plan['baseline']))
    meta = read(OUT / 'summary.json')
    assert meta['protocol'] == digest(ROOT / 'protocol.json')
    assert meta['predictions'] == digest(OUT / 'predictions.jsonl')
    assert read(OUT / 'calibration.json') == read(PAIR / 'output/calibration.json')
    assert (meta['suffix'], meta['eos']) == (base['suffix'], base['eos'])
    for layout, checks in meta['checks'].items():
        a, b = (checks[w] for w in cfg['worlds'])
        assert a['positions'] == b['positions'] and a['panel_lengths'] == b['panel_lengths']
        for arm, h in a['embedding_sha256'].items():
            assert (b['embedding_sha256'][arm] == h) == (arm == 'zero')
        for world, view in checks.items():
            assert view['order'] == base['checks'][world]['order']
            for arm, h in view['embedding_sha256'].items():
                assert (h == base['checks'][world]['embedding_sha256'][arm]) == (layout == 'as_shown')
                assert view['positions'][arm] == sum(view['panel_lengths'][arm])
    values = rows(OUT / 'predictions.jsonl')
    assert meta['completed'] == [v['id'] for v in values] and len(set(meta['completed'])) == len(values)
    order = [(layout, label, seed, w) for layout, label, seed in plan['treatments'] for w in cfg['worlds']
             if label != 'no_values' or w == cfg['worlds'][0]]
    conditions = {c[0]: c[1:] for c in cfg['conditions']}
    for v, (layout, label, seed, world) in zip(values, order, strict=True):
        assert v['id'] == f"{layout}-{label}-{seed}/{cfg['scene']}/{world}/open"
        assert (v['layout'], v['condition'], v['seed'], v['world']) == (layout, label, seed, world)
        assert [v[k] for k in ('arm', 'language', 'thinking')] == conditions[label]
        assert v['object_positions'] == meta['checks'][layout][world]['positions'][v['arm']]
        assert v['input_positions'] == v['object_positions'] + len(meta['suffix'])
        assert v['input_positions'] + v['generation_budget'] == cfg['context']
        assert v['visible_tokens'] == len(v['final_ids'])
        assert v['output_tokens'] == v['visible_tokens'] + v['reasoning_tokens'] + int(v['thinking_final_start'] is not None) + int(v['stop'] == 'eos')
        assert (v['stop'] == 'eos') == (v['eos_id'] in meta['eos'])
        assert v['output_tokens'] <= v['generation_budget']
        assert v['stop'] == 'eos' or (v['stop'] == 'context' and v['output_tokens'] == v['generation_budget'])
    return plan, cfg, values, meta['fidelity']


def subset_evidence():
    """Post-hoc factual checks for volunteered claims. Never shown to the models."""
    source = read(PAIR.parent / 'perception-interior-762/evaluation/structure.json')
    result = {}
    for world in ('original', 'interior'):
        dated = source['real/' + world]['all_column_values']
        days = sorted(dated)
        values = [dated[k] for k in days]
        first_week = [dated[k] for k in days if k <= '2023-01-06']
        middle = [dated[k] for k in days if '2023-01-04' <= k <= '2023-01-27']
        assert len(first_week) == 4 and len(middle) == 17
        def changes(rows):
            return [[b - a for a, b in zip(col, col[1:])] for col in zip(*rows, strict=True)]
        moves = changes(values)
        result[world] = dict(
            avg_abs_change=[mean(map(abs, col)) for col in moves],
            jan04_to_27_avg_abs_change=[mean(map(abs, col)) for col in changes(middle)],
            first_week_mean_range=mean(max(row) - min(row) for row in first_week),
            first_week_mean_sd=mean(map(pstdev, first_week)),
            above_5y_7y=sum(v[0] > v[1] for v in values),
            above_5y_10y=sum(v[0] > v[2] for v in values),
            avg_abs_gap_5y_10y=mean(abs(v[0] - v[2]) for v in values),
            change_corr_5y_10y=correlation(moves[0], moves[2]),
            axis_ranges=[[min(col), max(col)] for col in zip(*values, strict=True)])
    return result


def score():
    plan, cfg, values, fidelity = verify()
    pairs = {}
    baseline = previous['score']()['by_condition']
    for layout, name, seed in plan['reuse']:
        assert layout == 'as_shown' and seed == cfg['seed']
        pairs[f'{layout}-{name}-{seed}'] = baseline[name]
    annotations = read(ROOT / 'review/claims.json')
    assert set(annotations) == {v['id'] for v in values}
    for v in values:
        review = annotations[v['id']]
        assert review['sha256'] == sha256(v['response'].strip().encode()).hexdigest()
        claims = review['comparisons']
        expected = None if v['condition'] == 'no_values' else ('A' if v['world'] == 'original_first' else 'B')
        indicated = {a for a in claims.values() if a in ('A', 'B')}
        correct = indicated == {expected} and 'CONFLICT' not in claims.values() and v['stop'] == 'eos'
        pairs.setdefault(v['label'], {})[v['world']] = dict(comparisons=claims, expected=expected,
            distributed=correct, strict=correct and not review['reservation'], input_positions=v['input_positions'],
            reasoning=v['reasoning_tokens'], visible=v['visible_tokens'], seconds=v['seconds'], stop=v['stop'])
    shared = {}
    for name, views in pairs.items():
        if 'no_values' in name:
            assert len(views) == 1
            continue
        assert set(views) == set(cfg['worlds'])
        passed = all(v['distributed'] for v in views.values())
        shared[name] = dict(both_orders=passed, strict=passed and all(v['strict'] for v in views.values()),
                            recurring=[k for k in ('synchrony', 'smoothness', 'rank_stability', 'trough')
                                       if all(v['comparisons'][k] == v['expected'] for v in views.values())])
    return dict(by_condition=pairs, paired=shared, fidelity=fidelity, post_hoc=subset_evidence(), physical=len(values),
                eos=sum(v['stop'] == 'eos' for v in values), seconds=sum(v['seconds'] for v in values))


if __name__ == '__main__':
    print(json.dumps(score(), indent=2, ensure_ascii=False, allow_nan=False))
