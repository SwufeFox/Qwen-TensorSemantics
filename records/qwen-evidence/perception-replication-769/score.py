"""Verify frozen observations, preserve absent claims, and score the two orderings independently."""
from hashlib import sha256
from itertools import pairwise
from statistics import mean, pstdev
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'output'
REVIEW = ROOT / 'review'
source = runpy.run_path(str(ROOT / 'panels.py'))
previous = runpy.run_path(str(ROOT.parent / 'perception-compare-763/score.py'))
read, rows, digest = previous['read'], previous['rows'], previous['digest']


def verify():
    plan = read(ROOT / 'protocol.json')
    cfg = read(Path(plan['parent']))
    tables = source['build']()
    assert read(ROOT / 'objects.json') == tables
    metrics = source['audit'](tables)
    assert metrics == read(ROOT / 'evaluation/independent.json')
    assert all(cfg[k] == plan[k] for k in ('seed', 'worlds', 'question'))
    meta = read(OUT / 'summary.json')
    assert meta['protocol'] == digest(ROOT / 'protocol.json')
    assert meta['objects'] == digest(ROOT / 'objects.json')
    assert meta['predictions'] == digest(OUT / 'predictions.jsonl')
    assert read(OUT / 'calibration.json') == read(previous['OUT'] / 'calibration.json')
    base = read(previous['OUT'] / 'summary.json')
    assert meta['suffix'] == base['suffix'] and meta['eos'] == base['eos']
    for layout in meta['checks'].values():
        a, b = (layout[w] for w in cfg['worlds'])
        assert a['order'] == ['original', 'interior'] and b['order'] == a['order'][::-1]
        assert a['positions'] == b['positions'] and a['panel_lengths'] == b['panel_lengths']
        for arm, h in a['embedding_sha256'].items():
            assert (h == b['embedding_sha256'][arm]) == (arm == 'zero')
    observations = rows(OUT / 'predictions.jsonl')
    assert meta['completed'] == [v['id'] for v in observations] and len(set(meta['completed'])) == len(observations)
    conditions = {c[0]: c[1:] for c in cfg['conditions']}
    expected = [(axis, label, w) for axis, label in plan['conditions'] for w in cfg['worlds']
                if label != 'no_values' or w == cfg['worlds'][0]]
    for v, (axis, label, world) in zip(observations, expected, strict=True):
        assert v['id'] == f'{axis}-{label}/next20/{world}/open'
        assert (v['axis'], v['condition'], v['world']) == (axis, label, world)
        assert [v[k] for k in ('arm', 'language', 'thinking')] == conditions[label]
        assert v['object_positions'] == meta['checks'][axis][world]['positions'][v['arm']]
        assert v['input_positions'] == v['object_positions'] + len(meta['suffix'])
        assert v['input_positions'] + v['generation_budget'] == cfg['context'] and v['seed'] == plan['seed']
        assert v['visible_tokens'] == len(v['final_ids'])
        assert v['output_tokens'] == v['visible_tokens'] + v['reasoning_tokens'] + int(v['thinking_final_start'] is not None) + int(v['stop'] == 'eos')
        assert (v['stop'] == 'eos') == (v['eos_id'] in meta['eos'])
        assert v['output_tokens'] <= v['generation_budget']
        assert v['stop'] == 'eos' or (v['stop'] == 'context' and v['output_tokens'] == v['generation_budget'])
    ref = read(ROOT / 'evaluation/reference-plan.json')
    assert ref['protocol'] == meta['protocol'] and ref['parameters']['reasoning_effort'] == 'max'
    assert ref['parameters']['max_tokens'] == ref['model']['max_output_tokens']
    assert ref['script'] == digest(ROOT.parent / 'perception-interior-762/stream.py')
    strong = rows(OUT / 'deepseek.jsonl')
    for row, target, world in zip(strong, ref['requests'], plan['worlds'], strict=True):
        assert all(row[k] == v for k, v in target.items()) and row['model'] == ref['model']['id']
        assert row['world'] == world and row['scene'] == 'next20'
        observations.append(dict(id=f'date-max/next20/{world}/open', label='date-max', condition='max', world=world,
                                 response=row['response'], stop='eos' if row['finish'] == 'stop' else row['finish']))
    return observations, metrics['stronger']


def volunteered_checks():
    """Checks selected after reading the answers, kept out of the registered comparison key."""
    report = {}
    tables = read(ROOT / 'objects.json')
    for name, obj in tables.items():
        dates = obj['axes'][1]['labels']
        daily = dict(zip(dates, zip(*obj['values'], strict=True), strict=True))
        stats = dict(short_order=sum(v[0] > v[1] > v[2] for v in daily.values()),
                     highest_30y=sum(v[-1] == max(v) for v in daily.values()),
                     increasing_5y_to_30y=sum(v[-1] > v[0] for v in daily.values()),
                     declining_steps=[sum(a > b for a, b in pairwise(row)) for row in obj['values']],
                     feb02_30y_minus_10y=round(daily['2023-02-02'][-1] - daily['2023-02-02'][2], 4))
        for lo, hi in [('01', '14'), ('01', '15'), ('10', '20')]:
            sample = [v for d, v in daily.items() if '2023-02-' + lo <= d <= '2023-02-' + hi]
            steps = [mean(abs(a - b) for a, b in pairwise(row)) for row in zip(*sample, strict=True)]
            stats['feb' + lo + '_' + hi] = dict(days=len(sample), level=mean(map(mean, sample)),
                                               avg_abs_change=mean(steps), avg_abs_change_10y=steps[2])
        stats['feb01_14_mean_5y_7y_10y'] = mean(mean(row[:3]) for d, row in daily.items() if d <= '2023-02-14')
        report[name] = stats
    gaps = []
    for original, changed in zip(tables['original']['values'], tables['interior']['values'], strict=True):
        errors = [abs(a - b) for a, b in zip(original, changed, strict=True)]
        gap = mean(errors)
        gaps.append(dict(mean_abs_gap=gap, gap_over_sd=gap / pstdev(original), matches=errors.count(0)))
    report['between_panels'] = {label: {k: mean(v[k] for v in rows) for k in gaps[0]}
                                for label, rows in [('5y_7y_10y', gaps[:3]), ('20y_30y', gaps[3:])]}
    report['per_tenor'] = gaps
    return report


def score():
    inputs, stronger = verify()
    tags = read(REVIEW / 'claims.json')
    assert set(tags) == {v['id'] for v in inputs}
    results = {}
    for v in inputs:
        rec = tags[v['id']]
        assert rec['sha256'] == sha256(v['response'].strip().encode()).hexdigest()
        assert set(rec['comparisons']) == {'synchrony', 'smoothness', 'rank_stability', 'trough'}
        panels = ('original', 'interior') if v['world'] == 'original_first' else ('interior', 'original')
        supported, opposed = [], []
        for axis, answer in rec['comparisons'].items():
            if answer == 'UNSTATED' or stronger[axis] is None:
                continue
            expected = 'AB'[panels.index(stronger[axis])]
            (supported if answer == expected else opposed).append(axis)
        success = bool(supported) and not opposed and v['stop'] == 'eos' and v['condition'] != 'no_values'
        results.setdefault(v['label'], {})[v['world']] = dict(supported=supported, opposed=opposed,
            whole=success, strict=success and not rec['reservation'], narrower=rec['narrower'], stop=v['stop'])
    paired = {}
    for label, worlds in results.items():
        if len(worlds) == 1:
            assert label == 'date-no_values'
            continue
        a, b = worlds.values()
        good = a['whole'] and b['whole']
        paired[label] = dict(both_orders=good, recurring=sorted(set(a['supported']) & set(b['supported'])) if good else [],
                             strict=a['strict'] and b['strict'])
    return dict(by_condition=results, paired=paired, post_hoc=volunteered_checks(),
                eos=sum(v['stop'] == 'eos' for v in inputs))


if __name__ == '__main__':
    print(json.dumps(score(), ensure_ascii=False, indent=2, allow_nan=False))
