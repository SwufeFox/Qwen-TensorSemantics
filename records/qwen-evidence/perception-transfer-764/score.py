"""Replay both independent transfer tests for the same unmodified Qwen language model."""
from collections import Counter
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import runpy
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'output'
PAIR = ROOT.parent / 'perception-compare-763'
POINT = ROOT.parent / 'perception-native-761/replication'
comparison = runpy.run_path(str(PAIR / 'score.py'))
location = runpy.run_path(str(POINT / 'check.py'))
read, rows, sha = location['read'], location['rows'], location['sha']


def verify():
    p = read(ROOT / 'protocol.json')
    for item in p['inputs'].values():
        assert item['sha256'] == sha(Path(item['path']))
    training = read(Path(p['inputs']['training']['path']))
    parent = read(Path(read(POINT / 'protocol.json')['main_protocol']))
    paired = read(PAIR / 'protocol.json')
    assert training['initial_sha256'] == parent['weights']['soft']['sha256'] == paired['numeric']['sha256']
    assert sha(Path(training['train']['source'])) == training['train']['sha256']
    assert read(Path(p['inputs']['training_audit']['path']))['per_arm_steps'] == training['train']['steps']
    summary = read(OUT / 'summary.json')
    assert summary['protocol'] == sha(ROOT / 'protocol.json') and summary['predictions'] == sha(OUT / 'predictions.jsonl')
    assert read(OUT / 'calibration.json') == read(PAIR / 'output/calibration.json')
    pair_meta = read(PAIR / 'output/summary.json')
    assert summary['suffixes'][paired['scene']] == pair_meta['suffix']
    full = read(POINT.parent / 'evaluation/v5e-bf16/reference.json')['meta']
    assert all(summary['suffixes'][s] == full['suffix']['True'] for s in p['replication_scenes'])
    previous = [r for d in (PAIR / 'output', POINT) for r in rows(d / 'predictions.jsonl') if r['label'] == 'continuous']
    index = {(r['scene'], r['world']): r for r in previous}
    order = [(s, a, w) for s in [paired['scene'], *p['replication_scenes']] for a in p['arms']
             for w in (p['comparisons'] if s == paired['scene'] else p['replication_worlds'])]
    observations = rows(OUT / 'predictions.jsonl')
    assert summary['completed'] == [r['id'] for r in observations]
    assert len(observations) == len(order) == len(set(summary['completed']))
    for (s, a, w), v in zip(order, observations, strict=True):
        assert v['id'] == f'{a}/{s}/{w}/open'
        assert (v['scene'], v['label'], v['world']) == (s, a, w)
        ref = index[s, w]
        for k in ('arm', 'seed', 'input_positions', 'object_positions', 'generation_budget', 'thinking', 'language'):
            assert v[k] == ref[k], (v['id'], k)
        assert v['object_positions'] == summary['inputs'][v['id']]['positions']
        assert v['input_positions'] + v['generation_budget'] == parent['context']
        assert v['visible_tokens'] == len(v['final_ids'])
        assert v['output_tokens'] == v['visible_tokens'] + v['reasoning_tokens'] + int(v['thinking_final_start'] is not None) + int(v['stop']=='eos')
        assert (v['stop'] == 'eos') == (v['eos_id'] in summary['eos'])
        assert v['stop']=='eos' or v['stop']=='context' and v['output_tokens']==v['generation_budget']
        assert v['output_tokens'] <= v['generation_budget']
    assert len({q['sha256'] for q in summary['inputs'].values()}) == len(order)
    return p, observations


def supporting_checks(cfg, tables):
    training = read(Path(cfg['inputs']['training']['path']))
    train_dates = {d for v in rows(Path(training['train']['source'])) for d in v['obj']['dates']}
    test_dates = {json.loads(label)[0] for scene in cfg['replication_scenes']
                  for label in tables[scene, 'original']['axes'][1]['labels']}
    rates = read(PAIR.parent / 'perception-interior-762/evaluation/structure.json')
    checks = {}
    for world in ('original', 'interior'):
        dated = rates['real/' + world]['all_column_values']
        test_dates.update(dated)
        five = [v[0] for v in dated.values()]
        spread = [v[0] - v[-1] for v in dated.values()]
        moves = [abs(a - b) for a, b in zip(five, five[1:])]
        checks[world] = dict(first=five[0], last=five[-1], last_spread=spread[-1],
                             mean_abs_5y_change=mean(moves), mean_abs_5y_change_through_jan13=mean(moves[:8]),
                             mean_abs_5y_30y_spread=mean(map(abs, spread)), spread_sd=pstdev(spread),
                             jan18_5y_with_neighbors=five[9:12])
    assert train_dates.isdisjoint(test_dates)
    return dict(date_overlap=0, source_dates=len(train_dates), evaluation_dates=len(test_dates),
                post_hoc_observations=checks)


def score():
    cfg, results = verify()
    _, _, tables = location['records']()
    pair = comparison['score']()['by_condition']['continuous']
    baseline = location['score']()['counts']['replication/continuous']
    report = {'parent': dict(distributed_both_orders=all(v['distributed'] for v in pair.values()),
                              strict_both_orders=all(v['strict'] for v in pair.values()),
                              locations={k: baseline[k] for k in ['deliveries','eligible','unique_first','exact','closer','orientation']})}
    claims = read(ROOT / 'review/claims.json')
    assert set(claims) == {r['id'] for r in results}
    for label in cfg['arms']:
        observed, counts, detail = {}, Counter(), {}
        for v in results:
            if v['label'] != label:
                continue
            name, scene, world = v['id'], v['scene'], v['world']
            rec = claims[name]
            assert rec['sha256'] == sha256(v['response'].strip().encode()).hexdigest()
            if world in cfg['comparisons']:
                expected = 'A' if world == 'original_first' else 'B'
                selected = {a for a in rec['comparisons'].values() if a in ('A', 'B')}
                good = selected == {expected} and v['stop'] == 'eos' and 'CONFLICT' not in rec['comparisons'].values()
                observed[world] = dict(correct=good, strict=good and not rec['reservation'], comparisons=rec['comparisons'])
                continue
            counts['deliveries'] += 1
            q = rec['quote']
            if not q or v['stop'] != 'eos':
                detail[name] = None
                continue
            own = location['locate'](q, tables[scene, world])
            swapped = location['locate'](q, tables[scene, 'changed' if world == 'original' else 'original'])
            detail[name] = dict(own=own, swapped=swapped)
            if own and swapped:
                counts.update(dict(eligible=1, exact=own['exact'], unique_first=own['unique_first'],
                                   orientation=own['orientation'], closer=Decimal(own['error']) < Decimal(swapped['error'])))
        assert len(observed) == 2 and counts['deliveries'] == 4
        report[label] = dict(distributed_both_orders=all(v['correct'] for v in observed.values()),
            strict_both_orders=all(v['strict'] for v in observed.values()), ordered=observed,
            locations={k: counts[k] for k in report['parent']['locations']}, detail=detail)
    return dict(transfer=report, checks=supporting_checks(cfg, tables),
                physical=len(results), eos=sum(r['stop']=='eos' for r in results),
                seconds=sum(r['seconds'] for r in results), reasoning_tokens=sum(r['reasoning_tokens'] for r in results),
                visible_tokens=sum(r['visible_tokens'] for r in results))


if __name__ == '__main__':
    print(json.dumps(score(), ensure_ascii=False, indent=2, allow_nan=False))
