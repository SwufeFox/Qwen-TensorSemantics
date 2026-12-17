"""Recompute two-order success from closed comparisons of the same real-rate window."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, pvariance
import runpy

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'output'
REV = ROOT / 'review'


def read(p):
    return json.loads(p.read_bytes())


def rows(p):
    return list(map(json.loads, p.read_bytes().splitlines()))


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def program():
    cfg = read(ROOT / 'protocol.json')
    parent = Path(cfg['parent'])
    assert digest(parent) == cfg['parent_sha']
    assert cfg['input_sha'] == digest(parent.parent / 'data/objects.jsonl')
    facts = runpy.run_path(str(parent.parent / 'structure.py'))['audit']()
    evidence = runpy.run_path(str(parent.parent / 'evidence.py'))['evidence']
    signals = {}
    for v in rows(parent.parent / 'data/objects.jsonl'):
        if v['scene'] != cfg['scene']:
            continue
        truth = facts[cfg['scene'] + '/' + v['world']]
        profile = evidence(v['obj'])
        signals[v['world']] = dict(synchrony=profile['adjacent_date_movements']['mean_pairwise_change_correlation'],
            unanimous=truth['days_all_moving_together'], mixed=truth['days_mixing_directions'],
            mean_absolute_change=truth['mean_adjacent_time_step'], rank_stability=truth['full_trough_order'],
            trough=truth['days_at_low'])
    a, b = signals['original'], signals['interior']
    assert a['synchrony'] > b['synchrony'] and a['unanimous'] > b['unanimous'] and a['mixed'] < b['mixed']
    assert a['mean_absolute_change'] < b['mean_absolute_change']
    assert a['rank_stability'] > b['rank_stability'] and a['trough'] > b['trough']
    # Audit the additional subperiod comparisons volunteered after viewing the panels.
    for name, stats in signals.items():
        dated = facts['real/' + name]['all_column_values']
        early = [values for date, values in dated.items() if date <= '2023-01-13']
        tenors = list(zip(*early, strict=True))
        stats['early_5_7_variance'] = [pvariance(v) for v in tenors[:2]]
        stats['early_7_10_mean_step'] = [mean(abs(b - a) for a, b in zip(v, v[1:])) for v in tenors[1:3]]
        stats['early_5_above_30'] = sum(v[0] > v[-1] for v in early)
    return cfg, signals


def deliveries(cfg):
    meta = read(OUT / 'summary.json')
    assert digest(ROOT / 'protocol.json') == meta['protocol']
    assert read(OUT / 'calibration.json') == read(ROOT.parent / 'perception-native-761/output/v5e-bf16/calibration.json')
    assert digest(OUT / 'predictions.jsonl') == meta['predictions']
    a, b = (meta['checks'][w] for w in cfg['worlds'])
    assert a['order'] == ['original', 'interior'] and b['order'] == a['order'][::-1]
    assert a['positions'] == b['positions'] and a['panel_lengths'] == b['panel_lengths']
    for k, h in a['embedding_sha256'].items():
        assert (h == b['embedding_sha256'][k]) == (k == 'zero')
    data = rows(OUT / 'predictions.jsonl')
    assert meta['completed'] == [r['id'] for r in data]
    expected = [(c, w) for c in cfg['conditions'] for w in cfg['worlds'] if c[1] != 'zero' or w == cfg['worlds'][0]]
    for (c, w), r in zip(expected, data, strict=True):
        assert r['scene'] == cfg['scene'] and r['world'] == w
        assert [r[k] for k in ('label', 'arm', 'language', 'thinking')] == c
        assert r['input_positions'] == sum(a['panel_lengths'][c[1]]) + len(meta['suffix'])
        assert r['input_positions'] + r['generation_budget'] == cfg['context']
        assert r['seed'] == cfg['seed'] and r['output_tokens'] <= r['generation_budget']
        assert r['visible_tokens'] == len(r['final_ids'])
        assert r['output_tokens'] == r['reasoning_tokens'] + r['visible_tokens'] + int(r['thinking_final_start'] is not None) + int(r['stop'] == 'eos')
        assert (r['stop'] == 'eos') == (r['eos_id'] in meta['eos'])
        assert r['stop'] == 'eos' or r['stop'] == 'context' and r['output_tokens'] == r['generation_budget']
    strong = rows(OUT / 'deepseek.jsonl')
    ref = read(ROOT / 'evaluation/reference-plan.json')
    assert ref['protocol'] == meta['protocol'] and ref['parameters']['reasoning_effort'] == 'max'
    assert ref['parameters']['max_tokens'] == ref['model']['max_output_tokens']
    for r, binding in zip(strong, ref['requests'], strict=True):
        assert all(r[k] == value for k, value in binding.items()) and r['model'] == ref['model']['id']
        data.append(dict(label='max', world=r['world'], response=r['response'] or '', stop='eos' if r['finish'] == 'stop' else r['finish'],
                         reasoning_tokens=r['usage']['completion_tokens_details']['reasoning_tokens'],
                         visible_tokens=r['usage']['completion_tokens'] - r['usage']['completion_tokens_details']['reasoning_tokens'],
                         seconds=r['seconds'], input_positions=r['usage']['prompt_tokens']))
    assert len(strong) == 2
    return data


def score():
    cfg, signals = program()
    data = deliveries(cfg)
    tags = read(REV / 'claims.json')
    out = {}
    for r in data:
        label, world = r['label'], r['world']
        key = label + '/' + world
        t = tags[key]
        assert sha256(r['response'].strip().encode()).hexdigest() == t['sha256']
        selected = {v for v in t['comparisons'].values() if v in ('A', 'B')}
        target = 'A' if world == 'original_first' else 'B'
        success = label != 'no_values' and selected == {target} and r['stop'] == 'eos' and 'CONFLICT' not in t['comparisons'].values()
        local = t.get('local')
        if local:
            observed = local['metric']
            assert all(a < b for a, b in zip(signals['original'][observed], signals['interior'][observed], strict=True))
        any_supported = success or bool(local and local['lower_in'] == target and r['stop'] == 'eos')
        out.setdefault(label, {})[world] = dict(comparisons=t['comparisons'], expected=target if label != 'no_values' else None,
            distributed=success, any_supported=any_supported, strict=any_supported and not t['reservation'],
            seconds=r['seconds'], input_positions=r['input_positions'],
            reasoning=r['reasoning_tokens'], visible=r['visible_tokens'], stop=r['stop'])
    assert len(tags) == len(data)
    paired = {arm: {metric: all(d[metric] for d in variants.values()) for metric in ('distributed','any_supported','strict')}
              for arm, variants in out.items() if len(variants) == 2}
    for arm, record in paired.items():
        record['shared_axes'] = [metric for metric in ('synchrony', 'smoothness', 'rank_stability', 'trough')
            if all(t['comparisons'][metric] == t['expected'] for t in out[arm].values())]
    return dict(signals=signals, by_condition=out, both_orders=paired)


if __name__ == '__main__':
    print(json.dumps(score(), ensure_ascii=False, allow_nan=False, indent=2))
