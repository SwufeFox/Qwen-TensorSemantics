"""Replay whole-panel claims and objections for the 27B reference and 9B heading control."""
from hashlib import sha256
import json
from pathlib import Path
import runpy
from struct import pack

ROOT = Path(__file__).resolve().parent
LABELS = ROOT.parent / 'perception-labels-772'
PREV = ROOT.parent / 'perception-replication-769'
JAN = ROOT.parent / 'perception-layout-766'
AXES = ('synchrony', 'smoothness', 'rank_stability', 'trough')


def read(p):
    return json.loads(Path(p).read_bytes())


def digest(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def prompt_proof():
    cfg = read(ROOT / 'protocol.json')
    assert all(digest(k) == h for k, h in cfg['sha256'].items())
    plan = read(LABELS / 'protocol.json')
    assert digest(ROOT / 'protocol.json') == plan['source_sha256']
    assert digest(PREV / 'protocol.json') == plan['parent_sha256']
    prev, jan = [read(p / 'output/summary.json') for p in (PREV, JAN)]
    evidence = read(LABELS / 'evaluation/verified-inputs.json')
    path = ROOT / 'evaluation/prompts.json'
    prompts = read(path)
    assert digest(path) == evidence['prompts']
    assert prompts['suffix'] == evidence['suffix'] == prev['suffix'] == jan['suffix']
    assert set(prompts['eos']) == set(prev['eos']) == {248044, 248046}
    for world in plan['worlds']:
        meta = evidence['checks'][world]
        baseline = prev['checks']['date'][world]
        assert meta['order'] == baseline['order']
        for arm in ('text', 'soft'):
            assert meta['source_sha256'][arm] == baseline['embedding_sha256'][arm]
            assert meta['positions'][arm] == baseline['positions'][arm]
            assert meta['embedding_sha256'][arm] != meta['source_sha256'][arm]
            i, j = meta['title_positions'][arm]
            assert i < baseline['panel_lengths'][arm][0] <= j
        a, b = [prompts['ids'][f'next20/{world}/{t}'] for t in ('AB', 'BA')]
        diff = [i for i, (x,y) in enumerate(zip(a, b, strict=True)) if x != y]
        assert diff == meta['title_positions']['text']
        i, j = diff
        assert (a[i], a[j]) == (b[j], b[i])
        assert len(a) == meta['positions']['text'] + len(prompts['suffix'])
        jan_count = jan['checks']['transposed'][world]['positions']['text']
        assert len(prompts['ids'][f'january/{world}/AB']) == jan_count + len(prompts['suffix'])
    assert all(ids[-len(prompts['suffix']):] == prompts['suffix'] for ids in prompts['ids'].values())
    return cfg, plan, prompts, evidence


def verify(folder):
    cfg, plan, prompts, evidence = prompt_proof()
    if folder != LABELS:
        cfg = read(folder / 'protocol.json')
    out = folder / 'output'
    meta = read(out / 'summary.json')
    assert all(digest(out / f) == h for f, h in read(out / 'receipt.json')['remote_sha256'].items())
    assert meta['protocol'] == digest(folder / 'protocol.json')
    assert meta['predictions'] == digest(out / 'predictions.jsonl') and meta['prompts'] == evidence['prompts']
    values = [json.loads(line) for line in (out / 'predictions.jsonl').read_bytes().splitlines()]
    assert meta['completed'] == [v['id'] for v in values] and len(set(meta['completed'])) == len(values)
    if folder == LABELS:
        assert meta['checks'] == evidence['checks']
        assert read(out / 'calibration.json') == read(PREV / 'output/calibration.json')
        order = [(arm, w) for arm in plan['arms'] for w in plan['worlds']]
        for row, (arm, world) in zip(values, order, strict=True):
            assert row['id'] == f'BA-{arm}/next20/{world}/open'
            assert row['condition'] == arm and row['titles'] == 'BA' and row['world'] == world
            assert row['arm'] == ('soft' if arm == 'continuous' else 'text') and not row['language']
            assert row['input_positions'] == evidence['checks'][world]['positions'][row['arm']] + len(prompts['suffix'])
    else:
        assert meta['engine'] == cfg['engine'] and meta['context'] == cfg['context']
        assert meta['weights'] == read(ROOT / 'evaluation/download.json')
        assert meta['weights']['sha256'] == cfg['weights']['sha256']
        assert read(out / 'build.json')['commit'] == cfg['engine']['revision']
        assert read(out / 'calibration.json')['split_prefill']['total_variation'] < 0.1
        for row, item in zip(values, cfg['questions'], strict=True):
            assert all(row[k] == v for k, v in item.items())
            view = 'hidden' if row['mask'] else row['world']
            assert row['id'] == f"{row['scene']}/{view}/{row['titles']}"
            ids = prompts['ids'][row['id']]
            assert row['input_positions'] == len(ids)
            assert sha256(pack(f'<{len(ids)}I', *ids)).hexdigest() == row['prompt_uint32_le_sha256']
    for v in values:
        assert v['thinking'] and v['seed'] == cfg['seed']
        assert v['input_positions'] + v['generation_budget'] == cfg['context'] == 262144
        assert v['visible_tokens'] == len(v['final_ids'])
        assert v['output_tokens'] == v['visible_tokens'] + v['reasoning_tokens'] + int(v['thinking_final_start'] is not None) + int(v['stop'] == 'eos')
        assert v['output_tokens'] <= v['generation_budget'] and (v['stop'] == 'eos') == (v['eos_id'] in prompts['eos'])
        assert v['stop'] == 'eos' or (v['stop'] == 'context' and v['output_tokens'] == v['generation_budget'])
    return values


def decisions(folder, values, *, annotations=None):
    tags = read(folder / 'review/claims.json') if annotations is None else annotations
    assert set(tags) == {v['id'] for v in values}
    facts = runpy.run_path(str(PREV / 'panels.py'))
    tables = facts['build']()
    january = {v['world']: v['obj'] for v in map(json.loads, (facts['SOURCE'] / 'data/objects.jsonl').read_bytes().splitlines()) if v['scene'] == 'real'}
    directions = {k: facts['audit'](t)['stronger'] for k, t in [('next20', tables), ('january', january)]}
    results = {}
    for v in values:
        claim = tags[v['id']]
        assert claim['sha256'] == sha256(v['response'].strip().encode()).hexdigest()
        assert set(claim['comparisons']) == set(AXES)
        original = v['titles'][int(v['world'] == 'interior_first')]
        truth = {original: 'original', ('B' if original == 'A' else 'A'): 'interior'}
        good, bad = [], []
        for axis, answer in claim['comparisons'].items():
            expected = directions[v['scene']][axis]
            if answer == 'UNSTATED' or expected is None or v.get('mask'):
                continue
            (good if truth.get(answer) == expected else bad).append(axis)
        whole = bool(good) and not bad and v['stop'] == 'eos'
        results[v['id']] = dict(original_label=None if v.get('mask') else original, whole=whole,
                                strict=whole and not claim['reservation'], supported=good, opposed=bad,
                                narrower=claim['narrower'], stop=v['stop'])
    return results


def score():
    values = verify(ROOT)
    result = decisions(ROOT, values)
    paired = {}
    for scene in ('next20', 'january'):
        views = [result[v['id']] for v in values if v['scene'] == scene and not v['mask']]
        assert {v['original_label'] for v in views} == {'A','B'} and len(views) == 2
        both = all(v['whole'] for v in views)
        paired[scene] = dict(both_orders=both, strict=all(v['strict'] for v in views),
                             recurring=sorted(set.intersection(*(set(v['supported']) for v in views))) if both else [])
    return dict(records=result, paired=paired, eos=sum(v['stop'] == 'eos' for v in values),
                generation_seconds=sum(v['seconds'] for v in values))


if __name__ == '__main__':
    print(json.dumps(score(), indent=2, ensure_ascii=False, allow_nan=False))
