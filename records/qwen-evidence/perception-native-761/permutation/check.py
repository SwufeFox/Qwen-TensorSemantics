"""Re-score the same two windows under pre-existing row permutations, without adding independent samples."""
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent
R = runpy.run_path(str(ROOT.parent / 'replication' / 'check.py'))
read, rows, sha = R['read'], R['rows'], R['sha']


def records():
    protocol = read(ROOT / 'protocol.json')
    main = read(Path(protocol['main_protocol']))
    launch = read(ROOT / 'launch.json')
    summary = read(ROOT / 'summary.json')
    assert sha(ROOT / 'protocol.json') == launch['protocol'] == summary['protocol']
    assert sha(ROOT / 'predictions.jsonl') == summary['predictions']
    assert main['question'] == protocol['question'] and main['seed'] == protocol['seed']
    assert read(ROOT / 'calibration.json') == read(ROOT.parent / 'replication' / 'calibration.json')
    original, _, panels = R['records']()
    data = Path(main['source']) / 'test.objects.jsonl'
    assert sha(data) == main['hashes'][data.name]
    for line in data.read_bytes().splitlines():
        r = json.loads(line, parse_float=R['Decimal'])
        scene, world = r['scene'], r['world']
        if scene not in protocol['scenes']:
            continue
        obj = r['obj']
        base = panels[scene.removeprefix('permuted-'), world]
        assert obj['field'] == base['field'] and obj['axes'][1] == base['axes'][1]
        assert obj['axes'][0]['labels'] != base['axes'][0]['labels']
        assert R['assertion_table'](obj) == R['assertion_table'](base)
        panels[scene, world] = obj
    results = rows(ROOT / 'predictions.jsonl')
    assert [x['id'] for x in results] == summary['ids']
    for v, parent in zip(results, [x for x in original if x['label'] == 'continuous'], strict=True):
        assert v['scene'] == 'permuted-' + parent['scene']
        for k in ('label', 'arm', 'language', 'thinking', 'world', 'seed', 'input_positions', 'generation_budget'):
            assert v[k] == parent[k]
        assert v['stop'] == 'eos' or (v['stop'] == 'context' and v['output_tokens'] == v['generation_budget'])
        assert v['input_positions'] + v['generation_budget'] == main['context']
        assert v['visible_tokens'] == len(v['final_ids'])
        assert v['output_tokens'] == (v['reasoning_tokens'] + v['visible_tokens'] +
                                      int(v['thinking_final_start'] is not None) + int(v['stop'] == 'eos'))
    return results, panels


def score():
    results, panels = records()
    quotes = read(ROOT / 'transcriptions.json')
    previous = read(ROOT.parent / 'replication' / 'transcriptions.json')
    trials = R['trials'](results)
    marks = R['M']['ref']['reviewed'](trials, ROOT / 'review', R['review_tables'](panels))
    evidence = {}
    counts = R['Counter'](deliveries=len(results))
    for r in results:
        key, w = r['id'], r['world']
        for role in ('primary', 'replicate'):
            counts[role + '_factual'] += marks[role, key]['factual']
        rec = quotes[key]
        assert rec['response_sha256'] == R['sha256'](r['response'].strip().encode()).hexdigest()
        q = rec['quote']
        if not q or r['stop'] != 'eos':
            evidence[key] = None
            continue
        obj = panels[r['scene'], w]
        base = panels[r['scene'].removeprefix('permuted-'), w]
        oldq = previous[key.replace('permuted-', '')]['quote']
        own = R['locate'](q, obj)
        other = R['locate'](q, panels[r['scene'], 'changed' if w == 'original' else 'original'])
        if own is None or other is None:
            evidence[key] = None
            continue
        index = obj['axes'][0]['labels'].index(q['industry'])
        former = base['axes'][0]['labels'][index]
        ordinal = R['locate'](dict(q, industry=former), base)
        same_index = former == q['industry']
        error, alt, pos = [R['Decimal'](p['error']) for p in (own, other, ordinal)]
        repeated = oldq and (oldq['industry'], oldq['date']) == (q['industry'], q['date'])
        counts.update(dict(eligible=1, unique_first=own['unique_first'], closer=error < alt,
                           exact=own['exact'], orientation=own['orientation'], same_index=same_index,
                           closer_than_ordinal=not same_index and error < pos,
                           ordinal_tied=not same_index and error == pos, repeated_coordinate=bool(repeated)))
        evidence[key] = dict(own=own, swapped=other, previous_ordinal_name=former, ordinal=ordinal,
                             same_index=same_index, repeated_coordinate=repeated)
    return dict(counts=counts, evidence=evidence, seconds=sum(r['seconds'] for r in results),
                natural=sum(r['stop'] == 'eos' for r in results),
                reasoning_tokens=sum(r['reasoning_tokens'] for r in results),
                visible_tokens=sum(r['visible_tokens'] for r in results))


if __name__ == '__main__':
    print(json.dumps(score(), ensure_ascii=False, indent=2, allow_nan=False))
