"""Check self-selected, explicitly identified F/G pairs. No coordinate inference from data."""
from collections import Counter
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent
MAIN = ROOT.parent
M = runpy.run_path(str(MAIN / 'score.py'))
REF = M['REF']
read, rows, sha = M['read'], M['rows'], M['sha']


def records():
    plan = read(ROOT / 'protocol.json')
    source = Path(plan['main_protocol'])
    assert sha(source) == plan['sha256'] == sha(M['ENV'] / 'protocol.json')
    cfg = read(source)
    assert plan['question'] == cfg['question'] and cfg['seed'] == plan['seed']
    assert all(v in cfg['conditions'] for v in plan['conditions'])
    objs = Path(cfg['source']) / 'test.objects.jsonl'
    assert sha(objs) == cfg['hashes'][objs.name]
    selected = set(plan['scenes'] + cfg['scenes'])
    tables = {}
    for line in objs.read_bytes().splitlines():
        obj = json.loads(line, parse_float=Decimal)
        if obj['scene'] in selected:
            tables[obj['scene'], obj['world']] = obj['obj']
    summary = read(ROOT / 'summary.json')
    assert summary['protocol'] == sha(ROOT / 'protocol.json')
    assert summary['predictions'] == sha(ROOT / 'predictions.jsonl')
    results = rows(ROOT / 'predictions.jsonl')
    expected = [(s, c, w) for s in plan['scenes'] for c in plan['conditions'] for w in plan['worlds']]
    assert [r['id'] for r in results] == summary['ids'] and len(set(summary['ids'])) == len(expected)
    meta = read(M['ENV'] / 'reference.json')['meta']
    for (scene, c, world), row in zip(expected, results, strict=True):
        key = f'{scene}/{world}/open'
        assert row['id'] == c[0] + '/' + key and row['scene'] == scene and row['world'] == world
        assert [row[k] for k in ('label', 'arm', 'language', 'thinking')] == c
        assert row['generation_budget'] + row['input_positions'] == cfg['context']
        assert row['input_positions'] == len(meta['suffix']['True']) + summary['checks'][key]['positions'][c[1]]
        assert row['seed'] == plan['seed'] and row['visible_tokens'] == len(row['final_ids'])
        assert (row['stop'] == 'eos') == (row['eos_id'] in meta['eos'])
        assert row['stop'] == 'eos' or row['output_tokens'] == row['generation_budget']
        assert row['output_tokens'] == (row['reasoning_tokens'] + int(row['thinking_final_start'] is not None)
                                         + row['visible_tokens'] + int(row['stop'] == 'eos'))
    exploratory = [x for x in M['verified']()[1] if x['label'] in ('text', 'continuous')]
    return results, exploratory, tables


def assertion_table(obj):
    cols = [json.loads(label) for label in obj['axes'][1]['labels']]
    pairs = {}
    for industry, row in zip(obj['axes'][0]['labels'], obj['values'], strict=True):
        by_label = dict(zip(map(tuple, cols), row, strict=True))
        for date, field in cols:
            if field == 'F':
                pairs[industry, date] = by_label[date, 'F'], by_label[date, 'G']
    assert len(pairs) == 150
    return pairs


def locate(quote, obj):
    pairs = assertion_table(obj)
    key = quote['industry'], quote['date']
    if key not in pairs:
        return None
    f, g = Decimal(quote['F']), Decimal(quote['G'])
    errors = {k: abs(a-f) + abs(b-g) for k, (a, b) in pairs.items()}
    a, b = pairs[key]
    rank = 1 + sum(v < errors[key] for v in errors.values())
    ties = sum(v == errors[key] for v in errors.values())
    return dict(truth=[str(a), str(b)], error=str(errors[key]), rank=rank, ties=ties,
                unique_first=rank == ties == 1, exact=errors[key] == 0,
                orientation=(a > b) - (a < b) == (f > g) - (f < g))


def review_tables(tables):
    audit = runpy.run_path(str(REF / 'audit.py'))
    return {k: json.dumps(t, ensure_ascii=False, default=str) +
            '\nIndependent checks for reviewers only. minus_zero_plus represents negative, zero, positive counts.\n' +
            json.dumps(audit['checks'](t), ensure_ascii=False) for k, t in tables.items()}


def trials(results):
    inputs = [dict(id=r['id'], arm=r['label'], scene=r['scene'], world=r['world'], text=r['response'].strip(),
                   stop=r['stop']) for r in results]
    return M['checks'](inputs)


def score():
    results, exploratory, tables = records()
    quotes = read(ROOT / 'transcriptions.json')
    assert set(quotes) == {x['id'] for x in results + exploratory}
    evidence, counts = {}, {}
    factual = M['ref']['reviewed'](trials(results), ROOT / 'review', review_tables(tables))
    for section, outputs in [('replication', results), ('exploratory', exploratory)]:
        for r in outputs:
            uid = r['id']
            rec = quotes[uid]
            assert rec['response_sha256'] == sha256(r['response'].strip().encode()).hexdigest()
            metric = counts.setdefault(section + '/' + r['label'], Counter())
            metric['deliveries'] += 1
            if section == 'replication':
                for role in ('primary', 'replicate'):
                    metric[role + '_factual'] += factual[role, uid]['factual']
                    metric[role + '_specific'] += factual[role, uid]['factual'] and not factual[role, 'other/' + uid]['factual']
            quote = rec['quote']
            if quote is None or r['stop'] != 'eos':
                evidence[uid] = None
                continue
            own = locate(quote, tables[r['scene'], r['world']])
            alt = locate(quote, tables[r['scene'], 'changed' if r['world'] == 'original' else 'original'])
            evidence[uid] = dict(own=own, swapped=alt)
            if own is None or alt is None:
                continue
            metric.update(dict(eligible=1, exact=own['exact'], unique_first=own['unique_first'],
                               orientation=own['orientation'], closer=Decimal(own['error']) < Decimal(alt['error'])))
    return dict(counts=counts, evidence=evidence,
                natural=sum(x['stop'] == 'eos' for x in results), seconds=sum(x['seconds'] for x in results),
                reasoning_tokens=sum(x['reasoning_tokens'] for x in results),
                visible_tokens=sum(x['visible_tokens'] for x in results))


if __name__ == '__main__':
    print(json.dumps(score(), ensure_ascii=False, indent=2, allow_nan=False))
