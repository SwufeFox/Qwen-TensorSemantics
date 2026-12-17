"""Recheck claims from the public final answers. This retrospective transcription is unblinded."""
from collections import Counter
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent
main = runpy.run_path(str(ROOT / 'score.py'))


def facts(obj):
    cols = [json.loads(v) for v in obj['axes'][1]['labels']]
    names = obj['axes'][0]['labels']
    dates = list(dict.fromkeys(day for day, _ in cols))
    assert len(cols) == len(dates) * 2 and set(t for _, t in cols) == {'F', 'G'}
    data = {}
    for industry, row in zip(names, obj['values'], strict=True):
        for (date, field), v in zip(cols, row, strict=True):
            data[industry, int(date[-2:]), field] = Decimal(v)
    days = [int(day[-2:]) for day in dates]
    pairs = {(n, d): (data[n, d, 'F'], data[n, d, 'G']) for n in names for d in days}
    summary = dict(industries=len(names), dates=len(days), pairs=len(pairs),
                   same_sign=sum(f * g > 0 for f, g in pairs.values()),
                   opposite_sign=sum(f * g < 0 for f, g in pairs.values()),
                   equal_last=sum(pairs[k, days[-1]][0] == pairs[k, days[-1]][1] for k in names))
    for field in ('F', 'G'):
        records = {k: v for k, v in data.items() if k[2] == field}
        values = list(records.values())
        summary[field] = dict(low=min(values), high=max(values), spread=max(values)-min(values),
                              low_at=min(records, key=records.get), high_at=max(records, key=records.get))
        for day in days:
            col = [data[n, day, field] for n in names]
            summary[f'{field} positive {day}'] = sum(x > 0 for x in col)
            summary[f'{field} negative {day}'] = sum(x < 0 for x in col)
    summary['always_G_higher'] = [n for n in names if all(pairs[n,d][0] < pairs[n,d][1] for d in days)]
    summary['widest_F'] = max(names, key=lambda n: max(data[n,d,'F'] for d in days)-min(data[n,d,'F'] for d in days))
    summary['Fin_high'] = max(v for (n, d, f), v in data.items() if n == 'Fin')
    summary['Coal_high_6'] = max(pairs['Coal', 6])
    summary['Steel_low'] = min(v for (n, d, f), v in data.items() if n == 'Steel')
    summary['Steel_high'] = max(v for (n, d, f), v in data.items() if n == 'Steel')
    summary['Telcm_low'] = min(v for (n, d, f), v in data.items() if n == 'Telcm')
    summary['Cnstr_gap_9'] = data['Cnstr',9,'G'] - data['Cnstr',9,'F']
    summary['all_high'] = max(data.values())
    return data, summary


def audit():
    plan, _ = main['verified']()
    scene, = plan['scenes']
    raw = (Path(plan['source']) / 'test.objects.jsonl').read_bytes()
    worlds = {}
    for line in raw.splitlines():
        r = json.loads(line, parse_float=Decimal)
        if r['scene'] == scene:
            worlds[r['world']] = facts(r['obj'])
    a, b = (worlds[w][0] for w in ['original', 'changed'])
    assert a.keys() == b.keys()
    assert all(Counter(v for k,v in a.items() if k[2] == f) == Counter(v for k,v in b.items() if k[2] == f)
               for f in ('F', 'G'))
    assert all((x > 0) - (x < 0) == (b[k] > 0) - (b[k] < 0) for k, x in a.items())
    table = {w: summary for w, (_, summary) in worlds.items()}
    claims = main['read'](ROOT / 'review' / 'claims.json')
    items = main['enrollment']()
    assert {x['arm'] + '/' + x['world'] for x in items} == set(claims)
    checked = {}
    for r in items:
        key = r['arm'] + '/' + r['world']
        entry = claims[key]
        assert entry['sha256'] == sha256(r['text'].encode()).hexdigest()
        tests = {}
        for w, (data, aggregate) in worlds.items():
            differences = []
            for query, stated in entry['checks'].items():
                if '/' in query:
                    n, day, f = query.split('/')
                    expected = data[n, int(day), f]
                elif '.' in query:
                    field, stat = query.split('.')
                    expected = aggregate[field][stat]
                else:
                    expected = aggregate[query]
                if isinstance(expected, Decimal):
                    stated = Decimal(str(stated))
                if expected != stated:
                    differences.append(dict(item=query, stated=stated, measured=expected))
            tests[w] = differences
        checked[key] = dict(mismatches=tests[r['world']], other_assignment=tests['original' if r['world']=='changed' else 'changed'],
                            material_reservation=entry['reservation'],
                            all_checked_claims_supported=not tests[r['world']] and not entry['reservation'] and r['stop']=='eos')
    return dict(intervention=dict(changed=sum(v != b[k] for k,v in a.items()), sign_changes=0,
                                 fieldwise_multisets_preserved=True), tables=table, checks=checked)


if __name__ == '__main__':
    print(json.dumps(audit(), ensure_ascii=False, indent=2, default=str, allow_nan=False))
