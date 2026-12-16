"""Offline numerical checks for the interrupted 760 experiment. No model or grading calls."""
from collections import Counter
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def replay(run):
    folder = ROOT / 'gpu' / run
    evidence = ROOT / 'evaluation' / run
    cfg = read(evidence / 'protocol.json')
    receipt = read(evidence / 'recovery.json')
    for name, digest in receipt['files'].items():
        assert sha256((folder / name).read_bytes()).hexdigest() == digest
    stop, meta = read(folder / 'stop.json'), read(folder / 'progress.json')
    assert stop['status'] == 'interrupted_by_user' and not stop['live_processes']
    assert sha256((evidence / 'protocol.json').read_bytes()).hexdigest() == meta['plan']
    for item in cfg['weights'].values():
        assert sha256(Path(item['path']).read_bytes()).hexdigest() == item['sha256']
    for name, digest in cfg['hashes'].items():
        assert sha256((Path(cfg['source']) / name).read_bytes()).hexdigest() == digest
    rows = list(map(json.loads, (folder / 'predictions.jsonl').read_bytes().splitlines()))
    assert [x['id'] for x in rows] == stop['record_ids'] == meta['completed']
    assert stop['current'] == meta['current'] and stop['current'] not in meta['completed']
    assert len(set(meta['completed'])) == len(rows)
    contracts = {name: (arm, trained, thinking) for name, arm, trained, thinking in cfg['conditions']}
    for r in rows:
        assert contracts[r['label']] == (r['arm'], r['language'], r['thinking'])
        assert r['id'] == '/'.join([r['label'], r['scene'], r['world'], 'open'])
        assert r['input_positions'] + r['generation_budget'] == cfg['context'] == meta['context']
        assert r['object_positions'] + len(meta['suffixes'][str(r['thinking'])]) == r['input_positions']
        assert r['seed'] == cfg['seed'] and r['visible_tokens'] == len(r['final_ids'])
        assert r['stop'] == 'eos' and r['eos_id'] in meta['eos'] and r['output_tokens'] <= r['generation_budget']
        assert r['thinking_final_start'] == r['reasoning_tokens'] + 1
        assert r['output_tokens'] == r['thinking_final_start'] + r['visible_tokens'] + 1
    objects = {}
    for line in (Path(cfg['source']) / 'test.objects.jsonl').read_bytes().splitlines():
        record = json.loads(line, parse_float=Decimal)
        if record['scene'] in cfg['scenes']:
            objects[record['world']] = record['obj']
    scene, = cfg['scenes']
    a, b = (meta['checks'][scene + '/' + w + '/open'] for w in ('original', 'changed'))
    for arm, digest in a['embedding_sha256'].items():
        assert (digest == b['embedding_sha256'][arm]) == (arm == 'place_blank')
    checks = {}
    for world, obj in objects.items():
        columns = [json.loads(k) for k in obj['axes'][1]['labels']]
        assert all(d1 == d2 and (x, y) == ('F', 'G') for (d1, x), (d2, y) in zip(columns[::2], columns[1::2], strict=True))
        names = obj['axes'][0]['labels']
        pairs = [(name, columns[i][0], row[i], row[i + 1]) for name, row in zip(names, obj['values'], strict=True)
                 for i in range(0, len(columns), 2)]
        gap = max(pairs, key=lambda v: abs(v[2] - v[3]))
        checks[world] = dict(industries=len(names), pairs=len(pairs), same_sign=sum(f*g > 0 for _, _, f, g in pairs),
            peak=max(max(f, g) for _, _, f, g in pairs),
            widest_difference=dict(industry=gap[0], date=gap[1], F=gap[2], G=gap[3], gap=abs(gap[2]-gap[3])),
            always_G_above_F=[k for k in names if all(g > f for n, _, f, g in pairs if n == k)],
            FabPr_G_above_F=sum(n == 'FabPr' and g > f for n, _, f, g in pairs),
            last_date_positive=[sum(v[i] > 0 for v in obj['values']) for i in (-2, -1)],
            quoted_rows=[v for v in pairs if v[0] in ('FabPr', 'Steel', 'Cnstr')])
    return dict(status=stop['status'], interrupted=stop['current'], physical_generations=len(rows),
                by_condition=Counter(x['label'] for x in rows), no_completed_answer=sorted(set(contracts) - {r['label'] for r in rows}),
                natural=sum(x['stop'] == 'eos' for x in rows), reasoning_tokens=sum(x['reasoning_tokens'] for x in rows),
                visible_tokens=sum(x['visible_tokens'] for x in rows), completed_seconds=sum(x['seconds'] for x in rows),
                peak_allocated=max(x['peak_allocated'] for x in rows), checks=checks)


if __name__ == '__main__':
    print(json.dumps(replay('native760-nf4'), ensure_ascii=False, indent=2, default=str))
