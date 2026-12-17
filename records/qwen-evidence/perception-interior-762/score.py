"""Recompute attribution without handing the answer to any generator or evaluator."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
EV = ROOT / 'evaluation'
REV = ROOT / 'review'
OUT = ROOT / 'output'


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return list(map(json.loads, path.read_bytes().splitlines()))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def inputs():
    cfg = read(ROOT / 'protocol.json')
    assert digest(Path(cfg['parent'])) == cfg['parent_sha256']
    assert digest(ROOT / 'panels.py') == cfg['source_builder_sha256']
    assert all(digest(DATA / k) == h for k, h in cfg['input_sha256'].items())
    panels, counts = runpy.run_path(str(ROOT / 'panels.py'))['build']()
    assert panels == rows(DATA / 'objects.jsonl') and counts == read(DATA / 'audit.json')
    audit = runpy.run_path(str(ROOT / 'evidence.py'))['evidence']
    summaries = read(EV / 'arithmetic.json')
    tables = {}
    for row in panels:
        key = row['scene'] + '/' + row['world']
        assert summaries[key] == audit(row['obj'])
        tables[key] = dict(table=row['obj'], reviewer_only=summaries[key])
    return cfg, tables


def outputs(cfg):
    recs = rows(OUT / 'predictions.jsonl')
    summary = read(OUT / 'summary.json')
    assert summary['predictions'] == digest(OUT / 'predictions.jsonl')
    assert summary['protocol'] == digest(ROOT / 'protocol.json')
    assert [r['id'] for r in recs] == summary['completed']
    assert read(OUT / 'calibration.json') == read(ROOT.parent / 'perception-native-761/output/v5e-bf16/calibration.json')
    planned = [(scene, c, w) for scene in cfg['scenes'] for c in cfg['conditions'] for w in cfg['worlds']
               if c[1] != 'zero' or w == 'original']
    assert len(recs) == len(planned) == len(set(summary['completed']))
    for scene in cfg['scenes']:
        a, b = (summary['checks'][scene][w] for w in cfg['worlds'])
        counts = read(DATA / 'audit.json')[scene]
        for v in (a, b):
            assert (v['observed'], v['missing'], v['zeros']) == (counts['observations'], counts['missing'], counts['zeros'])
            assert v['positions']['soft'] == v['positions']['zero']
        assert a['positions'] == b['positions']
        for arm, h in a['embedding_sha256'].items():
            assert (h == b['embedding_sha256'][arm]) == (arm == 'zero')
    for row, (scene, condition, world) in zip(recs, planned, strict=True):
        assert row['scene'] == scene and row['world'] == world
        assert row['id'] == '/'.join((condition[0], scene, world, 'open'))
        assert [row[k] for k in ('label', 'arm', 'language', 'thinking')] == condition
        assert row['seed'] == cfg['seed']
        assert row['input_positions'] + row['generation_budget'] == cfg['context']
        assert row['input_positions'] == len(summary['suffix']) + summary['checks'][scene][world]['positions'][row['arm']]
        assert row['output_tokens'] == row['reasoning_tokens'] + len(row['final_ids']) + int(row['thinking_final_start'] is not None) + int(row['stop'] == 'eos')
        assert row['visible_tokens'] == len(row['final_ids'])
        assert (row['stop'] == 'eos') == (row['eos_id'] in summary['eos'])
        assert row['stop'] == 'eos' or row['stop'] == 'context' and row['output_tokens'] == row['generation_budget']
        assert row['output_tokens'] <= row['generation_budget']
    dsplan = read(EV / 'reference-plan.json')
    assert dsplan['protocol'] == summary['protocol']
    assert dsplan['parameters']['reasoning_effort'] == 'max'
    assert dsplan['parameters']['max_tokens'] == dsplan['model']['max_output_tokens']
    strong = rows(OUT / 'deepseek.jsonl')
    assert len(strong) == len(cfg['scenes']) * 2
    for row, binding in zip(strong, dsplan['requests'], strict=True):
        assert all(row[k] == v for k, v in binding.items())
        assert row['model'] == dsplan['model']['id']
        recs.append(dict(id='max/' + row['scene'] + '/' + row['world'] + '/open', label='max',
                          scene=row['scene'], world=row['world'], response=row['response'] or '',
                          stop='eos' if row['finish'] == 'stop' else row['finish'], seconds=row['seconds'],
                          input_positions=row['usage']['prompt_tokens'], output_tokens=row['usage']['completion_tokens'],
                          reasoning_tokens=row['usage']['completion_tokens_details']['reasoning_tokens']))
    return recs


def ratings(tables, recs):
    index = read(REV / 'key.json')
    marks = read(REV / 'ratings.json')
    assert index.keys() == marks.keys()
    by_id = {v['id']: v for v in recs}
    assigned = defaultdict(dict)
    for key, binding in index.items():
        item = by_id[binding['id']]
        packet = dict(A=tables[item['scene'] + '/' + binding['A']], B=tables[item['scene'] + '/' + binding['B']],
                      answer=item['response'].strip())
        assert sha256(json.dumps(packet, ensure_ascii=False, allow_nan=False).encode()).hexdigest() == binding['sha256']
        assert {binding['A'], binding['B']} == {'original', 'interior'}
        vote = marks[key]
        position = 'A' if binding['A'] == item['world'] else 'B'
        assert position not in assigned[item['id']]
        assigned[item['id']][position] = dict(choice=binding.get(vote['choice'], vote['choice']),
                                              grounded=vote['factual_' + position],
                                              issue=vote['issue'], evidence=vote['evidence'])
    assert assigned.keys() == by_id.keys() and all(v.keys() == {'A','B'} for v in assigned.values())
    return assigned


def score():
    cfg, tables = inputs()
    recs = outputs(cfg)
    ballots = ratings(tables, recs)
    result = defaultdict(lambda: defaultdict(dict))
    usage = defaultdict(Counter)
    for row in recs:
        arm, scene, world = (row[k] for k in ('label', 'scene', 'world'))
        stats = usage[arm]
        stats.update({k: row[k] for k in ('input_positions', 'output_tokens', 'reasoning_tokens', 'seconds')})
        stats.update(dict(physical=1, eos=row['stop'] == 'eos', empty=not row['response'].strip()))
        a, b = (ballots[row['id']][side] for side in 'AB')
        delivered = row['stop'] == 'eos' and bool(row['response'].strip())
        selection = a['choice'] if a['choice'] == b['choice'] else 'DISAGREE'
        stats.update(dict(order_agreement=selection != 'DISAGREE'))
        result[arm][scene][world] = dict(selection=selection, own=delivered and selection == world,
                                      factual_both_orders=bool(delivered and a['grounded'] and b['grounded']))
    for arm, panels in result.items():
        if arm == 'no_values':
            # One identical input has no orientation. A source preference here is a false positive.
            for pair in panels.values():
                vote = pair['original']
                vote.pop('own')
                vote.pop('factual_both_orders')
                usage[arm]['spurious_preference'] += vote['selection'] in cfg['worlds']
            continue
        for pair in panels.values():
            assert set(pair) == set(cfg['worlds'])
            usage[arm].update(dict(correct=sum(v['own'] for v in pair.values()),
                                   paired=all(v['own'] for v in pair.values()),
                                   factual=sum(v['factual_both_orders'] for v in pair.values())))
    return dict(aggregate=dict(usage), assignments={k: dict(v) for k, v in result.items()})


if __name__ == '__main__':
    print(json.dumps(score(), ensure_ascii=False, indent=2, allow_nan=False))
