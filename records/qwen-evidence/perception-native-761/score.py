"""Offline replay of TPU deliveries and the two blinded readings. No model calls."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent
RUN = 'v5e-bf16'
ENV = ROOT / 'evaluation' / RUN
OUT = ROOT / 'output' / RUN
REF = ROOT.parent / 'perception-deepseek-759'
PRIOR = ROOT.parent / 'perception-native-760'
ref = runpy.run_path(str(REF / 'score.py'))
read, rows = ref['read'], ref['rows']


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def verified():
    cfg = read(ENV / 'protocol.json')
    meta = read(ENV / 'reference.json')['meta']
    summary = read(OUT / 'summary.json')
    for name, h in read(ENV / 'inputs.json').items():
        path = PRIOR / 'worker.py' if name == 'worker760.py' else Path(name)
        assert sha(path) == h, path
    assert sha(ENV / 'protocol.json') == meta['plan'] == summary['plan']
    assert sha(OUT / 'predictions.jsonl') == summary['predictions']
    assert read(ENV / 'calibration.json') == summary['checks']
    for pair in summary['checks'].values():
        assert all(v['cosine'] >= 0.98 and v['total_variation'] <= 0.15 for v in pair)
    assert cfg['precision'] == 'bf16' and cfg['context'] == 262144
    assert cfg['sampling']['top_k'] == 20 and cfg['sampling']['top_p'] == 0.95
    scene, = cfg['scenes']
    a, b = (meta['checks'][world] for world in ('original', 'changed'))
    for arm, digest in a['embedding_sha256'].items():
        assert (digest == b['embedding_sha256'][arm]) == (arm == 'place_blank')
    actual = rows(OUT / 'predictions.jsonl')
    expected = [(label, arm, lang, thinking, world) for label, arm, lang, thinking in cfg['conditions']
                for world in ('original', 'changed') if world == 'original' or arm != 'place_blank']
    assert [r['id'] for r in actual] == summary['completed']
    assert len(actual) == len(expected) == len(set(summary['completed']))
    for x, contract in zip(actual, expected, strict=True):
        assert tuple(x[k] for k in ('label', 'arm', 'language', 'thinking', 'world')) == contract
        assert x['id'] == '/'.join([x['label'], scene, x['world'], 'open'])
        assert x['object_positions'] == meta['checks'][x['world']]['positions'][x['arm']]
        assert x['input_positions'] == x['object_positions'] + len(meta['suffix'][str(x['thinking'])])
        assert x['input_positions'] + x['generation_budget'] == cfg['context'] and x['seed'] == cfg['seed']
        end = x['stop'] == 'eos'
        assert (x['eos_id'] in meta['eos']) == end
        assert end or (x['stop'] == 'context' and x['generation_budget'] == x['output_tokens'])
        assert x['output_tokens'] <= x['generation_budget']
        assert x['visible_tokens'] == len(x['final_ids'])
        start = x['thinking_final_start']
        if start is None:
            assert x['thinking'] and not x['response'] and not x['visible_tokens']
        else:
            assert start == x['reasoning_tokens'] + int(x['thinking'])
        assert x['output_tokens'] == (x['reasoning_tokens'] + x['visible_tokens'] + int(end)
                                      + int(x['thinking'] and start is not None))
    return cfg, actual


def enrollment():
    cfg, actual = verified()
    scene, = cfg['scenes']
    prior = rows(PRIOR / 'gpu/native760-nf4/predictions.jsonl')
    collected = []
    for group, records in [('tpu', actual), ('t4', prior)]:
        for row in records:
            assert row['scene'] == scene
            label = group + '/' + row['label']
            # Matched masks have identical binary prefixes, prompts, weights and seed.
            worlds = ('original', 'changed') if row['arm'] == 'place_blank' else [row['world']]
            for world in worlds:
                collected.append(dict(arm=label, world=world, text=row['response'].strip(), stop=row['stop']))
    ref_cfg = read(Path(read(REF / 'protocol.json')['source']))
    assert ref_cfg['hashes'] == cfg['hashes'] and ref_cfg['first_prompt'] == cfg['question']
    for row in ref['deliveries'](ref['ledger']()):
        if row['scene'] == scene and row['arm'] == 'max/open':
            collected.append(dict(arm='deepseek/max', world=row['world'], text=row['text'], stop=row['stop']))
    for r in collected:
        r.update(scene=scene, id='/'.join((r['arm'], scene, r['world'])))
    assert len({r['id'] for r in collected}) == len(collected)
    assert all({x['world'] for x in entries} == {'original', 'changed'} for entries in ref['groups'](collected, 'arm').values())
    return collected


def checks(items):
    return items + [dict(x, id='other/' + x['id'], world='changed' if x['world'] == 'original' else 'original')
                    for x in items]


def score():
    _, actual = verified()
    items = enrollment()
    trials = checks(items)
    facts = ref['reviewed'](trials, ROOT / 'review', ref['evidence_tables']())
    readings = {}
    for role in ('primary', 'replicate'):
        report = defaultdict(dict)
        for row in items:
            key = row['id']
            own = facts[role, key]
            other = facts[role, 'other/' + key]
            report[row['arm']][row['world']] = dict(factual=own['factual'],
                specific=own['factual'] and not other['factual'], opposite_table=other['factual'],
                quote_error=own['false_quote'], scope=own['false_direction_or_scope'],
                unsupported=own['unsupported_inference'], cited_relationship=own['supported_relation'],
                within_limit=own['within_limit'], reasons=own['deduction'])
        readings[role] = report
    usage = {}
    for label, obs in ref['groups'](actual, 'label').items():
        usage[label] = dict(requests=len(obs), seconds=sum(v['seconds'] for v in obs),
            prefill_seconds=sum(v['prefill_seconds'] for v in obs),
            inputs=[v['input_positions'] for v in obs], reasoning=[v['reasoning_tokens'] for v in obs],
            visible=[v['visible_tokens'] for v in obs], stopped=sum(v['stop'] == 'eos' for v in obs),
            truncated=sum(v['stop'] == 'context' for v in obs), empty=sum(not v['response'].strip() for v in obs),
            beyond_short_limit=sum(v['thinking'] and v['reasoning_tokens'] >= 4096 for v in obs))
    return dict(physical_requests=len(actual), usage=usage, readings=readings, comparisons=len(trials),
                agreement=sum(facts['primary', x['id']]['factual'] == facts['replicate', x['id']]['factual'] for x in trials))


if __name__ == '__main__':
    print(json.dumps(score(), indent=2, ensure_ascii=False, allow_nan=False))
