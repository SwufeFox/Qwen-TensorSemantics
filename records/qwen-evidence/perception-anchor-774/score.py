"""Verify the direct numerics path against byte-identical 771 content and both masks."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
from struct import pack

ROOT = Path(__file__).resolve().parent
REF = ROOT.parent / 'perception-qwen27-771'
checks = runpy.run_path(str(REF / 'score.py'))
read, digest = checks['read'], checks['digest']
OUT = ROOT / 'output'


def verify(visible_only=False):
    plan = read(ROOT / 'protocol.json')
    assert all(digest(f) == value for f, value in plan['inputs'].items())
    cfg, _, prompts, _ = checks['prompt_proof']()
    assert all(cfg[k] == plan[k] for k in ('context','seed','sampling'))
    archive = ROOT / 'evaluation'
    delivered = read(archive / 'partial.json')['delivered']
    previous = read(archive / 'interruption.json')
    raw = b''.join((json.dumps(v, ensure_ascii=False, allow_nan=False) + '\n').encode() for v in delivered)
    assert sha256(raw).hexdigest() == previous['finalized_before_interruption']
    assert [v['id'] for v in delivered] == previous['delivered']
    if visible_only:
        meta = read(archive / 'input-checks.json')
        cal = read(archive / 'prefill-checks.json')['vector_vs_token']
        rows = delivered
        arms = ['place']
    else:
        meta = read(OUT / 'summary.json')
        assert all(digest(OUT/k) == h for k,h in read(OUT / 'receipt.json')['remote_sha256'].items())
        assert meta['predictions'] == digest(OUT / 'predictions.jsonl')
        assert meta['checks'] == read(OUT / 'inputs.json')['checks'] == read(archive / 'input-checks.json')['checks']
        cal = read(OUT / 'calibration.json')['vector_vs_token']
        rows = list(map(json.loads,(OUT / 'predictions.jsonl').read_bytes().splitlines()))
        assert rows[:len(delivered)] == delivered
        assert [v['id'] for v in rows] == meta['completed']
        arms = plan['conditions']
    assert meta['protocol'] == digest(ROOT / 'protocol.json')
    assert meta['engine'] == cfg['engine'] and meta['context'] == cfg['context']
    assert meta['prompts'] == digest(REF / 'evaluation/prompts.json')
    assert meta['weights']['sha256'] == cfg['weights']['sha256']
    assert meta['weights']['bytes'] == cfg['weights']['size']
    sequence = [(arm,w) for arm in arms for w in plan['orders']]
    for row, (arm, w) in zip(rows, sequence, strict=True):
        assert row['id'] == f'{arm}/next20/{w}/AB'
        assert row['condition'] == arm and row['world'] == w and row['mask'] == (arm == 'place_blank')
        proof = meta['checks'][w]
        ids = prompts['ids'][f'next20/{w}/AB']
        assert proof['positions'] == len(ids) == row['input_positions']
        assert row['carrier_ids_sha256'] == sha256(pack(f'<{len(ids)}I', *ids)).hexdigest()
        assert row['vector_sha256'] == proof['vector_sha256'][arm]
        assert cal[w]['text']['total_variation'] < 0.01 and cal[w]['text']['cosine'] > 0.999
        assert len(proof['digit_positions']) == len(set(proof['digit_positions']))
        assert row['seed'] == cfg['seed'] and row['thinking']
        assert row['visible_tokens'] == len(row['final_ids'])
        assert row['output_tokens'] == row['reasoning_tokens'] + row['visible_tokens'] + int(row['thinking_final_start'] is not None) + int(row['stop'] == 'eos')
        assert row['input_positions'] + row['generation_budget'] == 262144
        assert (row['stop'] == 'eos') == (row['eos_id'] in prompts['eos'])
        assert row['output_tokens'] <= row['generation_budget']
        assert row['stop'] == 'eos' or (row['stop'] == 'context' and row['output_tokens'] == row['generation_budget'])
    return rows, meta, cal


def score(visible_only=False):
    rows, meta, cal = verify(visible_only)
    masks = [meta['checks'][world]['vector_sha256']['place_blank'] for world in meta['checks']]
    positions = list(meta['checks'].values())
    source = read(ROOT.parent / 'perception-replication-769/objects.json')
    a,b = (source[k]['values'] for k in ('original','interior'))
    length_leaks = sum(len(str(x)) != len(str(y)) for u,v in zip(a,b,strict=True) for x,y in zip(u,v,strict=True))
    tags = read(ROOT / 'review/visible-pair.json')['claims']
    if not visible_only:
        tags.update(read(ROOT / 'review/masked.json')['claims'])
    factual = checks['decisions'](ROOT, rows, annotations=tags)
    outcomes = [factual[v['id']] for v in rows if not v['mask']]
    guesses = {v['world']:tags[v['id']]['comparisons'] for v in rows if v['mask']}
    return dict(scope='visible_only' if visible_only else 'complete', answers=factual, both_orders=all(v['whole'] for v in outcomes),
                recurring=sorted(set.intersection(*(set(v['supported']) for v in outcomes))),
                strict=all(v['strict'] for v in outcomes), digit_positions=[len(v['digit_positions']) for v in positions],
                changed_vectors=[v['changed_vectors'] for v in positions], nearest_correct=[v['nearest_correct'] for v in positions],
                max_l2=max(v['max_l2'] for v in positions), precision_leaks_per_panel=length_leaks,
                masked_identical=len(set(masks)) == 1, masked_directions=guesses,
                first_step_tv={w:{a:c['total_variation'] for a,c in record.items()} for w,record in cal.items()},
                eos=sum(v['stop'] == 'eos' for v in rows), seconds=sum(v['seconds'] for v in rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--visible-only', action='store_true', help='Replay the original two delivered numeric inputs only.')
    print(json.dumps(score(parser.parse_args().visible_only), indent=2, ensure_ascii=False, allow_nan=False))
