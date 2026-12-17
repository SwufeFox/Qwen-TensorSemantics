"""Rebuild 771 token inputs and isolate the title letters on the held 761 TPU."""
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch
from transformers import AutoTokenizer

import run
from scripts.qwen_perception_interface import load_adapter, object_layout
from tensor_semantics.qwen import chat_frame
from worker762 import read, sha
from worker766 import transpose

ROOT = Path('records/qwen-evidence/perception-labels-772')
OLD = ROOT.parent / 'perception-replication-769'
JAN = ROOT.parent / 'perception-interior-762'


def render(views, order, tok, before, cfg, arm, adapter, titles):
    starts = (before + cfg['opening'].replace('Panel A', 'Panel ' + titles[0]),
              cfg['separator'].replace('Panel B', 'Panel ' + titles[1]))
    return [object_layout(views[panel], tok, arm, start, adapter=adapter).ids
            for panel, start in zip(order, starts, strict=True)]


def inputs(plan, larger, cfg, tok, model, cache, info):
    before, after = chat_frame(tok, thinking=True)
    suffix = tok.encode('\n' + cfg['question'] + after, add_special_tokens=False)
    assert after.rstrip().endswith('<think>') and cfg['question'] == larger['question']
    info['suffix'] = {'True': suffix}
    soft = load_adapter(cfg['numeric']['path'], 'cpu')
    january = {o['world']: o['obj'] for o in map(json.loads, (JAN / 'data/objects.jsonl').read_bytes().splitlines())
               if o['scene'] == cfg['scene']}
    corpus = {'next20': read(OLD / 'objects.json'), 'january': january}
    data, audit = {}, {}
    embed = model.embed.view(np.uint16)
    for scene, tables in corpus.items():
        views = {k: transpose(v) for k, v in tables.items()}
        if scene == 'next20':
            base = read('output769/summary.json')
            old = base['checks']['date']
            folder = cache / 'replication769/date/comparison'
        else:
            base = read('output766/summary.json')
            old = base['checks']['transposed']
            folder = cache / 'transposed'
        assert suffix == base['suffix'] and info['eos'] == base['eos']
        for world in plan['worlds']:
            parent = old[world]
            order = parent['order']
            for arm in (('text', 'soft') if scene == 'next20' else ('text',)):
                orig = render(views, order, tok, before, cfg, arm, soft, 'AB')
                assert list(map(len, orig)) == parent['panel_lengths'][arm]
                ids = orig[0] + orig[1]
                path = folder / f'{world}-{arm}.npy'
                prev = np.load(path, allow_pickle=False)
                orig_hash = sha256(prev).hexdigest()
                assert orig_hash == parent['embedding_sha256'][arm]
                if arm == 'text':
                    assert np.array_equal(prev, embed[ids])
                    data[f'{scene}/{world}/AB'] = ids + suffix
                if scene == 'january':
                    continue
                changed = render(views, order, tok, before, cfg, arm, soft, 'BA')
                new_ids = changed[0] + changed[1]
                delta = [i for i, (a, b) in enumerate(zip(ids, new_ids, strict=True)) if a != b]
                assert len(delta) == 2 and delta[0] < len(orig[0]) <= delta[1]
                for i, old_token, new_token in zip(delta, [' A', ' B'], [' B', ' A'], strict=True):
                    assert tok.decode([ids[i]]) == old_token and tok.decode([new_ids[i]]) == new_token
                    assert np.array_equal(prev[i], embed[ids[i]])
                    prev[i] = embed[new_ids[i]]
                if arm == 'text':
                    assert np.array_equal(prev, embed[new_ids])
                    data[f'{scene}/{world}/BA'] = new_ids + suffix
                np.save(run.PRE / f'{world}-{arm}.npy', prev, allow_pickle=False)
                entry = audit.setdefault(world, dict(order=order, title_positions={}, positions={},
                                                     embedding_sha256={}, source_sha256={}))
                entry['title_positions'][arm] = delta
                entry['positions'][arm] = len(prev)
                entry['embedding_sha256'][arm] = sha256(prev).hexdigest()
                entry['source_sha256'][arm] = orig_hash
            if scene == 'next20':
                hidden = render(views, order, tok, before, cfg, 'blank', None, 'AB')
                hidden_ids = hidden[0] + hidden[1] + suffix
                assert data.setdefault('next20/hidden/AB', hidden_ids) == hidden_ids
    run.save('prompts.json', dict(ids=data, suffix=suffix, eos=info['eos'], close_id=info['close_id']))
    return audit


@torch.inference_mode()
def main():
    start = time.monotonic()
    plan = read(ROOT / 'protocol.json')
    assert sha(plan['source']) == plan['source_sha256'] and sha(plan['parent']) == plan['parent_sha256']
    larger = read(plan['source'])
    cfg = read(read(plan['parent'])['parent'])
    assert sha(cfg['numeric']['path']) == cfg['numeric']['sha256']
    assert cfg['seed'] == plan['seed'] and cfg['worlds'] == plan['worlds']
    tok = AutoTokenizer.from_pretrained('base', use_fast=True)
    cache = run.PRE
    info = read(cache / 'reference.json')
    run.OUT = Path('output772')
    run.OUT.mkdir(exist_ok=True)
    model = run.Decoder(info)
    run.calibrate(model, info)
    run.PRE = cache / 'relabel772'
    run.PRE.mkdir(exist_ok=True)
    info['checks'] = inputs(plan, larger, cfg, tok, model, cache, info)
    meta = dict(protocol=sha(ROOT / 'protocol.json'), prompts=sha(run.OUT / 'prompts.json'),
                checks=info['checks'], suffix=info['suffix']['True'], eos=info['eos'])
    run.save('inputs.json', meta)
    conditions = {c[0]: c[1:] for c in cfg['conditions']}
    order = [(arm, w) for arm in plan['arms'] for w in plan['worlds']]
    path = run.OUT / 'predictions.jsonl'
    outputs = list(map(json.loads, path.read_bytes().splitlines())) if path.exists() else []
    assert [(v['condition'], v['world']) for v in outputs] == order[:len(outputs)]
    with path.open('a', encoding='utf8') as stream:
        for arm, world in order[len(outputs):]:
            cond = ['BA-' + arm, *conditions[arm]]
            row = run.run_one(model, tok.backend_tokenizer, info, dict(cfg, scenes=['next20']), cond, world)
            row.update(titles='BA', condition=arm)
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush()
            outputs.append(row)
            print(row['id'], row['stop'], row['output_tokens'], flush=True)
    meta.update(predictions=sha(path), completed=[v['id'] for v in outputs], seconds=time.monotonic()-start,
                stats=model.stats(), device=model.device.device_kind)
    run.save('summary.json', meta)


if __name__ == '__main__':
    main()
