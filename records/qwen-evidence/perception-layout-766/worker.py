"""Cross seed and lossless layout changes using the unmodified 763 inputs and 761 decoder."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch
from transformers import AutoTokenizer

import run
from prepare import store
from scripts.qwen_perception_interface import load_adapter, object_layout, layout_embeddings
from tensor_semantics.qwen import chat_frame
from worker762 import read, sha

ROOT = Path('records/qwen-evidence/perception-layout-766')


def transpose(obj):
    return dict(obj, axes=obj['axes'][::-1], values=[list(row) for row in zip(*obj['values'], strict=True)])


def render(tables, tok, before, cfg, embedding, cache, baseline):
    adapter = load_adapter(cfg['numeric']['path'], 'cpu')
    checks, diagnostics = {}, {}
    for layout in ('as_shown', 'transposed'):
        work = cache / ('comparison' if layout == 'as_shown' else layout)
        work.mkdir(exist_ok=True)
        views = {w: obj if layout == 'as_shown' else transpose(obj) for w, obj in tables.items()}
        identities = defaultdict(set)
        codes = {}
        raw = {k: [v for row in obj['values'] for v in row] for k, obj in views.items()}
        checks[layout] = {}
        for world in cfg['worlds']:
            expected = baseline['checks'][world]
            order = expected['order']
            meta = dict(order=order, embedding_sha256={}, positions={}, panel_lengths={})
            chunks = {k: [] for k in ('soft', 'text', 'zero')}
            for key, start in zip(order, (before + cfg['opening'], cfg['separator']), strict=True):
                obj = views[key]
                view = object_layout(obj, tok, 'soft', start, adapter=adapter)
                values = raw[key]
                assert view.raw == values and all(view.observed) and len(view.slots) == len(values)
                soft = layout_embeddings(view, embedding, adapter)
                bits = soft.view(torch.uint16).numpy()
                ids = [sha256(bits[i:i+2]).digest() for i in view.slots]
                assert ids == codes.setdefault(key, ids)
                for h, value in zip(ids, values, strict=True):
                    identities[h].add(value)
                places = torch.tensor(view.slots, dtype=torch.long)
                blank = soft.index_fill(0, torch.stack((places, places+1), dim=1).flatten(), 0)
                chunks['soft'].append(soft)
                chunks['zero'].append(blank)
                chunks['text'].append(layout_embeddings(object_layout(obj, tok, 'text', start), embedding))
            for arm, parts in chunks.items():
                prefix = torch.cat(parts)
                assert torch.isfinite(prefix).all()
                h = sha256(prefix.view(torch.uint16).numpy()).hexdigest()
                meta['positions'][arm] = len(prefix)
                meta['panel_lengths'][arm] = list(map(len, parts))
                meta['embedding_sha256'][arm] = h
                if layout == 'as_shown':
                    assert h == expected['embedding_sha256'][arm]
                else:
                    store(f'{layout}/{world}-{arm}.npy', prefix)
            checks[layout][world] = meta
        first, second = checks[layout].values()
        assert first['positions'] == second['positions']
        for k, h in first['embedding_sha256'].items():
            assert (h == second['embedding_sha256'][k]) == (k == 'zero')
        changes = zip(raw['original'], raw['interior'], strict=True)
        changed = [i for i, (a, b) in enumerate(changes) if a != b]
        diagnostics[layout] = dict(unique_pairs=len(identities), mixed_values=sum(len(v) > 1 for v in identities.values()),
                                   changed_cells=len(changed), changed_pairs=sum(codes['original'][i] != codes['interior'][i] for i in changed))
    return checks, diagnostics


@torch.inference_mode()
def main():
    start = time.monotonic()
    plan = read(ROOT / 'protocol.json')
    assert sha(plan['source']) == plan['source_sha256'] and sha(plan['baseline']) == plan['baseline_sha256']
    cfg, baseline = read(plan['source']), read(plan['baseline'])
    assert baseline['protocol'] == plan['source_sha256'] and plan['question'] == cfg['question']
    source = Path(cfg['parent']).parent / 'data/objects.jsonl'
    assert sha(source) == cfg['input_sha'] and sha(cfg['numeric']['path']) == cfg['numeric']['sha256']
    tables = {v['world']: v['obj'] for v in map(json.loads, source.read_bytes().splitlines()) if v['scene'] == cfg['scene']}
    assert all(transpose(transpose(t)) == t for t in tables.values())
    tok = AutoTokenizer.from_pretrained('base', use_fast=True)
    before, after = chat_frame(tok, thinking=True)
    cache = run.PRE
    info = read(cache / 'reference.json')
    run.OUT = Path('output766')
    run.OUT.mkdir(exist_ok=True)
    model = run.Decoder(info)
    run.calibrate(model, info)
    embedding = torch.nn.Embedding.from_pretrained(torch.from_numpy(model.embed.view(np.uint16)).view(torch.bfloat16))
    info['suffix'] = {'True': tok.encode('\n' + cfg['question'] + after, add_special_tokens=False)}
    assert info['suffix']['True'] == baseline['suffix'] and after.rstrip().endswith('<think>')
    checks, diagnostics = render(tables, tok, before, cfg, embedding, cache, baseline)
    meta = dict(protocol=sha(ROOT / 'protocol.json'), checks=checks, fidelity=diagnostics, suffix=baseline['suffix'], eos=info['eos'])
    run.save('inputs.json', meta)
    conditions = {v[0]: v[1:] for v in cfg['conditions']}
    order = [(layout, arm, seed, w) for layout, arm, seed in plan['treatments'] for w in cfg['worlds']
             if arm != 'no_values' or w == cfg['worlds'][0]]
    path = run.OUT / 'predictions.jsonl'
    outputs = list(map(json.loads, path.read_bytes().splitlines())) if path.exists() else []
    assert [(v['layout'], v['condition'], v['seed'], v['world']) for v in outputs] == order[:len(outputs)]
    with path.open('a', encoding='utf8') as stream:
        for layout, arm, seed, world in order[len(outputs):]:
            run.PRE = cache / ('comparison' if layout == 'as_shown' else layout)
            info['checks'] = checks[layout]
            condition = [f'{layout}-{arm}-{seed}', *conditions[arm]]
            row = run.run_one(model, tok.backend_tokenizer, info, dict(cfg, scenes=[cfg['scene']], seed=seed), condition, world)
            row.update(layout=layout, condition=arm)
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush()
            outputs.append(row)
            print(row['id'], row['stop'], row['output_tokens'], flush=True)
    meta.update(predictions=sha(path), completed=[v['id'] for v in outputs], seconds=time.monotonic()-start,
                stats=model.stats(), device=model.device.device_kind)
    run.save('summary.json', meta)


if __name__ == '__main__':
    main()
