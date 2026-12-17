"""Apply the unchanged 761 decoder to complete numerical panels without view-specific cues."""
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch
from transformers import AutoTokenizer

import run
from prepare import store
from scripts.qwen_perception_interface import load_adapter, object_layout, render_object
from tensor_semantics.qwen import chat_frame

ROOT = Path('records/qwen-evidence/perception-interior-762')


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def render_inputs(cases, tok, before, adapter, embedding, scene):
    checks = {}
    for world, obj in cases.items():
        layout = object_layout(obj, tok, 'soft', before, adapter=adapter)
        positions = torch.tensor([[i, i+1] for i in layout.slots], dtype=torch.long).flatten()
        text = render_object(obj, tok, 'text', adapter=None, embedding=embedding, before=before)
        soft = render_object(obj, tok, 'soft', adapter=adapter, embedding=embedding, before=before)
        blank = soft.index_fill(0, positions, 0)
        assert len(soft) == len(layout.ids) and len(positions) == 2 * len(layout.observed)
        observed = sum(layout.observed)
        checks[world] = dict(embedding_sha256={}, positions={}, observed=observed,
                             missing=len(layout.slots)-observed, zeros=sum(v == 0 and seen for v, seen in
                                                                        zip(layout.raw, layout.observed, strict=True)))
        for arm, tensor in (('text', text), ('soft', soft), ('zero', blank)):
            assert torch.isfinite(tensor).all()
            store(f'{scene}/{world}-{arm}.npy', tensor)
            checks[world]['embedding_sha256'][arm] = sha256(tensor.view(torch.uint16).numpy()).hexdigest()
            checks[world]['positions'][arm] = len(tensor)
    a, b = checks['original'], checks['interior']
    assert a['positions'] == b['positions']
    for k, h in a['embedding_sha256'].items():
        assert (h == b['embedding_sha256'][k]) == (k == 'zero')
    return checks


@torch.inference_mode()
def main():
    start = time.monotonic()
    plan = read(ROOT / 'protocol.json')
    parent = read(plan['parent'])
    info = read(run.PRE / 'reference.json')
    assert sha(plan['parent']) == plan['parent_sha256'] == info['plan']
    assert all(parent[k] == plan[k] for k in ('context', 'sampling', 'base', 'revision'))
    assert all(sha(ROOT / 'data' / f) == h for f, h in plan['input_sha256'].items())
    assert sha(plan['numeric']['path']) == plan['numeric']['sha256']
    tok = AutoTokenizer.from_pretrained('base', use_fast=True)
    before, after = chat_frame(tok, thinking=True)
    assert after.rstrip().endswith('<think>')
    info['suffix'] = {'True': tok.encode('\n' + plan['question'] + after, add_special_tokens=False)}
    panels = list(map(json.loads, (ROOT / 'data/objects.jsonl').read_bytes().splitlines()))
    adapter = load_adapter(plan['numeric']['path'], 'cpu')
    run.OUT = Path('output762')
    run.OUT.mkdir(exist_ok=True)
    model = run.Decoder(info)
    run.calibrate(model, info)
    emb = torch.from_numpy(model.embed.view(np.uint16)).view(torch.bfloat16)
    embedding = torch.nn.Embedding.from_pretrained(emb, freeze=True)
    cache = run.PRE
    path = run.OUT / 'predictions.jsonl'
    outputs = list(map(json.loads, path.read_bytes().splitlines())) if path.exists() else []
    order = [(s, c, w) for s in plan['scenes'] for c in plan['conditions'] for w in plan['worlds']
             if c[1] != 'zero' or w == 'original']
    assert [(x['scene'], x['label'], x['world']) for x in outputs] == [(s, c[0], w) for s, c, w in order[:len(outputs)]]
    meta = dict(protocol=sha(ROOT / 'protocol.json'), checks={}, suffix=info['suffix']['True'], eos=info['eos'])
    with path.open('a', encoding='utf8') as f:
        for scene in plan['scenes']:
            run.PRE = cache / scene
            run.PRE.mkdir(exist_ok=True)
            subset = {x['world']: x['obj'] for x in panels if x['scene'] == scene}
            info['checks'] = render_inputs(subset, tok, before, adapter, embedding, scene)
            meta['checks'][scene] = info['checks']
            run.save('inputs.json', meta)
            for s, condition, world in order[len(outputs):]:
                if s != scene:
                    break
                row = run.run_one(model, tok.backend_tokenizer, info, dict(plan, scenes=[scene]), condition, world)
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                f.flush()
                outputs.append(row)
                print(row['id'], row['stop'], row['output_tokens'], row['visible_tokens'], flush=True)
    assert len(outputs) == len(order)
    meta.update(predictions=sha(path), completed=[v['id'] for v in outputs], seconds=time.monotonic() - start,
                stats=model.stats(), device=model.device.device_kind)
    run.save('summary.json', meta)


if __name__ == '__main__':
    main()
