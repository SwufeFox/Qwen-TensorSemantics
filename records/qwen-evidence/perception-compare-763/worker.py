"""Two full labeled panels with native reasoning, no learned task head or question-dependent filtering."""
from hashlib import sha256
import json
from pathlib import Path
import time

import torch
from transformers import AutoTokenizer

import run
from prepare import store
from scripts.qwen_perception_interface import load_adapter, object_layout, render_object
from scripts.qwen_perception_places import load_places
from tensor_semantics.qwen import chat_frame
from worker762 import read, sha

ROOT = Path('records/qwen-evidence/perception-compare-763')


def render_pair(objects, tokenizer, before, cfg, embedding):
    soft = load_adapter(cfg['numeric']['path'], 'cpu')
    digits = load_places(Path(cfg['digits']['path']), 'cpu')
    assert digits.native_notation
    result = {}
    for world, order in zip(cfg['worlds'], [('original', 'interior'), ('interior', 'original')], strict=True):
        meta = dict(order=order, embedding_sha256={}, positions={}, panel_lengths={})
        result[world] = meta
        parts = {c[1]: [] for c in cfg['conditions']}
        for item, start in zip(order, (before + cfg['opening'], cfg['separator']), strict=True):
            obj = objects[item]
            for arm, adapter in [('soft', soft), ('place', digits), ('text', None)]:
                x = render_object(obj, tokenizer, arm, adapter=adapter, embedding=embedding, before=start)
                parts[arm].append(x)
                if arm == 'soft':
                    layout = object_layout(obj, tokenizer, arm, start, adapter=adapter)
                    pos = torch.tensor([[i, i+1] for i in layout.slots], dtype=torch.long).flatten()
                    assert len(pos) == 2 * sum(map(len, obj['values']))
                    parts['zero'].append(x.index_fill(0, pos, 0))
        for arm, tensors in parts.items():
            pair = torch.cat(tensors)
            assert torch.isfinite(pair).all()
            meta['embedding_sha256'][arm] = sha256(pair.view(torch.uint16).numpy()).hexdigest()
            meta['positions'][arm] = len(pair)
            meta['panel_lengths'][arm] = list(map(len, tensors))
            store(f'comparison/{world}-{arm}.npy', pair)
    a, b = result.values()
    assert a['positions'] == b['positions'] and a['panel_lengths'] == b['panel_lengths']
    assert all((value == b['embedding_sha256'][k]) == (k == 'zero') for k, value in a['embedding_sha256'].items())
    return result


@torch.inference_mode()
def main():
    start = time.monotonic()
    cfg = read(ROOT / 'protocol.json')
    parent = read(cfg['parent'])
    assert sha(cfg['parent']) == cfg['parent_sha']
    assert all(parent[k] == cfg[k] for k in ('context', 'sampling', 'seed', 'base', 'revision'))
    assert all(sha(cfg[k]['path']) == cfg[k]['sha256'] for k in ('numeric', 'digits'))
    source = Path(cfg['parent']).parent / 'data/objects.jsonl'
    assert sha(source) == cfg['input_sha']
    tables = {v['world']: v['obj'] for v in map(json.loads, source.read_bytes().splitlines()) if v['scene'] == cfg['scene']}
    info = read(run.PRE / 'reference.json')
    run.OUT = Path('output763')
    run.OUT.mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained('base', use_fast=True)
    before, after = chat_frame(tok, thinking=True)
    assert after.rstrip().endswith('<think>')
    info['suffix'] = {'True': tok.encode('\n' + cfg['question'] + after, add_special_tokens=False)}
    decoder = run.Decoder(info)
    run.calibrate(decoder, info)
    run.PRE = run.PRE / 'comparison'
    run.PRE.mkdir(exist_ok=True)
    embedding = torch.nn.Embedding.from_pretrained(torch.from_numpy(decoder.embed.view('uint16')).view(torch.bfloat16))
    checks = render_pair(tables, tok, before, cfg, embedding)
    info['checks'] = checks
    meta = dict(protocol=sha(ROOT / 'protocol.json'), checks=checks, suffix=info['suffix']['True'], eos=info['eos'])
    run.save('inputs.json', meta)
    f = run.OUT / 'predictions.jsonl'
    order = [(c, w) for c in cfg['conditions'] for w in cfg['worlds'] if c[1] != 'zero' or w == cfg['worlds'][0]]
    outputs = list(map(json.loads, f.read_bytes().splitlines())) if f.exists() else []
    assert [(x['label'], x['world']) for x in outputs] == [(c[0], w) for c, w in order[:len(outputs)]]
    with f.open('a', encoding='utf8') as stream:
        for c, world in order[len(outputs):]:
            row = run.run_one(decoder, tok.backend_tokenizer, info, dict(cfg, scenes=[cfg['scene']]), c, world)
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush()
            outputs.append(row)
            print(row['id'], row['stop'], row['output_tokens'], row['visible_tokens'], flush=True)
    meta.update(predictions=sha(f), completed=[v['id'] for v in outputs], seconds=time.monotonic() - start,
                stats=decoder.stats(), device=decoder.device.device_kind)
    run.save('summary.json', meta)


if __name__ == '__main__':
    main()
