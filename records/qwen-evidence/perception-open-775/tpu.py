"""Reuse the single-object 761 TPU decoder without providing any world or reviewer labels."""
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch
from transformers import AutoTokenizer

import prepare
import run
from scripts.qwen_perception_interface import load_adapter, object_layout, render_object
from scripts.qwen_perception_places import load_places
from tensor_semantics.qwen import chat_frame
from worker762 import read, sha

ROOT = Path('records/qwen-evidence/perception-open-775')
PARENT = ROOT.parent / 'perception-compare-763/protocol.json'


@torch.inference_mode()
def main():
    start = time.monotonic()
    cfg, parent = read(ROOT / 'protocol.json'), read(PARENT)
    assert sha(PARENT) == cfg['inputs'][str(PARENT)]
    assert all(cfg[k] == parent[k] for k in ('context','sampling','seed'))
    assert all(sha(parent[k]['path']) == parent[k]['sha256'] for k in ('numeric','digits'))
    tables = read(ROOT / 'objects.json')
    tok = AutoTokenizer.from_pretrained('base', use_fast=True)
    before, after = chat_frame(tok, thinking=True)
    assert after.rstrip().endswith('<think>')
    cache = run.PRE
    info = read(cache / 'reference.json')
    run.OUT = Path('output775')
    run.OUT.mkdir(exist_ok=True)
    model = run.Decoder(info)
    run.calibrate(model, info)
    table = torch.nn.Embedding.from_pretrained(torch.from_numpy(model.embed.view(np.uint16)).view(torch.bfloat16))
    info['suffix'] = {'True': tok.encode('\n' + cfg['question'] + after, add_special_tokens=False)}
    suffix = info['suffix']['True']
    conditions = {c[0]: c[1:] for c in parent['conditions']}
    adapters = dict(text=None, soft=load_adapter(parent['numeric']['path'], 'cpu'),
                    place=load_places(parent['digits']['path'], 'cpu'))
    checks, ids = {}, {}
    for scene, views in tables.items():
        prepare.OUT = cache / 'open775' / scene
        prepare.OUT.mkdir(parents=True, exist_ok=True)
        checks[scene] = {}
        for world, obj in views.items():
            assert not any(v is None for row in obj['values'] for v in row)
            raw = object_layout(obj, tok, 'text', before).ids
            ids[f'{scene}/{world}/single'] = raw + suffix
            masked = object_layout(obj, tok, 'blank', before).ids + suffix
            assert ids.setdefault(f'{scene}/hidden/single', masked) == masked
            view = dict(embedding_sha256={}, positions={})
            checks[scene][world] = view
            for arm, adapter in adapters.items():
                tensor = render_object(obj, tok, arm, adapter=adapter, embedding=table, before=before)
                assert torch.isfinite(tensor).all()
                if arm == 'text':
                    assert torch.equal(tensor, table(torch.tensor(raw)))
                if arm == 'place':
                    assert len(tensor) == len(raw)
                view['embedding_sha256'][arm] = sha256(tensor.view(torch.uint16).numpy()).hexdigest()
                view['positions'][arm] = len(tensor)
                prepare.store(f'{world}-{arm}.npy', tensor)
        a, b = checks[scene].values()
        assert a['positions'] == b['positions'] and all(a['embedding_sha256'][k] != b['embedding_sha256'][k] for k in adapters)
    run.save('prompts.json', dict(ids=ids, suffix=suffix, eos=info['eos'], close_id=info['close_id']))
    meta = dict(protocol=sha(ROOT / 'protocol.json'), objects=sha(ROOT / 'objects.json'), prompts=sha(run.OUT / 'prompts.json'),
                checks=checks, suffix=suffix, eos=info['eos'])
    run.save('inputs.json', meta)
    order = [(name, scene, world) for name in cfg['arms']['9B'] for scene in cfg['scenes'] for world in cfg['worlds']]
    path = run.OUT / 'predictions.jsonl'
    done = list(map(json.loads, path.read_bytes().splitlines())) if path.exists() else []
    assert [(v['label'],v['scene'],v['world']) for v in done] == order[:len(done)]
    with path.open('a', encoding='utf8') as stream:
        for name, scene, world in order[len(done):]:
            run.PRE = cache / 'open775' / scene
            info['checks'] = checks[scene]
            row = run.run_one(model, tok.backend_tokenizer, info, dict(cfg, scenes=[scene]), [name,*conditions[name]], world)
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush()
            done.append(row)
            print(row['id'], row['stop'], row['output_tokens'], flush=True)
    meta.update(predictions=sha(path), completed=[v['id'] for v in done], seconds=time.monotonic()-start,
                stats=model.stats(), device=model.device.device_kind)
    run.save('summary.json', meta)


if __name__ == '__main__':
    main()
