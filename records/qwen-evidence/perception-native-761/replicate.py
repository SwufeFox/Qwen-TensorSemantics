"""Repeat the identical open question on two preselected dual-field panels."""
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch
from transformers import AutoTokenizer

import run
from prepare import store
from scripts.qwen_perception_eval import load_split
from scripts.qwen_perception_interface import load_adapter, render_object
from tensor_semantics.qwen import chat_frame


@torch.inference_mode()
def main():
    start = time.monotonic()
    protocol = Path('replication761.json')
    rep = json.loads(protocol.read_bytes())
    cfg = json.loads(run.PLAN.read_bytes())
    assert rep['sha256'] == sha256(run.PLAN.read_bytes()).hexdigest()
    assert rep['question'] == cfg['question'] and rep['seed'] == cfg['seed']
    assert all(c in cfg['conditions'] and c[3] and not c[2] for c in rep['conditions'])
    info = json.loads((run.PRE / 'reference.json').read_bytes())
    tok = AutoTokenizer.from_pretrained('base', use_fast=True)
    before, after = chat_frame(tok, thinking=True)
    assert tok.encode('\n' + cfg['question'] + after, add_special_tokens=False) == info['suffix']['True']
    adapter = load_adapter(cfg['weights']['soft']['path'], 'cpu')
    cases, objects, hashes = load_split(Path(cfg['source']), 'test')
    assert cfg['hashes'] == hashes
    run.OUT = Path('repeat761')
    run.OUT.mkdir(exist_ok=True)
    decoder = run.Decoder(info)
    run.calibrate(decoder, info)
    emb = torch.from_numpy(decoder.embed.view(np.uint16)).view(torch.bfloat16)
    embedding = torch.nn.Embedding.from_pretrained(emb, freeze=True)
    result = dict(protocol=sha256(protocol.read_bytes()).hexdigest(), checks={}, ids=[])
    path = run.OUT / 'predictions.jsonl'
    prepared = run.PRE
    with path.open('x', encoding='utf8') as stream:
        for scene in rep['scenes']:
            cfg['scenes'] = [scene]
            run.PRE = prepared / scene
            run.PRE.mkdir(exist_ok=True)
            pair = [x for x in cases if x['scene'] == scene and x['family'] == 'open']
            assert len(pair) == 2 and {c['world'] for c in pair} == set(rep['worlds'])
            for c in pair:
                world = c['world']
                assert c['gold'] is None and c['question'] == rep['question']
                obj = objects[scene, world]['obj']
                check = dict(embedding_sha256={}, positions={})
                for _, arm, _, _ in rep['conditions']:
                    v = render_object(obj, tok, arm, adapter=adapter if arm == 'soft' else None,
                                      embedding=embedding, before=before)
                    store(f'{scene}/{world}-{arm}.npy', v)
                    check['positions'][arm] = len(v)
                    check['embedding_sha256'][arm] = sha256(v.view(torch.uint16).numpy()).hexdigest()
                result['checks'][c['id']] = check
                info['checks'][world] = check
            for condition in rep['conditions']:
                label, arm, _, _ = condition
                assert len({v['embedding_sha256'][arm] for v in info['checks'].values()}) == 2
                for world in rep['worlds']:
                    row = run.run_one(decoder, tok.backend_tokenizer, info, cfg, condition, world)
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                    stream.flush()
                    result['ids'].append(row['id'])
                    print(row['id'], row['stop'], row['output_tokens'], row['visible_tokens'], flush=True)
    result.update(predictions=sha256(path.read_bytes()).hexdigest(), seconds=time.monotonic() - start,
                  device=decoder.device.device_kind, stats=decoder.stats())
    run.save('summary.json', result)


if __name__ == '__main__':
    main()
