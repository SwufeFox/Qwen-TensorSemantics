"""Isolate support, scale interpretation and earlier task-agnostic training on the same 20 cells."""
from decimal import Decimal, ROUND_HALF_EVEN
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch
from transformers import AutoTokenizer

import prepare
import run
from scripts.qwen_perception_frame import field_frame
from scripts.qwen_perception_interface import DECIMAL_FRAME, layout_embeddings, load_adapter, object_layout, set_field_frame
from tensor_semantics.qwen import chat_frame
from worker762 import read, sha

ROOT = Path('records/qwen-evidence/perception-scale-777')
SOURCE = ROOT.parent / 'perception-open-775'


def prepare_table(obj, tok, before, table, parent, fit):
    frame = field_frame(obj)
    origin, scale, quantum = map(Decimal, (frame.origin, frame.scale, frame.quantum))
    set_field_frame(parent, 'raw')
    raw = object_layout(obj, tok, 'soft', before, adapter=parent)
    reference = layout_embeddings(raw, table, parent)
    set_field_frame(parent, DECIMAL_FRAME)
    scaled = object_layout(obj, tok, 'soft', before, adapter=parent)
    assert fit.field_frame == DECIMAL_FRAME and scaled == object_layout(obj, tok, 'soft', before, adapter=fit)
    assert all(scaled.observed) and len(raw.raw) == len(scaled.raw) == 20
    tokens, start, recovered = [], 0, []
    for idx, x, z in zip(scaled.slots, raw.raw, scaled.raw, strict=True):
        value = Decimal(str(x))
        assert frame.encode(x) == (z, None)
        reconstruction = (origin + scale * Decimal.from_float(z)).quantize(quantum, rounding=ROUND_HALF_EVEN)
        assert reconstruction == value
        exact = (value - origin) / scale
        assert origin + exact * scale == value
        tokens.extend(scaled.ids[start:idx])
        tokens.extend(tok.encode(format(exact, 'f'), add_special_tokens=False))
        start = idx + 2
        recovered.append(str(reconstruction))
    tokens.extend(scaled.ids[start:])
    tensors = dict(scaled_text=table(torch.tensor(tokens)), same_weights=layout_embeddings(scaled, table, parent),
                   prior_training=layout_embeddings(scaled, table, fit))
    stats = dict(origin=frame.origin, scale=frame.scale, quantum=frame.quantum, recovered=recovered,
                 raw_sha256=sha256(reference.view(torch.uint16).numpy()).hexdigest(), token_ids=tokens,
                 positions={}, embedding_sha256={}, geometry={})
    for label, layout, x, weights in [('raw',raw,reference,parent), ('same_weights',scaled,tensors['same_weights'],parent),
                                      ('prior_training',scaled,tensors['prior_training'],fit)]:
        idx = torch.tensor(layout.slots)
        pairs = torch.stack((x[idx], x[idx+1]), 1).float().flatten(1)
        norms = pairs.norm(dim=1)
        unit = torch.nn.functional.normalize(pairs, dim=1)
        similarities = unit @ unit.T
        similarities.fill_diagonal_(-1)
        lo, hi = (float(weights.literal.knots[i]) for i in (0,-1))
        stats['geometry'][label] = dict(knots=[lo,hi], outside=sum(not lo <= v <= hi for v in layout.raw),
                                        pair_norm=norms.tolist(), closest_cosine=similarities.max(1).values.tolist(),
                                        unique_pairs=len(torch.unique(pairs,dim=0)))
    for label, x in tensors.items():
        assert torch.isfinite(x).all()
        stats['positions'][label] = len(x)
        stats['embedding_sha256'][label] = sha256(x.view(torch.uint16).numpy()).hexdigest()
    return stats, tensors


@torch.inference_mode()
def main():
    start = time.monotonic()
    cfg = read(ROOT / 'protocol.json')
    files = cfg['inputs']
    for f in (cfg['settings']['parent'],cfg['settings']['fit'],str(SOURCE/'objects.json'),str(SOURCE/'protocol.json'),
              'scripts/qwen_perception_frame.py','scripts/qwen_perception_interface.py'):
        assert sha(f) == files[f]
    original = read(SOURCE / 'protocol.json')
    assert all(original[k] == cfg[k] for k in ('question','seed','sampling','context','worlds'))
    scene = cfg['scene']
    inputs = read(SOURCE / 'objects.json')[scene]
    previous = read('output775/summary.json')
    tok = AutoTokenizer.from_pretrained('base', use_fast=True)
    before, after = chat_frame(tok, thinking=True)
    cache = run.PRE
    info = read(cache / 'reference.json')
    info['suffix'] = {'True': tok.encode('\n' + cfg['question'] + after, add_special_tokens=False)}
    assert info['suffix']['True'] == previous['suffix']
    run.OUT = Path('output777')
    run.OUT.mkdir(exist_ok=True)
    model = run.Decoder(info)
    run.calibrate(model, info)
    table = torch.nn.Embedding.from_pretrained(torch.from_numpy(model.embed.view(np.uint16)).view(torch.bfloat16))
    parent, fit = (load_adapter(cfg['settings'][k], 'cpu') for k in ('parent','fit'))
    checks = {}
    run.PRE = prepare.OUT = cache / 'scale777'
    run.PRE.mkdir(exist_ok=True)
    for name, obj in inputs.items():
        stats, tensors = prepare_table(obj,tok,before,table,parent,fit)
        assert stats['raw_sha256'] == previous['checks'][scene][name]['embedding_sha256']['soft']
        checks[name] = stats
        for arm, x in tensors.items():
            prepare.store(f'{name}-{arm}.npy', x)
    info['checks'] = checks
    meta = dict(protocol=sha(ROOT/'protocol.json'), checks=checks, suffix=previous['suffix'], eos=info['eos'])
    run.save('inputs.json',meta)
    order = [(arm,world) for arm in cfg['conditions'] for world in cfg['worlds']]
    path = run.OUT/'predictions.jsonl'
    outputs = list(map(json.loads,path.read_bytes().splitlines())) if path.exists() else []
    assert [(v['label'],v['world']) for v in outputs] == order[:len(outputs)]
    with path.open('a',encoding='utf8') as stream:
        for arm,world in order[len(outputs):]:
            v = run.run_one(model,tok.backend_tokenizer,info,dict(cfg,scenes=[scene]),[arm,arm,False,True],world)
            stream.write(json.dumps(v,ensure_ascii=False,allow_nan=False) + '\n')
            stream.flush()
            outputs.append(v)
            print(v['id'],v['stop'],v['output_tokens'],flush=True)
    meta.update(predictions=sha(path), completed=[v['id'] for v in outputs],seconds=time.monotonic()-start,
                stats=model.stats(),device=model.device.device_kind)
    run.save('summary.json',meta)


if __name__ == '__main__':main()
