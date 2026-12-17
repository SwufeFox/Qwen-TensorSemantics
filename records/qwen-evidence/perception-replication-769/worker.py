"""Chronological replication with both layouts and both orders. Inference never reads the audit."""
import json
from pathlib import Path
import time

import torch
from transformers import AutoTokenizer

import prepare
import run
from tensor_semantics.qwen import chat_frame
from worker762 import read, sha
from worker763 import render_pair
from worker766 import transpose

ROOT = Path('records/qwen-evidence/perception-replication-769')


@torch.inference_mode()
def main():
    start = time.monotonic()
    plan = read(ROOT / 'protocol.json')
    cfg = read(plan['parent'])
    assert sha(plan['parent']) == plan['sha256'][plan['parent']]
    assert all(cfg[k] == plan[k] for k in ('seed', 'question', 'worlds'))
    assert all(sha(cfg[k]['path']) == cfg[k]['sha256'] for k in ('numeric', 'digits'))
    path = ROOT / 'objects.json'
    tables = read(path)
    cache = run.PRE
    info = read(cache / 'reference.json')
    run.OUT = Path('output769')
    run.OUT.mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained('base', use_fast=True)
    before, after = chat_frame(tok, thinking=True)
    assert after.rstrip().endswith('<think>')
    info['suffix'] = {'True': tok.encode('\n' + cfg['question'] + after, add_special_tokens=False)}
    model = run.Decoder(info)
    run.calibrate(model, info)
    embedding = torch.nn.Embedding.from_pretrained(torch.from_numpy(model.embed.view('uint16')).view(torch.bfloat16))
    meta = dict(protocol=sha(ROOT / 'protocol.json'), objects=sha(path), checks={}, suffix=info['suffix']['True'], eos=info['eos'])
    for axis in dict.fromkeys(c[0] for c in plan['conditions']):
        views = tables if axis == 'maturity' else {k: transpose(t) for k, t in tables.items()}
        prepare.OUT = cache / 'replication769' / axis
        (prepare.OUT / 'comparison').mkdir(parents=True, exist_ok=True)
        meta['checks'][axis] = render_pair(views, tok, before, cfg, embedding)
    run.save('inputs.json', meta)
    conditions = {c[0]: c[1:] for c in cfg['conditions']}
    order = [(axis, label, w) for axis, label in plan['conditions'] for w in cfg['worlds']
             if label != 'no_values' or w == cfg['worlds'][0]]
    path = run.OUT / 'predictions.jsonl'
    outputs = list(map(json.loads, path.read_bytes().splitlines())) if path.exists() else []
    assert [(v['axis'], v['condition'], v['world']) for v in outputs] == order[:len(outputs)]
    with path.open('a', encoding='utf8') as stream:
        for axis, label, world in order[len(outputs):]:
            run.PRE = cache / 'replication769' / axis / 'comparison'
            info['checks'] = meta['checks'][axis]
            cond = [axis + '-' + label, *conditions[label]]
            v = run.run_one(model, tok.backend_tokenizer, info, dict(cfg, scenes=['next20']), cond, world)
            v.update(axis=axis, condition=label)
            stream.write(json.dumps(v, ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush()
            outputs.append(v)
            print(v['id'], v['stop'], v['output_tokens'], flush=True)
    meta.update(predictions=sha(path), completed=[v['id'] for v in outputs], seconds=time.monotonic()-start,
                stats=model.stats(), device=model.device.device_kind)
    run.save('summary.json', meta)


if __name__ == '__main__':
    main()
