"""Use 774's exact same digit and embedding stack for natural single-panel reports."""
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from transformers import PreTrainedTokenizerFast

ROOT = Path('records/qwen-evidence/perception-open-775')
ANCHOR = ROOT.parent / 'perception-anchor-774'
spec = importlib.util.spec_from_file_location('anchor', ANCHOR / 'worker.py')
anchor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(anchor)
base = anchor.base
base.OUT = Path('output776')


@torch.inference_mode()
def main():
    start = time.monotonic()
    base.OUT.mkdir(exist_ok=True)
    cfg = base.read(ROOT / 'protocol.json')
    numeric = base.read(ANCHOR / 'protocol.json')
    parent = base.read(numeric['base'])
    assert all(parent[k] == cfg[k] for k in ('context','sampling','seed'))
    assert all(base.sha(k) == h for k,h in numeric['inputs'].items())
    assert base.sha('tokenizer.json') == parent['tokenizer_files']['tokenizer.json']
    inputs = base.read(ROOT / 'evaluation/prompts.json')
    source = base.read(ROOT / 'objects.json')
    tok = PreTrainedTokenizerFast(tokenizer_file='tokenizer.json')
    sys.path.insert(0, 'llama.cpp-' + parent['engine']['revision'] + '/gguf-py')
    model, = Path('.').glob('*/' + parent['weights']['name'])
    proof = base.read(model.parent / 'verified.json')
    assert proof['sha256'] == parent['weights']['sha256'] and model.stat().st_size == proof['bytes']
    digits = {tok.encode(d, add_special_tokens=False)[0] for d in '0123456789'}
    table = anchor.Rows(model, {i for ids in inputs['ids'].values() for i in ids} | digits | {0})
    codec = anchor.load_places(numeric['codec']['path'], 'cpu')
    parts, checks = {}, {}
    first, second = cfg['worlds']
    for scene in cfg['scenes']:
        for name in (*cfg['worlds'], 'hidden'):
            key = f'{scene}/{name}/single'
            ids = inputs['ids'][key]
            obj = source[scene][first if name == 'hidden' else name]
            before = tok.decode(ids[:3], skip_special_tokens=False)
            arm = 'blank' if name == 'hidden' else 'text'
            layout = anchor.object_layout(obj, tok, arm, before)
            assert layout.ids + inputs['suffix'] == ids
            if name == 'hidden':
                other = anchor.object_layout(source[scene][second], tok, 'blank', before)
                assert other.ids == layout.ids
                continue
            text = table(torch.tensor(layout.ids))
            placed = anchor.render_places(obj, tok, 'place', adapter=codec, embedding=table, before=before)
            assert placed.shape == text.shape and torch.isfinite(placed).all()
            slots = []
            def locate(value, index):
                literal = tok.encode(anchor._scalar(value), add_special_tokens=False)
                slots.extend(index + j for j, d in enumerate(literal) if d in digits)
                return literal
            assert anchor.object_layout(obj, tok, 'text', before, number_tokens=locate).ids == layout.ids
            index = torch.tensor(slots)
            diff = (text != placed).any(1)
            changed = int(diff.sum())
            assert changed == int(diff[index].sum())
            labels = torch.tensor(sorted(digits))
            closest = labels[torch.cdist(placed[index], table(labels)).argmin(1)]
            data = torch.cat([placed, table(torch.tensor(inputs['suffix']))]).numpy()
            checks[key] = dict(sha256=sha256(data).hexdigest(), positions=len(data), digits=len(slots),
                               changed=changed, nearest_correct=int((closest == torch.tensor(layout.ids)[index]).sum()))
            parts[key] = data
    info = dict(protocol=base.sha(ROOT / 'protocol.json'), objects=base.sha(ROOT/'objects.json'),
                prompts=base.sha(ROOT/'evaluation/prompts.json'), checks=checks, eos=inputs['eos'],
                engine=parent['engine'], weights=proof, context=cfg['context'])
    base.save('inputs.json', info)
    lib = base.build(parent)
    lib.forward_vectors.argtypes = [anchor.ct.c_void_p, anchor.ct.c_int32, anchor.ct.c_int32]
    lib.forward_vectors.restype = anchor.ct.POINTER(anchor.ct.c_float)
    path = base.OUT / 'predictions.jsonl'
    order = [(arm, scene, w) for arm in cfg['arms']['27B'] for scene in cfg['scenes']
             for w in ([first] if arm == 'hidden' else cfg['worlds'])]
    done = list(map(json.loads, path.read_bytes().splitlines())) if path.exists() else []
    assert [(v['condition'],v['scene'],v['world']) for v in done] == order[:len(done)]
    try:
        status = lib.init_model(os.fsencode(model), cfg['context'])
        if status:
            raise RuntimeError(f'CUDA model preflight failed at step {status}')
        cal = base.calibrate(lib, tok.backend_tokenizer, base.read('prompts.json'))
        cal['native_transfer'] = {}
        for key, ids in inputs['ids'].items():
            assert all(lib.token_text(i).decode('utf8') == tok.backend_tokenizer.id_to_token(i) for i in set(ids))
            if key not in parts:
                continue
            array = np.array(ids, dtype=np.int32)
            lib.clear_context()
            token_scores = base.forward(lib, array).copy()
            matched = anchor.VectorPrompt(lib, table(torch.tensor(ids)).numpy())
            matched.clear_context()
            result = base.native.compare(base.forward(matched, array), token_scores)
            assert result['total_variation'] < 0.01 and result['cosine'] > 0.999
            cal['native_transfer'][key] = result
        base.save('calibration.json', cal)
        with path.open('a', encoding='utf8') as stream:
            for arm, scene, world in order[len(done):]:
                key = f'{scene}/{world}/single'
                engine = anchor.VectorPrompt(lib, parts[key]) if arm == 'digits' else lib
                item = dict(scene=scene, world=world, mask=arm == 'hidden', titles='single')
                row = base.generate(engine, tok.backend_tokenizer, parent, inputs, item)
                if arm == 'digits':
                    assert engine.offset == row['input_positions']
                    row['carrier_ids_sha256'] = row.pop('prompt_uint32_le_sha256')
                    row['vector_sha256'] = checks[key]['sha256']
                row.update(id=arm + '/' + row['id'], condition=arm)
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                stream.flush()
                done.append(row)
                print(row['id'], row['stop'], row['output_tokens'], flush=True)
        info.update(predictions=base.sha(path), completed=[v['id'] for v in done], seconds=time.monotonic()-start)
        base.save('summary.json', info)
    finally:
        lib.release_model()


if __name__ == '__main__':
    main()
