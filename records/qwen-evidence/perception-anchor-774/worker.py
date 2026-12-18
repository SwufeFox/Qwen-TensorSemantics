"""Frozen numerical inputs, delivered through the same 27B Q8_0 engine and sampler as 771."""
import ctypes as ct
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

from scripts.qwen_perception_interface import _scalar, object_layout
from scripts.qwen_perception_places import load_places, render_places

ROOT = Path('records/qwen-evidence/perception-anchor-774')
PARENT = ROOT.parent / 'perception-qwen27-771'
spec = importlib.util.spec_from_file_location('reference', PARENT / 'worker.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
base.ROOT = ROOT
base.OUT = Path('output774')


class Rows:
    """Only dequantize embedding rows present in the two panels and digit codebook."""
    def __init__(self, path, ids):
        from gguf import GGUFReader, dequantize
        data, = [t for t in GGUFReader(path).tensors if t.name == 'token_embd.weight']
        self.kind = data.tensor_type.name
        selected = np.asarray(sorted(ids), dtype=np.int32)
        self.weight = torch.from_numpy(dequantize(data.data[selected], data.tensor_type)).float()
        assert self.weight.shape == (len(ids), 5120)
        self.order = torch.full((base.VOCAB,), -1, dtype=torch.long)
        self.order[selected] = torch.arange(len(selected))

    def __call__(self, ids):
        idx = self.order[ids]
        assert (idx >= 0).all()
        return self.weight[idx]


class VectorPrompt:
    """Send direct vectors for prefill, then decode only the newly sampled token IDs."""
    def __init__(self, lib, vectors):
        self.lib = lib
        self.vectors = vectors
        self.offset = 0

    def clear_context(self):
        self.lib.clear_context()
        self.offset = 0

    def forward_ids(self, token_pointer, count):
        if self.offset == len(self.vectors):
            return self.lib.forward_ids(token_pointer, count)
        part = self.vectors[self.offset:self.offset+count]
        assert len(part) == count and part.dtype == np.float32 and part.flags.c_contiguous
        logits = self.lib.forward_vectors(part.ctypes.data, count, self.offset)
        self.offset += count
        return logits


def panel_inputs(plan, cfg, inputs, tok, table):
    source = base.read(ROOT.parent / 'perception-replication-769/objects.json')
    views = {k: dict(v, axes=v['axes'][::-1], values=list(map(list, zip(*v['values'], strict=True)))) for k, v in source.items()}
    codec = load_places(plan['codec']['path'], 'cpu')
    assert codec.native_notation
    digit_ids = [tok.encode(str(i), add_special_tokens=False)[0] for i in range(10)]
    basis = table(torch.tensor(digit_ids))
    prompts, checks = {}, {}
    suffix = inputs['suffix']
    for world in plan['orders']:
        key = 'next20/' + world + '/AB'
        ids = inputs['ids'][key]
        order = ('original','interior') if world == 'original_first' else ('interior','original')
        starts = (tok.decode(ids[:3], skip_special_tokens=False) + cfg['opening'], cfg['separator'])
        parts = {arm: [] for arm in plan['conditions']}
        raw_ids, slots = [], []
        for name, before in zip(order, starts, strict=True):
            def mark_digits(value, index):
                pieces = tok.encode(_scalar(value), add_special_tokens=False)
                slots.extend(len(raw_ids) + index + i for i, d in enumerate(pieces) if d in digit_ids)
                return pieces
            layout = object_layout(views[name], tok, 'text', before, number_tokens=mark_digits)
            raw_ids.extend(layout.ids)
            for arm in parts:
                parts[arm].append(render_places(views[name], tok, arm, adapter=codec, embedding=table, before=before))
        assert raw_ids + suffix == ids and len(slots) == len(set(slots))
        ref = table(torch.tensor(ids))
        positions = torch.tensor(slots)
        other = torch.ones(len(ids), dtype=torch.bool)
        other[positions] = False
        prompts[world] = {'text': ref.numpy()}
        checks[world] = dict(positions=len(ids), digit_positions=slots, vector_sha256={})
        for arm, tensors in parts.items():
            data = torch.cat([*tensors, table(torch.tensor(suffix))])
            assert torch.equal(data[other], ref[other]) and torch.isfinite(data).all()
            if arm == 'place':
                nearest = torch.cdist(data[positions], basis).argmin(dim=1)
                matches = torch.tensor(digit_ids)[nearest] == torch.tensor(ids)[positions]
                checks[world].update(nearest_correct=int(matches.sum()), changed_vectors=int((data != ref).any(1).sum()),
                                     max_l2=float((data-ref).norm(dim=1).max()))
            else:
                assert torch.equal(data[positions], basis.mean(0).expand(len(slots), -1))
            prompts[world][arm] = data.numpy()
        checks[world]['vector_sha256'] = {k:sha256(v).hexdigest() for k,v in prompts[world].items()}
    return prompts, checks


@torch.inference_mode()
def main():
    start = time.monotonic()
    base.OUT.mkdir(exist_ok=True)
    plan = base.read(ROOT / 'protocol.json')
    assert all(base.sha(k) == h for k,h in plan['inputs'].items())
    parent = base.read(plan['base'])
    settings = base.read(ROOT.parent / 'perception-compare-763/protocol.json')
    assert all(plan[k] == parent[k] for k in ('context','sampling','seed','budget'))
    assert base.sha('prompts.json') == base.sha(PARENT / 'evaluation/prompts.json')
    assert base.sha('tokenizer.json') == parent['tokenizer_files']['tokenizer.json']
    sys.path.insert(0, 'llama.cpp-' + parent['engine']['revision'] + '/gguf-py')
    inputs = base.read('prompts.json')
    tok = PreTrainedTokenizerFast(tokenizer_file='tokenizer.json')
    model, = Path('.').glob('*/' + parent['weights']['name'])
    proof = base.read(model.parent / 'verified.json')
    assert proof['sha256'] == parent['weights']['sha256'] and model.stat().st_size == proof['bytes']
    selected = {i for ids in inputs['ids'].values() for i in ids} | {0}
    table = Rows(model, selected)
    vectors, checks = panel_inputs(plan, settings, inputs, tok, table)
    meta = dict(protocol=base.sha(ROOT/'protocol.json'), prompts=base.sha('prompts.json'),
                checks=checks, table_type=table.kind, eos=inputs['eos'], weights=proof, engine=parent['engine'], context=plan['context'])
    base.save('inputs.json', meta)
    lib = base.build(parent)
    lib.forward_vectors.argtypes = [ct.c_void_p, ct.c_int32, ct.c_int32]
    lib.forward_vectors.restype = ct.POINTER(ct.c_float)
    path = base.OUT / 'predictions.jsonl'
    order = [(arm,w) for arm in plan['conditions'] for w in plan['orders']]
    outputs = list(map(json.loads, path.read_bytes().splitlines())) if path.exists() else []
    assert [(v['condition'],v['world']) for v in outputs] == order[:len(outputs)]
    try:
        status = lib.init_model(os.fsencode(model), plan['context'])
        if status:
            raise RuntimeError(f'CUDA model preflight failed at step {status}')
        report = base.calibrate(lib, tok.backend_tokenizer, inputs)
        report['vector_vs_token'] = {}
        for world in plan['orders']:
            ids = np.array(inputs['ids']['next20/' + world + '/AB'], dtype=np.int32)
            lib.clear_context()
            raw = base.forward(lib, ids).copy()
            results = {}
            for arm, panel in vectors[world].items():
                stream = VectorPrompt(lib, panel)
                stream.clear_context()
                scores = base.forward(stream, ids)
                assert stream.offset == len(ids)
                results[arm] = base.native.compare(scores, raw)
            report['vector_vs_token'][world] = results
            base.save('calibration.json', report)
            assert results['text']['total_variation'] < 0.01 and results['text']['cosine'] > 0.999
        with path.open('a', encoding='utf8') as fd:
            for arm, world in order[len(outputs):]:
                stream = VectorPrompt(lib, vectors[world][arm])
                item = dict(scene='next20', world=world, mask=False, titles='AB')
                row = base.generate(stream, tok.backend_tokenizer, parent, inputs, item)
                assert stream.offset == row['input_positions']
                row['carrier_ids_sha256'] = row.pop('prompt_uint32_le_sha256')
                row.update(id=arm + '/' + row['id'], condition=arm, mask=arm == 'place_blank',
                           vector_sha256=checks[world]['vector_sha256'][arm])
                fd.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                fd.flush()
                outputs.append(row)
                print(row['id'], row['stop'], row['output_tokens'], flush=True)
        meta.update(predictions=base.sha(path), completed=[v['id'] for v in outputs], seconds=time.monotonic()-start)
        base.save('summary.json', meta)
    finally:
        lib.release_model()


if __name__ == '__main__':
    main()
