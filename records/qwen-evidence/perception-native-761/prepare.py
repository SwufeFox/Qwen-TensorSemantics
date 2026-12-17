"""Render the frozen whole-table prompts and compute independent HF next-token references on the host."""
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch
from peft import LoraConfig, inject_adapter_in_model
import transformers
from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5TextConfig

from scripts.qwen_perception_eval import (THINKING_SAMPLING, generation_end_ids, load_split)
from scripts.qwen_perception_interface import load_adapter, render_object
from scripts.qwen_perception_places import load_places
from tensor_semantics.qwen import LORA_ALPHA, LORA_RANK, MODEL_9B, REVISIONS, chat_frame
from worker760 import fidelity


ROOT = Path('records/qwen-evidence/perception-native-761/evaluation/v5e-bf16')
OUT = Path('prepared761')


def read(path):
    return Path(path).read_bytes()


def store(name, x):
    # Preserve the exact BF16 bit patterns when crossing the PyTorch / JAX boundary.
    assert x.dtype == torch.bfloat16
    np.save(OUT / name, x.contiguous().view(torch.uint16).numpy(), allow_pickle=False)


def install(model, path, numeric):
    state = torch.load(path, map_location='cpu', weights_only=True)
    assert state['numeric_adapter_sha256'] == sha256(read(numeric)).hexdigest()
    assert (state['base'], state['revision']) == (MODEL_9B, REVISIONS[MODEL_9B])
    layer = state['language_layer']
    weights = state['language']
    base = f'model.layers.{layer}.'
    assert all(k.startswith(base) for k in weights)
    names = {s.split('.lora_')[0] for s in weights}
    inject_adapter_in_model(LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, target_modules=sorted(names)), model)
    params = {k: p for k, p in model.named_parameters() if '.lora_' in k}
    assert params.keys() == weights.keys()
    for k, p in params.items():
        p.data = p.data.float()
        p.copy_(weights[k])
    model.eval()
    np.savez(OUT / 'lora.npz', **{k.removeprefix(base): x.numpy() for k, x in weights.items()})
    return dict(layer=layer, rank=LORA_RANK, alpha=LORA_ALPHA, scale=LORA_ALPHA / LORA_RANK)


@torch.inference_mode()
def main():
    start = time.monotonic()
    OUT.mkdir(exist_ok=True)
    for name, digest in json.loads(read(ROOT / 'inputs.json')).items():
        assert sha256(read(name)).hexdigest() == digest, name
    plan = json.loads(read(ROOT / 'protocol.json'))
    assert plan['base'] == MODEL_9B and plan['revision'] == REVISIONS[MODEL_9B]
    assert plan['sampling'] == THINKING_SAMPLING and transformers.__version__ == '5.3.0'
    cases, objects, hashes = load_split(Path(plan['source']), 'test')
    assert hashes == plan['hashes']
    paths = {k: v['path'] for k, v in plan['weights'].items()}
    tok = AutoTokenizer.from_pretrained('base', use_fast=True)
    config = Qwen3_5TextConfig.from_pretrained('base')
    config.tie_word_embeddings = False
    assert config.max_position_embeddings == plan['context']
    model, loading = Qwen3_5ForCausalLM.from_pretrained(
        'base', config=config, use_safetensors=True, dtype=torch.bfloat16, attn_implementation='sdpa',
        key_mapping={r'^model\.language_model\.': 'model.'}, output_loading_info=True)
    assert not loading['missing_keys'] and not loading['mismatched_keys']
    model.requires_grad_(False).eval()
    embedding = model.get_input_embeddings()
    print('loaded', time.monotonic() - start, flush=True)
    before, tail = chat_frame(tok, thinking=True)
    direct_before, direct_tail = chat_frame(tok, thinking=False)
    assert before == direct_before and tail.rstrip().endswith('<think>') and '</think>' in direct_tail
    suffix = {str(k): tok.encode('\n' + plan['question'] + t, add_special_tokens=False)
              for k, t in [(True, tail), (False, direct_tail)]}
    report = dict(plan=sha256(read(ROOT / 'protocol.json')).hexdigest(), torch=str(torch.__version__),
                  transformers=transformers.__version__, eos=sorted(generation_end_ids(model, tok)),
                  close_id=tok.convert_tokens_to_ids('</think>'), suffix=suffix, checks={})
    assert tok.decode([report['close_id']]) == '</think>'
    scene, = plan['scenes']
    pair = [c for c in cases if c['scene'] == scene and c['family'] == 'open']
    assert {c['world'] for c in pair} == {'original', 'changed'} and len(pair) == 2
    place, soft = load_places(paths['digits'], 'cpu'), load_adapter(paths['soft'], 'cpu')
    assert place.native_notation
    for case in pair:
        assert case['question'] == plan['question'] and case['gold'] is None
        world = case['world']
        obj = objects[scene, world]['obj']
        rendered = {k: render_object(obj, tok, k, adapter=codec, embedding=embedding, before=before)
                    for k, codec in dict(text=None, place=place, place_blank=place, soft=soft).items()}
        report['checks'][world] = fidelity(obj, tok, before, embedding, rendered, soft)
        for name, prefix in rendered.items():
            store(f'{world}-{name}.npy', prefix)
    a, b = (report['checks'][w] for w in ('original', 'changed'))
    for k, x in a['embedding_sha256'].items():
        assert (x == b['embedding_sha256'][k]) == (k == 'place_blank')
    # A short public numeric prefix includes a separator, a sign and several digits.
    # Both the initial distribution and a one-token recurrent continuation are checked.
    ids = tok.encode(before + 'F and G are measured in percent.\nF | G\n-0.37 | 3.92\nCompare the returns.',
                     add_special_tokens=False)
    report['probe_ids'] = ids
    for variant in ('base', 'trained'):
        if variant == 'trained':
            report['lora'] = install(model, paths['language'], paths['digits'])
        out = model(input_ids=torch.tensor([ids[:-1]]), use_cache=True, logits_to_keep=1)
        pref = out.logits[0, -1].float().numpy()
        out = model(input_ids=torch.tensor([ids[-1:]]), past_key_values=out.past_key_values,
                    use_cache=True, logits_to_keep=1)
        nxt = out.logits[0, -1].float().numpy()
        assert np.isfinite(pref).all() and np.isfinite(nxt).all()
        np.save(OUT / (variant + '.npy'), np.stack((pref, nxt)), allow_pickle=False)
        print('reference', variant, len(ids), int(pref.argmax()), int(nxt.argmax()), time.monotonic() - start, flush=True)
    report['seconds'] = time.monotonic() - start
    (OUT / 'reference.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
