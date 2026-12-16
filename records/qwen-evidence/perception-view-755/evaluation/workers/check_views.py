"""Run a native gradient equivalence check or the fixed text-only language controls."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import torch
from transformers import AutoTokenizer
from scripts.qwen_perception_brief_fit import _offload_lookup, _recompute_blocks, _start_language, _view_loss, load_pairs
from scripts.qwen_market_ranker import MARKET_LAYERS
from scripts.qwen_perception_eval import generation_end_ids, greedy
from scripts.qwen_perception_grounded import load_language
from scripts.qwen_perception_interface import render_object
from scripts.qwen_perception_places import load_places
from tensor_semantics.qwen import MODEL_9B, REVISIONS, chat_frame, load_qwen, model_source

mode, codec_file, dest, *inputs = sys.argv[1:]
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
start = time.monotonic()
rev = REVISIONS[MODEL_9B]
sha = hashlib.sha256(Path(codec_file).read_bytes()).hexdigest()
source = model_source('base', MODEL_9B)
tok = AutoTokenizer.from_pretrained(source, revision=rev, use_fast=True)
torch.manual_seed(755)
torch.cuda.reset_peak_memory_stats()
device = torch.device('cuda')
lm = load_qwen(source, rev, device, MARKET_LAYERS, False, attention_lora=True).requires_grad_(False).eval()
pre, post = chat_frame(tok)
result = dict(base=MODEL_9B, revision=rev, numeric=sha, mode=mode)
if mode == 'gradients':
    pairs, captions = load_pairs(*map(Path, inputs))
    pair = min(pairs, key=lambda r: len(json.dumps(r['original'])) + len(captions[r['id'], 'original']))
    adapter = load_places(Path(codec_file), device)
    params = _start_language(lm, 23, sha, None)
    for p in params.values():
        p.requires_grad_(True)
    with torch.no_grad():
        prefixes = {w: render_object(pair[w], tok, 'place', adapter=adapter, embedding=lm.get_input_embeddings(), before=pre)
                    for w in ('original', 'changed')}
    suffix = tok.encode('\n' + pair['prompt'] + post, add_special_tokens=False)
    samples = []
    gradients = []
    for repeat, recompute in enumerate((False, True)):
        torch.use_deterministic_algorithms(True)
        if recompute:
            _offload_lookup(lm)
            with torch.no_grad():
                for w, values in prefixes.items():
                    replay = render_object(pair[w], tok, 'place', adapter=adapter, embedding=lm.get_input_embeddings(), before=pre)
                    assert torch.equal(values, replay)
                    prefixes[w] = replay
            result['prefix_equal'] = True
        if recompute:
            _recompute_blocks(lm, 23)
        else:
            lm.eval()
        lm.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        obj, ce, kl, n = _view_loss(lm, tok, prefixes, suffix, captions[pair['id'], 'original'], 1.)
        obj.backward()
        grad = torch.cat([p.grad.detach().flatten().cpu() for p in params.values()])
        assert torch.isfinite(grad).all() and grad.norm() > 0
        gradients.append(grad)
        samples.append(dict(recompute=recompute, loss=obj.item(), kl=kl.item(), ce=[v.item() for v in ce],
                            target_tokens=n, parameters=grad.numel(), grad_norm=grad.norm().item(),
                            peak_bytes=torch.cuda.max_memory_allocated()))
    relative = (gradients[0] - gradients[1]).norm() / gradients[0].norm()
    result.update(pair=pair['id'], trials=samples, deterministic_indices=[0, 1],
                  relative_gradient_error=relative.item(), abs_loss_error=abs(samples[0]['loss'] - samples[1]['loss']))
    print(json.dumps(result), flush=True)
    assert result['relative_gradient_error'] <= .001 and result['abs_loss_error'] <= .0001
elif mode == 'language':
    eos = generation_end_ids(lm, tok)
    examples = json.loads(Path(inputs[0]).read_bytes())
    conditions = {'parent': None, 'paired_ce': Path(inputs[1]), 'view_kl': Path(inputs[2])}
    data = {}
    with torch.no_grad():
        for label, path in conditions.items():
            if path:
                load_language(lm, path, expected_numeric_sha=sha)
            answers = []
            for r in examples:
                prompt = tok.apply_chat_template([dict(role='user', content=r['question'])], tokenize=False,
                                                 enable_thinking=False, add_generation_prompt=True)
                ids = tok.encode(prompt, add_special_tokens=False)
                prefix = lm.get_input_embeddings()(torch.tensor(ids[:-1], device='cuda'))
                seq = greedy(lm, prefix, ids[-1:], eos_token_ids=eos, max_new_tokens=96)
                stop = seq[-1] in eos
                answers.append(dict(id=r['id'], input_length=len(ids), token_ids=seq, stop='eos' if stop else 'length',
                                    text=tok.decode(seq[:-1] if stop else seq, clean_up_tokenization_spaces=False,
                                                    skip_special_tokens=False)))
            data[label] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest() if path else None, outputs=answers)
    result.update(conditions=data, eos=sorted(eos))
else:
    raise ValueError(mode)
result.update(seconds=time.monotonic()-start, peak_bytes=torch.cuda.max_memory_allocated())
path = Path(dest)
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
