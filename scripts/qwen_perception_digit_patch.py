"""Swap only disagreeing digit mixtures between two codecs on the same complete tensor."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from scripts.qwen_market_preflight import digest
from scripts.qwen_market_ranker import MARKET_LAYERS
from scripts.qwen_perception_eval import _Runner, _prefill, decoder_context, greedy, load_split
from scripts.qwen_perception_places import load_places
from scripts.qwen_perception_recognition import records
from scripts.qwen_sense_train import write_json
from tensor_semantics.qwen import MODEL_9B, REVISIONS, load_qwen, model_source


def swap_prefixes(render, parent, calibrated):
    """Use the normal renderer. The patch selects positions without looking at any question or label."""
    if not parent.native_notation or not calibrated.native_notation:
        raise ValueError('expected two native decimal codecs')
    old, new = render(parent), render(calibrated)
    if old.shape != new.shape:
        raise ValueError('different input layouts')
    disagreements = []

    def swap(module, inputs, logits):
        other = calibrated(*inputs)
        change = logits.argmax(-1) != other.argmax(-1)
        disagreements.append(change.sum())
        return torch.where(change[:, None], other, logits)

    with parent.register_forward_hook(swap):
        patched = render(parent)
    changed = (old != patched).any(dim=-1)
    positions = changed.nonzero().flatten()
    if len(positions) != sum(disagreements) or not torch.equal(patched[positions], new[positions]):
        raise ValueError('digit patch did not survive the embedding projection')
    restored = new.index_copy(0, positions, old[positions])
    return dict(parent=old, patched=patched, restored=restored, calibrated=new), positions.tolist()


def replay(runner, prefix, suffix, history):
    """Force the parent continuation one token at a time, preserving the native cache path."""
    state = _prefill(runner.lm, prefix, suffix, use_cache=True)
    for item in runner.ids(history):
        state = runner.lm.model(input_ids=item.reshape(1, 1), past_key_values=state.past_key_values, use_cache=True)
    logits = runner.head(state.last_hidden_state[:, -1])[0].float()
    digits = [runner.encode(str(i))[0] for i in range(10)]
    return dict(top=logits.argmax().item(), digit_logps=logits.log_softmax(-1)[digits].tolist())


@torch.inference_mode()
def run(args):
    from transformers import AutoTokenizer

    cases, objects, hashes = load_split(args.data, 'test')
    histories = {row['id']: row['history'] for row in records(args.histories)}
    if histories.keys() != {c['id'] for c in cases} or any(c['gold'] is not None for c in cases):
        raise ValueError('expected a fixed history for every open case')
    device = torch.device('cuda')
    source = model_source(args.base9, MODEL_9B)
    revision = REVISIONS[MODEL_9B]
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision, use_fast=True)
    lm = load_qwen(source, revision, device, MARKET_LAYERS, False, attention_lora=True).requires_grad_(False).eval()
    runner = _Runner(lm, tokenizer, device, 1, 'direct', args.open_tokens, thinking=False)
    parent, calibrated = (load_places(p, device) for p in (args.parent, args.calibrated))
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out/'predictions.jsonl'
    torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    with decoder_context(lm, None, None), output.open('w', encoding='utf-8') as stream:
        for case in cases:
            obj = objects[case['scene'], case['world']]
            views, positions = swap_prefixes(lambda codec: runner.prefix(obj, 'place', codec), parent, calibrated)
            suffix = runner.suffix(case)
            for name, prefix in views.items():
                ids = greedy(lm, prefix, suffix, eos_token_ids=runner.eos, max_new_tokens=args.open_tokens)
                stopped = ids[-1] in runner.eos
                score = replay(runner, prefix, suffix, histories[case['id']])
                row = dict(**case, arm=name, patched_positions=positions, prefix_tokens=len(prefix),
                           suffix_tokens=len(suffix), token_ids=ids, fixed_history=score,
                           raw_text=tokenizer.decode(ids, clean_up_tokenization_spaces=False),
                           response=tokenizer.decode(ids[:-1] if stopped else ids, clean_up_tokenization_spaces=False),
                           stop_reason='eos' if stopped else 'length')
                print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream, flush=True)
    write_json(args.out/'summary.json', dict(revision=revision, parent=digest(args.parent),
               calibrated=digest(args.calibrated), histories=digest(args.histories), data_sha256=hashes,
               predictions_sha256=digest(output), eos=sorted(runner.eos), seconds=perf_counter()-started,
               peak_cuda_bytes=torch.cuda.max_memory_allocated(device)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base9', required=True)
    for name in ('data', 'histories', 'parent', 'calibrated', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--open-tokens', type=int, default=160)
    run(parser.parse_args())
