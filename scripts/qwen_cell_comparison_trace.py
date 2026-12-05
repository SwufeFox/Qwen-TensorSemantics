"""Ask frozen Qwen to emit both raw operands before its Boolean comparison on the full matrix."""
import argparse
from decimal import Decimal
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoTokenizer

from scripts.qwen_cell_binding import cell_payload, cents
from scripts.qwen_cell_binding_data import binding_scenes
from scripts.qwen_literal_alignment import load_value_adapter
from scripts.qwen_market_preflight import digest
from scripts.qwen_market_ranker import MARKET_LAYERS
from scripts.qwen_reader_attribution import without_adapters
from scripts.qwen_sense_train import write_json
from tensor_semantics.qwen import MODEL_9B, REVISIONS, chat_frame, load_qwen

START = '{"left":'
INSTRUCTION = ('\nFirst copy the two returns in the order named in the question into the numeric fields '
               '"left" and "right". Then give the Boolean comparison in "answer". '
               'Reply with one JSON object in that field order.')


def trace_grade(completion, gold_left, gold_right):
    try:
        pairs = json.loads(START + completion, parse_float=Decimal, parse_int=Decimal, object_pairs_hook=list)
    except (ValueError, ArithmeticError):
        pairs = []
    left = right = answer = None
    valid = (isinstance(pairs, list) and len(pairs) == 3 and [k for k,_ in pairs] == ['left','right','answer'])
    if valid:
        left, right, answer = (v for _,v in pairs)
        valid = (isinstance(left, Decimal) and left.is_finite() and isinstance(right, Decimal) and right.is_finite()
                 and isinstance(answer, bool))
    if not valid:
        return dict(valid=False, left=None, right=None, answer=None, both_exact=False,
                    agrees_with_written=False, correct=False, strict=False)
    both = left == Decimal(gold_left) / 100 and right == Decimal(gold_right) / 100
    correct = answer == (gold_left > gold_right)
    return dict(valid=True, left=str(left), right=str(right), answer=answer, both_exact=both,
                agrees_with_written=answer == (left > right), correct=correct, strict=both and correct)


def generate(lm, tokenizer, prompt):
    out = lm.model(inputs_embeds=prompt[None], use_cache=True)
    cache, hidden = out.past_key_values, out.last_hidden_state[:, -1]
    del out
    ids = []
    for _ in range(48):
        token = lm.get_output_embeddings()(hidden).argmax(-1)
        index = token.item()
        ids.append(index)
        if index == tokenizer.eos_token_id or '}' in tokenizer.decode([index]):
            break
        hidden = lm.model(input_ids=token[:, None], past_key_values=cache, use_cache=True).last_hidden_state[:, -1]
    return ids


@torch.inference_mode()
def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    design = json.loads(args.design.read_text())
    if digest(args.panel / 'panel.npz') != design['source_panel_sha256'] or design['revision'] != REVISIONS[MODEL_9B]:
        raise ValueError('panel or revision differs from the direct study')
    scenes = binding_scenes(args.panel, design['seed'])
    if [s.day for s in scenes] != design['windows']:
        raise ValueError('source windows differ from direct comparison')
    start = perf_counter()
    device = torch.device('cuda')
    tokenizer = AutoTokenizer.from_pretrained(str(args.base9), revision=design['revision'], use_fast=True)
    encode = lru_cache(maxsize=32768)(lambda s: tokenizer.encode(s, add_special_tokens=False))
    lm = load_qwen(str(args.base9), design['revision'], device, MARKET_LAYERS, False, attention_lora=True).requires_grad_(False).eval()
    embed = lm.get_input_embeddings()
    adapter = load_value_adapter(args.adapter, device) if args.adapter is not None else None
    before, after = chat_frame(tokenizer)
    rows = []
    path = args.out / 'predictions.jsonl'
    with without_adapters(lm), path.open('w', encoding='utf-8') as stream:
        for scene in scenes:
            for world, raw in enumerate(scene.values):
                tokens, offsets = cell_payload(scene.dates, scene.assets, raw, scene.marks[0], encode, before, adapter is not None)
                full = embed(torch.tensor(tokens, device=device))
                if offsets:
                    values = torch.tensor(raw.T.copy(), device=device, dtype=torch.float32)
                    slots = adapter(values, torch.isfinite(values)).reshape(len(offsets), 2, -1)
                    positions = torch.tensor(offsets, device=device)[:, None] + torch.arange(2, device=device)
                    full[positions] = slots.to(full.dtype)
                for j, question in enumerate(scene.questions['compare']):
                    tail = encode('\n' + question + INSTRUCTION + after + START)
                    generated = generate(lm, tokenizer, torch.cat((full, embed(torch.tensor(tail, device=device)))))
                    text = tokenizer.decode(generated, clean_up_tokenization_spaces=False, skip_special_tokens=False)
                    left = cents(raw[scene.targets['compare'][j]])
                    right = cents(raw[scene.targets['anchor']])
                    row = dict(day=scene.day, variant=world, question=j, text=question, gold=scene.gold['compare'][world][j],
                               source_left_cents=left, source_right_cents=right, token_ids=generated, completion=text,
                               tokens=len(tokens)+len(tail), **trace_grade(text, left, right))
                    stream.write(json.dumps(row, allow_nan=False)+'\n')
                    rows.append(row)
            stream.flush()
            print('TRACE_WINDOW', scene.day, flush=True)
    summary = {k:sum(r[k] for r in rows) for k in ('valid','both_exact','agrees_with_written','correct','strict')}
    for k in ('both_exact','correct','strict'):
        summary[k+'_quartets'] = sum(all(r[k] for r in rows if r['day']==s.day) for s in scenes)
    summary.update(rows=len(rows), windows=len(scenes), lm_optimizer_steps=0, trace_design_sha256=digest(args.trace_design),
                   direct_design_sha256=digest(args.design), predictions_sha256=digest(path), wall_seconds=perf_counter()-start,
                   adapter_sha256=digest(args.adapter) if args.adapter else None)
    write_json(args.out/'summary.json', summary)
    print('TRACE_COMPLETE', json.dumps(summary), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('panel','design','trace-design','base9','out'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--adapter', type=Path, help='use the literal-only two-slot adapter in place of exact native text')
    run(p.parse_args())


if __name__ == '__main__':
    main()
