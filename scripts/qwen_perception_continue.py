"""Continue length-censored open answers from their original token IDs without adding a prompt."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from scripts.qwen_market_preflight import digest
from scripts.qwen_market_ranker import MARKET_LAYERS
from scripts.qwen_perception_eval import (
    _Runner, _decode, _prefill, decoder_context, load_split, prior_generations, score_rows,
)
from scripts.qwen_perception_places import load_places
from scripts.qwen_sense_train import write_json
from tensor_semantics.qwen import MODEL_9B, REVISIONS, load_qwen, model_runtime, model_source


def continuation_batches(items, size):
    """Align complete tensor prefixes. Only genuine text tokens may spill into decoding."""
    items.sort(key=lambda x: len(x[0]) + len(x[1]))
    start = 0
    while start < len(items):
        width = len(items[start][0]) + len(items[start][1])
        end = start + 1
        while end < min(start + size, len(items)):
            prefix, text, _ = items[end]
            if len(prefix) > width or len(prefix) + len(text) > width + 128:
                break
            end += 1
        yield width, items[start:end]
        start = end


def continue_rows(runner, cases, objects, prior, arm, codec, previous_limit, report):
    if previous_limit >= runner.open_tokens:
        raise ValueError('new budget must exceed the original limit')
    prefixes, pending, finished = {}, [], {}
    for c in cases:
        identifier = c['id']
        old = prior[identifier]
        ids = old['token_ids']
        if c['gold'] is not None or not ids or runner.eos.intersection(ids[:-1]):
            raise ValueError(f'invalid open history for {identifier}')
        if old['stop_reason'] == 'eos' and ids[-1] in runner.eos and len(ids) <= previous_limit:
            finished[identifier] = old
            continue
        if old['stop_reason'] != 'length' or ids[-1] in runner.eos or len(ids) != previous_limit:
            raise ValueError(f'inconsistent length boundary for {identifier}')
        k = c['scene'], c['world']
        if k not in prefixes:
            prefixes[k] = runner.prefix(objects[k], arm, codec)
        prefix, suffix = prefixes[k], runner.suffix(c)
        if len(prefix) != old['prefix_tokens'] or len(suffix) != old['suffix_tokens']:
            raise ValueError(f'input layout changed for {identifier}')
        pending.append((prefix, suffix + ids, c))
    checks = report['batch_checks'] = []
    for width, batch in continuation_batches(pending, runner.batch_size):
        inputs, tails = [], []
        for prefix, text, _ in batch:
            cut = width - len(prefix)
            inputs.append(torch.cat((prefix, runner.embedding(runner.ids(text[:cut])))))
            tails.append(text[cut:])
        state = runner.lm.model(inputs_embeds=torch.stack(inputs), use_cache=True)
        del inputs
        new_ids = _decode(runner.lm, state, tails, runner.open_tokens - previous_limit, runner.eos)
        del state
        prefix, text, first = batch[0]
        probe = _prefill(runner.lm, prefix, text, use_cache=False)
        token = runner.head(probe.last_hidden_state[0, -1]).argmax().item()
        checks.append(dict(id=first['id'], batched=new_ids[0][0], independent=token, rows=len(batch)))
        del probe
        for (prefix, _, c), more in zip(batch, new_ids, strict=True):
            identifier = c['id']
            old = prior[identifier]
            finished[identifier] = runner.prediction(c, arm, old['token_ids'] + more, len(prefix),
                                                    old['suffix_tokens'], 'continued_native')
    return [finished[c['id']] for c in cases]


@torch.inference_mode()
def run(args):
    from transformers import AutoTokenizer
    if args.batch_size < 1 or args.out.resolve() == args.prior.resolve():
        raise ValueError('use a positive batch size and a separate output directory')
    if (args.arm == 'text') != (args.codec is None):
        raise ValueError('supply a digit codec for place and place_blank only')
    cases, objects, hashes = load_split(args.data, 'test')
    source = model_source(args.base9, MODEL_9B)
    revision = REVISIONS[MODEL_9B]
    device = torch.device('cuda')
    start = perf_counter()
    tok = AutoTokenizer.from_pretrained(source, revision=revision, use_fast=True)
    lm = load_qwen(source, revision, device, MARKET_LAYERS, False, attention_lora=True).requires_grad_(False).eval()
    runner = _Runner(lm, tok, device, args.batch_size, 'direct', args.open_tokens, thinking=False)
    codec = load_places(args.codec, device) if args.codec else None
    identity = dict(model=MODEL_9B, requested_revision=revision, config_digests={
        n: digest(Path(source) / n) for n in ('config.json', 'model.safetensors.index.json',
                                             'tokenizer.json', 'tokenizer_config.json')})
    report = dict(arm=args.arm, split='test', data_sha256=hashes, pretrained=identity, answer_style='direct',
                  adapter_sha256=digest(args.codec) if args.codec else None, eos_token_ids=sorted(runner.eos),
                  language_sha256=digest(args.language) if args.language else None, batch_size=args.batch_size,
                  max_new_tokens=dict(open=args.open_tokens))
    previous = json.loads((args.prior / 'summary.json').read_bytes())
    if (previous['pretrained']['requested_revision'] != revision or set(previous['eos_token_ids']) != runner.eos):
        raise ValueError('changed backbone revision or stop tokens')
    prior = prior_generations(args.prior, cases, args.arm, report)
    limit = previous['max_new_tokens']['open']
    torch.cuda.reset_peak_memory_stats(device)
    with decoder_context(lm, args.language, args.codec):
        began = runner.now()
        rows = continue_rows(runner, cases, objects, prior, args.arm, codec, limit, report)
        elapsed = runner.now() - began
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / 'predictions.jsonl'
    with output.open('w', encoding='utf-8') as stream:
        for row in score_rows(cases, rows, args.arm):
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)
    continued = [z for z in rows if prior[z['id']]['stop_reason'] == 'length']
    report.update(previous_limit=limit, setup_seconds=began-start, arm_seconds=elapsed,
                  predictions_sha256=digest(output), runtime=model_runtime(MODEL_9B, device),
                  prefill_tokens=sum(z['prefix_tokens'] + z['suffix_tokens'] + limit for z in continued),
                  additional_tokens=sum(len(z['token_ids']) - limit for z in continued))
    write_json(args.out / 'summary.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('base9', 'data', 'prior', 'out', 'codec', 'language'):
        parser.add_argument('--' + field, type=Path, required=field not in ('codec', 'language'))
    parser.add_argument('--arm', choices=('text', 'place', 'place_blank'), required=True)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--open-tokens', type=int, default=1024)
    run(parser.parse_args())
