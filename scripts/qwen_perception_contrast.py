"""Compare full-vocabulary continuations with and without digit-conditioned logit changes."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from scripts.qwen_market_preflight import digest
from scripts.qwen_market_ranker import MARKET_LAYERS
from scripts.qwen_perception_eval import _Runner, decoder_context, load_split, score_rows
from scripts.qwen_perception_places import load_places
from scripts.qwen_sense_train import write_json
from tensor_semantics.qwen import MODEL_9B, REVISIONS, load_qwen, model_runtime, model_source


@torch.inference_mode()
def paired_decode(lm, inputs, eos, limit, *, contrast, permutation=None):
    """Both cache rows see the same emitted history, including after the first correction."""
    if inputs.ndim != 3 or inputs.shape[0] != 2 or not inputs.shape[1] or limit < 1:
        raise ValueError('expected two aligned prompts and a positive generation limit')
    head = lm.get_output_embeddings()
    state = lm.model(inputs_embeds=inputs, use_cache=True)
    generated, visible_ids = [], []
    for step in range(limit):
        visible, masked = head(state.last_hidden_state[:, -1]).float().unbind()
        native = visible.argmax()
        if contrast:
            change = visible - masked
            if permutation is not None:
                change = change.index_select(0, permutation)
            selected = (visible + change).argmax()
        else:
            selected = native
        token, ordinary = torch.stack((selected, native)).tolist()
        generated.append(token)
        visible_ids.append(ordinary)
        if token in eos or step + 1 == limit:
            break
        state = lm.model(input_ids=selected.expand(2, 1).contiguous(),
                         past_key_values=state.past_key_values, use_cache=True)
    return generated, visible_ids


def run(args):
    from transformers import AutoTokenizer

    cases, objects, hashes = load_split(args.data, args.split)
    if not cases or any(c['gold'] is not None for c in cases):
        raise ValueError('expected open questions')
    device = torch.device('cuda')
    source = model_source(args.base9, MODEL_9B)
    revision = REVISIONS[MODEL_9B]
    tok = AutoTokenizer.from_pretrained(source, revision=revision, use_fast=True)
    lm = load_qwen(source, revision, device, MARKET_LAYERS, False, attention_lora=True).requires_grad_(False).eval()
    runner = _Runner(lm, tok, device, 1, 'direct', args.open_tokens, thinking=False)
    codec = load_places(args.codec, device)
    # Preserve the exact correction histogram at any given prefix, breaking its token assignment.
    perm = torch.randperm(runner.head.weight.shape[0], generator=torch.Generator().manual_seed(args.seed))
    perm_hash = hashlib.sha256(perm.numpy().tobytes()).hexdigest()
    perm = perm.to(device)
    identity = dict(model=MODEL_9B, requested_revision=revision, config_digests={
        name: digest(Path(source) / name) for name in
        ('config.json', 'model.safetensors.index.json', 'tokenizer.json', 'tokenizer_config.json')})
    common = dict(arm='place', split=args.split, data_sha256=hashes, pretrained=identity,
                  adapter_sha256=digest(args.codec), language_sha256=digest(args.language) if args.language else None,
                  eos_token_ids=sorted(runner.eos), max_new_tokens=dict(open=args.open_tokens),
                  prompt_views=['place', 'place_blank'], batch_size=2)
    with torch.inference_mode(), decoder_context(lm, args.language, args.codec):
        for mode in ('native', 'contrast', 'permuted'):
            folder = args.out / mode
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / 'predictions.jsonl'
            tmp = path.with_suffix('.tmp')
            torch.cuda.reset_peak_memory_stats(device)
            start = runner.now()
            total_prompt = total_generated = overrides = 0
            with tmp.open('w', encoding='utf-8') as stream:
                for case in cases:
                    record = objects[case['scene'], case['world']]
                    prefixes = [runner.prefix(record, arm, codec) for arm in common['prompt_views']]
                    suffix = runner.embedding(runner.ids(runner.suffix(case)))
                    prompt = torch.cat((torch.stack(prefixes), suffix.expand(2, -1, -1)), dim=1)
                    ids, visible = paired_decode(lm, prompt, runner.eos, args.open_tokens,
                                                 contrast=mode != 'native', permutation=perm if mode == 'permuted' else None)
                    pred = runner.prediction(case, 'place', ids, len(prefixes[0]), len(suffix), 'paired_digits')
                    row, = score_rows([case], [pred], 'place')
                    row.update(decoding=mode, visible_argmax_ids=visible)
                    total_prompt += prompt.shape[1]
                    total_generated += len(ids)
                    overrides += sum(a != b for a, b in zip(ids, visible, strict=True))
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            tmp.replace(path)
            report = dict(**common, decoding=mode, predictions_sha256=digest(path),
                          arm_seconds=runner.now() - start, runtime=model_runtime(MODEL_9B, device),
                          total_prompt_tokens=total_prompt, processed_prompt_positions=2 * total_prompt,
                          total_generated_tokens=total_generated, overrides=overrides)
            if mode == 'permuted':
                report.update(seed=args.seed, permutation_sha256=perm_hash)
            write_json(folder / 'summary.json', report)
            print('CONTRAST', mode, total_generated, overrides, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('base9', 'data', 'codec', 'out'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--language', type=Path)
    parser.add_argument('--split', choices=('dev', 'test'), required=True)
    parser.add_argument('--open-tokens', type=int, default=160)
    parser.add_argument('--seed', type=int, default=746)
    run(parser.parse_args())
