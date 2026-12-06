"""Finish a recorded Qwen reasoning pass on the complete original numerical object."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch

from scripts.qwen_market_preflight import digest
from scripts.qwen_market_ranker import MARKET_LAYERS
from scripts.qwen_perception_eval import decoder_context, generation_end_ids, greedy, load_split, prior_generations, question_suffix
from scripts.qwen_perception_interface import load_adapter, render_object
from scripts.qwen_perception_places import load_places
from scripts.qwen_perception_report import verify_tokens
from scripts.qwen_sense_train import write_json
from tensor_semantics.qwen import MODEL_9B, REVISIONS, chat_frame, load_qwen, model_source


def replay_parts(tokenizer, row, eos):
    ids = row['token_ids']
    if 'thinking_final_start' not in row or not ids or eos.intersection(ids[:-1]):
        raise ValueError('expected an original native thinking pass ending at its first stop')
    verify_tokens(tokenizer, row, eos)
    start = row['thinking_final_start']
    if ids[-1] in eos:
        return 'natural_eos', ids[start:] if start is not None else ids[-1:], []
    if start is not None:
        return 'continue_existing_final', ids[start:], []
    boundary = tokenizer.encode('</think>\n\n', add_special_tokens=False)
    if not boundary or boundary[0] != tokenizer.convert_tokens_to_ids('</think>'):
        raise ValueError('expected the native thinking-to-answer boundary')
    return 'insert_native_boundary', [], boundary


def run(args):
    from transformers import AutoTokenizer

    if args.final_tokens < 1:
        raise ValueError('expected a positive final-token budget')
    first = json.loads((args.first / 'summary.json').read_bytes())
    arm = first['arm']
    if (arm not in ('text', 'blank', 'soft', 'place', 'coefficients', 'place_blank')
            or (arm != 'place_blank' and (arm in ('soft', 'place')) != bool(args.numeric))):
        raise ValueError('supply the original numeric checkpoint for a learned numerical interface')
    cases, objects, hashes = load_split(args.data, first['split'], first.get('limit_scenes'))
    revision = REVISIONS[MODEL_9B]
    if first['pretrained']['requested_revision'] != revision:
        raise ValueError('first-pass base revision differs')
    source = model_source(args.base9, MODEL_9B)
    expected = dict(arm=arm, split=first['split'], data_sha256=hashes, scalar_only=False, open_thinking=True,
                    adapter_sha256=digest(args.numeric) if args.numeric else None,
                    language_sha256=digest(args.language) if args.language else None, answer_style=first['answer_style'],
                    pretrained={'config_digests': {f: digest(Path(source) / f) for f in
                                ('config.json', 'model.safetensors.index.json', 'tokenizer.json', 'tokenizer_config.json')}})
    previous = prior_generations(args.first, cases, arm, expected)
    selected = [c for c in cases if c['gold'] is None]
    if not selected:
        raise ValueError('the recorded panel has no open responses')
    device = torch.device('cuda')
    tok = AutoTokenizer.from_pretrained(source, revision=revision, use_fast=True)
    before, after = chat_frame(tok, thinking=True)
    lm = load_qwen(source, revision, device, MARKET_LAYERS, False, attention_lora=True).requires_grad_(False).eval()
    eos = generation_end_ids(lm, tok)
    if eos != set(first['eos_token_ids']):
        raise ValueError('first-pass end tokens differ')
    adapter = None
    if arm == 'soft':
        adapter = load_adapter(args.numeric, device)
    elif arm in ('place', 'place_blank') and args.numeric:
        adapter = load_places(args.numeric, device)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / 'predictions.jsonl'
    temporary = path.with_suffix('.tmp')
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    began = perf_counter()
    with torch.inference_mode(), decoder_context(lm, args.language, args.numeric), temporary.open('w', encoding='utf-8') as stream:
        for case in selected:
            row = previous[case['id']]
            mode, visible, inserted = replay_parts(tok, row, eos)
            appended, replay_hash, positions = [], None, 0
            if mode != 'natural_eos':
                if len(row['token_ids']) != first['max_new_tokens']['open']:
                    raise ValueError('length-stopped source did not use its recorded token budget')
                prefix = render_object(objects[case['scene'], case['world']]['obj'], tok, arm, adapter=adapter,
                                       embedding=lm.get_input_embeddings(), before=before)
                suffix = tok.encode(question_suffix(case['question'], True, after, first['answer_style']), add_special_tokens=False)
                if (len(prefix), len(suffix)) != (row['prefix_tokens'], row['suffix_tokens']):
                    raise ValueError('reconstructed numerical or question positions differ')
                context = suffix + row['token_ids'] + inserted
                replay_hash = hashlib.sha256(json.dumps(context, separators=(',', ':')).encode()).hexdigest()
                positions = len(prefix) + len(context)
                appended = greedy(lm, prefix, context, eos_token_ids=eos, max_new_tokens=args.final_tokens)
            final = visible + appended
            stopped = final[-1] in eos
            answer = tok.decode(final[:-1] if stopped else final, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            record = dict(**case, arm=arm, token_ids=final, response=answer, stop_reason='eos' if stopped else 'length',
                          raw_text=tok.decode(final, skip_special_tokens=False, clean_up_tokenization_spaces=False),
                          mode=mode, inserted_ids=inserted, additional_generated_ids=appended, first_stop=row['stop_reason'],
                          first_generated=len(row['token_ids']), first_final_start=row['thinking_final_start'],
                          replay_suffix_sha256=replay_hash, replay_input_positions=positions)
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
        torch.cuda.synchronize(device)
    temporary.replace(path)
    write_json(args.out / 'summary.json', dict(base=MODEL_9B, revision=revision, source_arm=arm, rows=len(selected),
               data_sha256=hashes, first_predictions_sha256=first['predictions_sha256'], first_summary_sha256=digest(args.first/'summary.json'),
               numeric_sha256=expected['adapter_sha256'], language_sha256=expected['language_sha256'],
               predictions_sha256=digest(path), final_tokens=args.final_tokens, eos_token_ids=sorted(eos),
               seconds=perf_counter()-began, peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base9', 'data', 'first', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--numeric', type=Path)
    parser.add_argument('--language', type=Path)
    parser.add_argument('--final-tokens', type=int, required=True)
    run(parser.parse_args())
