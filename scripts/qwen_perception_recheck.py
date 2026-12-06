"""Replay a real Qwen answer and ask for a source-grounded revision on the same complete object."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch

from scripts.qwen_market_preflight import digest
from scripts.qwen_market_ranker import MARKET_LAYERS
from scripts.qwen_perception_chat import turn_suffix
from scripts.qwen_perception_eval import decoder_context, generation_end_ids, greedy, load_split
from scripts.qwen_perception_interface import render_object
from scripts.qwen_perception_places import load_places
from scripts.qwen_perception_recognition import records
from scripts.qwen_perception_report import verify_tokens
from scripts.qwen_sense_train import write_json
from tensor_semantics.qwen import MODEL_9B, REVISIONS, chat_frame, load_qwen, model_source


def first_answers(path, cfg, hashes, selected, tokenizer, numeric_sha, language_sha):
    summary = json.loads((path / 'summary.json').read_bytes())
    file = path / 'predictions.jsonl'
    if (digest(file) != cfg['predictions_sha256'] or summary['predictions_sha256'] != cfg['predictions_sha256']
            or summary['data_sha256'] != hashes or summary['arm'] != cfg['arm']
            or summary['pretrained']['requested_revision'] != REVISIONS[MODEL_9B]
            or summary['adapter_sha256'] != numeric_sha or summary['language_sha256'] != language_sha):
        raise ValueError('first answer model, data or generation identities differ')
    found = {}
    for row in records(file):
        identity = row['id']
        if identity not in selected:
            continue
        case = selected[identity]
        if identity in found or any(row[k] != case[k] for k in ('scene', 'world', 'question', 'gold')):
            raise ValueError(f'first answer is ambiguous or bound to a different case: {identity}')
        verify_tokens(tokenizer, row, set(summary['eos_token_ids']))
        if row['stop_reason'] != 'eos' or not row['response'].strip():
            raise ValueError(f'expected a naturally finished, nonempty initial answer: {identity}')
        found[identity] = row
    if found.keys() != selected.keys():
        raise ValueError('missing an enrolled first answer')
    return found


def run(args):
    from transformers import AutoTokenizer

    cfg = json.loads(args.config.read_bytes())
    cases, objects, hashes = load_split(Path(cfg['data']), 'test')
    scenes = set(cfg['scenes'])
    selected = {r['id']: r for r in cases if r['scene'] in scenes}
    if (not scenes or len(selected) != 2 * len(scenes) or cfg['data_sha256'] != hashes
            or any(r['gold'] is not None for r in selected.values())
            or {(r['scene'], r['world']) for r in selected.values()} != {
                (s, w) for s in scenes for w in ('original', 'changed')}):
        raise ValueError('expected one open case per world on the registered complete panel')
    source = model_source(args.base9, MODEL_9B)
    revision = REVISIONS[MODEL_9B]
    tok = AutoTokenizer.from_pretrained(source, revision=revision, use_fast=True)
    before, _ = chat_frame(tok)
    device = torch.device('cuda')
    lm = load_qwen(source, revision, device, MARKET_LAYERS, False, attention_lora=True).requires_grad_(False).eval()
    embedding = lm.get_input_embeddings()
    eos = generation_end_ids(lm, tok)
    meta = dict(base=MODEL_9B, revision=revision, config_sha256=digest(args.config), data_sha256=hashes,
                question=cfg['question'], max_new_tokens=cfg['max_new_tokens'], arms={})
    for group, spec in cfg['sources'].items():
        numeric = Path(spec['numeric']) if 'numeric' in spec else None
        language = Path(spec['language']) if 'language' in spec else None
        nsh, lsh = digest(numeric) if numeric else None, digest(language) if language else None
        first = first_answers(Path(spec['directory']), spec, hashes, selected, tok, nsh, lsh)
        codec = load_places(numeric, device) if numeric else None
        with torch.inference_mode(), decoder_context(lm, language, numeric):
            for name, arm in spec['views'].items():
                if arm != spec['arm'] and (spec['arm'], arm) != ('place', 'place_blank'):
                    raise ValueError('unexpected second-turn numerical interface')
                directory = args.out / name
                directory.mkdir(parents=True, exist_ok=True)
                output = directory / 'predictions.jsonl'
                tmp = output.with_suffix('.tmp')
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                start = perf_counter()
                with tmp.open('w', encoding='utf-8') as stream:
                    for identity, case in selected.items():
                        row = first[identity]
                        prefix = render_object(objects[case['scene'], case['world']]['obj'], tok, arm,
                                               adapter=codec,
                                               embedding=embedding, before=before)
                        if len(prefix) != row['prefix_tokens']:
                            raise ValueError('second-turn evidence must occupy all first-turn object positions')
                        tail = turn_suffix(tok, before, [case['question'], cfg['question']], [row['response']])
                        ids = tok.encode(tail, add_special_tokens=False)
                        new = greedy(lm, prefix, ids, eos_token_ids=eos, max_new_tokens=cfg['max_new_tokens'])
                        stopped = new[-1] in eos
                        answer = tok.decode(new, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                        record = dict(id=identity, scene=case['scene'], world=case['world'], gold=None,
                                      question=cfg['question'], first_question=case['question'], first_answer=row['response'],
                                      suffix_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                                      response=answer, token_ids=new, stop_reason='eos' if stopped else 'length',
                                      prefix_tokens=len(prefix), suffix_tokens=len(ids))
                        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
                tmp.replace(output)
                torch.cuda.synchronize(device)
                meta['arms'][name] = dict(first_source=group, first_sha256=spec['predictions_sha256'], arm=arm,
                    numeric_parent_sha256=nsh, language_sha256=lsh, revised_rows=len(first),
                    predictions_sha256=digest(output), seconds=perf_counter()-start,
                    peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device))
    write_json(args.out/'summary.json', meta)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base9', 'config', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    run(parser.parse_args())
