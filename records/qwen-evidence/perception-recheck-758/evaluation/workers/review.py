"""Evaluate two-turn revision under controlled changes of the complete source object."""
import hashlib
import json
from pathlib import Path
import sys
from time import monotonic

import torch
from transformers import AutoTokenizer
from scripts.qwen_market_preflight import digest
from scripts.qwen_market_ranker import MARKET_LAYERS
from scripts.qwen_perception_chat import turn_suffix
from scripts.qwen_perception_eval import decoder_context, generation_end_ids, greedy, load_split
from scripts.qwen_perception_interface import render_object
from scripts.qwen_perception_places import load_places
from tensor_semantics.qwen import MODEL_9B, REVISIONS, chat_frame, load_qwen, model_source


def load(config):
    for key in ('bindings', 'drafts', 'language'):
        if digest(Path(config[key])) != config[key + '_sha']:
            raise ValueError('source identity mismatch: ' + key)
    _, objects, hashes = load_split(Path(config['source']), 'test')
    if hashes != config['hashes']:
        raise ValueError('unexpected numerical sources')
    drafts = {x['uid']: x for x in map(json.loads, Path(config['drafts']).read_bytes().splitlines())}
    cells = list(map(json.loads, Path(config['bindings']).read_bytes().splitlines()))
    ids = {(x['uid'], x['world']) for x in cells}
    if len(ids) != len(cells) or ids != {(u, w) for u in drafts for w in ('original', 'changed')}:
        raise ValueError('expected both data assignments for each unique draft')
    for x in cells:
        d = drafts[x['uid']]
        if (x['scene'] != d['scene'] or x['origin'] != d['world'] or x['same'] != (x['world'] == d['world'])
                or config['first_prompt'] != d['question'] or not d['draft'].strip()):
            raise ValueError('draft bound to wrong source or prompt')
    return cells, drafts, objects


def main():
    began = monotonic()
    plan, label, directory = sys.argv[1:]
    config = json.loads(Path(plan).read_bytes())
    mode = config['conditions'][label]
    cells, drafts, objects = load(config)
    out = Path(directory)
    out.mkdir(exist_ok=True, parents=True)
    revision = REVISIONS[MODEL_9B]
    assert revision == config['base']['revision'] and MODEL_9B == config['base']['base']
    source = model_source('base', MODEL_9B)
    device = torch.device('cuda')
    tok = AutoTokenizer.from_pretrained(source, revision=revision, use_fast=True)
    before, _ = chat_frame(tok)
    model = load_qwen(source, revision, device, MARKET_LAYERS, False, attention_lora=True).requires_grad_(False).eval()
    eos = generation_end_ids(model, tok)
    numeric = Path(config['base']['numeric'])
    assert digest(numeric) == config['base']['numeric_sha256']
    language = Path(config['language']) if mode['adapter'] else None
    codec = None if mode['arm'] == 'text' else load_places(numeric, device)
    responses = out / 'predictions.jsonl'
    inputs = generated = natural = 0
    with torch.inference_mode(), decoder_context(model, language, numeric):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = monotonic()
        with responses.open('w', encoding='utf-8') as stream:
            for i, cell in enumerate(cells, 1):
                obj = objects[cell['scene'], cell['world']]['obj']
                draft = drafts[cell['uid']]
                prefix = render_object(obj, tok, mode['arm'], adapter=codec,
                                       embedding=model.get_input_embeddings(), before=before)
                assert len(prefix) == cell['prefix']
                tail = turn_suffix(tok, before, [draft['question'], mode['prompt']], [draft['draft']])
                prompt_ids = tok.encode(tail, add_special_tokens=False)
                new = greedy(model, prefix, prompt_ids, eos_token_ids=eos, max_new_tokens=config['max_new_tokens'])
                ended = new[-1] in eos
                text = tok.decode(new[:-1] if ended else new, skip_special_tokens=False,
                                  clean_up_tokenization_spaces=False)
                inputs += len(prefix) + len(prompt_ids)
                generated += len(new)
                natural += int(ended)
                record = dict(id=cell['id'], prefix=len(prefix), suffix=len(prompt_ids),
                              suffix_sha256=hashlib.sha256(json.dumps(prompt_ids).encode()).hexdigest(),
                              token_ids=new, response=text, stop='eos' if ended else 'length')
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
                if i % 8 == 0:
                    stream.flush()
                    print(label, i, generated, flush=True)
        torch.cuda.synchronize()
        elapsed = monotonic() - start
    report = dict(plan=digest(Path(plan)), label=label, condition=mode, base=MODEL_9B, revision=revision,
                  data=config['hashes'], language=digest(language) if language else None,
                  adapter=digest(numeric) if codec is not None else None, eos=sorted(eos),
                  predictions=digest(responses), input_positions=inputs, output_tokens=generated,
                  examples=len(cells), finished=natural, gpu=torch.cuda.get_device_name(),
                  seconds=elapsed, setup=start-began, peak=torch.cuda.max_memory_allocated())
    (out / 'summary.json').write_text(json.dumps(report, allow_nan=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
