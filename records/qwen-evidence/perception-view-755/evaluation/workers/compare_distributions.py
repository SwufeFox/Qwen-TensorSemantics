import json
import sys
from pathlib import Path
from time import monotonic

import torch
from torch.nn import functional as F
from transformers import AutoTokenizer
from scripts.qwen_market_preflight import digest
from scripts.qwen_market_ranker import MARKET_LAYERS
from scripts.qwen_perception_eval import load_split, generation_end_ids
from scripts.qwen_perception_grounded import load_language
from scripts.qwen_perception_interface import render_object
from scripts.qwen_perception_places import load_places
from tensor_semantics.qwen import REVISIONS, MODEL_9B, model_source, load_qwen, chat_frame

start = monotonic()
source, codec_path, reference, plain, aligned, output = map(Path, sys.argv[1:])
cases, objects, input_hashes = load_split(source, 'test')
parent = {v['id']: v for v in map(json.loads, reference.read_bytes().splitlines())}
revision = REVISIONS[MODEL_9B]
base = model_source('base', MODEL_9B)
tokenizer = AutoTokenizer.from_pretrained(base, revision=revision, use_fast=True)
before, after = chat_frame(tokenizer)
device = torch.device('cuda')
model = load_qwen(base, revision, device, MARKET_LAYERS, False, attention_lora=True).requires_grad_(False).eval()
codec = load_places(codec_path, device)
eos = generation_end_ids(model, tokenizer)
embed = model.get_input_embeddings()


def probabilities(obj, suffix, target):
    prefix = render_object(obj, tokenizer, 'place', adapter=codec, embedding=embed, before=before)
    ids = torch.cat((suffix, target[:-1]))
    prompt = torch.cat((prefix, embed(ids)))
    hidden = model.model(inputs_embeds=prompt[None], use_cache=False).last_hidden_state
    logits = model.get_output_embeddings()(hidden[0, -len(target):])
    return logits.float().log_softmax(dim=-1)


def measure(left, right, target):
    per_position = ((left.exp() - right.exp()) * (left - right)).sum(-1) / 2
    return dict(first=per_position[0].item(), mean=per_position.mean().item(),
                nll=F.nll_loss(right, target).item(), top1_agreement=(left.argmax(-1) == right.argmax(-1)).float().mean().item())


records = []
with torch.no_grad():
    for arm, path in [('parent', None), ('paired_ce', plain), ('view_kl', aligned)]:
        if path:
            load_language(model, path, expected_numeric_sha=digest(codec_path))
        for case in cases:
            scene, world = case['scene'], case['world']
            if objects[scene, world]['obj']['axes'][0]['type'] != 'nominal':
                continue
            idx = case['id']
            src = parent[idx]
            assert src['stop_reason'] == 'eos' and src['token_ids'][-1] in eos and src['question'] == case['question']
            target = torch.tensor(src['token_ids'], device=device)
            suffix = torch.tensor(tokenizer.encode('\n' + case['question'] + after, add_special_tokens=False), device=device)
            other = 'changed' if world == 'original' else 'original'
            reordered = scene.removeprefix('permuted-') if scene.startswith('permuted-') else 'permuted-' + scene
            current = probabilities(objects[scene, world]['obj'], suffix, target)
            row = dict(arm=arm, id=idx, scene=scene, world=world, tokens=len(target), source_nll=F.nll_loss(current, target).item())
            for key, index in [('order', (reordered, world)), ('values', (scene, other))]:
                row[key] = measure(current, probabilities(objects[index]['obj'], suffix, target), target)
            del current
            records.append(row)
        print(arm, len(records), flush=True)
report = dict(base=MODEL_9B, revision=revision, inputs=input_hashes, codec=digest(codec_path),
              references=digest(reference), paired_ce=digest(plain), view_kl=digest(aligned),
              seconds=monotonic()-start, peak=torch.cuda.max_memory_allocated(), records=records)
output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
