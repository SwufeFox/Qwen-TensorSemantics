"""Measure unmodified Qwen predictions. Neither task references nor scores enter free decoding."""
import json
import re
import sys
from pathlib import Path
from time import monotonic

import torch
from transformers import AutoTokenizer

from scripts.qwen_market_preflight import digest
from scripts.qwen_market_ranker import MARKET_LAYERS
from scripts.qwen_perception_brief_fit import _first_difference, load_pairs
from scripts.qwen_perception_eval import generation_end_ids, greedy, load_split
from scripts.qwen_perception_grounded import load_language
from scripts.qwen_perception_interface import render_object
from scripts.qwen_perception_places import load_places
from tensor_semantics.qwen import MODEL_9B, REVISIONS, chat_frame, load_qwen, model_source


def classes(tok, ids, names):
    # An entity can span multiple BPE tokens, or only part of one token.
    pieces = [tok.decode([i], clean_up_tokenization_spaces=False) for i in ids]
    text = ''.join(pieces)
    pattern = r'(?<!\w)(?:' + '|'.join(map(re.escape, names)) + r')(?!\w)'
    spans = [m.span() for m in re.finditer(pattern, text)]
    result = []
    start = 0
    for part in pieces:
        end = start + len(part)
        if any(start < j and i < end for i, j in spans):
            result.append('name')
        elif any(ch.isdecimal() for ch in part):
            result.append('digit')
        else:
            result.append('other')
        start = end
    return result


def compare(left, right, targets):
    # Use the union, giving a duplicated top-K index zero weight on its second appearance.
    ids = torch.cat([v.topk(32).indices for v in (left, right)], dim=1).sort().values
    weights = torch.ones_like(ids, dtype=left.dtype)
    weights[:, 1:] = (ids[:, 1:] != ids[:, :-1])
    mass = weights.sum(1, keepdim=True)

    def direction(x):
        chosen = x.gather(1, ids)
        centered = (chosen - (chosen * weights).sum(1, keepdim=True) / mass) * weights
        return torch.nn.functional.normalize(centered, dim=1)

    return {
        'kl': (((left.exp() - right.exp()) * (left - right)).sum(1) * .5).tolist(),
        'angle_distance': ((direction(left) - direction(right)).square().sum(1) * .5).tolist(),
        'changed_top1': (left.argmax(1) != right.argmax(1)).tolist(),
        'nll_delta': (left.gather(1, targets) - right.gather(1, targets)).flatten().tolist(),
    }


def main():
    start = monotonic()
    config_path, output = map(Path, sys.argv[1:])
    config = json.loads(config_path.read_bytes())
    model_id = REVISIONS[MODEL_9B]
    base = model_source('base', MODEL_9B)
    tok = AutoTokenizer.from_pretrained(base, revision=model_id, use_fast=True)
    before, after = chat_frame(tok)
    device = torch.device('cuda')
    model = load_qwen(base, model_id, device, MARKET_LAYERS, False, attention_lora=True).requires_grad_(False).eval()
    embed = model.get_input_embeddings()
    eos = generation_end_ids(model, tok)
    codec_file = Path(config['codec'])
    codec = load_places(codec_file, device)
    codec_hash = digest(codec_file)
    conditions = config['conditions']
    if 'text' in conditions:
        assert conditions == {'text': None} and config['mode'] == 'continuations'
    else:
        assert list(conditions)[0] == 'parent' and conditions['parent'] is None
    records, choices, instructions = [], [], {}
    mode = config['mode']
    if mode == 'history':
        cases, objects, hashes = load_split(Path(config['source']), 'test')
        reference = {v['id']: v for v in map(json.loads, Path(config['reference']).read_bytes().splitlines())}
    else:
        assert mode == 'continuations'
        cases, objects, hashes = load_split(Path(config['source']), 'test')
        tests = json.loads(Path(config['targets']).read_bytes())
        pairs, captions = load_pairs(Path(config['pairs']), Path(config['captions']))
        by_id = {p['id']: p for p in pairs}
        prompts = {c['scene']: c['question'] for c in cases}
        language = json.loads(Path(config['language']).read_bytes())
    summary = dict(base=MODEL_9B, revision=model_id, codec=codec_hash, settings=digest(config_path),
                   source=hashes, mode=mode, conditions={})

    def vector(obj, question, prefix, length):
        source = render_object(obj, tok, interface, adapter=codec, embedding=embed, before=before)
        tail = tok.encode('\n' + question + after, add_special_tokens=False) + prefix
        inputs = torch.cat((source, embed(torch.tensor(tail, device=device))))
        hidden = model.model(inputs_embeds=inputs[None], use_cache=False).last_hidden_state[0, -length:]
        return model.get_output_embeddings()(hidden).float()

    def probe(name, group, pair, question, objects_by_world):
        a, b = [tok.encode(t, add_special_tokens=False) + [tok.eos_token_id] for t in pair]
        j = _first_difference(a, b)
        assert a[:j] == b[:j]
        tokens = [a[j], b[j]]
        for layout, world, obj in objects_by_world:
            logits = vector(obj, question, a[:j], 1)[0]
            choices.append(dict(arm=arm, scene=name, task=group, layout=layout, world=world, shared=j,
                                options=tokens, option_logits=logits[tokens].tolist(), top1=logits.argmax().item()))

    with torch.no_grad():
        for arm, path in conditions.items():
            began = monotonic()
            interface = {'masked': 'place_blank', 'text': 'text'}.get(arm, 'place')
            if path:
                load_language(model, Path(path), expected_numeric_sha=codec_hash)
            if mode == 'history':
                for case in cases:
                    scene, world = case['scene'], case['world']
                    obj = objects[scene, world]['obj']
                    if obj['axes'][0]['type'] != 'nominal':
                        continue
                    item = reference[case['id']]
                    ids = item['token_ids']
                    assert item['question'] == case['question'] and ids[-1] in eos and item['stop_reason'] == 'eos'
                    other = 'changed' if world == 'original' else 'original'
                    perm = scene.removeprefix('permuted-') if scene.startswith('permuted-') else 'permuted-' + scene
                    target = torch.tensor(ids, device=device)[:, None]
                    left = vector(obj, item['question'], ids[:-1], len(ids)).log_softmax(-1)
                    row = dict(arm=arm, scene=scene, world=world, id=case['id'], types=classes(tok, ids, obj['axes'][0]['labels']),
                               entropy=(-(left.exp() * left).sum(1)).tolist(), nll=(-left.gather(1, target)).flatten().tolist())
                    for change, key in [('order', (perm, world)), ('values', (scene, other))]:
                        right = vector(objects[key]['obj'], item['question'], ids[:-1], len(ids)).log_softmax(-1)
                        row[change] = compare(left, right, target)
                        del right
                    del left
                    records.append(row)
            else:
                for key in tests['train']:
                    ids = [key + '/' + kind for kind in ('source', 'swapped')]
                    pair = [captions[k, 'original'] for k in ids]
                    matrices = [(layout, world, by_id[k][w]) for world, k in enumerate(ids)
                                for layout, w in enumerate(('original', 'changed'))]
                    probe(key, 'train', pair, by_id[ids[0]]['prompt'], matrices)
                for row in tests['disjoint']:
                    scene = row['scene']
                    matrices = [(layout, world, objects[s, w]['obj']) for world, w in enumerate(('original', 'changed'))
                                for layout, s in enumerate((scene, 'permuted-' + scene))]
                    for task, pair in row['examples'].items():
                        probe(scene, task, pair, prompts[scene], matrices)
                if arm not in ('masked', 'text'):
                    replies = []
                    for prompt in language:
                        text = tok.apply_chat_template([dict(role='user', content=prompt['question'])], tokenize=False,
                                                       enable_thinking=False, add_generation_prompt=True)
                        ids = tok.encode(text, add_special_tokens=False)
                        seq = greedy(model, embed(torch.tensor(ids[:-1], device=device)), ids[-1:],
                                     eos_token_ids=eos, max_new_tokens=96)
                        stop = seq[-1] in eos
                        replies.append(dict(id=prompt['id'], input_length=len(ids), token_ids=seq,
                                            stop='eos' if stop else 'length', text=tok.decode(seq[:-1] if stop else seq,
                                            clean_up_tokenization_spaces=False, skip_special_tokens=False)))
                    instructions[arm] = replies
            summary['conditions'][arm] = dict(sha256=digest(Path(path)) if path else None, seconds=monotonic()-began)
            print(mode, arm, len(records), len(choices), flush=True)
    summary.update(seconds=monotonic()-start, peak_bytes=torch.cuda.max_memory_allocated(),
                   records=records, choices=choices, language=instructions)
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
