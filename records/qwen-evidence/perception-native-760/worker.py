"""Full-context comparison using one frozen Qwen checkpoint and identical raw objects."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic

import torch
from transformers import AutoTokenizer

from scripts.qwen_market_preflight import digest
from scripts.qwen_market_ranker import MARKET_LAYERS
from scripts.qwen_perception_eval import (THINKING_SAMPLING, _decode, _prefill, decoder_context,
                                          generation_budget, generation_end_ids, load_split, thinking_final_start)
from scripts.qwen_perception_interface import _scalar, load_adapter, object_layout, render_object
from scripts.qwen_perception_places import load_places
from tensor_semantics.qwen import MODEL_9B, REVISIONS, chat_frame, load_qwen, model_source


def write(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def fingerprint(tensor):
    return sha256(tensor.contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


def fidelity(obj, tok, before, embedding, prefixes, adapter):
    # Re-read only from the actual model inputs, never the encoder's pre-rounding distribution.
    codes = [tok.encode(str(i), add_special_tokens=False) for i in range(10)]
    assert all(len(c) == 1 for c in codes)
    digits = [c[0] for c in codes]
    positions = []
    targets = []

    def record(value, pos):
        ids = tok.encode(_scalar(value), add_special_tokens=False)
        for offset, token in enumerate(ids):
            if token in digits:
                positions.append(pos + offset)
                targets.append(digits.index(token))
        return ids

    layout = object_layout(obj, tok, 'text', before, number_tokens=record)
    text, place, mask = (prefixes[k] for k in ('text', 'place', 'place_blank'))
    device = text.device
    assert torch.equal(text, embedding(torch.tensor(layout.ids, device=device)))
    assert text.shape == place.shape == mask.shape
    other = torch.ones(len(text), dtype=torch.bool, device=device)
    other[positions] = False
    assert torch.equal(text[other], place[other]) and torch.equal(text[other], mask[other])
    anchors = embedding(torch.tensor(digits, device=device)).float()
    nearest = torch.cdist(place[positions].float(), anchors).argmin(dim=1)
    error = nearest != torch.tensor(targets, device=device)
    soft = object_layout(obj, tok, 'soft', before, adapter=adapter)
    assert len(soft.ids) == len(prefixes['soft']) and len(soft.slots) == len(soft.observed)
    return dict(digit_positions=len(positions), nearest_digit_errors=int(error.sum()),
                changed_embeddings=int((place[positions] != text[positions]).any(dim=1).sum()),
                non_digit_positions=int(other.sum()), observed=sum(soft.observed), missing=soft.observed.count(False),
                positions={k: len(v) for k, v in prefixes.items()},
                embedding_sha256={k: fingerprint(v) for k, v in prefixes.items()})


def deliver(lm, tok, prompt, suffix, eos, seed, thinking):
    used = len(prompt) + len(suffix)
    limit = generation_budget(lm, used)
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = monotonic()
    state = _prefill(lm, prompt, suffix, True)
    assert torch.isfinite(state.last_hidden_state[:, -1]).all()
    prefill = monotonic() - start
    ids = _decode(lm, state, [[]], limit, eos, sample=True)[0]
    torch.cuda.synchronize()
    elapsed = monotonic() - start
    del state
    ended = ids[-1] in eos
    assert ended or len(ids) == limit
    body = ids[:-1] if ended else ids
    boundary = thinking_final_start(tok, body) if thinking else 0
    final_ids = [] if boundary is None else body[boundary:]
    reasoning = len(body) if boundary is None else max(0, boundary - 1)
    text = tok.decode(final_ids, clean_up_tokenization_spaces=False, skip_special_tokens=False)
    return dict(input_positions=used, generation_budget=limit, output_tokens=len(ids),
                reasoning_tokens=reasoning, thinking_final_start=boundary, visible_tokens=len(final_ids),
                final_ids=final_ids, response=text, stop='eos' if ended else 'context',
                eos_id=ids[-1] if ended else None, generated_sha256=sha256(json.dumps(ids).encode()).hexdigest(),
                seconds=elapsed, prefill_seconds=prefill, peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(), seed=seed)


def main():
    started = monotonic()
    plan, directory = map(Path, sys.argv[1:])
    cfg = json.loads(plan.read_bytes())
    directory.mkdir(exist_ok=True, parents=True)
    paths = {k: Path(f['path']) for k, f in cfg['weights'].items()}
    for key, path in paths.items():
        assert digest(path) == cfg['weights'][key]['sha256']
    cases, objects, hashes = load_split(Path(cfg['source']), 'test')
    assert hashes == cfg['hashes'] and cfg['sampling'] == THINKING_SAMPLING
    assert cfg['base'] == MODEL_9B and cfg['revision'] == REVISIONS[MODEL_9B]
    source = model_source('base', MODEL_9B)
    device = torch.device('cuda')
    nf4 = cfg['precision'] == 'nf4'
    tok = AutoTokenizer.from_pretrained(source, revision=cfg['revision'], use_fast=True)
    lm = load_qwen(source, cfg['revision'], device, MARKET_LAYERS, nf4, attention_lora=True).requires_grad_(False).eval()
    embedding = lm.get_input_embeddings()
    assert embedding.weight.dtype == (torch.float32 if nf4 else torch.bfloat16)
    assert bool(getattr(lm, 'is_loaded_in_4bit', False)) == nf4
    eos = generation_end_ids(lm, tok)
    adapters = dict(text=None, soft=load_adapter(paths['soft'], device), place=load_places(paths['digits'], device))
    adapters['place_blank'] = adapters['place']
    assert adapters['place'].native_notation
    before, thinking_tail = chat_frame(tok, thinking=True)
    direct_before, direct_tail = chat_frame(tok, thinking=False)
    assert before == direct_before and thinking_tail.rstrip().endswith('<think>') and '</think>' in direct_tail
    suffixes = {k: tok.encode('\n' + cfg['question'] + tail, add_special_tokens=False)
                for k, tail in [(True, thinking_tail), (False, direct_tail)]}
    report = dict(plan=digest(plan), base=MODEL_9B, revision=cfg['revision'], hashes=hashes, precision=cfg['precision'],
                  config=digest(Path(source) / 'config.json'), context=lm.config.max_position_embeddings,
                  gpu=torch.cuda.get_device_name(), gpu_bytes=torch.cuda.get_device_properties(0).total_memory,
                  eos=sorted(eos), suffixes={str(k): v for k, v in suffixes.items()},
                  sampling=THINKING_SAMPLING, setup_seconds=monotonic() - started, checks={}, completed=[])
    assert report['context'] == cfg['context']
    outputs = directory / 'predictions.jsonl'
    with torch.inference_mode(), outputs.open('x', encoding='utf8') as stream:
        for scene in cfg['scenes']:
            pair = [c for c in cases if c['scene'] == scene and c['family'] == 'open']
            assert len(pair) == 2 and {c['world'] for c in pair} == {'original', 'changed'}
            assert all(c['question'] == cfg['question'] and c['gold'] is None for c in pair)
            prefixes = {}
            for case in pair:
                world = case['world']
                obj = objects[scene, world]['obj']
                prefixes[world] = {k: render_object(obj, tok, k, adapter=v, embedding=embedding, before=before)
                                   for k, v in adapters.items()}
                report['checks'][case['id']] = fidelity(obj, tok, before, embedding, prefixes[world], adapters['soft'])
            a, b = prefixes['original'], prefixes['changed']
            assert torch.equal(a['place_blank'], b['place_blank'])
            assert all(not torch.equal(a[k], b[k]) for k in ('text', 'place', 'soft'))
            for label, arm, trained, reasoning in cfg['conditions']:
                language = paths['language'] if trained else None
                with decoder_context(lm, language, paths['digits'] if trained else None):
                    for case in pair:
                        world = case['world']
                        if arm == 'place_blank' and world == 'changed':
                            continue  # Same GPU input, seed and weights. Score the one answer against both worlds.
                        key = label + '/' + case['id']
                        write(directory / 'progress.json', dict(current=key, **report))
                        record = deliver(lm, tok, prefixes[world][arm], suffixes[reasoning], eos, cfg['seed'], reasoning)
                        item = dict(id=key, label=label, arm=arm, scene=scene, world=world, language=trained,
                                    thinking=reasoning, object_positions=len(prefixes[world][arm]), **record)
                        stream.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + '\n')
                        stream.flush()
                        report['completed'].append(key)
                        print(key, item['stop'], item['output_tokens'], item['visible_tokens'], round(item['seconds'], 2), flush=True)
    report.update(predictions=digest(outputs), seconds=monotonic() - started)
    write(directory / 'summary.json', report)


if __name__ == '__main__':
    main()
