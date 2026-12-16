"""Score fixed alternatives and separately decode with no alternatives in the input."""
import json
from pathlib import Path
import sys
from time import monotonic

import torch
from torch.nn import functional as F
from transformers import AutoTokenizer

from scripts.qwen_market_preflight import digest
from scripts.qwen_market_ranker import MARKET_LAYERS
from scripts.qwen_perception_brief_fit import _first_difference
from scripts.qwen_perception_eval import generation_end_ids, greedy, load_split
from scripts.qwen_perception_grounded import load_language
from scripts.qwen_perception_interface import render_object
from scripts.qwen_perception_places import load_places
from tensor_semantics.qwen import MODEL_9B, REVISIONS, chat_frame, load_qwen, model_source


def compare(model, prefix, question, pair, eos):
    """Return unnormalized first-choice scores and the exact log likelihood through EOS."""
    i = _first_difference(*pair)
    if not (pair[0][i + 1:] == pair[1][i + 1:] and i < min(map(len, pair))):
        raise ValueError('expected one token substitution at fixed length')
    options = [seq[i] for seq in pair]
    embedding = model.get_input_embeddings()
    rows = []
    for ids in pair:
        extra = torch.tensor(question + ids, device=prefix.device)
        inputs = torch.cat((prefix, embedding(extra)))
        gold = torch.tensor(ids[i:] + [eos], device=prefix.device)
        hidden = model.model(inputs_embeds=inputs[None], use_cache=False).last_hidden_state
        logits = model.get_output_embeddings()(hidden[0, -len(gold):]).float()
        logp = -F.cross_entropy(logits, gold, reduction='none')
        rows.append(dict(ids=gold.tolist(), logp=logp.tolist(), option_logits=logits[0, options].tolist(),
                         top1=logits[0].argmax().item()))
    return dict(shared=pair[0][:i], candidates=rows)


def generate(model, tok, eos, prefix, suffix, limit):
    ids = greedy(model, prefix, suffix, eos_token_ids=eos, max_new_tokens=limit)
    done = ids[-1] in eos
    return dict(token_ids=ids, stop_reason='eos' if done else 'length',
                response=tok.decode(ids[:-1] if done else ids, skip_special_tokens=False,
                                    clean_up_tokenization_spaces=False))


def main():
    started = monotonic()
    plan_path, arm, output = sys.argv[1:]
    plan = json.loads(Path(plan_path).read_bytes())
    mode = plan['arms'][arm]
    revision = REVISIONS[MODEL_9B]
    assert plan['base']['base'] == MODEL_9B and plan['base']['revision'] == revision
    cases, objects, hashes = load_split(Path(plan['data']), 'test')
    assert hashes == plan['source_hashes']
    target_path = Path(plan['comparisons'])
    assert digest(target_path) == plan['comparison_hash']
    tests = {e['scene']: e['examples'] for e in json.loads(target_path.read_bytes())['disjoint']}
    old = json.loads(Path(plan['reuse']).read_bytes())['reuse'][arm]
    device = torch.device('cuda')
    base = model_source('base', MODEL_9B)
    tok = AutoTokenizer.from_pretrained(base, revision=revision, use_fast=True)
    before, after = chat_frame(tok)
    model = load_qwen(base, revision, device, MARKET_LAYERS, False, attention_lora=True).requires_grad_(False).eval()
    eos = generation_end_ids(model, tok)
    codec_file = Path(plan['base']['numeric'])
    sha = digest(codec_file)
    assert sha == plan['base']['numeric_sha256']
    codec = None if mode['interface'] == 'text' else load_places(codec_file, device)
    lang = mode['language']
    if lang:
        assert digest(Path(lang)) == plan['adapters'][lang]
        load_language(model, Path(lang), expected_numeric_sha=sha)
    timings = dict(scoring=0., finishing=0., open=0.)
    records, reports = [], []
    operations = []
    initialized = monotonic()
    with torch.inference_mode():
        for case in cases:
            scene = case['scene']
            original = scene.removeprefix('permuted-')
            answer_open = original in plan['open_scenes'] and case['id'] not in old
            if original not in tests and not answer_open:
                continue
            assert case['question'] == plan['prompt']
            obj = objects[scene, case['world']]['obj']
            prefix = render_object(obj, tok, mode['interface'], adapter=codec, embedding=model.get_input_embeddings(),
                                   before=before)
            question = tok.encode('\n' + case['question'] + after, add_special_tokens=False)
            header = dict(id=case['id'], scene=scene, world=case['world'], prefix_tokens=len(prefix),
                          suffix_tokens=len(question), question=case['question'])
            if answer_open:
                t = monotonic()
                out = generate(model, tok, eos, prefix, question, 384)
                reports.append(dict(**header, **out))
                timings['open'] += monotonic() - t
            for task, sentences in tests.get(original, {}).items():
                pair = [tok.encode(x, add_special_tokens=False) for x in sentences]
                t = monotonic()
                score = compare(model, prefix, question, pair, tok.eos_token_id)
                timings['scoring'] += monotonic() - t
                if original == scene:
                    t = monotonic()
                    score['continuation'] = generate(model, tok, eos, prefix, question + score['shared'], 192)
                    timings['finishing'] += monotonic() - t
                records.append(dict(**header, task=task, **score))
            operations.append(case['id'])
            print(arm, len(operations), len(records), len(reports), flush=True)
    result = dict(arm=arm, mode=mode, gpu=torch.cuda.get_device_name(), revision=revision, codec=sha,
                  language_sha=digest(Path(lang)) if lang else None, plan=digest(Path(plan_path)),
                  source_hashes=hashes, timings=timings, setup_seconds=initialized-started,
                  seconds=monotonic()-started, peak_bytes=torch.cuda.max_memory_allocated(),
                  eos=sorted(eos), operations=operations, scored=records, open=reports)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
