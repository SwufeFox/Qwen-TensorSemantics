"""Measure whether Qwen's own caption probabilities follow a change in the complete tensor."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch
from torch.nn import functional as F

from scripts.qwen_market_preflight import digest
from scripts.qwen_perception_eval import decoder_context
from scripts.qwen_perception_interface import load_adapter, render_object
from scripts.qwen_perception_places import load_places
from scripts.qwen_sense_train import write_json
from tensor_semantics.qwen import MODEL_9B, REVISIONS, chat_frame, load_qwen, model_source


PROMPT = 'State an observation that is supported by this object.'
WORLDS = ('original', 'changed')


def records(path):
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def sentence_logps(lm, prefix, suffix_ids, options, pad_id):
    """Right padding is strictly after every scored token. The last prompt state predicts token zero."""
    device = prefix.device
    lengths = [len(ids) for ids in options]
    if not lengths or min(lengths) < 1 or not suffix_ids:
        raise ValueError('a prompt and nonempty sentence tokens are required')
    width = max(lengths)
    targets = torch.full((len(options), width), pad_id, dtype=torch.long, device=device)
    for i, ids in enumerate(options):
        targets[i, :len(ids)] = torch.tensor(ids, device=device)
    embed = lm.get_input_embeddings()
    shared = torch.cat((prefix, embed(torch.tensor(suffix_ids, device=device))))
    inputs = torch.cat((shared.expand(len(options), -1, -1), embed(targets[:, :-1])), dim=1)
    hidden = lm.model(inputs_embeds=inputs, use_cache=False).last_hidden_state[:, len(shared) - 1:]
    valid = torch.arange(width, device=device) < torch.tensor(lengths, device=device)[:, None]
    logits = lm.get_output_embeddings()(hidden[valid]).float()
    logps = -F.cross_entropy(logits, targets[valid], reduction='none')
    return [v.tolist() for v in logps.cpu().split(lengths)]


def run(args):
    from transformers import AutoTokenizer
    from scripts.qwen_market_ranker import MARKET_LAYERS

    inputs = records(args.objects)
    objects = {(row['scene'], row['world']): row['obj'] for row in inputs}
    by_scene = defaultdict(list)
    specifications = records(args.sentences)
    for p in specifications:
        sentences = p['alternatives']
        if not sentences or any(not isinstance(s, str) or not s.strip() for s in sentences) or len(set(sentences)) != len(sentences):
            raise ValueError('expected one or more distinct nonempty native continuations')
        by_scene[p['scene']].append(p)
    if (len({p['id'] for p in specifications}) != len(specifications) or len(inputs) != len(objects)
            or set(objects) != {(s, w) for s in by_scene for w in WORLDS}):
        raise ValueError('expected unique contrasts and complete paired objects')
    conditions = json.loads(args.arms.read_text(encoding='utf-8'))
    if args.sentence_batch is not None and args.sentence_batch < 1:
        raise ValueError('sentence batch size must be positive')
    revision = REVISIONS[MODEL_9B]
    source = model_source(args.base9, MODEL_9B)
    device = torch.device('cuda')
    tok = AutoTokenizer.from_pretrained(source, revision=revision, use_fast=True)
    before, after = chat_frame(tok)
    suffix = tok.encode('\n' + PROMPT + after, add_special_tokens=False)
    lm = load_qwen(source, revision, device, MARKET_LAYERS, False, attention_lora=True).requires_grad_(False).eval()
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = dict(base=MODEL_9B, revision=revision, objects_sha256=digest(args.objects),
                    sentences_sha256=digest(args.sentences), configuration_sha256=digest(args.arms),
                    neutral_prompt=PROMPT, scoring='Mean native conditional log probability including every sentence token and excluding EOS.',
                    base_config_digests={p:digest(Path(source)/p) for p in ('config.json','model.safetensors.index.json','tokenizer.json','tokenizer_config.json')},
                    sentence_batch=args.sentence_batch, arms={})
    output = args.out / 'likelihoods.jsonl'
    tmp = output.with_suffix('.tmp')
    with torch.inference_mode(), tmp.open('w', encoding='utf-8') as f:
        for name, cond in conditions.items():
            arm = cond['arm']
            numeric = Path(cond['numeric']) if cond.get('numeric') else None
            language = Path(cond['language']) if cond.get('language') else None
            if (arm not in ('text', 'blank', 'coefficients', 'place_blank', 'place', 'soft')
                    or (arm != 'place_blank' and (arm in ('place', 'soft')) != (numeric is not None))):
                raise ValueError(f'inconsistent numerical configuration for {name}')
            if language is not None and numeric is None:
                raise ValueError('a learned language checkpoint requires its numerical parent')
            adapter = load_adapter(numeric, device) if arm == 'soft' else load_places(numeric, device) if numeric else None
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
            start = perf_counter()
            check = None
            written = 0
            identical = 0
            with decoder_context(lm, language, numeric):
                for scene, contrasts in by_scene.items():
                    flat = [(p['id'], j, text) for p in contrasts for j, text in enumerate(p['alternatives'])]
                    ids = [tok.encode(text, add_special_tokens=False) for _, _, text in flat]
                    if any(tok.decode(seq, clean_up_tokenization_spaces=False) != text for seq, (_, _, text) in zip(ids, flat, strict=True)):
                        raise ValueError('the native tokenizer must round-trip both statements')
                    previous = None
                    for world in WORLDS:
                        pre = render_object(objects[scene, world], tok, arm, adapter=adapter,
                                            embedding=lm.get_input_embeddings(), before=before)
                        if previous is not None:
                            identical += int(torch.equal(previous, pre))
                        previous = pre
                        width = args.sentence_batch or len(ids)
                        scored = [values for i in range(0, len(ids), width) for values in
                                  sentence_logps(lm, pre, suffix, ids[i:i + width], tok.eos_token_id)]
                        if check is None:
                            single = sentence_logps(lm, pre, suffix, ids[:1], tok.eos_token_id)[0]
                            check = dict(scene=scene, world=world, contrast=flat[0][0], option=flat[0][1],
                                         independent_single_logps=single, max_token_difference=max(abs(a-b) for a,b in zip(scored[0],single,strict=True)),
                                         mean_logp_difference=mean(scored[0])-mean(single))
                            full_tail = torch.tensor(suffix + ids[0], device=device)
                            full_input = torch.cat((pre, lm.get_input_embeddings()(full_tail)))[None]
                            labels = torch.full(full_input.shape[:2], -100, device=device, dtype=torch.long)
                            labels[0, -len(ids[0]):] = full_tail[-len(ids[0]):]
                            native_loss = lm(inputs_embeds=full_input, labels=labels, use_cache=False).loss.item()
                            check.update(native_masked_lm_loss=native_loss, single_vs_native_ce=-mean(single)-native_loss)
                        for (identity, j, text), target, logps in zip(flat, ids, scored, strict=True):
                            row = dict(model=name, scene=scene, world=world, id=identity, option=j, sentence=text,
                                       object_positions=len(pre), suffix_positions=len(suffix), token_ids=target,
                                       token_logps=logps, mean_logp=mean(logps))
                            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                            written += 1
            torch.cuda.synchronize(device)
            metadata['arms'][name] = dict(rows=written, numeric_sha256=digest(numeric) if numeric else None,
                language_sha256=digest(language) if language else None, seconds=perf_counter()-start,
                peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device), equal_embedded_pairs=identical,
                batched_single_check=check)
            f.flush()
            print('RECOGNITION', name, written, flush=True)
    tmp.replace(output)
    metadata['likelihoods_sha256'] = digest(output)
    write_json(args.out/'summary.json', metadata)


def outcomes(scores, original_option):
    o, c = original_option, 1-original_option
    d_original = scores['original', o] - scores['changed', o]
    d_changed = scores['changed', c] - scores['original', c]
    choice_original = scores['original', o] - scores['original', c]
    choice_changed = scores['changed', c] - scores['changed', o]
    return dict(interaction=d_original+d_changed, original_sentence_world_margin=d_original,
                changed_sentence_world_margin=d_changed, original_choice_margin=choice_original,
                changed_choice_margin=choice_changed, both_sentences_prefer_true_input=min(d_original,d_changed)>0,
                correct_choice_on_both_inputs=min(choice_original,choice_changed)>0)


def score(directory, key_path):
    entries = records(key_path)
    key = {p['id']: p for p in entries}
    if len(key) != len(entries) or any(type(p['original_option']) is not int or p['original_option'] not in (0, 1) for p in entries):
        raise ValueError('expected unique contrasts with binary original assignments')
    meta = json.loads((directory/'summary.json').read_text(encoding='utf-8'))
    path = directory/'likelihoods.jsonl'
    if digest(path) != meta['likelihoods_sha256']:
        raise ValueError('native score digest differs')
    grouped = defaultdict(dict)
    for row in records(path):
        k, world, option = row['id'], row['world'], row['option']
        if (k not in key or row['scene'] != key[k]['scene'] or option not in (0,1) or world not in WORLDS
                or row['sentence'] != key[k]['alternatives'][option]
                or len(row['token_ids']) != len(row['token_logps']) or not row['token_ids']
                or not all(math.isfinite(x) and x <= 0 for x in row['token_logps'])
                or row['mean_logp'] != mean(row['token_logps'])):
            raise ValueError(f'inconsistent native sentence score for {k}')
        g = grouped[row['model'], k]
        if (world,option) in g:
            raise ValueError(f'duplicate native score for {k}')
        g[world,option] = row['mean_logp']
    if set(grouped) != {(a,k) for a in meta['arms'] for k in key} or any(len(g) != 4 for g in grouped.values()):
        raise ValueError('the score matrix is incomplete')
    rows = [dict(model=a, id=k, scene=key[k]['scene'], category=key[k]['category'],
                 **outcomes(g, key[k]['original_option'])) for (a,k),g in sorted(grouped.items())]

    def count(group):
        margins = [r['interaction'] for r in group]
        return dict(contrasts=len(group), positive=sum(i>0 for i in margins), ties=sum(i==0 for i in margins),
                    negative=sum(i<0 for i in margins), mean_interaction=mean(margins),
                    both_sentences_prefer_true_input=sum(r['both_sentences_prefer_true_input'] for r in group),
                    correct_choice_on_both_inputs=sum(r['correct_choice_on_both_inputs'] for r in group))

    summary = {}
    for arm in meta['arms']:
        part = [r for r in rows if r['model']==arm]
        summary[arm] = dict(overall=count(part), by_scene={s:count([r for r in part if r['scene']==s]) for s in sorted({r['scene'] for r in part})})
    return dict(arms=summary, per_contrast=rows, blinded_likelihoods_sha256=digest(path), key_sha256=digest(key_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='action', required=True)
    gpu = modes.add_parser('run')
    gpu.add_argument('--base9', required=True)
    gpu.add_argument('--sentence-batch', type=int, help='maximum simultaneous continuations for one object')
    for name in ('objects','sentences','arms','out'):
        gpu.add_argument('--'+name, type=Path, required=True)
    cpu = modes.add_parser('score')
    for name in ('directory','key','out'):
        cpu.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'run':
        run(args)
    else:
        write_json(args.out, score(args.directory, args.key))


if __name__ == '__main__':
    main()
