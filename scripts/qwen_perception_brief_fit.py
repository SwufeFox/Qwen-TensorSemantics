"""Align a Qwen language block or its compact numerical input to source-matched or decorrelated captions."""
import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
from random import Random
from time import perf_counter

import torch
from torch.nn import functional as F

from scripts.qwen_market_preflight import digest
from scripts.qwen_market_ranker import MARKET_LAYERS
from scripts.qwen_perception_fit import OPEN_PROMPTS
from scripts.qwen_perception_grounded import _restore, language_parameters, load_language
from scripts.qwen_perception_interface import FORMAT, ObjectAdapter, load_adapter, render_object
from scripts.qwen_perception_places import load_places
from scripts.qwen_reader_attribution import without_adapters
from scripts.qwen_sense_train import lr_factor, save_weights, weights_cpu, write_json
from tensor_semantics.qwen import MODEL_9B, REVISIONS, chat_frame, load_qwen, model_source


WORLDS = ('original', 'changed')


def load_pairs(objects, captions, published_captions=False):
    with captions.open(encoding='utf-8') as stream:
        descriptions = {}
        for line in stream:
            row = json.loads(line)
            if published_captions and ('world' in row or row.get('id') is None):
                raise ValueError('each published caption needs a chart id and no world label')
            key = row['id'], 'original' if published_captions else row['world']
            if (key in descriptions or key[1] not in WORLDS
                    or not isinstance(row.get('caption'), str) or not row['caption'].strip()):
                raise ValueError(f'invalid caption for {key}')
            descriptions[key] = row['caption']
    with objects.open(encoding='utf-8') as stream:
        pairs = [json.loads(line) for line in stream]
    for pair in pairs:
        if 'prompt' in pair and (not isinstance(pair['prompt'], str) or not pair['prompt'].strip()):
            raise ValueError('expected one nonempty prompt shared by both inputs')
    if published_captions and any(p.get('id') is None or any(w not in p for w in WORLDS) for p in pairs):
        raise ValueError('each published chart needs an id and both input tables')
    caption_worlds = ('original',) if published_captions else WORLDS
    keys = {(p['id'], w) for p in pairs for w in caption_worlds}
    if not pairs or len(keys) != len(pairs) * len(caption_worlds) or descriptions.keys() != keys:
        if published_captions:
            raise ValueError('each unique chart needs exactly one published caption with the same id')
        raise ValueError('each unique input pair needs two captions')
    return pairs, descriptions


def pair_schedule(count, epochs, seed, alignment):
    if count <= 0 or epochs <= 0 or alignment not in ('matched', 'decorrelated'):
        raise ValueError('expected paired inputs, positive epochs and a known alignment')
    if alignment == 'decorrelated' and epochs % 2:
        raise ValueError('the decorrelated control needs complete two-epoch cycles')
    flips = set(Random(seed + 1).sample(range(count), count // 2))
    prompts = Random(seed + 2).choices(OPEN_PROMPTS, k=count)
    rng = Random(seed)
    order = list(range(count))
    for epoch in range(epochs):
        rng.shuffle(order)
        for i in order:
            swap = alignment == 'decorrelated' and ((i in flips) != bool(epoch % 2))
            yield epoch, i, prompts[i], swap


def _training_views(swap, published_captions):
    if published_captions:
        return (('changed' if swap else 'original', 'original'),)
    if swap:
        return (('original', 'changed'), ('changed', 'original'))
    return (('original', 'original'), ('changed', 'changed'))


def _first_difference(left, right):
    for i, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return i
    if len(left) == len(right):
        raise ValueError('paired captions have identical token IDs')
    return min(len(left), len(right))  # The shorter continuation should end here.


def _caption_logits(lm, tokenizer, prefix, suffix_ids, text, *, position=None):
    device = prefix.device
    ids = tokenizer.encode(text, add_special_tokens=False) if isinstance(text, str) else text
    if position is None:
        labels = [*ids, tokenizer.eos_token_id]
    else:
        if not 0 <= position <= len(ids):
            raise ValueError('target position falls outside the continuation')
        labels = [ids[position] if position < len(ids) else tokenizer.eos_token_id]
        ids = ids[:position]
    with torch.no_grad():
        embedding = lm.get_input_embeddings()
        suffix = torch.tensor(suffix_ids + ids, device=embedding.weight.device, dtype=torch.long)
        suffix_embeddings = embedding(suffix).to(device)
    inputs = torch.cat((prefix, suffix_embeddings))[None]
    gold = torch.tensor(labels, device=device, dtype=torch.long)
    hidden = lm.model(inputs_embeds=inputs, use_cache=False).last_hidden_state
    logits = lm.get_output_embeddings()(hidden[0, -gold.numel():]).float()
    return logits, gold


def caption_loss(lm, tokenizer, prefix, suffix_ids, text, *, position=None):
    logits, gold = _caption_logits(lm, tokenizer, prefix, suffix_ids, text, position=position)
    return F.cross_entropy(logits, gold), gold.numel()


def _check_row_views(pair, captions):
    """Only nominal row presentation may differ, never evidence or the target."""
    first, second = (pair[w] for w in WORLDS)
    if captions[pair['id'], 'original'] != captions[pair['id'], 'changed']:
        raise ValueError('row views require a shared caption')
    rows, columns = first['axes']
    labels = rows['labels']
    other = second['axes'][0]['labels']
    if (rows['type'] != 'nominal' or labels == other or len(set(labels)) != len(labels)
            or sorted(labels) != sorted(other)):
        raise ValueError('expected a nontrivial permutation of unique nominal rows')
    by_name = dict(zip(labels, first['values'], strict=True))
    expected = dict(first, axes=[dict(rows, labels=other), columns], values=[by_name[k] for k in other])
    if expected != second:
        raise ValueError('row permutation changed measurements or metadata')


def _check_counterparts(pairs, captions):
    """The negative must be another assignment of these same complete rows."""
    index = {p['id']: p for p in pairs}
    for pair in pairs:
        other = index.get(pair.get('counterpart'))
        if (other is None or other.get('counterpart') != pair['id'] or not pair.get('prompt')
                or pair['prompt'] != other.get('prompt')
                or captions[pair['id'], 'original'] == captions[other['id'], 'original']):
            raise ValueError('expected reciprocal counterparts with one prompt and distinct captions')
        for w in WORLDS:
            a, b = pair[w], other[w]
            if (a['values'] == b['values'] or dict(a, values=b['values']) != b
                    or Counter(map(json.dumps, a['values'])) != Counter(map(json.dumps, b['values']))):
                raise ValueError('counterpart must reassign complete rows at fixed axes')


def _view_loss(lm, tokenizer, prefixes, suffix, caption, weight, *, alternative=None, contrast_weight=0., terms=None):
    ids = tokenizer.encode(caption, add_special_tokens=False)
    if alternative is not None:
        other = tokenizer.encode(alternative, add_special_tokens=False)
        position = _first_difference(ids, other)
        own = ids[position] if position < len(ids) else tokenizer.eos_token_id
        rival = other[position] if position < len(other) else tokenizer.eos_token_id
    distributions = []
    losses = []
    for world in WORLDS:
        logits, labels = _caption_logits(lm, tokenizer, prefixes[world], suffix, ids)
        log_probs = F.log_softmax(logits, dim=-1)
        del logits
        losses.append(F.nll_loss(log_probs, labels))
        distributions.append(log_probs if weight or contrast_weight else log_probs.detach())
    # Half the sum of the two directed KLs, averaged over aligned positions including EOS.
    p, q = distributions
    divergence = ((p.exp() - q.exp()) * (p - q)).sum() / (2 * labels.numel())
    objective = (losses[0] + losses[1]) / 2 + weight * divergence
    if alternative is not None:
        # Histories are identical up to this position. Normalization cancels in log odds.
        odds = torch.stack([d[position, rival] - d[position, own] for d in distributions])
        penalty = F.softplus(odds).mean()
        objective = objective + contrast_weight * penalty
        if terms is not None:
            terms['contrast'] = dict(position=position, own=own, rival=rival, penalty=penalty.item(),
                                     margins=(-odds).detach().tolist())
    return objective, losses, divergence, labels.numel()


def _offload_lookup(lm):
    embedding = lm.get_input_embeddings()
    if embedding.weight.requires_grad or embedding.weight is lm.get_output_embeddings().weight:
        raise ValueError('offload requires a frozen, untied input embedding')
    embedding.cpu()


def _recompute_blocks(lm, first):
    # load_qwen enables non-reentrant checkpointing. Keep dropout and all children in eval.
    for block in lm.model.layers[first:]:
        if not block.gradient_checkpointing:
            raise ValueError('block recomputation requires gradient checkpointing')
        block.training = True


def _source_contrast(losses, polarity, *, within_object=False):
    ce00, ce01, ce10, ce11 = losses
    generative = (ce00 + ce11) / 2
    margin = (ce01 + ce10 - ce00 - ce11) / 2
    if within_object:
        margins = torch.stack((ce01 - ce00, ce10 - ce11))
        ranking = 0.1 * F.softplus(-polarity * margins / 0.1).mean()
    else:
        ranking = 0.1 * F.softplus(-polarity * margin / 0.1)
    return generative, margin, ranking


def _source_preference(losses, reference, polarity, tau):
    """Reward only a change in the assignment gap, penalizing shared caption drift."""
    shift = (losses - reference).view(2, 2)
    gain = (shift[0, 1] + shift[1, 0] - shift[0, 0] - shift[1, 1]) / 2
    ranking = tau * F.softplus(-polarity * gain / tau)
    anchor = shift.mean(dim=0).square().mean() / (2 * tau)
    return gain, ranking, anchor


def _start_language(lm, layer, numeric_sha, checkpoint):
    if checkpoint is not None:
        load_language(lm, checkpoint, expected_numeric_sha=numeric_sha)
    params = language_parameters(lm, layer)
    if checkpoint is None and layer != MARKET_LAYERS[-1]:
        with torch.no_grad():
            for name, param in params.items():
                reference = name.replace(f'model.layers.{layer}.', f'model.layers.{MARKET_LAYERS[-1]}.', 1)
                param.copy_(lm.get_parameter(reference))
    return params


def run(args):
    from transformers import AutoTokenizer

    train_numeric = getattr(args, 'train_numeric', False)
    if train_numeric and args.arm != 'soft':
        raise ValueError('training the compact numerical adapter requires --arm soft')
    published_captions = getattr(args, 'published_captions', False)
    within_object = getattr(args, 'within_object', False)
    preference = getattr(args, 'source_preference', False)
    if preference and train_numeric:
        raise ValueError('source preference requires a fixed numerical interface')
    source_contrast = getattr(args, 'source_contrast', False) or within_object or preference
    first_difference = getattr(args, 'first_difference', False)
    if first_difference and (published_captions or source_contrast):
        raise ValueError('first-difference CE requires two caption targets and no contrastive loss')
    if source_contrast and published_captions:
        raise ValueError('contrastive training requires two captions per object pair')
    pairs, captions = load_pairs(args.objects, args.captions, published_captions)
    view_kl = getattr(args, 'view_kl', None)
    contrast_weight = getattr(args, 'counterpart_weight', None)
    if contrast_weight is not None:
        if view_kl is None or not math.isfinite(contrast_weight) or contrast_weight < 0:
            raise ValueError('counterpart weight requires view KL and a finite nonnegative weight')
        _check_counterparts(pairs, captions)
    recompute = getattr(args, 'recompute_language', False)
    offload = getattr(args, 'offload_embeddings', False)
    if offload and args.arm != 'place':
        raise ValueError('input embedding offload requires the frozen decimal interface')
    if recompute and train_numeric:
        raise ValueError('language recomputation requires a language fit')
    if view_kl is not None:
        if not math.isfinite(view_kl) or view_kl < 0 or train_numeric or args.alignment != 'matched':
            raise ValueError('view KL requires a nonnegative finite weight and a matched language fit')
        for pair in pairs:
            _check_row_views(pair, captions)
    steps = args.epochs * len(pairs)
    schedule = list(pair_schedule(len(pairs), args.epochs, args.seed, args.alignment))
    revision = REVISIONS[MODEL_9B]
    numeric_sha = digest(args.adapter)
    config = dict(base=MODEL_9B, revision=revision, seed=args.seed, epochs=args.epochs, steps=steps,
                  arm=args.arm, alignment=args.alignment, objects_sha256=digest(args.objects), captions_sha256=digest(args.captions),
                  numeric_adapter_sha256=numeric_sha, peak_lr=0.0001, published_captions=published_captions,
                  objective='published caption CE including EOS' if published_captions else 'equal-view caption CE including EOS')
    if recompute:
        config['recompute_language'] = True
    if offload:
        config['offload_embeddings'] = True
    if view_kl is not None:
        config.update(view_kl=view_kl, objective='equal-view caption CE plus symmetric KL including EOS')
        if contrast_weight is not None:
            config.update(counterpart_weight=contrast_weight)
            config['objective'] += ' plus paired first-divergence logit contrast'
    if first_difference:
        config.update(first_difference=True, objective='full-vocabulary CE at the first different caption token')
    layer = getattr(args, 'language_layer', MARKET_LAYERS[-1])
    if train_numeric:
        config['train_numeric'] = True
        if layer != MARKET_LAYERS[-1]:
            raise ValueError('select a language layer only when optimizing the language model')
    layer_identity = {} if layer == MARKET_LAYERS[-1] else dict(language_layer=layer)
    initial_language = getattr(args, 'initial_language', None)
    if initial_language is not None:
        if train_numeric:
            raise ValueError('the numerical fit disables the language adapters')
        config.update(layer_identity, initial_language_sha256=digest(initial_language))
    elif layer_identity:
        config.update(layer_identity, initialization_copied_from_layer=MARKET_LAYERS[-1])
    if source_contrast:
        config.update(source_contrast=True, tau=0.1, objective='correct-pair caption CE including EOS plus signed source contrast')
        if within_object:
            config.update(within_object=True, objective='correct-pair caption CE including EOS plus signed within-object preference')
        if preference:
            config.update(source_preference=True, objective='reference-relative assignment preference with per-caption drift penalty')
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out / 'checkpoint.pt'
    if checkpoint.exists() and not args.resume:
        raise FileExistsError('checkpoint exists; use --resume to continue this fit')
    state = torch.load(checkpoint, weights_only=True, map_location='cpu') if args.resume else None
    if state is not None and {'arm': 'soft', 'published_captions': False, **state['config']} != config:
        raise ValueError('resume configuration differs from the current inputs or schedule')
    source = model_source(args.base9, MODEL_9B)
    device = torch.device('cuda')
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats(device)
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision, use_fast=True)
    before, after = chat_frame(tokenizer)
    lm = load_qwen(source, revision, device, MARKET_LAYERS, False, attention_lora=True).requires_grad_(False).eval()
    if offload:
        _offload_lookup(lm)
    adapter = load_places(args.adapter, device) if args.arm == 'place' else load_adapter(args.adapter, device)
    if train_numeric:
        if not isinstance(adapter, ObjectAdapter):
            raise ValueError('expected a complete trained numerical ObjectAdapter')
        _recompute_blocks(lm, 0)
        params = dict(adapter.named_parameters())
        init_key, output_name = 'initial_numeric_parameters_sha256', 'adapter'
    else:
        params = _start_language(lm, layer, numeric_sha, initial_language)
        init_key, output_name = 'initial_lora_sha256', 'language'
        if recompute:
            _recompute_blocks(lm, layer)
    initial = hashlib.sha256()
    for name, p in sorted(params.items()):
        reference = name.replace(f'model.layers.{layer}.', f'model.layers.{MARKET_LAYERS[-1]}.', 1)
        # Canonical names compare identical initial matrices placed in different blocks.
        initial.update(reference.encode())
        initial.update(p.detach().cpu().contiguous().numpy().tobytes())
    if state is not None:
        if train_numeric:
            adapter.load_state_dict(state['export']['adapter'], strict=True)
        else:
            _restore(lm, state['export'], numeric_sha)
    for p in params.values():
        p.requires_grad_(True)
    optimizer = torch.optim.AdamW(params.values(), lr=config['peak_lr'], weight_decay=0.)
    trace = []
    if state is not None:
        optimizer.load_state_dict(state['optimizer'])
        trace = state['trace']
        del state
    start = len(trace)
    log_path = args.out / 'train.jsonl'
    log_path.write_text(''.join(json.dumps(row) + '\n' for row in trace), encoding='utf-8')
    identity = {init_key: initial.hexdigest()}
    if train_numeric:
        identity.update(field_frame=adapter.field_frame, trainable_lm_parameters=sum(p.numel() for p in lm.parameters() if p.requires_grad))
    write_json(args.out / 'config.json', dict(**config, **identity, trainable={name: p.numel() for name, p in params.items()}))

    def export(step):
        if train_numeric:
            return dict(format=FORMAT, base=MODEL_9B, revision=revision, steps=step, field_frame=adapter.field_frame,
                        initial_sha256=numeric_sha, adapter=weights_cpu(adapter.state_dict()))
        return dict(base=MODEL_9B, revision=revision, steps=step, numeric_adapter_sha256=numeric_sha,
                    language=weights_cpu(params), **layer_identity)

    # The prompt and the two caption strings are fixed per training pair across epochs.
    references = {row['id']: torch.tensor(row['reference_ce'], device=device)
                  for row in trace if row.get('computed_reference')}
    decoder = without_adapters(lm) if train_numeric else nullcontext()
    with decoder, log_path.open('a', encoding='utf-8') as log:
        for step, (epoch, index, prompt, swap) in enumerate(schedule, 1):
            if step <= start:
                continue
            began = perf_counter()
            pair = pairs[index]
            prompt = pair.get('prompt', prompt)
            suffix = tokenizer.encode('\n' + prompt + after, add_special_tokens=False)
            lr = config['peak_lr'] * lr_factor(step, steps, 8)
            optimizer.param_groups[0]['lr'] = lr
            optimizer.zero_grad(set_to_none=True)
            views = []
            position = None
            if source_contrast or first_difference:
                targets = {w: tokenizer.encode(captions[pair['id'], w], add_special_tokens=False) for w in WORLDS}
            if first_difference:
                position = _first_difference(targets['original'], targets['changed'])
            if source_contrast:
                training_views = [(world, target) for world in WORLDS for target in WORLDS]
                losses = []
            else:
                training_views = _training_views(swap, published_captions)
            prefixes = {}
            for world, _ in training_views:
                if world in prefixes:
                    continue
                with torch.set_grad_enabled(train_numeric):
                    prefixes[world] = render_object(pair[world], tokenizer, args.arm, adapter=adapter,
                                                    embedding=lm.get_input_embeddings(), before=before)
            compute_reference = preference and pair['id'] not in references
            if compute_reference:
                with torch.no_grad(), without_adapters(lm):
                    references[pair['id']] = torch.stack([
                        caption_loss(lm, tokenizer, prefixes[w], suffix, targets[t])[0] for w, t in training_views
                    ])
                # Re-enable just the requested LoRA block after the reference forward.
                for p in params.values():
                    p.requires_grad_(True)
            terms = {}
            if view_kl is not None:
                alternative = captions[pair['counterpart'], 'original'] if contrast_weight is not None else None
                objective, losses, divergence, tokens = _view_loss(
                    lm, tokenizer, prefixes, suffix, captions[pair['id'], 'original'], view_kl,
                    alternative=alternative, contrast_weight=contrast_weight or 0., terms=terms)
                if alternative is not None:
                    terms['contrast']['counterpart'] = pair['counterpart']
                objective.backward()
                terms.update(view_divergence=divergence.item(), loss=objective.item())
                for world, loss in zip(WORLDS, losses, strict=True):
                    views.append(dict(input_world=world, caption_world=world, object_positions=len(prefixes[world]),
                                      suffix_tokens=len(suffix), target_tokens=tokens, ce=loss.item()))
            else:
                for world, target in training_views:
                    prefix = prefixes[world]
                    caption = targets[target] if source_contrast or first_difference else captions[pair['id'], target]
                    loss, tokens = caption_loss(lm, tokenizer, prefix, suffix, caption, position=position)
                    if source_contrast:
                        losses.append(loss)
                    else:
                        (loss / len(training_views)).backward()
                    views.append(dict(input_world=world, caption_world=target, object_positions=len(prefix),
                                      suffix_tokens=len(suffix), target_tokens=tokens, ce=loss.item()))
                    if first_difference:
                        views[-1].update(shared_caption_tokens=position, suffix_tokens=len(suffix) + position,
                                         target_id=caption[position] if position < len(caption) else tokenizer.eos_token_id)
                    if published_captions:
                        views[-1]['caption_id'] = pair['id']
            if source_contrast:
                polarity = -1 if swap else 1
                if preference:
                    frozen_ce = references[pair['id']]
                    gain, ranking, anchor = _source_preference(torch.stack(losses), frozen_ce, polarity, config['tau'])
                    objective = ranking + anchor
                    terms.update(gain=gain.item(), anchor_loss=anchor.item(),
                                 reference_ce=frozen_ce.tolist(), computed_reference=compute_reference)
                else:
                    generative, margin, ranking = _source_contrast(losses, polarity, within_object=within_object)
                    objective = generative + ranking
                    terms.update(d=margin.item(), generative_ce=generative.item())
                objective.backward()
                terms.update(polarity=polarity, ranking_loss=ranking.item(), loss=objective.item())
            norm = torch.nn.utils.clip_grad_norm_(params.values(), 1., error_if_nonfinite=True).item()
            optimizer.step()
            torch.cuda.synchronize(device)
            record = dict(step=step, epoch=epoch + 1, id=pair['id'], prompt=prompt, views=views, lr=lr,
                          grad_norm_before_clip=norm, seconds=perf_counter() - began,
                          peak_cuda_bytes=torch.cuda.max_memory_allocated(device), **terms)
            trace.append(record)
            log.write(json.dumps(record, allow_nan=False) + '\n')
            log.flush()
            if step == 1 or step % 16 == 0 or step == steps:
                save_weights(checkpoint, dict(config=config, export=export(step), optimizer=optimizer.state_dict(), trace=trace))
                print('BRIEF_FIT', step, *(v['ce'] for v in views), flush=True)
    output = args.out / f'{output_name}.pt'
    save_weights(output, export(steps))
    exposure = {}
    if source_contrast:
        exposure = dict(processed_tokens=sum(v['object_positions'] + v['suffix_tokens'] + v['target_tokens'] - 1
                                             for r in trace for v in r['views']),
                        positive_target_tokens=sum(v['target_tokens'] for r in trace for v in r['views']
                                                   if v['input_world'] == v['caption_world']),
                        training_pair_ids=len({r['id'] for r in trace}))
    if preference:
        exposure['reference_positions'] = sum(
            v['object_positions'] + v['suffix_tokens'] + v['target_tokens'] - 1
            for r in trace if r['computed_reference'] for v in r['views'])
    write_json(args.out / 'summary.json', dict(**config, **identity, **{output_name + '_sha256': digest(output)},
               trainable_parameters=sum(p.numel() for p in params.values()),
               optimizer_steps=len(trace), seconds=sum(r['seconds'] for r in trace),
               target_tokens=sum(v['target_tokens'] for r in trace for v in r['views']),
               peak_cuda_bytes=max(r['peak_cuda_bytes'] for r in trace), **exposure))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base9', required=True)
    parser.add_argument('--arm', choices=('soft', 'place'), default='soft', help='numerical interface supplied by --adapter')
    parser.add_argument('--train-numeric', action='store_true', help='optimize the compact numerical adapter with Qwen frozen')
    parser.add_argument('--language-layer', type=int, choices=MARKET_LAYERS, default=MARKET_LAYERS[-1],
                        help='zero-based full-attention block receiving the trainable update')
    for name in ('adapter', 'objects', 'captions', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--alignment', choices=('matched', 'decorrelated'), required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--published-captions', action='store_true',
                       help='fit one original source caption per chart id using one table per update')
    modes.add_argument('--source-contrast', action='store_true',
                       help='fit both correct captions and rank their assignment to the two inputs')
    modes.add_argument('--within-object', action='store_true',
                       help='rank the true and counterfactual captions separately for each complete input')
    modes.add_argument('--source-preference', action='store_true',
                       help='learn the change in true source preference versus the frozen decoder, without caption CE')
    modes.add_argument('--first-difference', action='store_true',
                       help='predict only the first token that differs after the common caption prefix')
    modes.add_argument('--view-kl', type=float, metavar='WEIGHT',
                       help='require identical captions on nominal row permutations and add symmetric KL')
    parser.add_argument('--counterpart-weight', type=float, metavar='WEIGHT',
                        help='with --view-kl, contrast the first different token of row-reassignment counterparts')
    parser.add_argument('--recompute-language', action='store_true',
                        help='recompute decoder blocks from the adapted layer during backward')
    parser.add_argument('--offload-embeddings', action='store_true',
                        help='keep the frozen untied input table on CPU and transfer only looked-up rows')
    parser.add_argument('--initial-language', type=Path,
                        help='start a fresh optimizer from a language export on the same numerical interface and block')
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--seed', type=int, default=751)
    parser.add_argument('--resume', action='store_true')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
