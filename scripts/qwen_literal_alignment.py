"""Align two cell embeddings by copying a single raw return with frozen Qwen3.5-9B."""
import argparse
from collections import Counter
from datetime import date
from decimal import Decimal
import json
from pathlib import Path
from random import Random
import re
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from tensor_semantics.qwen import HIDDEN_SIZES, MODEL_9B, REVISIONS, chat_frame

WIDTH = HIDDEN_SIZES[MODEL_9B]
HELD_DIGITS = (3, 7)
MAX_NEW_TOKENS = 10
TRAIN = (date(2000, 1, 1), date(2014, 12, 31))
CAL = (date(2015, 1, 1), date(2016, 12, 31))
COPY = 'Copy the scalar exactly into the JSON field "value".\nScalar: '
ANSWER = '{"value":'
COMPLETION = re.compile(r'[ \t\r\n]*(null|-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?)[ \t\r\n]*\}[ \t\r\n]*')


class ValueAdapter(nn.Module):
    def __init__(self, knots, table, missing):
        super().__init__()
        if (knots.ndim != 1 or len(knots) < 2 or not torch.isfinite(knots).all()
                or not (knots[1:] > knots[:-1]).all()):
            raise ValueError('expected strictly increasing finite knots')
        if table.shape != (len(knots), 2, WIDTH) or missing.shape != (2, WIDTH):
            raise ValueError('expected two 4096-dimensional embeddings per knot and per missing cell')
        self.register_buffer('knots', knots.detach().float())
        self.table = nn.Parameter(table.detach().float())
        self.missing = nn.Parameter(missing.detach().float())

    def forward(self, values, observed):
        if values.shape != observed.shape or observed.dtype != torch.bool or not values.is_floating_point():
            raise ValueError('expected matching floating values and Boolean visibility')
        visible = observed & torch.isfinite(values)
        x = torch.where(visible, values.float(), self.knots[0]).contiguous()
        hi = torch.searchsorted(self.knots, x).clamp_(1, len(self.knots) - 1)
        lo = hi - 1
        fraction = (x - self.knots[lo]) / (self.knots[hi] - self.knots[lo])
        pair = torch.lerp(self.table[lo], self.table[hi], fraction[..., None, None])
        return torch.where(visible[..., None, None], pair, self.missing)


def load_value_adapter(checkpoint, device):
    """Load adapter.pt. Forward takes raw percentage points and a same-shape bool mask."""
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    if state['base'] != MODEL_9B or state['revision'] != REVISIONS[MODEL_9B]:
        raise ValueError('adapter checkpoint does not match the pinned 9B')
    return ValueAdapter(**state['adapter']).requires_grad_(False).eval()


def spelling(cents):
    if cents is None:
        return 'null'
    whole, frac = divmod(abs(cents), 100)
    return f'{"-" if cents < 0 else ""}{whole}.{frac:02d}'


def source_cents(value):
    if value is None:
        return None
    cents = value * 100
    if cents != int(cents):
        raise ValueError(f'source value exceeds published precision: {value}')
    return int(cents)


def held_out(cents):
    return abs(cents) % 10 in HELD_DIGITS


def training_pool(rows):
    eligible = sorted(c for day, values in rows if TRAIN[0] <= day <= TRAIN[1]
                      for v in values if (c := source_cents(v)) is not None and not held_out(c))
    if 0 not in eligible or not any(eligible):
        raise ValueError('expected both published zero and nonzero fitting cells')
    # Nearest empirical ranks keep every knot on an actual eligible quote, including the endpoints.
    knots = sorted({eligible[round(i * (len(eligible) - 1) / 96)] for i in range(97)} | {0})
    return [c for c in eligible if c], knots, eligible.count(0)


def training_draw(pool, rng, start, batch):
    # Every eight draws contain a masked cell and one real published zero. The other six
    # draw with the empirical frequencies of eligible nonzero early source cells.
    draw = [None if i % 8 == 0 else 0 if i % 8 == 1 else rng.choice(pool)
            for i in range(start, start + batch)]
    rng.shuffle(draw)
    return draw


def calibration_cells(rows, assets, seed):
    groups = {k: [] for k in ('missing', 'zero', 'seen_negative', 'seen_positive', 'held_negative', 'held_positive')}
    for day, values in rows:
        if CAL[0] <= day <= CAL[1]:
            for asset, value in zip(assets, values, strict=True):
                cents = source_cents(value)
                if cents is None:
                    key = 'missing'
                elif cents == 0:
                    key = 'zero'
                else:
                    key = ('held' if held_out(cents) else 'seen') + ('_negative' if cents < 0 else '_positive')
                groups[key].append((day.isoformat(), asset, cents))
    rng = Random(seed + 1)
    cells = []
    for key, population in groups.items():
        if key == 'missing':
            chosen = rng.sample(population, min(8, len(population)))
            # Real masked quotes supply null inputs if this source period lacks enough native missing values.
            for day, asset, _ in rng.sample(groups['seen_positive'], 8 - len(chosen)):
                cells.append(dict(day=day, asset=asset, cents=None, cohort=key, synthetic_mask=True))
        else:
            chosen = rng.sample(population, 8)
        for day, asset, cents in chosen:
            cells.append(dict(day=day, asset=asset, cents=cents, cohort=key, synthetic_mask=False))
    return cells


@torch.no_grad()
def initialize(knots, tokenizer, embedding):
    device = embedding.weight.device
    # Chunk the vocabulary to avoid a second float32 copy of the full native table.
    norm = sum(w.norm(dim=1, dtype=torch.float32).sum() for w in embedding.weight.split(4096)) / embedding.num_embeddings
    parts = []
    for c in knots:
        left, right = spelling(c).split('.')
        parts.extend((left, '.' + right))
    parts.extend((' ', 'null'))
    native = {}
    for s in dict.fromkeys(parts):
        ids = torch.tensor(tokenizer.encode(s, add_special_tokens=False), device=device)
        native[s] = F.normalize(embedding(ids).float().mean(0), dim=0) * norm
    pairs = torch.stack([native[s] for s in parts]).reshape(-1, 2, WIDTH)
    return ValueAdapter(torch.tensor(knots, device=device, dtype=torch.float32) / 100, pairs[:-1], pairs[-1]), norm.item()


def teacher_inputs(targets, device):
    """At prompt length L, label j uses hidden state L-1+j and sees only target[:j]."""
    longest = max(map(len, targets))
    preceding = torch.zeros((len(targets), longest - 1), dtype=torch.long, device=device)
    labels = torch.full((len(targets), longest), -100, dtype=torch.long, device=device)
    for i, row in enumerate(targets):
        ids = torch.tensor(row, device=device)
        preceding[i, :len(row)-1] = ids[:-1]
        labels[i, :len(row)] = ids
    return preceding, labels


class LiteralCopier:
    def __init__(self, lm, tokenizer):
        self.lm, self.tokenizer = lm, tokenizer
        self.embedding = lm.get_input_embeddings()
        self.device = self.embedding.weight.device
        before, after = chat_frame(tokenizer)
        self.left, self.right = before + COPY, after + ANSWER
        self.left_emb = self.embed_text(self.left)
        self.right_emb = self.embed_text(self.right)

    def ids(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def embed_text(self, text):
        return self.embedding(torch.tensor(self.ids(text), device=self.device))

    def prompts(self, adapter, cents):
        if adapter is None:
            return [self.embed_text(self.left + spelling(c) + self.right) for c in cents]
        values = torch.tensor([float('nan') if c is None else c / 100 for c in cents], device=self.device, dtype=torch.float32)
        pairs = adapter(values, torch.isfinite(values)).to(self.embedding.weight.dtype)
        n = len(cents)
        return torch.cat((self.left_emb.expand(n, -1, -1), pairs, self.right_emb.expand(n, -1, -1)), dim=1)

    def loss_sum(self, adapter, cents, targets):
        prompts = self.prompts(adapter, cents)
        preceding, labels = teacher_inputs(targets, self.device)
        x = torch.cat((prompts, self.embedding(preceding)), dim=1)
        # Right padding is strictly after each row's valid causal states.
        h = self.lm.model(inputs_embeds=x, use_cache=False).last_hidden_state[:, prompts.shape[1]-1:]
        valid = labels != -100
        logits = self.lm.get_output_embeddings()(h[valid]).float()
        return F.cross_entropy(logits, labels[valid], reduction='sum')

    @torch.inference_mode()
    def readback(self, adapter, cells):
        prompts = list(self.prompts(adapter, [s['cents'] for s in cells]))
        generated = [[] for _ in cells]
        active = list(range(len(cells)))
        for _ in range(MAX_NEW_TOKENS):
            x = nn.utils.rnn.pad_sequence([prompts[i] for i in active], batch_first=True)
            pos = torch.tensor([len(prompts[i]) - 1 for i in active], device=self.device)
            h = self.lm.model(inputs_embeds=x, use_cache=False).last_hidden_state[torch.arange(len(active), device=self.device), pos]
            ids = self.lm.get_output_embeddings()(h).argmax(dim=1)
            embeddings = self.embedding(ids)
            unfinished = []
            for j, token in enumerate(ids.tolist()):
                i = active[j]
                generated[i].append(token)
                if '}' in self.tokenizer.decode([token]) or token == self.tokenizer.eos_token_id:
                    continue
                prompts[i] = torch.cat((prompts[i], embeddings[j:j+1]))
                unfinished.append(i)
            active = unfinished
            if not active:
                break
        result = []
        for cell, ids in zip(cells, generated, strict=True):
            text = self.tokenizer.decode(ids, clean_up_tokenization_spaces=False, skip_special_tokens=False)
            result.append(dict(**cell, token_ids=ids, text=text, **grade(cell['cents'], text)))
        return result


def grade(cents, text):
    match = COMPLETION.fullmatch(text)
    scalar = match[1] if match else None
    gold = spelling(cents)
    numeric = scalar is not None and scalar != 'null'
    error = sign = None
    if cents is not None and numeric:
        value, target = Decimal(scalar), Decimal(gold)
        error = float(abs(value - target))
        sign = value.compare(0) == target.compare(0)
    return dict(target=gold, parsed=scalar, valid=match is not None, exact_spelling=scalar == gold,
                exact_hundredth=(scalar == 'null' if cents is None else error == 0),
                sign_correct=sign, absolute_error_points=error)


def summarize(rows):
    metrics = {}
    subsets = {'all': rows, 'observed': [r for r in rows if r['cents'] is not None],
               'seen_digit': [r for r in rows if r['cents'] is not None and not held_out(r['cents'])],
               'held_digit': [r for r in rows if r['cents'] is not None and held_out(r['cents'])]}
    subsets.update({k: [r for r in rows if r['cohort'] == k] for k in ('missing', 'zero')})
    for key, subset in subsets.items():
        errors = [r['absolute_error_points'] for r in subset if r['absolute_error_points'] is not None]
        metrics[key] = dict(n=len(subset), invalid=sum(not r['valid'] for r in subset),
                            predicted_null=sum(r['parsed'] == 'null' for r in subset),
                            exact_spelling=sum(r['exact_spelling'] for r in subset),
                            exact_hundredth=sum(r['exact_hundredth'] for r in subset),
                            numeric_pairs=len(errors), sign_correct=sum(r['sign_correct'] is True for r in subset),
                            within_0_50_points=sum(e <= .5 for e in errors),
                            mae_points_on_numeric_pairs=sum(errors) / len(errors) if errors else None)
    return metrics


def run(args):
    from transformers import AutoTokenizer
    from scripts.qwen_market_preflight import digest
    from scripts.qwen_market_ranker import MARKET_LAYERS
    from scripts.qwen_reader_attribution import without_adapters
    from scripts.qwen_sense_train import SOURCE_DIGEST, lr_factor, protected_rows, save_weights, write_json
    from tensor_semantics.qwen import load_qwen, model_source

    if min(args.steps, args.batch) <= 0:
        raise ValueError('steps and batch must be positive')
    began = perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = Random(args.seed)
    assets, rows = protected_rows(args.industry_zip, TRAIN[0], CAL[1])
    pool, knots, zeros = training_pool(rows)
    cells = calibration_cells(rows, assets, args.seed)
    device = torch.device(args.device)
    revision = REVISIONS[MODEL_9B]
    source = model_source(args.source, MODEL_9B)
    if re.fullmatch(r'[a-f0-9]{40}', Path(source).name) and Path(source).name != revision:
        raise ValueError('9B snapshot revision does not match the pinned base')
    tok = AutoTokenizer.from_pretrained(source, revision=revision, use_fast=True)
    lm = load_qwen(source, revision, device, MARKET_LAYERS, False, attention_lora=True).requires_grad_(False).eval()
    kernels = sorted({m.chunk_gated_delta_rule.__module__ for m in lm.modules() if hasattr(m, 'chunk_gated_delta_rule')})
    with without_adapters(lm):
        copier = LiteralCopier(lm, tok)
        adapter, native_norm = initialize(knots, tok, copier.embedding)
        opt = torch.optim.AdamW(adapter.parameters(), lr=.002, weight_decay=0.)
        summary = dict(seed=args.seed, steps=args.steps, batch=args.batch, base=MODEL_9B, revision=revision,
                       source=source, source_sha256=SOURCE_DIGEST, train_bounds=[str(d) for d in TRAIN],
                       calibration_bounds=[str(d) for d in CAL], knots_points=[c / 100 for c in knots],
                       held_out_rule='abs(return_in_integer_hundredths) % 10 in {3, 7}; exclude from knots and all observed fit draws',
                       source_eligible_nonzero_cells=len(pool), source_observed_zero_cells=zeros,
                       train_draw='All early rows, empirical nonzero quotes with replacement. Per eight draws one published zero and one synthetic missing cell.',
                       calibration_draw='Seed+1, eight per stratum: zero, missing, +/- observed nonzero seen digit and +/- held digit. Fill missing stratum by masking if needed.',
                       optimizer_parameters={n: p.numel() for n, p in adapter.named_parameters()},
                       frozen_lm_optimizer_parameters=0, lora='disabled', delta_kernels=kernels,
                       native_mean_embedding_norm=native_norm, optimizer='AdamW lr .002, weight_decay 0, 8-step linear warmup then cosine to 15%',
                       checkpoint_selection='final fixed optimizer step', loss='token-mean native-vocabulary CE on scalar and closing brace',
                       input_template=COPY + '<cell>', assistant_prefix=ANSWER, max_new_tokens=MAX_NEW_TOKENS,
                       readback='Greedy full vocabulary. Require a complete JSON fixed-point number or null plus closing brace, allowing JSON whitespace.',
                       calibration={}, loss_trace=[])
        predictions = []

        def evaluate(name, representation):
            scored = [r for i in range(0, len(cells), 16) for r in copier.readback(representation, cells[i:i+16])]
            summary['calibration'][name] = summarize(scored)
            predictions.extend(dict(mode=name, **r) for r in scored)

        evaluate('native_text', None)
        evaluate('before_fit', adapter)
        fit_began = perf_counter()
        counts = Counter()
        micro = min(8, args.batch)
        summary['backward_microbatch'] = micro
        for step in range(1, args.steps + 1):
            draw = training_draw(pool, rng, (step - 1) * args.batch, args.batch)
            counts.update('missing' if c is None else 'zero' if c == 0 else 'nonzero' for c in draw)
            targets = [copier.ids(spelling(c) + '}') for c in draw]
            n_tokens = sum(map(len, targets))
            opt.param_groups[0]['lr'] = .002 * lr_factor(step, args.steps, 8)
            opt.zero_grad(set_to_none=True)
            losses = []
            for start in range(0, len(draw), micro):
                loss = copier.loss_sum(adapter, draw[start:start+micro], targets[start:start+micro]) / n_tokens
                loss.backward()
                losses.append(loss.detach())
            opt.step()
            if step == 1 or step % 16 == 0 or step == args.steps:
                record = dict(step=step, ce=torch.stack(losses).sum().item(), lr=opt.param_groups[0]['lr'])
                summary['loss_trace'].append(record)
                print('LITERAL_FIT', json.dumps(record), flush=True)
        summary['fit_seconds'] = perf_counter() - fit_began
        summary['fit_draw_counts'] = dict(counts)
        checkpoint = args.out / 'adapter.pt'
        save_weights(checkpoint, dict(base=MODEL_9B, revision=revision, step=args.steps,
                                      adapter={k: v.detach().cpu() for k, v in adapter.state_dict().items()}))
        summary['adapter_sha256'] = digest(checkpoint)
        evaluate('after_fit', adapter)
    with (args.out / 'predictions.jsonl').open('w', encoding='utf-8') as stream:
        for r in predictions:
            stream.write(json.dumps(r, allow_nan=False) + '\n')
    summary['seconds'] = perf_counter() - began
    write_json(args.out / 'summary.json', summary)
    print('LITERAL_COMPLETE', summary['adapter_sha256'], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--industry-zip', required=True, type=Path)
    p.add_argument('--source', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--steps', type=int, default=128)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--seed', type=int, default=741)
    p.add_argument('--device', default='cuda')
    run(p.parse_args())


if __name__ == '__main__':
    main()
