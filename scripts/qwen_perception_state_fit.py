"""Distil paired text states into two compact adapters without answers or captions."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from scripts.qwen_market_preflight import digest
from scripts.qwen_perception_fit import FIT, OPEN_PROMPTS
from scripts.qwen_perception_interface import FORMAT, layout_embeddings, load_adapter, object_layout
from scripts.qwen_perception_recognition import WORLDS, records
from scripts.qwen_reader_attribution import without_adapters
from scripts.qwen_sense_train import lr_factor, save_weights, write_json
from tensor_semantics.qwen import MODEL_9B, REVISIONS, chat_frame, load_qwen, model_source


BLOCKS = (8, 24)
ARMS = ('absolute', 'difference')


def state_errors(student, teacher):
    """Compare [2, positions, hidden] states, normalizing each token before differencing."""
    student, teacher = (F.normalize(x.float(), dim=-1) for x in (student, teacher))
    absolute = (student - teacher).square().sum(-1).mean() / 2
    ds, dt = student[1] - student[0], teacher[1] - teacher[0]
    energy = ds.square().sum() + dt.square().sum()
    difference = (ds - dt).square().sum() / energy.clamp_min(1e-12)
    return torch.stack((absolute, difference))


def paired_layouts(record, tokenizer, before, arm):
    views = [object_layout(record[w], tokenizer, arm, before) for w in WORLDS]
    a, b = views
    if a.boundaries != b.boundaries or len(a.ids) != len(b.ids):
        raise ValueError('paired views must have identical cell boundaries and length')
    if arm == 'soft' and (a.ids != b.ids or a.slots != b.slots or a.observed != b.observed or a.raw == b.raw):
        raise ValueError('paired views must change observed values alone')
    return views


def paired_states(lm, views, suffix, adapter=None):
    embedding = lm.get_input_embeddings()
    inputs = torch.stack([layout_embeddings(v, embedding, adapter) for v in views])
    positions = torch.tensor(views[0].boundaries, device=inputs.device)
    captured = []

    def capture(module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        captured.append(hidden.index_select(1, positions))

    hooks = [lm.model.layers[b - 1].register_forward_hook(capture) for b in BLOCKS]
    try:
        prompt = torch.cat((inputs, suffix.expand(len(views), -1, -1)), dim=1)
        result = lm.model(inputs_embeds=prompt, use_cache=False)
        captured.append(result.last_hidden_state[:, -1:].contiguous())
        return captured
    finally:
        for hook in hooks:
            hook.remove()


def run(args):
    from transformers import AutoTokenizer
    from scripts.qwen_market_ranker import MARKET_LAYERS

    torch.manual_seed(args.seed)
    device = torch.device('cuda')
    revision = REVISIONS[MODEL_9B]
    source = model_source(args.base9, MODEL_9B)
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision, use_fast=True)
    before, after = chat_frame(tokenizer)
    lm = load_qwen(source, revision, device, MARKET_LAYERS, False, attention_lora=True).requires_grad_(False).eval()
    suffixes = [lm.get_input_embeddings()(torch.tensor(tokenizer.encode('\n' + p + after, add_special_tokens=False),
                                                     device=device)) for p in OPEN_PROMPTS]
    train = records(args.train)
    config = dict(format=FORMAT, base=MODEL_9B, revision=revision, seed=args.seed, steps=len(train),
                  initial_sha256=digest(args.initial), train_sha256=digest(args.train), dev_sha256=digest(args.dev),
                  blocks=BLOCKS, prompts=OPEN_PROMPTS, lr=FIT.lr, warmup=FIT.warmup, grad_clip=FIT.grad_clip)
    parent = load_adapter(args.initial, device)
    if parent.field_frame != 'raw' or not hasattr(parent, 'literal'):
        raise ValueError('expected the complete raw-unit object adapter')
    adapters = {name: load_adapter(args.initial, device).requires_grad_(True) for name in ARMS}
    optimizers = {k: torch.optim.AdamW(v.parameters(), lr=FIT.lr, weight_decay=0.) for k, v in adapters.items()}
    args.out.mkdir(exist_ok=True, parents=True)
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    with without_adapters(lm):
        if any(p.requires_grad for p in lm.parameters()):
            raise RuntimeError('Qwen must stay frozen')
        for split, examples in [('train', train), ('dev', records(args.dev))]:
            fitting = split == 'train'
            active = adapters if fitting else {'parent': parent, **adapters}
            with (args.out / f'{split}.jsonl').open('w', encoding='utf-8') as trace:
                for step, row in enumerate(examples, 1):
                    prompt = ((step - 1) // 2 if fitting else step - 1) % len(suffixes)
                    suffix = suffixes[prompt]
                    text = paired_layouts(row, tokenizer, before, 'text')
                    soft = paired_layouts(row, tokenizer, before, 'soft')
                    item = dict(step=step, row=row['row'], kind=row['original']['kind'], prompt=prompt,
                                cells=len(text[0].boundaries), text_positions=len(text[0].ids) + len(suffix),
                                compact_positions=len(soft[0].ids) + len(suffix), arms={})
                    with torch.no_grad():
                        teacher = paired_states(lm, text, suffix)
                    for name, adapter in active.items():
                        if fitting:
                            opt = optimizers[name]
                            opt.zero_grad(set_to_none=True)
                            item['lr'] = opt.param_groups[0]['lr'] = FIT.lr * lr_factor(step, len(train), FIT.warmup)
                        with torch.set_grad_enabled(fitting):
                            student = paired_states(lm, soft, suffix, adapter)
                            terms = torch.stack([state_errors(s, t) for s, t in zip(student, teacher, strict=True)])
                            common, change = terms.mean(0).unbind()
                            loss = common + change if name == 'difference' else common
                            if fitting:
                                loss.backward()
                                norm = torch.nn.utils.clip_grad_norm_(adapter.parameters(), FIT.grad_clip, error_if_nonfinite=True)
                                opt.step()
                        item['arms'][name] = dict(loss=loss.item(), errors=terms.detach().tolist(),
                                                 grad_norm=norm.item() if fitting else None)
                        del student, terms, loss
                    print(json.dumps(item, allow_nan=False), file=trace, flush=True)
                    if step % 16 == 0:
                        print('STATE_TRANSFER', split, step, flush=True)
            if fitting:
                fit_seconds = perf_counter() - started
                for name, adapter in adapters.items():
                    save_weights(args.out / f'{name}.pt', dict(**config, objective=name,
                                 adapter={k: v.detach().cpu() for k, v in adapter.state_dict().items()}))
    summary = dict(**config, elapsed_seconds=perf_counter() - started, fit_seconds=fit_seconds,
                   peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                   trainable_numeric_per_arm=sum(p.numel() for p in parent.parameters()), trainable_language=0,
                   errors='[cosine distance, normalized squared view difference error] at block 8, block 24, final prompt',
                   sha256={p: digest(args.out / p) for p in ('train.jsonl', 'dev.jsonl', 'absolute.pt', 'difference.pt')})
    write_json(args.out / 'summary.json', summary)
    print('STATE_COMPLETE', summary['sha256'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base9', required=True)
    parser.add_argument('--seed', type=int, default=745)
    for name in ('train', 'dev', 'initial', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    run(parser.parse_args())
