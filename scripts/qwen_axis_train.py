"""Fit, evaluate and serve native Qwen answers from a full matrix, schema and question."""
import argparse
from datetime import date
from itertools import product
import json
from pathlib import Path
from random import Random
from statistics import fmean
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from scripts.qwen_axis_data import build_groups
from scripts.qwen_axis_eval import DIMENSIONS, score_axis
from scripts.qwen_market_preflight import TRAIN_START, TRAIN_END, digest
from scripts.qwen_sense_data import HOLDOUT_ASSETS, TASKS
from scripts.qwen_sense_train import (FIT_END, SOURCE_DIGEST, build_model, checkpoint_model, learnable,
                                     lr_factor, positive, protected_rows, restore, save_weights,
                                     weights_cpu, write_json)
from tensor_semantics.axis_qa import AxisTensorQwen
from tensor_semantics.qwen import REVISIONS, checkpoint_base, model_runtime

SPLITS = {'train': (TRAIN_START, FIT_END), 'calibration': (date(2015, 1, 1), TRAIN_END),
          'dev': (date(2017, 1, 1), date(2020, 12, 31)), 'test': (date(2025, 1, 1), date(2025, 12, 31))}
CORNERS = tuple(product((0, 1), (False, True), (False, True)))


def evaluation_batch(device, requested):
    if requested is not None:
        return requested
    if device.type == 'cuda':
        gpu = torch.cuda.get_device_properties(device)
        if 'A100' in gpu.name and gpu.total_memory >= 40_000_000_000:
            return 64
    return 16


def attention_runtime(model):
    kernels = [m.chunk_gated_delta_rule for m in model.qa.lm.modules() if hasattr(m, 'chunk_gated_delta_rule')]
    return {'linear_layers': len(kernels), 'delta_kernels': sorted({f'{k.__module__}.{k.__name__}' for k in kernels})}


def load_groups(path, split, seed, draws):
    assets, rows = protected_rows(path, *SPLITS[split])
    groups = build_groups(rows, assets, seed=seed, draws_per_window=draws, split=split)
    if not groups:
        raise ValueError(f'no eligible groups in {split}')
    dates = {s.day for g in groups for s in g}
    for group in groups:
        if tuple((s.option, s.inverse, s.swapped) for s in group) != CORNERS:
            raise ValueError('expected all eight ordered queries for each matched group')
        if split in ('train', 'calibration') and not set(HOLDOUT_ASSETS).isdisjoint(group[0].assets):
            raise ValueError('reserved names in a fitting schema')
    meta = {'source_first': rows[0][0].isoformat(), 'source_last': rows[-1][0].isoformat(),
            'first_window_end': min(dates), 'last_window_end': max(dates), 'window_ends': len(dates),
            'columns': len(groups[0][0].assets), 'groups': len(groups), 'questions': 8 * len(groups)}
    return groups, meta


def calibration_sample(groups, limit):
    result = []
    for task in TASKS:
        pool = [g for g in groups if g[0].task == task]
        if not pool:
            raise ValueError(f'no {task} calibration groups')
        indices = np.linspace(0, len(pool) - 1, min(limit, len(pool)), dtype=int)
        result.extend(pool[i] for i in indices)
    return result


def calibration_key(report):
    by_task = [report['tasks'][t] for t in TASKS]
    pairs = [m['pairs'][axis]['accuracy'] for m in by_task for axis in DIMENSIONS]
    return min(pairs), fmean(pairs), fmean(m['all_eight']['accuracy'] for m in by_task)


def gold_routes(batch, device):
    slots = []
    for row in batch:
        indices = [row.assets.index(name) for name in row.fields]
        if len(indices) not in (1, 2) or len(set(indices)) != len(indices):
            raise ValueError('expected one or two distinct labeled axes')
        slots.append((indices[0], indices[1] if len(indices) == 2 else -1))
    return torch.tensor(slots, device=device)


def selector_loss(model, batch, targets):
    scores = model.pointer_logits([s.assets for s in batch], [s.question for s in batch])
    first, second = targets.unbind(1)
    width = scores.shape[-1] - 1
    second_scores = scores[:, 1].scatter(1, first[:, None], -torch.inf)
    return (F.cross_entropy(scores[:, 0, :width], first)
            + F.cross_entropy(second_scores, second.masked_fill(second < 0, width))) / 2


def answer_loss(logits, labels, true_id, false_id):
    target = torch.where(labels, true_id, false_id)
    vocab = F.cross_entropy(logits, target)
    margins = (logits[:, true_id] - logits[:, false_id]).reshape(-1, 2, 2, 2)
    signs = labels.reshape_as(margins).float() * 2 - 1
    edges = []
    for dim in (1, 2, 3):
        diff = margins.select(dim, 0) - margins.select(dim, 1)
        edges.append(F.softplus(1 - signs.select(dim, 0) * diff).mean())
    return vocab, torch.stack(edges).mean()


def load_axis(source, checkpoint, device):
    state = torch.load(checkpoint, weights_only=True, map_location='cpu')
    if state['format'] != 'qwen-axis-1':
        raise ValueError('expected a native axis checkpoint')
    qa, tokenizer = build_model(source, device, checkpoint_base(state['config']))
    model = AxisTensorQwen(qa)
    restore(learnable(model), state['weights'])
    if [model.false_id, model.true_id] != state['answer_ids']:
        raise ValueError('tokenizer differs from the checkpoint answer vocabulary')
    model.eval()
    return model, tokenizer, state


def fit(args):
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / 'config.json').exists() and not args.resume:
        raise ValueError('use a new output directory or resume the existing run')
    torch.manual_seed(args.seed)
    rng = Random(args.seed)
    device = torch.device(args.device)
    if args.resume and args.eval_batch is None:
        args.eval_batch = json.loads((args.out / 'config.json').read_text(encoding='utf-8'))['eval_batch']
    args.eval_batch = evaluation_batch(device, args.eval_batch)
    if device.type == 'cuda' and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError('native BF16 required for GPU fitting')
    groups, training_data = load_groups(args.industry_zip, 'train', args.seed, args.draws)
    calibration, calibration_data = load_groups(args.industry_zip, 'calibration', args.seed, 1)
    calibration = calibration_sample(calibration, args.calibration_groups)
    pools = [[g for g in groups if g[0].task == task] for task in TASKS]
    qa, _, parent = checkpoint_model(args.source, device, args.initial)
    if parent['config']['source'] != SOURCE_DIGEST or parent['config']['fit_end'] != FIT_END.isoformat():
        raise ValueError('starting checkpoint uses a different fitting source or period')
    model = AxisTensorQwen(qa)
    parameters = learnable(model)
    base = checkpoint_base(parent['config'])
    config = {'base': base, 'revision': REVISIONS[base], 'source': SOURCE_DIGEST, 'parent_sha256': digest(args.initial),
              'seed': args.seed, 'steps': args.steps, 'router_steps': args.router_steps, 'draws': args.draws,
              'router_batch': args.router_batch, 'groups_per_task': args.groups_per_task,
              'calibration_groups_per_task': args.calibration_groups, 'check_every': args.check_every,
              'eval_batch': args.eval_batch, 'lora_lr': args.lora_lr, 'reader_lr': args.reader_lr,
              'connector_lr': args.connector_lr, 'router_lr': args.router_lr, 'pair_weight': 0.2,
              'heldout_assets': list(HOLDOUT_ASSETS), 'training_data': training_data,
              'calibration_data': calibration_data, 'lora': parent['config']['language_adapter']}
    rates = [args.router_lr, args.lora_lr, args.connector_lr, args.reader_lr]
    opt = torch.optim.AdamW([{'params': model.router.parameters()},
                             {'params': [p for p in model.qa.lm.parameters() if p.requires_grad]},
                             {'params': model.qa.connector.parameters()}, {'params': model.qa.reader.parameters()}],
                            weight_decay=0.01)
    best = (-1.0, -1.0, -1.0)
    start, history, router_history = 0, [], []
    began = perf_counter()
    model.train()
    if args.resume:
        saved = torch.load(args.out / 'last.pt', weights_only=True, map_location='cpu')
        if saved['config'] != config:
            raise ValueError('resumed experiment settings differ')
        restore(parameters, saved['weights'])
        opt.load_state_dict(saved['optimizer'])
        rng.setstate(saved['rng'])
        torch.set_rng_state(saved['torch_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(saved['cuda_rng'], device)
        start, history, best = saved['step'], saved['history'], tuple(saved['best'])
        router_history = saved['router_history']
    else:
        write_json(args.out / 'config.json', config)
        opt.param_groups[0]['lr'] = args.router_lr
        for step in range(1, args.router_steps + 1):
            batch = [rng.choice(rng.choice(groups)) for _ in range(args.router_batch)]
            loss = selector_loss(model, batch, gold_routes(batch, device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.router.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            if step == 1 or step % 32 == 0 or step == args.router_steps:
                router_history.append({'step': step, 'loss': loss.item()})
                print('ROUTING', step, round(loss.item(), 5), flush=True)
    for step in range(start + 1, args.steps + 1):
        selected = [group for pool in pools for group in rng.sample(pool, args.groups_per_task)]
        batch = [s for group in selected for s in group]
        values = torch.as_tensor(np.stack([s.values for s in batch]), device=device)
        routes = gold_routes(batch, device)
        labels = torch.tensor([s.gold for s in batch], device=device)
        factor = lr_factor(step, args.steps, 8)
        for settings, rate in zip(opt.param_groups, rates, strict=True):
            settings['lr'] = rate * factor
        opt.zero_grad(set_to_none=True)
        pointer = selector_loss(model, batch, routes)
        logits = model.answer_logits(values, [s.assets for s in batch], [s.question for s in batch], routes)
        vocab, pairs = answer_loss(logits, labels, model.true_id, model.false_id)
        loss = pointer + vocab + config['pair_weight'] * pairs
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters.values(), 1.0, error_if_nonfinite=True)
        opt.step()
        record = {'step': step, 'vocab_ce': vocab.item(), 'pointer_ce': pointer.item(), 'pair_loss': pairs.item(),
                  'groups': [g[0].group for g in selected]}
        history.append(record)
        if step == 1 or step % 32 == 0:
            print('UPDATE', step, round(vocab.item(), 4), round(pointer.item(), 4), flush=True)
        if step % args.check_every and step != args.steps:
            continue
        report = score_axis(model, calibration, device=device, batch_size=args.eval_batch, controls=False)
        key = calibration_key(report)
        record['calibration_key'] = list(key)
        pack = {'format': 'qwen-axis-1', 'config': config, 'weights': weights_cpu(parameters), 'step': step,
                'answer_ids': [model.false_id, model.true_id]}
        if key > best:
            best = key
            save_weights(args.out / 'model.pt', pack)
            write_json(args.out / 'calibration.json', {'selected_step': step, 'metrics': report})
        save_weights(args.out / 'last.pt', {**pack, 'optimizer': opt.state_dict(), 'rng': rng.getstate(),
                     'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
                     'best': best, 'history': history, 'router_history': router_history})
        print('CALIBRATION', step, json.dumps(key), flush=True)
    write_json(args.out / 'training.json', {'config': config, 'history': history, 'router_history': router_history,
               'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
               'attention': attention_runtime(model),
               'runtime': model_runtime(base, device),
               'seconds_this_invocation': perf_counter() - began, 'model_sha256': digest(args.out / 'model.pt'),
               'parameters': {name: sum(p.numel() for p in layer.parameters() if p.requires_grad) for name, layer in
                              [('router', model.router), ('reader', qa.reader), ('connector', qa.connector), ('lm', qa.lm)]}})


def evaluate(args):
    device = torch.device(args.device)
    batch_size = evaluation_batch(device, args.eval_batch)
    model, _, state = load_axis(args.source, args.checkpoint, device)
    groups, meta = load_groups(args.industry_zip, args.split, state['config']['seed'], args.draws)
    args.out.mkdir(parents=True, exist_ok=True)
    audit = args.out / 'predictions.jsonl'
    report = score_axis(model, groups, device=device, batch_size=batch_size, output_path=audit)
    write_json(args.out / 'summary.json', {'metrics': report, 'data': meta, 'split': args.split, 'draws': args.draws,
               'eval_batch': batch_size, 'attention': attention_runtime(model),
               'runtime': model_runtime(checkpoint_base(state['config']), device),
               'selected_step': state['step'], 'model_sha256': digest(args.checkpoint), 'predictions_sha256': digest(audit)})
    print('SCORED', args.split, json.dumps({task: m['all_eight'] for task, m in report['tasks'].items()}), flush=True)


@torch.inference_mode()
def answer_record(model, tokenizer, record, device):
    schema = tuple(record['assets'])
    values = torch.as_tensor(np.asarray(record['values'], dtype=np.float32), device=device).unsqueeze(0)
    logits, routes = model(values, [schema], [record['question']])
    token = logits[0].argmax().item()
    indices = [i for i in routes[0].tolist() if i >= 0]
    return {'selected_indices': indices, 'selected_names': [schema[i] for i in indices], 'token_id': token,
            'token': tokenizer.decode([token]), 'true_minus_false_logit': (logits[0, model.true_id] - logits[0, model.false_id]).item()}


def answer(args):
    device = torch.device(args.device)
    model, tokenizer, _ = load_axis(args.source, args.checkpoint, device)
    result = answer_record(model, tokenizer, json.loads(args.input.read_text(encoding='utf-8')), device)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    stages = {name: commands.add_parser(name) for name in ('fit', 'evaluate', 'answer')}
    for name, sub in stages.items():
        sub.add_argument('--device', default='cuda', choices=('cpu', 'cuda'))
        sub.add_argument('--source', type=Path)
        if name != 'answer':
            sub.add_argument('--industry-zip', type=Path, required=True)
            sub.add_argument('--out', type=Path, required=True)
            sub.add_argument('--eval-batch', type=positive, help='questions per evaluation batch (64 on a full A100, otherwise 16)')
            sub.add_argument('--draws', type=positive, default=3 if name == 'fit' else 1)
        if name != 'fit':
            sub.add_argument('--checkpoint', type=Path, required=True)
    trainer = stages['fit']
    trainer.add_argument('--initial', required=True, type=Path)
    trainer.add_argument('--seed', type=int, default=741)
    trainer.add_argument('--router-steps', type=positive, default=192)
    trainer.add_argument('--router-batch', type=positive, default=48)
    trainer.add_argument('--steps', type=positive, default=256)
    trainer.add_argument('--check-every', type=positive, default=32)
    trainer.add_argument('--groups-per-task', type=positive, default=1)
    trainer.add_argument('--calibration-groups', type=positive, default=16)
    trainer.add_argument('--lora-lr', type=float, default=0.00016)
    trainer.add_argument('--connector-lr', type=float, default=0.00035)
    trainer.add_argument('--reader-lr', type=float, default=0.0001)
    trainer.add_argument('--router-lr', type=float, default=0.002)
    trainer.add_argument('--resume', action='store_true')
    stages['evaluate'].add_argument('--split', choices=('dev', 'test'), required=True)
    stages['answer'].add_argument('--input', required=True, type=Path)
    args = parser.parse_args()
    {'fit': fit, 'evaluate': evaluate, 'answer': answer}[args.command](args)


if __name__ == '__main__':
    main()
