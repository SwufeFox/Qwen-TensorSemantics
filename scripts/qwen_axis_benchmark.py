"""Measure real Qwen tensor-question throughput and record decisions for backend parity."""
import argparse
from datetime import date
from importlib import metadata
from math import lcm
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from scripts.qwen_axis_data import build_groups
from scripts.qwen_axis_train import (answer_loss, attention_runtime, calibration_sample, gold_routes,
                                     load_axis, selector_loss)
from scripts.qwen_market_preflight import digest
from scripts.qwen_sense_train import positive, protected_rows, write_json


def measurement(operation, repeats, device):
    torch.cuda.synchronize(device)
    warm_start = perf_counter()
    operation()  # Warm the exact shape, including any Triton compilation.
    torch.cuda.synchronize(device)
    cold_seconds = perf_counter() - warm_start
    times = []
    torch.cuda.reset_peak_memory_stats(device)
    for _ in range(repeats):
        start = perf_counter()
        result = operation()
        torch.cuda.synchronize(device)
        times.append(perf_counter() - start)
    return {'first_call_seconds': cold_seconds, 'seconds': times, 'median_seconds': median(times),
            'peak_allocated_mib': torch.cuda.max_memory_allocated(device) / 2**20}, result


@torch.inference_mode()
def infer(model, samples, batch_size, device):
    decisions = []
    for index in range(0, len(samples), batch_size):
        chunk = samples[index:index + batch_size]
        matrix = torch.as_tensor(np.stack([s.values for s in chunk]), device=device)
        logits, routes = model(matrix, [s.assets for s in chunk], [s.question for s in chunk])
        margin = logits[:, model.true_id] - logits[:, model.false_id]
        for token, indices, gap in zip(logits.argmax(1).tolist(), routes.tolist(), margin.tolist(), strict=True):
            decisions.append({'token': token, 'indices': indices, 'margin': gap})
    return decisions


def backward(model, samples, device):
    model.zero_grad(set_to_none=True)
    matrix = torch.as_tensor(np.stack([s.values for s in samples]), device=device)
    routes = gold_routes(samples, device)
    labels = torch.tensor([s.gold for s in samples], device=device)
    logits = model.answer_logits(matrix, [s.assets for s in samples], [s.question for s in samples], routes)
    vocab, pairs = answer_loss(logits, labels, model.true_id, model.false_id)
    loss = vocab + 0.2 * pairs + selector_loss(model, samples, routes)
    loss.backward()
    return {'loss': loss.item(), 'connector_grad_norm': model.qa.connector.weight.grad.norm().item()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--industry-zip', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--batches', type=positive, nargs='+', default=[16, 32, 64])
    parser.add_argument('--repeats', type=positive, default=3)
    args = parser.parse_args(); device = torch.device('cuda')
    model, _, state = load_axis(args.source, args.checkpoint, device)
    seed = state['config']['seed']
    assets, cal_rows = protected_rows(args.industry_zip, date(2015, 1, 1), date(2015, 8, 31))
    calibration = build_groups(cal_rows, assets, seed=seed, draws_per_window=1, split='calibration')
    group_size = 8 * 2  # One complete group per task.
    block = lcm(group_size, *args.batches)
    wanted = block * ((64 + block - 1) // block)
    groups = calibration_sample(calibration, wanted // group_size)
    samples = [s for group in groups for s in group]
    if not samples or any(len(samples) % b for b in args.batches):
        raise ValueError('every batch size must divide the fixed calibration sample')
    report = {'gpu': torch.cuda.get_device_name(device), 'torch': torch.__version__, 'transformers': metadata.version('transformers'),
              'checkpoint': digest(args.checkpoint), 'calibration_questions': len(samples),
              'groups': [g[0].group for g in groups], **attention_runtime(model), 'inference': {}}
    for batch_size in args.batches:
        timing, decisions = measurement(lambda: infer(model, samples, batch_size, device), args.repeats, device)
        report['inference'][str(batch_size)] = {**timing, 'questions_per_second': len(samples) / timing['median_seconds'],
                                               'decisions': decisions}
        write_json(args.out, report)
        print('BENCH_FORWARD', batch_size, timing['median_seconds'], flush=True)
    assets, fit_rows = protected_rows(args.industry_zip, date(2000, 1, 1), date(2000, 5, 31))
    fitting = build_groups(fit_rows, assets, seed=seed, draws_per_window=1, split='train')
    # Preserve the fit run's effective batch and gradient objective. No optimizer updates.
    native_batch = [s for g in fitting[:2] for s in g]
    model.train()
    torch.manual_seed(seed)
    timing, gradients = measurement(lambda: backward(model, native_batch, device), args.repeats, device)
    report['backward'] = {**timing, **gradients, 'examples': len(native_batch),
                          'questions_per_second': len(native_batch) / timing['median_seconds']}
    torch.save(model.qa.connector.weight.grad.detach().float().cpu(), args.out.with_suffix('.grad.pt'))
    write_json(args.out, report)
    print('BENCH_BACKWARD', timing['median_seconds'], flush=True)


if __name__ == '__main__':
    main()
