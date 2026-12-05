"""Transfer frozen patch embeddings with shared lexical anchors and measure recoverable values and masks."""
from pathlib import Path
from random import Random
import json

import numpy as np
from safetensors import safe_open
import torch
from torch import nn
from torch.nn import functional as F

from scripts.qwen_market_ranker import _market_blocks


def input_rows(source, ids):
    index = Path(source) / 'model.safetensors.index.json'
    key = 'model.language_model.embed_tokens.weight'
    shard = json.loads(index.read_text())['weight_map'][key] if index.exists() else 'model.safetensors'
    with safe_open(str(Path(source) / shard), framework='pt', device='cpu') as weights:
        return weights.get_tensor(key).index_select(0, torch.tensor(ids)).float()


def retrieval(pred, actual):
    similarity = F.normalize(pred) @ F.normalize(actual).T
    order = similarity.argsort(-1, descending=True)
    where = (order == torch.arange(len(actual), device=actual.device)[:, None]).nonzero()[:, 1]
    return {'n': len(actual), 'top1': (where == 0).sum().item(), 'top5': (where < 5).sum().item(),
            'mean_paired_cosine': similarity.diag().mean().item()}


def bridge(sources, tokenizers, settings, seed, device):
    left, right = (t.get_vocab() for t in tokenizers)
    banned = set(tokenizers[0].all_special_tokens + tokenizers[1].all_special_tokens + ['true', 'false'])
    names = sorted((left.keys() & right.keys()) - banned)
    n, m = settings['anchor_train'], settings['anchor_eval']
    chosen = Random(seed).sample(names, n + m)
    x, y = (F.normalize(input_rows(src, [v[k] for k in chosen]).to(device))
            for src, v in zip(sources, (left, right), strict=True))
    u, _, vh = torch.linalg.svd(x[:n].T @ y[:n], full_matrices=False)
    mapping = u @ vh  # Rows are orthonormal; old patch geometry is preserved before the final BF16 cast.
    rng = torch.Generator().manual_seed(seed)
    indices = torch.randperm(y.shape[1], generator=rng)[:x.shape[1]].to(device)
    signs = (torch.randint(2, (x.shape[1],), generator=rng) * 2 - 1).float().to(device)
    def arbitrary(values):
        out = values.new_zeros((*values.shape[:-1], y.shape[1]))
        out[..., indices] = values * signs
        return out
    report = {'anchors': n, 'held_out': m, 'shared_vocabulary': len(names), 'widths': [x.shape[1], y.shape[1]],
              'aligned': retrieval(x[n:] @ mapping, y[n:]), 'arbitrary': retrieval(arbitrary(x[n:]), y[n:]),
              'max_held_out_squared_norm_error': ((x[n:] @ mapping).square().sum(-1) - 1).abs().max().item()}
    return mapping, arbitrary, report


def projectors(path, device):
    result = {}
    with np.load(path, allow_pickle=False) as pack:
        for key in ('trained', 'random'):
            model = nn.Sequential(nn.Linear(20, 64), nn.SiLU(), nn.Linear(64, 2560))
            model.load_state_dict({n: torch.from_numpy(pack[key + '.' + n]) for n in model.state_dict()})
            result[key] = model.to(device).eval().requires_grad_(False)
    return result


def injected(projector, features, norm4, norm_target, mapping=None):
    # Match the historical 4B normalization and BF16 cast before moving coordinates.
    old = (F.normalize(projector(features), dim=-1) * norm4).to(torch.bfloat16)
    if mapping is None:
        return old
    moved = mapping(old.float()) if callable(mapping) else old.float() @ mapping
    return (F.normalize(moved, dim=-1) * norm_target).to(torch.bfloat16)


def reconstruction_blocks(groups, center, scale, seed, device):
    # One full matrix per date. Independent generic dropout/zeros exercise every patch offset.
    rng = np.random.default_rng(seed)
    chunks = []
    for group in groups:
        if group.task != 'level':
            continue
        raw = group.values[0].copy()
        noise = rng.random(raw.shape)
        raw[noise < .12] = np.nan
        raw[(noise >= .12) & (noise < .24)] = 0.
        values = [[float(x) if np.isfinite(x) else None for x in row] for row in raw]
        blocks = _market_blocks(values, center, scale)
        observed = blocks[:, 10:].bool().numpy().reshape(30, 60).T
        restored = blocks[:, :10].numpy().reshape(30, 60).T * scale + center
        if not np.array_equal(observed, np.isfinite(raw)) or not np.array_equal(
                np.rint(restored[observed] * 100), np.rint(raw[observed] * 100)):
            raise ValueError('the full block features failed the raw-cent and mask round trip')
        chunks.append(blocks)
    return torch.cat(chunks).to(device)


def fit_patch_inverse(fit, model, norms, transfer):
    out = model[2]
    basis = torch.linalg.qr(torch.cat((out.weight, out.bias[:, None]), dim=1), mode='reduced').Q
    if transfer is not None:
        basis = transfer.T @ basis

    def coordinates(x):
        tokens = injected(model, x, norms[0], norms[1], transfer)
        return (tokens.float() @ basis).double()

    a = coordinates(fit)
    avg, sd = a.mean(0), a.std(0).clamp_min(1e-8)
    a = (a - avg) / sd
    y = fit.double()
    mean_y = y.mean(0)
    gram = a.T @ a
    gram.diagonal().add_(len(a) * 1e-4)
    weight = torch.linalg.solve(gram, a.T @ (y - mean_y))

    def predict(blocks):
        return ((coordinates(blocks) - avg) / sd) @ weight + mean_y

    return predict


def reconstruction(train, evaluation, models, center, scale, norms, mapping, seed, device):
    fit = reconstruction_blocks(train, center, scale, seed + 1, device)
    test = reconstruction_blocks(evaluation, center, scale, seed + 2, device)
    y = fit.double()
    report = {}
    for name, model, transfer in [('trained4', models['trained'], None), ('random4', models['random'], None),
                                  ('trained9_aligned', models['trained'], mapping)]:
        predicted = fit_patch_inverse(fit, model, norms, transfer)(test)
        mask = test[:, 10:].bool(); valid = predicted[:, 10:] >= .5
        values, target = predicted[:, :10] * scale + center, test[:, :10].double() * scale + center
        zero = mask & (target.abs() < .005)
        above = target.mul(100).round() > 50  # Compare at the original source precision.
        high, low = mask & above, mask & ~above
        level = values > .50
        high_recall = level[high].double().mean().item()
        low_recall = (~level[low]).double().mean().item()
        report[name] = {'train_patches': len(fit), 'held_out_patches': len(test), 'observed': mask.sum().item(),
                        'missing': (~mask).sum().item(), 'observed_zeros': zero.sum().item(),
                        'above_050_observed': high.sum().item(), 'at_or_below_050_observed': low.sum().item(),
                        'above_050_recall': high_recall, 'at_or_below_050_recall': low_recall,
                        'balanced_level_accuracy': .5 * (high_recall + low_recall),
                        'raw_mae_percentage_points': (values[mask] - target[mask]).abs().mean().item(),
                        'constant_mae_percentage_points': (target[mask] - (y[:, :10][y[:, 10:].bool()].mean()*scale+center)).abs().mean().item(),
                        'exact_reported_cents_fraction': (values[mask].mul(100).round() == target[mask].mul(100).round()).double().mean().item(),
                        'missing_recall': (~valid[~mask]).double().mean().item(), 'observed_recall': valid[mask].double().mean().item(),
                        'zero_recognized_as_present': valid[zero].double().mean().item()}
    return report
