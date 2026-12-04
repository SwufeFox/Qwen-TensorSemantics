"""Compare value heads and scalar interfaces without changing the frozen B encoder."""
import argparse
import time
from dataclasses import replace
from pathlib import Path

import torch

from qwen_numeric_probe import (AUDIT, CHECKPOINT, RIDGE, SPLITS, encode, fit_ridge, load_numeric,
                                probe_rows, sha256, verify_inputs, verify_panels, write_json)
from tensor_semantics.dataset import compact
from tensor_semantics.scoring import equal


def value_inputs(encoder, rows):
    slots = [r.slots[0] for r in rows]
    raw = torch.tensor([r.label for r in rows], dtype=torch.float64)
    scale = torch.tensor([s.scale for s in slots], dtype=torch.float64)
    offset = torch.tensor([s.offset for s in slots], dtype=torch.float64)
    normalized = (raw - offset) / scale
    normalized_slots = [replace(s, value=(s.value - s.offset) / s.scale, offset=0.0, scale=1.0)
                        for s in slots]
    return raw, offset, scale, normalized, encode(encoder, slots), encode(encoder, normalized_slots)


def compare_heads(data, audit, checkpoint, out):
    start = time.perf_counter()
    torch.set_num_threads(4)
    run, frozen, provenance, split_manifest = verify_inputs(data, audit, checkpoint)
    encoder = load_numeric(checkpoint, run, provenance)
    all_panels = {split: probe_rows(frozen['dev' if split == 'stress' else split], stress=split == 'stress')[0]
                  for split in SPLITS}
    verify_panels(all_panels, split_manifest)
    panels = {split: tasks['scalar_value'] for split, tasks in all_panels.items()}
    train, _, _, normalized, standard, canonical = value_inputs(encoder, panels['train'])
    standard_head, bias = fit_ridge(standard, torch.stack((train, normalized), dim=1))
    canonical_head, canonical_bias = fit_ridge(canonical, normalized[:, None])
    results, panel_ids = {}, {}
    out.mkdir(parents=True)
    with (out / 'predictions.jsonl').open('x', encoding='utf-8', newline='\n') as log:
        for split in ('dev', 'stress'):
            rows = panels[split]
            target, offset, scale, _, standard, canonical = value_inputs(encoder, rows)
            direct, standardized = (standard @ standard_head + bias).T
            normalized_prediction = (canonical @ canonical_head + canonical_bias).flatten()
            candidates = {'raw_from_raw_slots': direct,
                          'normalized_from_raw_slots': offset + scale * standardized,
                          'normalized_from_normalized_slots': offset + scale * normalized_prediction,
                          'field_midpoint': offset}
            results[split] = {name: {'mae': (prediction - target).abs().mean().item(),
                                     'exact': sum(equal(a, b) for a, b in zip(prediction.tolist(), target.tolist(), strict=True)),
                                     'n': len(rows)} for name, prediction in candidates.items()}
            scores = {key: value.tolist() for key, value in candidates.items()}
            for i, row in enumerate(rows):
                record = {'split': split, 'id': row.id, 'group': row.group, 'source_id': row.source_id,
                          'label': row.label, **{name: values[i] for name, values in scores.items()}}
                log.write(compact(record) + '\n')
            panel_ids[split] = [r.id for r in rows]
    write_json(out / 'heads.json', {'raw_slot_coefficients': standard_head.T.tolist(),
                                    'raw_slot_bias': bias.tolist(),
                                    'normalized_slot_coefficients': canonical_head.flatten().tolist(),
                                    'normalized_slot_bias': canonical_bias.item()})
    write_json(out / 'panel_ids.json', {'train': [r.id for r in panels['train']], **panel_ids})
    summary = {'checkpoint_sha256': provenance['checkpoint_sha256'],
               'data_manifest_sha256': provenance['data_manifest_sha256'], 'ridge': RIDGE,
               'method': 'CPU FP64 ridge on frozen B BF16 embeddings. Decode z with visible offset + scale * z. '
                         'Normalized-slot control feeds z as the scalar with offset 0 and scale 1. '
                         'The exact metric uses the existing numeric scorer tolerance.',
               'train_rows': len(panels['train']), 'torch': torch.__version__, 'metrics': results,
               'seconds': time.perf_counter() - start,
               'sha256': {name: sha256(out / name) for name in ('predictions.jsonl', 'heads.json', 'panel_ids.json')}}
    write_json(out / 'summary.json', summary)
    print(compact(results))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/core'))
    parser.add_argument('--audit', type=Path, default=AUDIT)
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    compare_heads(args.data, args.audit, args.checkpoint, args.out)
