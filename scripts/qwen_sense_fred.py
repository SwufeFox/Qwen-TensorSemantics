"""Evaluate the frozen industry-trained tensor QA model on real Treasury yield levels."""
import argparse
from pathlib import Path

import numpy as np
import torch

from scripts.qwen_market_preflight import FRED_SERIES, LOOKBACK, digest, fred_training_rows
from scripts.qwen_sense_data import make_panels, question_for
from scripts.qwen_sense_eval import evaluate
from scripts.qwen_sense_train import checkpoint_model, positive, write_json
from scripts.qwen_tensor_perception import perception_ends

FRED_SHA256 = '4a14be1c5a03e5072411af6b0d58b19fe903aa6e85d46e8f857868b898295d1f'


def treasury_question(task, names, wording):
    return question_for(task, names, wording=wording).replace('return', 'yield')


def treasury_panels(path, seed):
    if digest(path) != FRED_SHA256:
        raise ValueError('Treasury CSV differs from the frozen snapshot')
    rows = fred_training_rows(path)
    ends = list(perception_ends(len(rows)))
    selected = [ends[i] for i in np.linspace(0, len(ends) - 1, 48, dtype=int)]
    panels = {name: [] for name in ('counterfactual', 'trend-reversal', 'natural')}
    for end in selected:
        sample = make_panels(rows[end - LOOKBACK + 1:end + 1], FRED_SERIES, seed=seed)
        for name in panels:
            panels[name].extend(sample[name])
    return panels, [rows[end][0].isoformat() for end in selected]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fred-csv', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--eval-batch', type=positive, default=16)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('output directory already exists')
    device = torch.device(args.device)
    model, _, state = checkpoint_model(args.source, device, args.checkpoint)
    panels, days = treasury_panels(args.fred_csv, state['config']['seed'])
    args.out.mkdir(parents=True)
    predictions = args.out / 'predictions.jsonl'
    metrics = evaluate(model, panels, batch_size=args.eval_batch, device=device, output_path=predictions,
                       wording=2, render_question=treasury_question)
    write_json(args.out / 'summary.json', {'source_sha256': FRED_SHA256, 'model_sha256': digest(args.checkpoint),
               'selected_step': state['step'], 'units': 'percentage-point yields', 'series': FRED_SERIES,
               'decision_dates': days, 'predictions_sha256': digest(predictions), 'metrics': metrics})


if __name__ == '__main__':
    main()
