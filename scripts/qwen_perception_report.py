"""Rescore named checkpoints on identical cases and verify their native token transcripts."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

from scripts.qwen_expression_pack import checked_tokenizer
from scripts.qwen_perception_eval import compare_arms, load_split, score_rows, summarize, thinking_final_start


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_tokens(tokenizer, row, eos):
    def decoded(ids):
        return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    ids = row['token_ids']
    stopped = ids[-1] in eos
    body = ids[:-1] if stopped else ids
    if 'thinking_final_start' in row:
        start = thinking_final_start(tokenizer, body)
        if start != row['thinking_final_start']:
            raise ValueError(f"native final-answer boundary mismatch for {row['id']}")
        body = [] if start is None else body[start:]
    if (row['stop_reason'] != ('eos' if stopped else 'length') or row['raw_text'] != decoded(ids)
            or row['response'] != decoded(body)):
        raise ValueError(f"native response mismatch for {row['id']}")
    if 'decision_ids' in row:
        decision = row['decision_ids']
        stopped = decision[-1] in eos
        if (row['decision_stop'] != ('eos' if stopped else 'length')
                or row['decision_text'] != decoded(decision[:-1] if stopped else decision)):
            raise ValueError(f"native final decision mismatch for {row['id']}")


def compact_counts(rows):
    report = summarize(rows)
    worlds = {tuple(pair['worlds']): pair for pair in report['paired']['by_worlds']}
    flips = worlds.get(('changed', 'original'), {}).get('flip', {})
    permutations = worlds.get(('original', 'permuted'), {}).get('invariance', {})
    return dict(**report['overall'], full_scenes=report['full_scenes'],
                original_changed=flips, original_permuted=permutations,
                first_pass_correct=sum(r['correct'] for r in rows if r['gold'] is not None and 'decision_ids' not in r),
                final_decisions=sum('decision_ids' in r for r in rows))


def grouped(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return {k: compact_counts(group) for k, group in groups.items()}


def scene_delta(target, reference):
    ref = {r['id']: r for r in reference}
    diffs = defaultdict(list)
    for row in target:
        if row['gold'] is not None:
            diffs[row['scene']].append(int(row['correct']) - int(ref[row['id']]['correct']))
    if not diffs:
        return dict(scenes=0, mean_difference=None, paired_scene_bootstrap_95=None)
    by_scene = np.asarray([mean(diffs[k]) for k in sorted(diffs)])
    rng = np.random.default_rng(744)
    draws = rng.integers(0, len(by_scene), size=(8192, len(by_scene)))
    bounds = np.quantile(by_scene[draws].mean(axis=1), [0.025, 0.975])
    return dict(scenes=len(by_scene), mean_difference=by_scene.mean().item(),
                paired_scene_bootstrap_95=bounds.tolist(), improved=int((by_scene > 0).sum()),
                tied=int((by_scene == 0).sum()), worse=int((by_scene < 0).sum()))


def unchanged_structure(cases, objects, tokenizer, all_rows):
    """Identify flips for which non-numeric input positions carry identical evidence."""
    import torch
    from scripts.qwen_perception_interface import financial_fields, object_layout, render_object
    from tensor_semantics.qwen import chat_frame

    worlds = defaultdict(dict)
    for row in cases:
        if row['gold'] is not None and row['world'] in ('original', 'changed'):
            worlds[row['scene'], row['family'], row['question']][row['world']] = row
    pairs = [(scene, rows['original']['id'], rows['changed']['id']) for (scene, _, _), rows in worlds.items()
             if len(rows) == 2 and rows['original']['gold'] != rows['changed']['gold']]
    if not pairs:
        return {}
    before, _ = chat_frame(tokenizer)
    ids = torch.arange(max(tokenizer.get_vocab().values()) + 1, dtype=torch.float64)
    # Both moments make the mean-digit placeholder distinct from every native ID.
    symbols = torch.nn.Embedding.from_pretrained(torch.stack((ids, ids.square()), dim=1), freeze=True)

    def slot_structure(obj):
        if 'fields' in obj:
            return obj['axes'], [(definition, slot_structure(field)) for definition, field in financial_fields(obj)]
        layout = object_layout(obj, tokenizer, 'soft', before)
        return layout.ids, layout.slots, layout.observed, layout.cell_ids, layout.shape

    eligible = {'continuous_slot_structure': set(), 'fixed_point_digit_mask': set()}
    for scene in sorted({s for s, _, _ in pairs}):
        original, changed = [objects[scene, view]['obj'] for view in ('original', 'changed')]
        if slot_structure(original) == slot_structure(changed):
            eligible['continuous_slot_structure'].add(scene)
        masks = [render_object(obj, tokenizer, 'place_blank', adapter=None, embedding=symbols, before=before)
                 for obj in (original, changed)]
        if torch.equal(*masks):
            eligible['fixed_point_digit_mask'].add(scene)
    result = {}
    for control, scenes in eligible.items():
        selected = [(a, b) for scene, a, b in pairs if scene in scenes]
        counts = {}
        for name, rows in all_rows.items():
            indexed = {r['id']: r for r in rows}
            counts[name] = sum(indexed[a]['correct'] and indexed[b]['correct'] for a, b in selected)
        result[control] = dict(scenes=sorted(scenes), flipped_pairs=len(selected), both_correct=counts)
    return result


def run(data, split, arm_dirs, tokenizer, *, audit_structure=False, paired_references=None):
    if paired_references is None:
        defaults = ('blank', 'text', 'old', 'trained', 'place_blank', 'coefficients', 'decoder_blank')
        paired_references = [ref for ref in defaults if ref in arm_dirs]
    elif missing := set(paired_references).difference(arm_dirs):
        raise ValueError(f'unknown paired references: {sorted(missing)}')
    cases, objects, hashes = load_split(data, split)
    all_rows, arms = {}, {}
    for name, directory in arm_dirs.items():
        file = directory / 'predictions.jsonl'
        summary = json.loads((directory / 'summary.json').read_text(encoding='utf-8'))
        if sha(file) != summary['predictions_sha256'] or summary['data_sha256'] != hashes:
            raise ValueError(f'{name} predictions or input release differ')
        predictions = [json.loads(line) for line in file.read_text(encoding='utf-8').splitlines()]
        for p in predictions:
            verify_tokens(tokenizer, p, set(summary['eos_token_ids']))
        rows = score_rows(cases, predictions, summary['arm'])
        totals = compact_counts(rows)
        if any(totals[k] != v for k, v in summary['overall'].items()):
            raise ValueError(f'{name} score differs from independent replay')
        positions = [r['prefix_tokens'] + r['suffix_tokens'] for r in rows if not r['missing_prediction']]
        runtime = summary['runtime']
        arms[name] = dict(physical_arm=summary['arm'], numeric_sha256=summary['adapter_sha256'],
                          language_sha256=summary.get('language_sha256'), predictions_sha256=sha(file),
                          verified_transcripts=len(predictions), overall=totals, family=grouped(rows, 'family'),
                          kind=grouped(rows, 'kind'), shape=grouped(rows, 'shape'),
                          prompt_positions=dict(total=sum(positions), mean=mean(positions), median=median(positions)),
                          generated_tokens=summary['total_generated_tokens'],
                          extra_decision_input_positions=summary.get('extra_decision_input_positions', 0),
                          extra_decision_generated_tokens=summary.get('extra_decision_generated_tokens', 0),
                          seconds=summary['arm_seconds'] + summary.get('first_pass_seconds', 0),
                          peak_allocated_bytes=runtime['peak_cuda_allocated_bytes'], peak_reserved_bytes=runtime['peak_cuda_reserved_bytes'])
        all_rows[name] = rows
    deltas = {ref: {name: scene_delta(rows, all_rows[ref]) for name, rows in all_rows.items() if name != ref}
              for ref in paired_references}
    result = dict(split=split, data_sha256=hashes, arms=arms, conditional=compare_arms(all_rows), paired_across_scenes=deltas,
                  uncertainty='Percentile interval of 8,192 paired scene bootstrap resamples, seed 744; descriptive for these deliberately enrolled cases.')
    if audit_structure:
        result['unchanged_structure'] = unchanged_structure(cases, objects, tokenizer, all_rows)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--split', choices=('dev', 'test'), required=True)
    p.add_argument('--tokenizer-dir', type=Path, required=True)
    p.add_argument('--arms', nargs='+', metavar='NAME=DIRECTORY', required=True)
    p.add_argument('--audit-structure', action='store_true', help='measure correct flips with identical non-numeric input structure')
    p.add_argument('--paired-reference', action='append', help='compare every arm against this named condition by scene; repeat for several references')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    paths = {}
    for spec in args.arms:
        name, sep, directory = spec.partition('=')
        if not sep or not name or not directory or name in paths:
            p.error('expected distinct NAME=DIRECTORY arm paths')
        paths[name] = Path(directory)
    report = run(args.data, args.split, paths, checked_tokenizer(args.tokenizer_dir),
                 audit_structure=args.audit_structure, paired_references=args.paired_reference)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    print({name: (v['overall']['correct'], v['overall']['boolean']) for name, v in report['arms'].items()})


if __name__ == '__main__':
    main()
