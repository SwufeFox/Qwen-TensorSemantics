"""Recompute table-to-logic transfer from blinded paired and single-table judgments."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import random
from statistics import mean, median

from scripts.qwen_perception_open_score import score


WORLDS = ('original', 'changed')


def paired_difference(rows, treatment, control, seeds, scenes, *, both=False):
    """Flip and resample complete windows. The two worlds and all seeds stay together."""
    def wins(arm, seed, scene):
        values = [rows[arm, seed, scene, world] for world in WORLDS]
        return int(all(values)) if both else sum(values)

    by_window = [sum(wins(treatment, seed, s) - wins(control, seed, s) for seed in seeds) for s in scenes]
    count = len(scenes)
    denominator = len(seeds) * (1 if both else len(WORLDS))
    total = sum(by_window)
    extreme = sum(abs(sum(x * sign for x, sign in zip(by_window, signs))) >= abs(total)
                  for signs in product((-1, 1), repeat=count))
    rng = random.Random(746)
    draws = 20000
    scale = count * denominator
    bootstrap = sorted(sum(rng.choices(by_window, k=count)) for _ in range(draws))
    return dict(windows=count, conditional_seeds=seeds, difference=total / scale,
                by_window={s: x / denominator for s, x in zip(scenes, by_window, strict=True)},
                ci95=[bootstrap[int(q * draws)] / scale for q in (.025, .975)],
                sign_flip_tail=extreme / 2**count)


def analyze(study):
    protocol = json.loads((study/'protocol.json').read_bytes())
    scenes = list(protocol['eligibility'])
    arms = protocol['arms']
    seeds = sorted(int(a.split('-')[1]) for a in arms if a.startswith('structured-'))
    methods = ('structured', 'sentences', 'direct')
    expected = {(a, s, w) for a in arms for s in scenes for w in WORLDS}
    data = {}
    for row in (study/'delivered.jsonl').read_text(encoding='utf-8').splitlines():
        answer = json.loads(row)
        key = answer['arm'], answer['scene'], answer['world']
        if key in data or key not in expected:
            raise ValueError(f'unexpected or duplicate generation {key}')
        data[key] = answer
    if data.keys() != expected:
        raise ValueError('incomplete enrolled generations')

    single = study/'single'
    lookup = json.loads((single/'key.json').read_bytes())
    ratings = json.loads((single/'ratings.json').read_bytes())
    packets = json.loads((single/'packets.json').read_bytes())
    entailed = {}
    for packet, table in lookup.items():
        for item, entries in table.items():
            vote = ratings[packet][item]
            ok = vote['supported_relation'] and not (vote['false_quote'] or vote['false_direction_or_scope']
                                                      or vote['unsupported_inference'])
            for entry in entries:
                key = entry['arm'], entry['scene'], entry['world']
                answer = data[key]
                if (key in entailed or answer['id'] != entry['id'] or
                        packets[packet]['answers'][item] != answer['response']):
                    raise ValueError(f'single-table verdict does not match generation {key}')
                entailed[key] = ok
    if entailed.keys() != expected:
        raise ValueError('missing single-table judgments')

    agreement, primary = score(study/'reviews')
    accepted = {}
    for r in primary:
        key = r['arm'], r['scene'], r['world']
        answer = data[key]
        if key in accepted or answer['id'] != r['id']:
            raise ValueError(f'paired judgment does not match generation {key}')
        accepted[key] = bool(answer['response'].strip() and answer['stop'] == 'eos' and
                             r['relationship_correct'] and not r['contradicted'] and entailed[key])
    if accepted.keys() != expected:
        raise ValueError('missing paired judgments')

    counts = {a: dict(accepted=sum(accepted[a, s, w] for s in scenes for w in WORLDS),
                      accepted_both=sum(all(accepted[a, s, w] for w in WORLDS) for s in scenes),
                      single_table=sum(entailed[a, s, w] for s in scenes for w in WORLDS),
                      stops=dict(Counter(data[a, s, w]['stop'] for s in scenes for w in WORLDS))) for a in arms}
    aligned = {(method, seed, s, w): accepted[f'{method}-{seed}', s, w]
               for method in methods for seed in seeds for s in scenes for w in WORLDS}
    effects = {control: {level: paired_difference(aligned, 'structured', control, seeds, scenes, both=both)
                         for level, both in [('responses', False), ('both_worlds', True)]}
               for control in ('sentences', 'direct')}
    medians = {m: median(counts[f'{m}-{seed}']['accepted'] for seed in seeds) for m in methods}
    return dict(per_arm=counts, median_seed_count=medians, structured_minus=effects,
                replicate_agreement=agreement['replicate_agreement'],
                per_record=[dict(arm=a, scene=s, world=w, accepted=v) for (a, s, w), v in sorted(accepted.items())])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(analyze(args.study), indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
