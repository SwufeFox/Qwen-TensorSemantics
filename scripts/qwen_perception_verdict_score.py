"""Grade native verdicts on held-out claim pairs, with token preference as a separate diagnostic."""
import argparse
from collections import defaultdict
from fractions import Fraction
from itertools import product
import json
from math import isfinite
from pathlib import Path
from statistics import mean


WORLDS = ('original', 'changed')


def group(rows, field):
    result = defaultdict(list)
    for row in rows:
        result[row[field]].append(row)
    return result


def score_arm(key, predictions):
    by_id = {p['id']: p for p in predictions}
    if len(by_id) != len(predictions) or len(by_id) != len(key) or by_id.keys() != {q['id'] for q in key}:
        raise ValueError('expected exactly one independent prediction per verdict')
    results = []
    for pair, cells in group(key, 'pair').items():
        first = cells[0]
        if len(cells) != 4 or any(len(group(cells, k)) != 1 for k in ('scene', 'family', 'year', 'group')):
            raise ValueError(f'inconsistent source pair {pair}')
        positions = {(q['statement_source'], q['world']): q for q in cells}
        if positions.keys() != set(product(WORLDS, repeat=2)) or len(group(cells, 'assertion')) != 2:
            raise ValueError(f'incomplete statement cross {pair}')
        valid = correct = yes = preferred = 0
        by_input = dict.fromkeys(WORLDS, 0)
        statements = []
        for source, other in (WORLDS, WORLDS[::-1]):
            claim, counter = positions[source, source], positions[source, other]
            if any(claim[k] != counter[k] for k in ('assertion', 'claim', 'seen_claim')):
                raise ValueError(f'claim changed under intervention for {pair}')
            margins, votes = [], []
            for q in (claim, counter):
                p = by_id[q['id']]
                if (q['truth'] is not (source == q['world']) or p['world'] != q['world']
                        or q['claim'] not in p['question'] or p['question'] != by_id[claim['id']]['question']):
                    raise ValueError(f'claim, source or truth mismatch at {q["id"]}')
                text = p['response'].strip().lower()
                vote = text == 'true' if p['stop_reason'] == 'eos' and text in ('true', 'false') else None
                logps = p['first_token_logps']
                margin = logps['true'] - logps['false']
                if not isfinite(margin):
                    raise ValueError(f'invalid score at {q["id"]}')
                valid += vote is not None
                yes += vote is True
                correct += vote is q['truth']
                by_input[q['world']] += vote is q['truth']
                preferred += margin > 0 if q['truth'] else margin < 0
                votes.append(vote)
                margins.append(margin)
            statements.append(dict(assertion=claim['assertion'], seen=claim['seen_claim'],
                                   true_input_vote=votes[0], false_input_vote=votes[1],
                                   both=votes == [True, False], reversed=votes == [False, True],
                                   true_input_margin=margins[0], false_input_margin=margins[1],
                                   shift=margins[0] - margins[1]))
        results.append(dict(pair=pair, scene=first['scene'], year=first['year'], family=first['family'],
                            group=first['group'], valid=valid, true_votes=yes, correct=correct,
                            both_on_input=sum(n == 2 for n in by_input.values()),
                            all_four=correct == 4, preferred_four=preferred == 4, statements=statements))
    return results


def summarize(pairs):
    sources = group(pairs, 'scene')
    statements = [q for row in pairs for q in row['statements']]
    return dict(pairs=len(pairs), sources=len(sources), answers=4 * len(pairs),
                **{k: sum(p[k] for p in pairs) for k in ('valid', 'correct', 'true_votes', 'all_four',
                                                          'preferred_four', 'both_on_input')},
                both_per_claim=sum(q['both'] for q in statements),
                reverse_per_claim=sum(q['reversed'] for q in statements),
                positive=sum(q['shift'] > 0 for q in statements), ties=sum(q['shift'] == 0 for q in statements),
                mean_shift=mean(q['shift'] for q in statements),
                macro_four=mean(mean(p['all_four'] for p in subset) for subset in sources.values()))


def paired_effect(matched, control):
    """One contribution per source window, jointly flipping every window in the same year."""
    def counts(pairs):
        return {(p['scene'], p['year'], p['pair']): int(p['all_four']) for p in pairs}
    left, right = counts(matched), counts(control)
    if left.keys() != right.keys() or len(left) != len(matched) or len(right) != len(control):
        raise ValueError('treatment and control must cover the same unique pairs')
    changes = defaultdict(list)
    for key, value in left.items():
        scene, year, _ = key
        changes[scene, year].append(value - right[key])
    years = defaultdict(Fraction)
    for (_, year), diffs in changes.items():
        years[year] += Fraction(sum(diffs), len(diffs) * len(changes))
    delta = sum(years.values())
    tail = sum(abs(sum(a * s for a, s in zip(years.values(), signs, strict=True))) >= abs(delta)
               for signs in product((-1, 1), repeat=len(years)))
    return dict(source_difference=float(delta), by_year_contribution={k: float(v) for k, v in years.items()},
                two_sided_year_tail=tail / 2 ** len(years),
                gains=sum(left[k] > right[k] for k in left), losses=sum(left[k] < right[k] for k in left))


def analyze(key, arms):
    all_pairs, report, held = {}, {}, {}
    for name, predictions in arms.items():
        pairs = all_pairs[name] = score_arm(key, predictions)
        families = group(pairs, 'family')
        held[name] = families['qualitative']
        report[name] = {k: dict(overall=summarize(items),
                                by_group={g: summarize(sub) for g, sub in group(items, 'group').items()})
                        for k, items in families.items()}
        for state in (False, True):
            subset = [q for p in families['exposed'] for q in p['statements'] if q['seen'] == state]
            report[name]['exposed']['seen' if state else 'reversed'] = dict(
                claims=len(subset), both=sum(q['both'] for q in subset))
    comparisons = {k: paired_effect(held['matched'], held[k]) for k in ('decorrelated', 'symmetric')}
    return dict(arms=report, qualitative_matched_minus=comparisons, pairs=all_pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--key', type=Path, required=True)
    parser.add_argument('--claims', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    def read(path):
        with path.open(encoding='utf-8') as stream:
            return [json.loads(line) for line in stream]
    arms = ('text', 'symmetric', 'masked', 'matched', 'decorrelated', 'matched_masked')
    result = analyze(read(args.key), {k: read(args.claims / k / 'predictions.jsonl') for k in arms})
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
