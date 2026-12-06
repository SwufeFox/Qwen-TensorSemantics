"""Join blind caption judgments to their randomized source order and score each pair."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

QUALITY_FLAGS = ('relation_supported', 'qualitative_error', 'quantity_error')


def unblind(entry, vote):
    choice, basis = vote['choice'], vote['basis']
    if choice not in ('A', 'B', 'undetermined') or basis not in ('relationship', 'coordinate', 'none'):
        raise ValueError(f"invalid choice or evidence basis for {vote['id']}")
    abstained = choice == 'undetermined'
    if abstained != (basis == 'none') or not vote['evidence'].strip():
        raise ValueError(f"missing or inconsistent evidence for {vote['id']}")
    if any(type(vote[f'{flag}_{side}']) is not bool for flag in ('supported', 'contradicted') for side in ('A', 'B')):
        raise ValueError(f"expected Boolean fact-check flags for {vote['id']}")
    if not abstained and not vote[f'supported_{choice}']:
        raise ValueError(f"a source choice needs a supported observation for {vote['id']}")
    side = entry['true_side']
    if {entry['A'], entry['B']} != {'original', 'changed'} or entry[side] != entry['world']:
        raise ValueError(f"inconsistent source order for {vote['id']}")
    correct = choice == side
    quality = {}
    if any(f'{flag}_{candidate}' in vote for flag in QUALITY_FLAGS for candidate in ('A', 'B')):
        for candidate in ('A', 'B'):
            if any(type(vote.get(f'{flag}_{candidate}')) is not bool for flag in QUALITY_FLAGS):
                raise ValueError(f"incomplete qualitative review for {vote['id']}")
            supported_relation = vote[f'relation_supported_{candidate}']
            error = vote[f'qualitative_error_{candidate}'] or vote[f'quantity_error_{candidate}']
            if ((supported_relation and not vote[f'supported_{candidate}']) or error != vote[f'contradicted_{candidate}']
                    or (choice == candidate and basis == 'relationship' and not supported_relation)):
                raise ValueError(f"inconsistent qualitative review for {vote['id']}")
        quality = {flag: vote[f'{flag}_{side}'] for flag in QUALITY_FLAGS}
    return dict(arm=entry['arm'], id=entry['id'], scene=entry['scene'], world=entry['world'],
                category=entry['category'], selected_world=None if abstained else entry[choice],
                basis=basis, choice_correct=correct, relationship_correct=correct and basis == 'relationship',
                coordinate_only_correct=correct and basis == 'coordinate', abstained=abstained,
                supported=vote[f'supported_{side}'], contradicted=vote[f'contradicted_{side}'], judgment_id=vote['id'], **quality)


def counts(rows):
    pairs = defaultdict(list)
    for row in rows:
        pairs[row['scene']].append(row)
    if any(sorted(v['world'] for v in pair) != ['changed', 'original'] for pair in pairs.values()):
        raise ValueError('each scored scene must contain both generated descriptions')
    quality = {}
    if any('qualitative_error' in row for row in rows):
        if not all('qualitative_error' in row for row in rows):
            raise ValueError('all descriptions in the group need the same qualitative review fields')
        accurate = [r for r in rows if r['relation_supported'] and not r['qualitative_error']]
        quality = dict(supported_relation=sum(r['relation_supported'] for r in rows),
                       qualitative_errors=sum(r['qualitative_error'] for r in rows),
                       quantity_errors=sum(r['quantity_error'] for r in rows),
                       supported_relation_without_qualitative_error=len(accurate),
                       identified_by_relationship_without_qualitative_error=sum(r['relationship_correct'] for r in accurate),
                       pairs_both_relationally_identified_without_qualitative_error=sum(
                           all(r['relationship_correct'] and not r['qualitative_error'] for r in pair) for pair in pairs.values()))
    return dict(descriptions=len(rows), scenes=len(pairs), identified=sum(r['choice_correct'] for r in rows),
                identified_by_relationship=sum(r['relationship_correct'] for r in rows),
                identified_coordinate_only=sum(r['coordinate_only_correct'] for r in rows),
                abstained=sum(r['abstained'] for r in rows), wrong=sum(not (r['choice_correct'] or r['abstained']) for r in rows),
                any_supported=sum(r['supported'] for r in rows), any_contradicted=sum(r['contradicted'] for r in rows),
                identified_by_relationship_without_contradictions=sum(r['relationship_correct'] and not r['contradicted'] for r in rows),
                pairs_both_identified=sum(all(r['choice_correct'] for r in pair) for pair in pairs.values()),
                pairs_both_identified_by_relationship=sum(all(r['relationship_correct'] for r in pair) for pair in pairs.values()), **quality)


def summarize(rows):
    by_arm = defaultdict(list)
    for row in rows:
        by_arm[row['arm']].append(row)
    result = {}
    for arm, group in sorted(by_arm.items()):
        by_source = defaultdict(list)
        for row in group:
            by_source[row['category']].append(row)
        result[arm] = dict(overall=counts(group), by_source={k: counts(v) for k, v in sorted(by_source.items())})
    return result


def score(reviews):
    key_path = reviews / 'key.json'
    keys = json.loads(key_path.read_text(encoding='utf-8'))
    passes, hashes = {}, {}
    for name in ('primary', 'replicate'):
        key, seen, rows = keys[name], set(), {}
        for file in sorted(reviews.glob(f'{name}-*-ratings.jsonl')):
            hashes[file.name] = digest(file)
            for line in file.read_text(encoding='utf-8').splitlines():
                vote = json.loads(line)
                identity = vote['id']
                if identity in seen or identity not in key:
                    raise ValueError(f'duplicate or unknown blind ID {identity}')
                seen.add(identity)
                row = unblind(key[identity], vote)
                target = row['arm'], row['id']
                if target in rows:
                    raise ValueError(f'duplicate rating of {target} in {name}')
                rows[target] = row
        if seen != set(key):
            raise ValueError(f'{name} is missing {len(set(key) - seen)} ratings')
        passes[name] = rows
    first, second = passes['primary'], passes['replicate']
    if not second.keys() <= first.keys():
        raise ValueError('repeat review contains a case outside the primary review')
    agreement = dict(independently_rated=len(second),
                     same_selected_source_or_abstention=sum(v['selected_world'] == first[k]['selected_world'] for k, v in second.items()),
                     same_basis=sum(v['basis'] == first[k]['basis'] for k, v in second.items()),
                     same_error_flag=sum(v['contradicted'] == first[k]['contradicted'] for k, v in second.items()))
    if second and all('qualitative_error' in v and 'qualitative_error' in first[k] for k, v in second.items()):
        agreement['same_qualitative_error'] = sum(v['qualitative_error'] == first[k]['qualitative_error'] for k, v in second.items())
        agreement['same_quantity_error'] = sum(v['quantity_error'] == first[k]['quantity_error'] for k, v in second.items())
    result = dict(scope='Blinded model-assisted attribution. A relationship requires distinctive, verifiable evidence relating observations. Single-coordinate matches are counted separately. An identifiable description can also contain errors.',
                  judged={k: len(v) for k, v in passes.items()}, arms={k: summarize(v.values()) for k, v in passes.items()},
                  replicate_agreement=agreement, judgment_sha256=hashes, key_sha256=digest(key_path))
    return result, [first[k] for k in sorted(first)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reviews', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result, rows = score(args.reviews)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(result, ensure_ascii=False, indent=2) + '\n').encode())
    (args.reviews / 'primary-scored.jsonl').write_bytes(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows).encode())


if __name__ == '__main__':
    main()
