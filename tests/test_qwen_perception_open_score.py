import json

import pytest

from scripts.qwen_perception_open_score import score


def test_choices_follow_randomized_sources_and_keep_point_evidence_separate(tmp_path):
    key = {}
    for name, sides in [('primary', ('B', 'A')), ('replicate', ('A', 'B'))]:
        key[name], votes = {}, []
        for world, side in zip(('original', 'changed'), sides, strict=True):
            identity = f'{name}-{world}'
            other_world = 'changed' if world == 'original' else 'original'
            other_side = 'A' if side == 'B' else 'B'
            key[name][identity] = dict(arm='model', id=f'day/{world}', scene='day', category='matrix',
                                       world=world, true_side=side, **{side: world, other_side: other_world})
            vote = dict(id=identity, choice=side, basis='relationship' if world == 'original' else 'coordinate',
                        evidence='The dated reversal distinguishes the source.' if world == 'original' else 'Only the dated quote matches.',
                        supported_A=True, supported_B=True, contradicted_A=False, contradicted_B=False)
            vote[f'contradicted_{side}'] = world == 'changed'
            votes.append(vote)
        (tmp_path / f'{name}-matrix-ratings.jsonl').write_text(''.join(json.dumps(v) + '\n' for v in votes))
    (tmp_path / 'key.json').write_text(json.dumps(key))
    result, rows = score(tmp_path)
    counts = result['arms']['primary']['model']['overall']
    assert counts['pairs_both_identified'] == 1 and counts['pairs_both_identified_by_relationship'] == 0
    assert counts['identified_by_relationship'] == counts['identified_coordinate_only'] == counts['any_contradicted'] == 1
    assert result['replicate_agreement']['same_selected_source_or_abstention'] == 2
    assert {(r['world'], r['contradicted']) for r in rows} == {('original', False), ('changed', True)}
    (tmp_path / 'replicate-matrix-ratings.jsonl').write_text(json.dumps(votes[0]) + '\n')
    with pytest.raises(ValueError, match='missing 1 ratings'):
        score(tmp_path)


def test_magnitude_error_preserves_relationship_score_and_wrong_direction_does_not(tmp_path):
    keys, votes = {}, []
    for world, side in [('original', 'B'), ('changed', 'A')]:
        other = 'A' if side == 'B' else 'B'
        keys[world] = dict(arm='model', scene='week', id=world, world=world, true_side=side,
                           category='curve', **{side: world, other: 'original' if world == 'changed' else 'changed'})
        vote = dict(id=world, choice=side, basis='relationship', evidence='The two quoted maturities distinguish the curve.')
        for option in ('A', 'B'):
            vote.update({f'supported_{option}': option == side, f'relation_supported_{option}': option == side,
                         f'contradicted_{option}': True, f'quantity_error_{option}': True,
                         f'qualitative_error_{option}': option == other or world == 'changed'})
        votes.append(vote)
    (tmp_path / 'key.json').write_text(json.dumps({'primary': keys, 'replicate': {}}))
    file = tmp_path / 'primary-curve-ratings.jsonl'
    file.write_text(''.join(json.dumps(v) + '\n' for v in votes))
    result, _ = score(tmp_path)
    outcomes = result['arms']['primary']['model']['overall']
    assert outcomes['pairs_both_identified_by_relationship'] == 1
    assert outcomes['pairs_both_relationally_identified_without_qualitative_error'] == 0
    assert outcomes['supported_relation_without_qualitative_error'] == 1
    assert outcomes['identified_by_relationship_without_contradictions'] == 0
    assert outcomes['qualitative_errors'] == 1 and outcomes['quantity_errors'] == 2
    del votes[0]['qualitative_error_A']
    file.write_text(''.join(json.dumps(v) + '\n' for v in votes))
    with pytest.raises(ValueError, match='incomplete qualitative review'):
        score(tmp_path)
