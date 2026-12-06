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
