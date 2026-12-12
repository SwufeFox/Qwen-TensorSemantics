import pytest

from scripts.qwen_perception_logic import examples, execute, measurements


def test_logic_keeps_bag_multiplicity_missing_zero_and_reverses_every_true_statement():
    before = dict(kind='set', axes=[dict(name='station', type='nominal', labels=['A', 'B', 'Empty']),
                                    dict(name='date', type='temporal', labels=['x', 'y'])],
                  values=[[[8, 4, 4], [None, 3]], [[0, 1, None], [2]], [[], [None]]])
    after = dict(before, values=[before['values'][1], before['values'][0], before['values'][2]])
    a, b = measurements(before), measurements(after)
    assert a == {('A', ''): [8, 4, 4, 3], ('B', ''): [0, 1, 2]}
    targets = list(examples(dict(id='bags', original=before, changed=after)))
    assert {t['id'].split('/')[1] for t in targets} == {'maximum', 'minimum', 'median', 'range'}
    for row in targets:
        for key in ('logic', 'verbal'):
            actual = [execute(row[key], view, verbal=key == 'verbal') for view in [a, b]]
            assert actual == ([True, False] if row['world'] == 'original' else [False, True])
    with pytest.raises(ValueError, match='no reversible'):
        list(examples(dict(id='same', original=before, changed=before)))


def test_explicit_field_keys_and_unobserved_operand_are_distinct_from_a_false_claim():
    panel = dict(kind='matrix', axes=[dict(name='industry', type='nominal', labels=['A']),
                                      dict(name='(date, field)', type='ordinal',
                                           labels=['["one","G"]', '["one","F"]', '["two","F"]', '["two","G"]'])],
                 values=[[5, 1, 2, 9]])
    series = measurements(panel)
    assert series == {('A', 'G'): [5, 9], ('A', 'F'): [1, 2]}
    assert execute('["greater", ["median", "A", "F"], ["median", "A", "G"]]', series) is False
    assert execute('The median of the observed values for A in field G exceeded the median for A in field F.',
                   series, verbal=True) is True
    for malformed in ['["greater", ["maximum", "A", "F"], ["maximum", "A", "X"]]',
                      '["greater", ["minimum", "A", "F"], ["median", "A", "G"]]', 'not a program']:
        assert execute(malformed, series) is None
