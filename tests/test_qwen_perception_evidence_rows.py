from scripts.qwen_perception_evidence_rows import check_rows


def test_values_do_not_prove_correct_field_or_date():
    obj = dict(kind='matrix', assets=['["1992-01-02","F"]', '["1992-01-02","G"]',
                                     '["1992-01-03","F"]', '["1992-01-03","G"]'],
               dates=['Food', 'Oil'], values=[[2, 1.12, 3, 0], [9, None, 7, None]])
    key = dict(layout='two-fields', subjects=['Food', 'Oil'], field='G')
    text = ('Conclusion: Oil has no data.\nEvidence for field G, 1992-01-02, 1992-01-03: '
            'Oil = null | null; Food = 1.120 | 0.')
    good = check_rows(text, obj, key)
    assert good['order'] == 'conclusion' and good['exact_coordinates_and_values']
    for wrong in (text.replace('field G', 'field F'), text.replace('01-03', '02-03')):
        result = check_rows(wrong, obj, key)
        assert result['both_values'] and not result['exact_coordinates_and_values']
    assert not check_rows(text.replace('null', '0'), obj, key)['both_values']
    assert not check_rows(text, obj, dict(key, field=None))['all_parsed']


def test_unordered_members_keep_multiplicity_and_week():
    obj = dict(kind='set', dates=['Gas', 'Util'], assets=['1993-01-08', '1993-01-15'],
               values=[[[1.2, -1, 1.2], [0]], [[None], [3, 2]]])
    key = dict(layout='unordered', subjects=['Gas', 'Util'], field=None)
    text = ('Evidence for 1993-01-08 and 1993-01-15: Gas = [1.2,1.2,-1] | [0]; '
            'Util = [null] | [2,3].\nConclusion: A comparison.')
    good = check_rows(text, obj, key)
    assert good['order'] == 'evidence' and good['matching_slots'] == 7
    assert good['exact_coordinates_and_values']
    for wrong in (text.replace('1.2,1.2', '1.2'), text.replace('[null] | [2,3]', '[2,3] | [null]'),
                  text.replace('Gas =', 'Bio-Gas ='), text.replace('[0]', '[false]')):
        assert not check_rows(wrong, obj, key)['both_values']


def test_conclusion_cannot_supply_an_omitted_or_duplicated_row():
    obj = dict(kind='matrix', dates=['Coal', 'Oil'], assets=['1992-01-01'], values=[[3], [1]])
    key = dict(layout='daily', subjects=['Coal', 'Oil'], field=None)
    text = 'Evidence for 1992-01-01: Coal = 3.\nConclusion: Oil = 1.'
    assert not check_rows(text, obj, key)['all_parsed']
    repeated = 'Evidence for 1992-01-01: Coal = 3; Oil = 1; Oil = 5.'
    assert not check_rows(repeated, obj, key)['both_values']
