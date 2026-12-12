from copy import deepcopy

import pytest

from scripts.qwen_perception_digit_control import digit_control
from scripts.qwen_perception_interface import financial_fields


def test_same_shape_scalars_keep_sign_zero_and_precision_at_each_position():
    obj = dict(kind='matrix', field='returns', values=[[1.23, -8.75, 0, 0.9, None, -1.25, 0.51, 2]])
    changed, _ = digit_control('day', obj)
    assert changed['values'] == [[0.51, -1.25, 0, 0.9, None, -8.75, 1.23, 2]]
    with pytest.raises(ValueError, match='no distinct reassignment'):
        digit_control('same', dict(obj, values=[[0, 1, 1, None, -1, 1.1]]))


def test_bag_exchange_preserves_visible_multisets_and_inactive_storage_in_each_field():
    field = dict(name='estimates', definition='Observed', kind='set', unit='USD',
                 values=[[[3.1, 777, -1.0, 3.1, 998], [888, 4.9, 4.9, -5, 999], [], [None]]],
                 mask=[[[True, False, True, True, True], [False, True, True, True, True], [], [False]]],
                 lengths=[[4, 4, 0, 1]])
    second = dict(name='high', definition='High', kind='matrix', unit='USD',
                  values=[[1.6, 2.8, 10, 999]], mask=[[True, True, True, False]])
    obj = dict(dates=['2026-01-01'], assets=['A', 'B', 'C', 'D'], fields=[field, second])
    before = deepcopy(obj)
    changed, _ = digit_control('weekly', obj)
    assert obj == before
    a, b = [view for _, view in financial_fields(changed)]
    assert a['values'] == [[[4.9, None, 4.9, -5], [None, 3.1, -1.0, 3.1], [], [None]]]
    assert b['values'] == [[2.8, 1.6, 10, None]]
    assert changed['fields'][0]['values'][0][0] == [4.9, 777, 4.9, -5, 998]
    assert changed['fields'][0]['values'][0][1] == [888, 3.1, -1.0, 3.1, 999]
    assert changed['fields'][1]['values'][0][-1] == 999
