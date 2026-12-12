import json

import pytest

from scripts.qwen_perception_series import series_view


def test_reverse_transpose_preserves_complete_unordered_members_and_empty_cells():
    obj = dict(kind='set', axes=[dict(name='period', type='temporal', labels=['d', 'e']),
                                 dict(name='group', type='nominal', labels=['X', 'Y', 'Z'])],
               field='amounts', unit='USD', values=[[[1, None, 1], [], [0]], [[None], [3], [2]]])
    viewed = series_view(obj)
    assert viewed['values'] == [[[1, None, 1], [None]], [[], [3]], [[0], [2]]]
    assert series_view(viewed) == obj


def test_named_fields_unroll_dates_without_exposing_hidden_storage_or_interchanging_units():
    wet = dict(name='Rain', kind='matrix', definition='Rainfall', unit='mm',
               values=[[3, 14], [5, 8]], mask=[[True, True], [False, True]])
    dry = dict(wet, name='Dew', definition='Condensation', values=[[7, 2], [4, 0]])
    src = dict(dates=['t1', 't2'], assets=['S', 'N'], axes=['date', 'place'], fields=[wet, dry])
    view = series_view(src, asset_name='place')
    assert view['axes'][0] == {'name': 'place', 'type': 'nominal', 'labels': ['S', 'N']}
    assert list(map(json.loads, view['axes'][1]['labels'])) == [
        ['t1', 'Rain'], ['t1', 'Dew'], ['t2', 'Rain'], ['t2', 'Dew']]
    assert view['values'] == [[3, 7, None, None], [14, 2, 8, 0]]
    assert 'Rainfall' in view['field'] and 'Condensation' in view['field']
    with pytest.raises(ValueError, match='same-unit'):
        series_view(dict(src, fields=[wet, dict(dry, unit='cm')]))
    with pytest.raises(ValueError, match='labeled axes'):
        series_view(dict(src, assets=['S']))


def test_native_vector_follows_mask_and_active_lengths_without_turning_members_into_an_axis():
    estimates = dict(name='f', kind='set', definition='Forecasts', unit='USD',
                     lengths=[[4], [0], [1]], values=[[[0, 5, 5, 92, 99]], [[8]], [[77]]],
                     mask=[[[True, True, True, False, False]], [[False]], [[False]]])
    obj = dict(dates=['d1', 'd2', 'd3'], assets=['a'], axes=['day', 'asset'], fields=[estimates])
    panel = series_view(obj)
    assert panel['kind'] == 'set'
    assert panel['values'] == [[[0, 5, 5, None], [], [None]]]
    assert [json.loads(label) for label in panel['axes'][1]['labels']] == [
        ['d1', 'f'], ['d2', 'f'], ['d3', 'f']]
    scalar = dict(name='g', kind='matrix', definition='Close', unit='USD',
                  values=[[3], [2], [1]], mask=[[True], [True], [True]])
    with pytest.raises(ValueError, match='one kind'):
        series_view(dict(obj, fields=[estimates, scalar]))
