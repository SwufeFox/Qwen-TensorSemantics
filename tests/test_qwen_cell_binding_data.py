from datetime import date
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import pytest

np = pytest.importorskip('numpy')

from scripts.qwen_cell_binding_data import _comparison, binding_scenes


PANEL = Path(__file__).resolve().parents[1] / 'records/qwen-evidence/generic-modality/seed741'


@pytest.fixture(scope='module')
def scenes():
    return binding_scenes(PANEL)


@pytest.fixture(scope='module')
def archive():
    metadata = json.loads((PANEL / 'panel.json').read_text(encoding='utf-8'))
    with np.load(PANEL / 'panel.npz', allow_pickle=False) as data:
        return metadata, data['values'], data['observed']


def _write_archive(directory, metadata, values, observed):
    path = directory / 'panel.npz'
    np.savez_compressed(path, values=values, observed=observed)
    metadata = dict(metadata, values_sha256=sha256(path.read_bytes()).hexdigest())
    (directory / 'panel.json').write_text(json.dumps(metadata), encoding='utf-8')


def test_source_windows_and_numeric_interventions(scenes, archive):
    metadata, values, observed = archive
    levels = [(i, group) for i, group in enumerate(metadata['groups']) if group['task'] == 'level']
    assert len(scenes) == 8
    assert len({d for scene in scenes for d in scene.dates}) == 8 * 60
    for ordinal, (scene, (index, group)) in enumerate(zip(scenes, levels[4:], strict=True)):
        assert scene.day == group['day']
        assert scene.dates == tuple(map(date.fromisoformat, group['dates']))
        assert scene.assets == tuple(group['assets'])
        source = values[index, 0]
        a, b = scene.targets['compare']
        ref = scene.targets['anchor']
        u, v = scene.targets['missing']
        assert len({a, b, ref, u, v}) == 5
        axis = ordinal % 2
        assert a[axis] == b[axis] == ref[axis] and u[axis] == v[axis]
        operands = [a, b, ref]
        assert all(observed[index, 0][p] for p in operands)
        cents = [int(round(source[p] * 100)) for p in operands]
        lo, hi = sorted(cents[:2])
        assert lo + 20 <= cents[2] <= hi - 20
        assert lo > 50 or hi < 50
        assert lo > 0 or hi < 0
        assert scene.comparison_sign == ('positive' if lo > 0 else 'negative')
        assert scene.comparison_sign == ('positive' if ordinal % 4 in (0, 3) else 'negative')
        first, second = scene.values
        for matrix in scene.values:
            assert matrix.shape == (60, 30) and matrix.dtype.kind == 'f'
            assert not matrix.flags.writeable
            assert (matrix[u] == 0 and np.isnan(matrix[v])) or (matrix[v] == 0 and np.isnan(matrix[u]))
        assert all(first[p] == source[p] for p in operands)
        assert second[ref] == source[ref]
        assert observed[index, 0][u] and observed[index, 0][v]
        modified = ~np.isclose(first, source, rtol=0, atol=0, equal_nan=True)
        assert modified[u] and modified[v]
        assert np.all(np.isfinite(source[modified]) & (source[modified] != 0))
        assert sum(first[modified] == 0) == 5 and sum(np.isnan(first[modified])) == 5
        assert modified.sum() == 10
        expected = first.copy()
        expected[a], expected[b] = first[b], first[a]
        expected[u], expected[v] = first[v], first[u]
        np.testing.assert_equal(second, expected)
        np.testing.assert_equal(np.sort(first, axis=None), np.sort(second, axis=None))


def test_questions_tags_and_counterfactual_gold(scenes):
    for scene in scenes:
        assert set(scene.questions) == set(scene.gold) == {'address', 'missing', 'compare'}
        candidates, missing, anchor = (scene.targets[key] for key in ('compare', 'missing', 'anchor'))
        for marks in scene.marks:
            assert marks.shape == (60, 30) and marks.dtype == np.uint8 and not marks.flags.writeable
            assert set(np.unique(marks)) == {0, 1}
            assert marks[candidates[0]] != marks[candidates[1]]
        np.testing.assert_array_equal(scene.marks[1], 1 - scene.marks[0])
        for task, pair in (('address', candidates), ('compare', candidates), ('missing', missing)):
            for q, (question, (row, col)) in enumerate(zip(scene.questions[task], pair, strict=True)):
                point = f'{scene.assets[col]} on {scene.dates[row].isoformat()}'
                reference = f'{scene.assets[anchor[1]]} on {scene.dates[anchor[0]].isoformat()}'
                if task == 'compare':
                    assert question == f'Is the return for {point} greater than the return for {reference}?'
                elif task == 'address':
                    assert question == f'Is the marker for {point} B?'
                else:
                    assert question == f'Is the return for {point} missing?'
                for variant in range(2):
                    matrix = scene.values[0 if task == 'address' else variant]
                    marker = scene.marks[variant if task == 'address' else 0]
                    expected = {'address': marker[row, col] == 1, 'missing': np.isnan(matrix[row, col]),
                                'compare': matrix[row, col] > matrix[anchor]}[task]
                    assert scene.gold[task][variant][q] is bool(expected)
            gold = np.asarray(scene.gold[task])
            np.testing.assert_array_equal(gold.sum(axis=0), [1, 1])
            np.testing.assert_array_equal(gold.sum(axis=1), [1, 1])


def test_reproducibility_and_independent_orientations(scenes):
    for scene, again in zip(scenes, binding_scenes(PANEL, seed=741), strict=True):
        assert (scene.day, scene.targets, scene.questions, scene.gold) == (
            again.day, again.targets, again.questions, again.gold)
        np.testing.assert_equal(scene.values, again.values)
        np.testing.assert_equal(scene.marks, again.marks)
    other = binding_scenes(PANEL, seed=742)
    assert all(not np.array_equal(s.marks[0], t.marks[0]) for s, t in zip(scenes, other, strict=True))
    assert {s.gold['compare'][0][0] for s in (*scenes, *other)} == {False, True}
    assert {s.gold['missing'][0][0] for s in (*scenes, *other)} == {False, True}
    assert len({(s.gold['address'][0][0], s.gold['compare'][0][0]) for s in (*scenes, *other)}) == 4


def test_tags_do_not_follow_values_or_question_cells(scenes, archive, tmp_path):
    metadata, values, observed = archive
    _write_archive(tmp_path, metadata, values[..., ::-1], observed[..., ::-1])
    relocated = binding_scenes(tmp_path)
    assert any(a.targets['compare'] != b.targets['compare'] for a, b in zip(scenes, relocated, strict=True))
    for original, changed in zip(scenes, relocated, strict=True):
        np.testing.assert_equal(original.marks, changed.marks)


def test_comparison_exact_gap_ties_and_threshold():
    # The only qualifying trio consists of 0.04, 0.24, 0.44. Crossing or touching 0.50 is excluded.
    raw = np.array([[0.04, 0.24, 0.24, 0.44, 0.50, 0.70, np.nan, -0.60, 0.0]])
    marks = np.array([[0, 1, 0, 1, 0, 1, 1, 0, 0]], dtype=np.uint8)
    low, high, anchor = _comparison(raw, marks, True, True, 0, Random(10))
    assert (raw[low], raw[anchor], raw[high]) == (0.04, 0.24, 0.44)
    with pytest.raises(ValueError, match='no aligned'):
        _comparison(raw, np.zeros_like(marks), True, True, 0, Random(10))


def test_corrupt_archives_are_rejected(archive, tmp_path):
    metadata, values, observed = archive
    (tmp_path / 'panel.json').write_text(json.dumps(metadata), encoding='utf-8')
    (tmp_path / 'panel.npz').write_bytes(b'changed archive')
    with pytest.raises(ValueError, match='SHA-256'):
        binding_scenes(tmp_path)
    corrupt = observed.copy()
    corrupt[0, 0, 0, 0] = ~corrupt[0, 0, 0, 0]
    _write_archive(tmp_path, metadata, values, corrupt)
    with pytest.raises(ValueError, match='observed mask'):
        binding_scenes(tmp_path)
    _write_archive(tmp_path, metadata, values[:, :, :-1], observed[:, :, :-1])
    with pytest.raises(ValueError, match='60x30'):
        binding_scenes(tmp_path)
    bad_axes = dict(metadata, groups=list(metadata['groups']))
    group = metadata['groups'][0]
    bad_axes['groups'][0] = dict(group, assets=[group['assets'][0]] * 30)
    _write_archive(tmp_path, bad_axes, values, observed)
    with pytest.raises(ValueError, match='axes'):
        binding_scenes(tmp_path)
