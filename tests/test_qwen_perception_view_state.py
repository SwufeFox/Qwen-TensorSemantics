import base64
from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import qwen_perception_view_state as study


def views(*vectors):
    return dict(zip(study.WORLDS, vectors, strict=True))


def test_retrieves_nonidentical_views_and_rejects_swapped_candidates():
    q0, q1 = [3, 1, -2], [-2, 1, 4]
    p0, p1 = [2, 2, -1], [-1, 0, 2]
    hit = study.geometry(views(q0, q1, p0, p1))
    swapped = study.geometry(views(q0, q1, p1, p0))
    assert hit['cosines'][0][0] == pytest.approx(10 / np.sqrt(14 * 9))
    assert hit['cosines'][1][1] == pytest.approx(10 / np.sqrt(21 * 5))
    assert hit['strict_full_retrieval'] and hit['both_rows_correct'] and hit['both_columns_correct']
    assert hit['outcome'] == 'positive' and swapped['outcome'] == 'negative'
    assert hit['delta'] == -swapped['delta']
    assert hit['row_margins'] == [-m for m in swapped['row_margins']]
    assert not swapped['strict_full_retrieval']


def test_additive_world_and_layout_preferences_cancel_in_delta():
    # Four projections on unit vectors with dyadic cosines and separate row and column biases.
    first, second = np.eye(8)[:2]
    result = study.geometry(views(first, second, [4, 3, 2, 4, 4, 1, 1, 1], [3, 2, 4, 4, 4, 1, 1, 1]))
    assert result['cosines'] == [[.5, .375], [.375, .25]]
    assert result['delta'] == 0 and result['outcome'] == 'tie'
    assert result['row_margins'] == result['column_margins'] == [.125, -.125]
    assert result['row_ties'] == result['column_ties'] == 0
    assert not result['both_rows_correct'] and not result['both_columns_correct']


def test_positive_delta_does_not_require_strict_retrieval_and_nearest_ties_stay_tied():
    a, b = np.eye(4)[:2]
    c, d = [4, 3, 1, 4], [1, 2, 3, 4]
    rows_wrong = study.geometry(views(a, b, c, d))
    cols_wrong = study.geometry(views(c, d, a, b))
    assert rows_wrong['delta'] > 0 and cols_wrong['delta'] > 0
    assert rows_wrong['both_columns_correct'] and not rows_wrong['both_rows_correct']
    assert cols_wrong['both_rows_correct'] and not cols_wrong['both_columns_correct']
    assert not rows_wrong['strict_full_retrieval'] and not cols_wrong['strict_full_retrieval']
    tie = study.geometry(views([1, 0], [0, 1], [1, 1], [0, 1]))
    assert tie['delta'] > 0 and tie['both_rows_correct'] and tie['column_ties'] == 1
    assert not tie['both_columns_correct'] and not tie['strict_full_retrieval']
    blank = study.geometry(views(*([[1, 2]] * 4)))
    assert blank['delta'] == 0 and blank['row_ties'] == blank['column_ties'] == 2
    assert not blank['strict_full_retrieval']


def native(x, y, dtype=torch.bfloat16):
    vector = torch.zeros(study.WIDTH, dtype=dtype)
    vector[:2] = torch.tensor([x, y], dtype=dtype)
    return vector


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32, torch.float64])
def test_record_preserves_native_bits_and_dtype(dtype):
    vector = native(-1.25, -.0, dtype)
    row = study.encode_state(vector)
    raw = base64.b64decode(row['state_b64'])
    wire = {torch.bfloat16: 'a0bf0080', torch.float16: '00bd0080',
            torch.float32: '0000a0bf00000080', torch.float64: '000000000000f4bf0000000000000080'}
    assert raw.startswith(bytes.fromhex(wire[dtype])) and len(raw) == study.WIDTH * vector.element_size()
    assert sha256(raw).hexdigest() == row['state_sha256']
    result = study.decode_state(row)
    assert np.array_equal(result, vector.double().numpy()) and np.signbit(result[1])


def test_extracts_last_native_hidden_state_from_one_complete_uncached_prefill():
    prefix = torch.stack((native(4, 5), native(-2, 3)))
    suffix = [9, 6, 8]
    embedding = torch.nn.Embedding(10, study.WIDTH, dtype=torch.bfloat16)
    with torch.no_grad():
        embedding.weight.copy_(torch.arange(10)[:, None])
    expected = torch.cat((prefix, embedding(torch.tensor(suffix))))

    def backbone(*, inputs_embeds, use_cache):
        assert use_cache is False and torch.equal(inputs_embeds, expected[None])
        # The last embedding alone cannot reproduce the representation of the complete prefix.
        return SimpleNamespace(last_hidden_state=inputs_embeds.cumsum(dim=1))

    lm = SimpleNamespace(model=backbone, get_input_embeddings=lambda: embedding)
    encoded = study.final_prompt_state(lm, prefix, suffix)
    np.testing.assert_array_equal(study.decode_state(encoded), expected.sum(0).detach().double().numpy())


def lines(path, rows):
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')


@pytest.fixture
def archive(tmp_path):
    obj_path, config_path, raw_path = (tmp_path / n for n in (study.OBJECTS, study.CONDITIONS, study.STATES))
    source = [dict(scene='A', world=w, obj={'values': [[i]]}) for i, w in enumerate(study.WORLDS)]
    lines(obj_path, source)
    cond = {'arm': 'text'}
    study.write_json(config_path, {'text': cond})
    base = dict(model=study.MODEL_9B, revision=study.REVISIONS[study.MODEL_9B], loader_commit=None)
    prompt = dict(query=study.QUERY, before='pre', after='post', suffix=study.QUERY + 'post', suffix_token_ids=[1, 2])
    identity = dict(model='text', configuration=cond, base_sha256=study.json_hash(base),
                    prompt_sha256=study.json_hash(prompt), numeric_sha256=None, language_sha256=None)
    model_id = study.json_hash(identity)
    vectors = [native(3, 1), native(-1, 4), native(2, 1), native(0, 1)]
    states = [dict(model='text', scene='A', world=o['world'], identity_sha256=model_id, object_sha256=study.json_hash(o['obj']),
                   object_positions=5, suffix_positions=2, input_positions=7, state_position=6, **study.encode_state(v))
              for o, v in zip(source, vectors, strict=True)]
    lines(raw_path, states)
    summary = dict(objects_sha256=study.digest(obj_path), configuration_sha256=study.digest(config_path),
                   states_sha256=study.digest(raw_path), base=base, prompt=prompt,
                   arms={'text': dict(rows=4, identity=identity, identity_sha256=model_id)})
    study.write_json(tmp_path / study.SUMMARY, summary)
    return tmp_path, states, summary


def test_score_cli_reproduces_geometry_from_portable_files(archive):
    directory, _, _ = archive
    out = directory / 'scores.json'
    study.main(['score', '--directory', str(directory), '--out', str(out)])
    score = json.loads(out.read_text(encoding='utf-8'))
    assert score['arms']['text'] == dict(scenes=1, positive=1, ties=0, negative=0, both_rows_correct=1, both_columns_correct=1,
                                         strict_full_retrieval=1, row_ties=0, column_ties=0, mean_delta=score['per_scene'][0]['delta'])
    assert score['queries'] == ['original', 'changed'] and score['candidates'] == ['permuted', 'changed_permuted']
    assert score['per_scene'][0]['cosines'][0][0] == pytest.approx(7 / np.sqrt(50))


@pytest.mark.parametrize('change', ['missing', 'duplicate', 'object', 'model', 'identity', 'position', 'dimension', 'bits', 'zero', 'nan'])
def test_score_rejects_invalid_state_even_with_new_file_digest(archive, change):
    directory, states, summary = archive
    row = states[-1]
    if change == 'missing':
        states.pop()
    elif change == 'duplicate':
        states.append(states[0])
    elif change == 'object':
        row['object_sha256'] = states[0]['object_sha256']
    elif change == 'model':
        row['model'] = 'other'
    elif change == 'identity':
        row['identity_sha256'] = '0' * 64
    elif change == 'position':
        row['state_position'] -= 1
    elif change == 'dimension':
        row['dimensions'] -= 1
    elif change == 'bits':
        row['state_b64'] = states[0]['state_b64']
    else:
        raw = bytearray(2 * study.WIDTH)
        if change == 'nan':
            raw[:2] = bytes.fromhex('c07f')
        row.update(state_sha256=sha256(raw).hexdigest(), state_b64=base64.b64encode(raw).decode('ascii'))
    path = directory / study.STATES
    lines(path, states)
    summary['states_sha256'] = study.digest(path)
    study.write_json(directory / study.SUMMARY, summary)
    with pytest.raises(ValueError):
        study.score(directory)


@pytest.mark.parametrize('name', [study.OBJECTS, study.CONDITIONS, study.STATES])
def test_score_verifies_exact_input_and_output_bytes(archive, name):
    directory, _, _ = archive
    with (directory / name).open('ab') as stream:
        stream.write(b' ')
    with pytest.raises(ValueError, match='SHA-256'):
        study.score(directory)


@pytest.mark.parametrize('bad_worlds', [study.WORLDS[:-1], (*study.WORLDS, 'original')])
def test_rejects_incomplete_or_duplicate_source_worlds(tmp_path, bad_worlds):
    path = tmp_path / study.OBJECTS
    lines(path, [dict(scene='A', world=w, obj={}) for w in bad_worlds])
    with pytest.raises(ValueError):
        study.object_views(path)
