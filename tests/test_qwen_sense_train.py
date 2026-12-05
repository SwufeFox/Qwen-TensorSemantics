import json
from itertools import product
from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch')

from scripts.qwen_sense_train import BalancedWindows, qa_loss
from scripts import qwen_axis_train, qwen_sense_train
from tensor_semantics.qwen import MODEL_ID, MODEL_9B, REVISIONS, REVISION, model_source


def test_batches_keep_all_four_answers_on_identical_axes():
    samples = [SimpleNamespace(group=f'{day}:{tag}', variant=str(i), day=day, names=('A', day), labels=labels)
               for day in ('B', 'C') for i, (tag, labels) in
               enumerate(zip(('forward', 'forward', 'reversed', 'reversed'), product((False, True), repeat=2)))]
    sampler = BalancedWindows(samples, seed=7)
    indices = sampler.batch(12)
    for offset in range(0, len(indices), 4):
        batch = [samples[i] for i in indices[offset:offset + 4]]
        assert len({s.names for s in batch}) == 1
        assert len({s.labels for s in batch}) == 4


def test_native_ce_penalizes_an_invalid_token_and_pair_loss_removes_shared_window_bias():
    labels = torch.tensor(list(product((False, True), repeat=2)) * 2)
    flat = labels.flatten()
    scores = torch.zeros(len(flat), 3)
    scores[:, 1] = torch.where(flat, 2.0, -2.0)
    ce, gap = qa_loss(scores, labels, 1, 0)
    invalid = scores.clone()
    invalid[:, 2] = 6
    assert qa_loss(invalid, labels, 1, 0)[0] > ce
    shifted = scores.clone()
    shifted[:8, 1] += 20
    shifted[8:, 1] -= 20
    torch.testing.assert_close(qa_loss(shifted, labels, 1, 0)[1], gap)


@pytest.mark.parametrize('base,revision', [(MODEL_ID, REVISION),
                                         (MODEL_9B, 'c202236235762e1c871ad0ccb60c8ee5ba337b9a')])
@pytest.mark.parametrize('axis', [False, True])
def test_checkpoint_builds_its_own_pinned_base(tmp_path, monkeypatch, base, revision, axis):
    class TinyQA(torch.nn.Module):
        false_id, true_id = 10, 11

    def build(source, device, selected_base):
        assert model_source(source, selected_base) == base
        assert REVISIONS[selected_base] == revision
        return TinyQA(), None

    module = qwen_axis_train if axis else qwen_sense_train
    monkeypatch.setattr(module, 'build_model', build)
    if axis:
        monkeypatch.setattr(module, 'AxisTensorQwen', lambda qa: qa)
    path = tmp_path / 'model.pt'
    config = {'base': base, 'revision': revision}
    state = {'format': 'qwen-axis-1' if axis else 1, 'config': config, 'weights': {}, 'answer_ids': [10, 11]}
    torch.save(state, path)
    device = torch.device('cpu')
    def load():
        return module.load_axis(None, path, device) if axis else module.checkpoint_model(None, device, path)

    assert load()[2]['config'] == config
    config['base'] = MODEL_ID if base == MODEL_9B else MODEL_9B
    torch.save(state, path)
    with pytest.raises(ValueError, match='base/revision pair'):
        load()


def test_local_snapshot_must_match_selected_size(tmp_path):
    config = {'text_config': {'hidden_size': 2560, 'num_hidden_layers': 32}}
    (tmp_path / 'config.json').write_text(json.dumps(config), encoding='utf-8')
    assert model_source(tmp_path, MODEL_ID) == str(tmp_path.resolve())
    with pytest.raises(ValueError, match='text dimensions'):
        model_source(tmp_path, MODEL_9B)
