from itertools import product
from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch')

from scripts.qwen_sense_train import BalancedWindows, qa_loss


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
