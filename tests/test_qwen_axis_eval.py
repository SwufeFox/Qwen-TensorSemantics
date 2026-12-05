import json
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from scripts.qwen_axis_eval import score_axis


class ToyAxis(torch.nn.Module):
    true_id = 1
    false_id = 2

    def __init__(self, *, wrong_route=False, invalid=False, reverse_corr=False):
        super().__init__()
        self.wrong_route = wrong_route
        self.invalid = invalid
        self.reverse_corr = reverse_corr
        self.blank_calls = self.pointer_calls = self.answer_calls = 0

    def pointer_logits(self, schemas, questions):
        self.pointer_calls += 1
        scores = torch.zeros(len(schemas), 2, 4)
        for i, (schema, question) in enumerate(zip(schemas, questions)):
            field, _, anchor = question.split()
            routes = [schema.index('C' if self.wrong_route else field), schema.index('C') if anchor == 'C' else 3]
            if self.reverse_corr and anchor == 'C':
                routes.reverse()
            for role, index in enumerate(routes):
                scores[i, role, index] = 1
        return scores

    def choose(self, scores):
        indices = scores.argmax(dim=-1)
        return torch.where(indices == 3, -1, indices)

    def answer_logits(self, values, schemas, questions, routes, *, blank=False):
        self.answer_calls += 1
        self.blank_calls += blank
        scores = torch.zeros(len(values), 4)
        for i, question in enumerate(questions):
            route = routes[i, 0]
            if self.reverse_corr and question.endswith(' C'):
                route = routes[i, 1]
            sign = values[i, 0, route] * (-1 if ' down ' in question else 1)
            scores[i, self.true_id] = 3 + (0 if blank else sign)
            scores[i, self.false_id] = 3 - (0 if blank else sign)
            if self.invalid and sign > 0:
                scores[i, 3] = 12
        return scores


def cube(task='trend'):
    rows = []
    values = np.tile(np.array([1, -1, 0], dtype=np.float32), (60, 1))
    for option, inverse, swapped in product(range(2), repeat=3):
        schema = ('B', 'A', 'C') if swapped else ('A', 'B', 'C')
        field = ('A', 'B')[option]
        anchor = 'C' if task == 'correlation' else '-'
        rows.append(SimpleNamespace(group=task + '-group', day='2025-01-01', task=task, assets=schema,
                                    values=values, option=option, inverse=inverse, swapped=swapped,
                                    question=f"{field} {'down' if inverse else 'up'} {anchor}",
                                    fields=(field, 'C') if task == 'correlation' else (field,),
                                    gold=not (option ^ inverse ^ swapped)))
    return rows


def test_native_controls_and_audit(tmp_path):
    model = ToyAxis(reverse_corr=True)
    path = tmp_path / 'audit.jsonl'
    result = score_axis(model, [cube(), cube('correlation')], device='cpu', batch_size=3, output_path=path)
    assert model.training
    for metrics in result['tasks'].values():
        assert metrics['route_accuracy'] == metrics['accuracy'] == 1
        assert metrics['all_eight']['correct'] == 1
        assert metrics['blank_swapped']['correct'] == 0
        assert metrics['blank_accuracy'] == .5
        assert metrics['permutation_stability'] == {'correct': 8, 'eligible': 8, 'accuracy': 1}
        for dimension in ('option', 'inverse', 'swapped'):
            assert metrics['pairs'][dimension]['correct'] == metrics['pairs'][dimension]['eligible'] == 4
    assert result['tasks']['correlation']['ordered_route_accuracy'] == 0
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(records) == 16
    assert records[0]['selected_indices'] == records[0]['gold_indices'] == [0, -1]
    assert records[0]['margin'] == 2
    assert records[0]['permutation']['selected_indices'] == [2, -1]


def test_invalid_missing_and_no_control_passes():
    model = ToyAxis(invalid=True)
    group = cube()[:-1]
    metrics = score_axis(model, [group], batch_size=8, device='cpu', controls=False)['tasks']['trend']
    assert model.answer_calls == model.pointer_calls == 1
    assert model.blank_calls == 0
    assert 'blank_accuracy' not in metrics
    assert metrics['invalid'] == 4 and metrics['accuracy'] == 3 / 7
    assert metrics['all_eight']['missing'] == 1
    assert metrics['all_eight']['accuracy'] is None
    for pairs in metrics['pairs'].values():
        assert (pairs['missing'], pairs['eligible'], pairs['correct']) == (1, 3, 0)


def test_answers_use_predicted_routes():
    model = ToyAxis(wrong_route=True)
    result = score_axis(model, [cube()], device='cpu', batch_size=4, controls=False)['tasks']['trend']
    assert result['route_accuracy'] == 0
    assert result['accuracy'] == .5


def test_duplicate_and_nonopposite_corners():
    group = cube()
    group[1].gold = group[0].gold
    group.append(group[-1])
    report = score_axis(ToyAxis(), [group], batch_size=4, device='cpu', controls=False)
    pairs = report['tasks']['trend']['pairs']['swapped']
    assert (pairs['eligible'], pairs['duplicate'], pairs['non_opposite']) == (2, 1, 1)


def test_failed_evaluation_preserves_audit_and_mode(tmp_path):
    path = tmp_path / 'audit.jsonl'
    path.write_text('previous\n')
    group = cube()
    group[1].question = 'unknown up -'
    model = ToyAxis()
    with pytest.raises(ValueError):
        score_axis(model, [group], batch_size=1, device='cpu', output_path=path)
    assert model.training and path.read_text() == 'previous\n'
    assert list(tmp_path.iterdir()) == [path]
