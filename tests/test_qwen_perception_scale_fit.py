from collections import Counter
from copy import deepcopy
from decimal import Decimal
import json
import random

import torch

from scripts import qwen_perception_fit as fit
from scripts.qwen_perception_interface import ValueAdapter


def test_paired_schedule_and_training_only_offsets(tmp_path):
    matrix = dict(kind='matrix', values=[[0, None]], unit='kg', field='weight', dates=['d'], assets=['a', 'b'])
    bag = dict(matrix, kind='set', values=[[[2, 2, None], []]])
    rows = [matrix, bag, dict(matrix, unit='lb', values=[[99, 100]])]
    path = tmp_path / 'train.jsonl'
    path.write_text('\n'.join(json.dumps(dict(obj=obj, caption='700', evaluation={'values': [800]}))
                              for obj in rows), encoding='utf-8')
    exact, _ = fit.training_pool(path, exact=True)
    plain, _ = fit.training_pool(path)
    offsets = fit.unit_offsets(exact)
    assert offsets == {'kg': ((0, 1), (2, 2)), 'lb': ((99, 3), (100, 3))}
    counts = Counter()
    for left, right in zip(fit.schedule(plain, 192, 747), fit.schedule(exact, 192, 747), strict=True):
        step, row, original, task = left
        assert (step, row, task) == (right[0], right[1], right[3])
        obj, transform = fit.step_object(right[2], offsets, 747, step)
        assert (obj, transform) == fit.step_object(right[2], offsets, 747, step)
        counts[obj['kind'], task, transform['kind']] += 1
        if task == 'readback':
            def query(value):
                question, _, coords = fit.readback(value, random.Random(747 + step * 1000003))
                return question, coords
            assert query(original) == query(obj)
    assert len(counts) == 8 and set(counts.values()) == {24}


def test_exact_ticks_masks_bags_and_immutable_axes(tmp_path):
    path = tmp_path / 'train.jsonl'
    obj = dict(kind='set', values=[[[0, None, 0], [], ['TICK', 'NEXT']]],
               assets=['x', 'y', 'z'], dates=['d'], field='f', unit='u')
    tick = '12345678901234567890123456789.01'
    line = json.dumps(obj).replace('"TICK"', tick).replace('"NEXT"', tick[:-1] + '2')
    path.write_text(line + '\n' + json.dumps(dict(obj, kind='matrix', values=[[0, None, 0]])), encoding='utf-8')
    pool, _ = fit.training_pool(path, exact=True)
    source = pool['set'][0][1]
    before = deepcopy(source)
    # Select the scale first so the source offset cancels its integer component exactly.
    exponent = random.Random('affine/747/1').choice((-2, -1, 0, 1))
    offset = Decimal('-12345678901234567890123456789e' + str(exponent))
    result, meta = fit.step_object(source, {'u': ((offset, 2),)}, 747, 1)
    assert meta['source_row'] == 2 and Decimal(meta['offset']) == offset
    assert result['values'] == [[[float(offset), None, float(offset)], [],
                                 [float(f'0.01e{exponent}'), float(f'0.02e{exponent}')]]]
    assert source == before
    assert {k: v for k, v in result.items() if k != 'values'} == {k: v for k, v in source.items() if k != 'values'}


def test_complete_initializer_preserves_residual(tmp_path):
    literal = ValueAdapter(knots=torch.tensor([0., 1.]), table=torch.zeros(2, 2, 4096), missing=torch.zeros(2, 4096))
    parent = fit.ObjectAdapter(literal)
    with torch.no_grad():
        parent.decode.weight.fill_(0.125)
    path = tmp_path / 'adapter.pt'
    torch.save(dict(format=fit.FORMAT, base=fit.MODEL_9B, revision=fit.REVISIONS[fit.MODEL_9B],
                    adapter=parent.state_dict()), path)
    loaded = fit.initial_adapter(path, 'cpu', 'export')
    assert loaded.state_dict().keys() == parent.state_dict().keys()
    for key, tensor in loaded.state_dict().items():
        assert torch.equal(tensor, parent.state_dict()[key])
