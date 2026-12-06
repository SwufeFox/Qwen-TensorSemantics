from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import permutations
import math
import struct
import sys

import pytest

from scripts.qwen_perception_frame import field_frame


def matrix(*values):
    return {'kind': 'matrix', 'values': [list(values)]}


def check_slot(frame, value):
    z, correction = frame.encode(value)
    origin, scale, quantum = map(Fraction, (frame.origin, frame.scale, frame.quantum))
    source = Fraction(str(value))
    assert abs((source - origin) / scale) < Fraction(11, 2)
    assert abs(z) <= 5.5
    assert struct.unpack('!f', struct.pack('!f', z))[0] == z
    recovered = round((origin + scale * Fraction(z)) / quantum) * quantum
    assert correction == (None if recovered == source else str(value))
    return z, correction


@pytest.mark.parametrize('kind', ['matrix', 'set'])
def test_frame_ignores_row_column_member_order_and_axes(kind):
    cells = [[-90, None, 3.125], [2, 19, 910], [200, 1, -0.25]]
    if kind == 'set':
        cells = [[[x, 0.1, x] for x in row] for row in cells]
        cells[1][0] = []
    original = field_frame({'kind': kind, 'values': cells, 'dates': ['a', 'b', 'c']})
    for rows in permutations(range(3)):
        for columns in permutations(range(3)):
            values = [[cells[r][c] for c in columns] for r in rows]
            if kind == 'set':
                values = [[bag[1:] + bag[:1] for bag in row] for row in values]
            rearranged = field_frame({'kind': kind, 'values': values, 'axes': [
                {'name': name, 'type': 'nominal', 'labels': ['a', 'b', 'c']}
                for name in ('species', 'site')]})
            assert rearranged == original
            for row in values:
                for cell in row:
                    for x in (cell,) if kind == 'matrix' else cell:
                        if x is not None:
                            assert check_slot(rearranged, x) == original.encode(x)


@pytest.mark.parametrize(('obj', 'origin', 'scale', 'quantum'), [
    (matrix(), '0', '1', '1'),
    (matrix(None), '0', '1', '1'),
    ({'kind': 'set', 'values': [[[], [None]]]}, '0', '1', '1'),
    (matrix(-0.0, 0, 0.0), '0', '1', '0.1'),
    (matrix(2, 2.0, None), '2', '1', '0.1'),
    (matrix(-4, -1), '-2', '1', '1'),
    (matrix(2, 5), '4', '1', '1'),
    (matrix(2**53, 2**53 + 1), str(2**53), '1', '1'),
    (matrix(-1e-130, -3e-130), '-2e-130', '1e-130', '1e-130'),
    (matrix(1e130, 3e130), '2e130', '1e130', '1e130'),
    (matrix(5e-324, 5e-324), '5e-324', '1', '1e-324'),
])
def test_exact_field_metadata(obj, origin, scale, quantum):
    frame = field_frame(obj)
    assert (frame.origin, frame.scale, frame.quantum) == (origin, scale, quantum)
    if obj['kind'] == 'matrix':
        for value in obj['values'][0]:
            if value is not None:
                assert check_slot(frame, value)[1] is None


def test_mixed_precision_collision_uses_public_field_quantum():
    precise = struct.unpack('!f', struct.pack('!f', 0.1))[0]
    frame = field_frame(matrix(-1, 1, 0.1, precise))
    assert frame.quantum == '1e-17'
    assert check_slot(frame, precise) == (precise, None)
    assert check_slot(frame, 0.1) == (precise, '0.1')
    assert check_slot(field_frame(matrix(-1, 1, 0.1)), 0.1) == (precise, None)


def test_extreme_span_and_underflow_are_decimal_context_independent():
    maximum = sys.float_info.max
    values = [-maximum, maximum, 5e-324, 0, -7, 1.2345678901234567]
    with localcontext() as context:
        context.prec = 2
        frame = field_frame(matrix(*values))
        assert (frame.origin, frame.scale, frame.quantum) == ('0', '1e308', '1e-324')
        for x in values:
            check_slot(frame, x)
        assert frame.encode(5e-324) == (0.0, '5e-324')
        assert frame.encode(0) == (0.0, None)


def test_rounding_directly_to_binary32_including_near_midpoints():
    scale = 10**30
    halfway = scale + scale // 2**24
    frame = field_frame(matrix(-scale, halfway, halfway + 1))
    assert check_slot(frame, halfway)[0] == 1.0
    assert check_slot(frame, halfway + 1)[0] == 1 + 2**-23
    frame = field_frame(matrix(-1, 1, 1e-45))
    assert check_slot(frame, 1e-45)[0] == math.ldexp(1, -149)


@pytest.mark.parametrize('sign', [-1, 1])
def test_half_quantum_inverse_ties_select_even_source(sign):
    even, odd = sign * 100195312, sign * 100195313
    frame = field_frame(matrix(-100000000, 100000000, even, odd))
    assert check_slot(frame, even) == (sign * 513 / 512, None)
    assert check_slot(frame, odd) == (sign * 513 / 512, str(odd))


def test_binary32_bound_can_be_attained():
    frame = field_frame(matrix(-4.49999999, 5.49999999))
    assert check_slot(frame, 5.49999999)[0] == 5.5


@pytest.mark.parametrize('invalid', [True, False, float('inf'), -float('inf'), float('nan'), '1'])
def test_rejects_invalid_scalars(invalid):
    with pytest.raises(ValueError):
        field_frame({'kind': 'set', 'values': [[[None, invalid]]]})
    with pytest.raises(ValueError):
        field_frame(matrix(1)).encode(invalid)
