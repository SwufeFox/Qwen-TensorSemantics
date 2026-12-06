"""A field-wide decimal origin and power-of-ten scale for binary32 value slots."""

from dataclasses import dataclass
from decimal import Decimal
import math


def _parts(value):
    if type(value) is int:
        return value, 0
    if type(value) is not float or not math.isfinite(value):
        raise ValueError('expected a finite JSON number')
    mantissa, _, exponent = str(value).partition('e')
    whole, _, fraction = mantissa.partition('.')
    return int(whole + fraction), int(exponent or 0) - len(fraction)


def _text(coefficient, exponent):
    if not coefficient:
        return '0'
    digits = str(Decimal(abs(coefficient)))
    adjusted = len(digits) - 1 + exponent
    digits = digits.rstrip('0')
    if -6 <= adjusted <= 15:
        point = adjusted + 1
        if point <= 0:
            body = '0.' + '0' * -point + digits
        elif point < len(digits):
            body = digits[:point] + '.' + digits[point:]
        else:
            body = digits.ljust(point, '0')
    else:
        body = digits[0] + ('.' + digits[1:] if len(digits) > 1 else '') + f'e{adjusted}'
    return ('-' if coefficient < 0 else '') + body


def _nearest(numerator, denominator):
    """Round a signed ratio to the nearest integer, breaking ties to even."""
    q, r = divmod(numerator, denominator)
    twice = 2 * r
    return q + (twice > denominator or (twice == denominator and q % 2 == 1))


def _binary32(numerator, denominator):
    if not numerator:
        return 0.0
    magnitude = abs(numerator)
    exponent = magnitude.bit_length() - denominator.bit_length()
    if magnitude << max(0, -exponent) < denominator << max(0, exponent):
        exponent -= 1
    # Binary32 has 24 significant bits and a smallest subnormal of 2**-149.
    unit = max(-149, exponent - 23)
    significand = _nearest(magnitude << max(0, -unit), denominator << max(0, unit))
    z = math.ldexp(significand, unit)
    return -z if numerator < 0 else z


@dataclass(frozen=True)
class _FieldFrame:
    _origin_coefficient: int
    _origin_exponent: int
    _scale_exponent: int
    _quantum_exponent: int

    @property
    def origin(self) -> str:
        return _text(self._origin_coefficient, self._origin_exponent)

    @property
    def scale(self) -> str:
        return _text(1, self._scale_exponent)

    @property
    def quantum(self) -> str:
        return _text(1, self._quantum_exponent)

    def encode(self, value) -> tuple[float, str | None]:
        """Decode uncorrected slots by rounding (origin + scale*z)/quantum
        to the nearest integer (ties to even), then multiplying by quantum.
        """
        coefficient, exponent = _parts(value)
        common = min(self._quantum_exponent, self._origin_exponent, self._scale_exponent, exponent)
        source = coefficient * 10 ** (exponent - common)
        quantum = 10 ** (self._quantum_exponent - common)
        origin = self._origin_coefficient * 10 ** (self._origin_exponent - common)
        scale = 10 ** (self._scale_exponent - common)
        z = _binary32(source - origin, scale)
        n, d = z.as_integer_ratio()
        recovered = _nearest(origin * d + scale * n, quantum * d) * quantum
        if recovered == source:
            return z, None
        return z, str(Decimal(value)) if type(value) is int else str(value)


def field_frame(obj):
    """Fit all observed members. Exact in-field |z| < 5.5, binary32 |z| <= 5.5."""
    kind = obj['kind']
    if kind not in ('matrix', 'set'):
        raise ValueError(f'unknown object kind {kind!r}')
    low = high = common = None
    for row in obj['values']:
        for cell in row:
            if kind == 'set' and not isinstance(cell, list):
                raise ValueError('each set-valued cell must be a list')
            for value in (cell,) if kind == 'matrix' else cell:
                if value is None:
                    continue
                coefficient, exponent = _parts(value)
                if common is None:
                    low = high = coefficient
                    common = exponent
                    continue
                if exponent < common:
                    factor = 10 ** (common - exponent)
                    low *= factor
                    high *= factor
                    common = exponent
                else:
                    coefficient *= 10 ** (exponent - common)
                low = min(low, coefficient)
                high = max(high, coefficient)
    if common is None:
        return _FieldFrame(0, 0, 0, 0)
    if low == high:
        return _FieldFrame(low, common, 0, common)
    # Decimal(int) is exact regardless of context. adjusted() gives floor(log10).
    span_exponent = Decimal(high - low).adjusted()
    origin = _nearest(low + high, 2 * 10 ** span_exponent)
    exponent = common + span_exponent
    return _FieldFrame(origin, exponent, exponent, common)
