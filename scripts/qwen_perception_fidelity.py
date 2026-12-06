"""CPU audit of source values and decoder input layouts, independent of task labels."""
import argparse
from collections import Counter
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import struct

import torch

from scripts.qwen_expression_pack import checked_tokenizer
from scripts.qwen_perception_interface import (DECIMAL_FRAME, ObjectAdapter, financial_fields, layout_embeddings,
                                               load_adapter, object_layout, render_object)
from tensor_semantics.protocol import cell as protocol_cell, panel_axis_labels
from tensor_semantics.qwen import MODEL_9B, REVISIONS, chat_frame


def require(condition, message):
    if not condition:
        raise ValueError(message)


def scalar_text(value):
    if value is None:
        return 'null'
    require(type(value) in (float, int) and math.isfinite(value), 'invalid source number')
    return '0' if value == 0 else str(value).removesuffix('.0')


NUMBER = r'-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?'
FRAME_HEADER = re.compile(rf'For every numerical slot z, raw = ({NUMBER}) \+ ({NUMBER}) \* z\. '
                          rf'Round to the nearest multiple of ({NUMBER}), ties to even\. '
                          r'An explicit raw literal gives the exact value\. ')
CORRECTION = re.compile(rf' \(raw ({NUMBER})\)')


def _check_residual(residual, target):
    """Check the binary32 rounding interval, including its asymmetric edge at powers of two."""
    z = Fraction(residual)
    if target == z:
        return
    significand, exponent = math.frexp(abs(residual))
    inner = significand == .5 and (target < residual if residual > 0 else target > residual)
    spacing = Fraction(2) ** (max(-149, exponent - 24 - inner) if residual else -149)
    distance = 2 * abs(target - z)
    require(distance < spacing or (distance == spacing and (z / spacing) % 2 == 0), 'incorrect binary32 residual')


def _audit_layout(obj, layout, arm, before, decode, counts, interval, framed):
    rows, columns = panel_axis_labels(obj)
    matrix = obj['kind'] == 'matrix'
    legend = ('Each cell is a scalar.' if matrix else
              'Each cell is an unordered multiset. Repeated members count. [] is empty.')
    quote = lambda text: json.dumps(text, ensure_ascii=False)
    header = (f'{before}Field: {quote(obj["field"])}. Unit: {quote(obj["unit"])}. {legend} '
              'null means missing. ? means the evidence was withheld. ')
    require(layout.shape == (len(rows), len(columns)), 'axis shape mismatch')
    require(len(layout.boundaries) == len(rows) * len(columns), 'cell boundary count mismatch')
    require(len(layout.slots) == len(layout.raw) == len(layout.observed) == len(layout.cell_ids),
            'numeric metadata length mismatch')

    def native(start, stop):
        return decode(tuple(layout.ids[start:stop]))

    if framed:
        first = min(layout.boundaries[0] + 1, layout.slots[0]) if layout.slots else layout.boundaries[0] + 1
        prefix = native(0, first)
        frame = FRAME_HEADER.match(prefix, len(header))
        require(frame and prefix.startswith(header), 'missing decimal frame metadata')
        origin, scale, quantum = map(Fraction, frame.groups())
        require(scale > 0 and quantum > 0, 'invalid decimal frame scale or quantum')
        header += frame[0]
        counts['framed_fields'] += 1
    explicit = 'dates' not in obj
    if explicit:
        ra, ca = obj['axes']
        header += (f'Row axis: {quote(ra["name"])} ({ra["type"]}). Column axis: {quote(ca["name"])} ({ca["type"]}). '
                   f'Columns follow the displayed label order.\n{quote(ra["name"])} | ')
    else:
        header += 'Rows are dates. Columns are the following assets in order.\nDate | '
    header += ' | '.join(map(quote, columns)) + ' |'

    pos = member = 0
    max_error = 0.0
    for r, row in enumerate(obj['values']):
        for c, cell in enumerate(row):
            index = r * len(columns) + c
            end = layout.boundaries[index] + 1
            expected = header if index == 0 else ''
            if c == 0:
                expected += '\n' + (quote(rows[r]) if explicit else rows[r]) + ' | '
            members = [cell] if matrix else sorted(cell, key=lambda x: (x is None, x or 0, type(x) is float))
            if arm == 'blank':
                expected += '?'
            else:
                if not matrix:
                    expected += '['
                for j, value in enumerate(members):
                    if j:
                        expected += ', '
                    if arm == 'text':
                        expected += scalar_text(value)
                        continue
                    if value is None:
                        expected += 'null'
                    require(member < len(layout.slots), 'missing numeric slot')
                    slot = layout.slots[member]
                    require(pos <= slot and slot + 2 <= end and layout.ids[slot:slot+2] == [0, 0],
                            'invalid numeric slot positions')
                    require(native(pos, slot) == expected, 'soft slot placement mismatch')
                    require(layout.cell_ids[member] == index and layout.observed[member] is (value is not None),
                            'numeric visibility or cell mismatch')
                    raw = layout.raw[member]
                    expected = ''
                    pos = slot + 2
                    member += 1
                    if value is None:
                        require(raw == 0, 'masked numeric input mismatch')
                        counts['missing'] += 1
                        continue
                    rounded, = struct.unpack('f', struct.pack('f', raw))
                    require(math.isfinite(rounded), 'source overflows adapter float32 input')
                    counts['observed'] += 1
                    counts['observed_zero'] += value == 0
                    if framed:
                        require(rounded == raw, 'residual is not binary32')
                        source = Fraction(str(value))
                        _check_residual(rounded, (source - origin) / scale)
                        recovered = quantum * round((origin + scale * Fraction(rounded)) / quantum)
                        stop = min(end, layout.slots[member]) if member < len(layout.slots) else end
                        literal = CORRECTION.match(native(pos, stop))
                        if literal:
                            require(recovered != source, 'redundant raw correction')
                            recovered = Fraction(literal[1])
                            expected = literal[0]
                            counts['literal_corrections'] += 1
                        require(recovered == source, 'original-scale reconstruction mismatch')
                        counts['exact_source_reconstructions'] += 1
                        if interval is not None:
                            counts['outside_knot_residuals'] += not interval[0] <= rounded <= interval[1]
                    else:
                        require(raw == value, 'numeric source mismatch')
                        counts['float32_roundoff'] += rounded != value
                        error = abs(int(rounded) - value) if type(value) is int else abs(rounded - value)
                        max_error = max(max_error, error)
                        if interval is not None:
                            counts['outside_knot_interval'] += not interval[0] <= value <= interval[1]
                if not matrix:
                    expected += ']'
                if arm == 'soft' and not members:
                    counts['empty_cells'] += 1
            require(pos <= end <= len(layout.ids) and native(pos, end) == expected + ' |',
                    f'{arm} reconstruction mismatch at row {r}, column {c}')
            pos = end
    require(pos == len(layout.ids) and member == len(layout.slots), 'trailing positions or slots')
    counts[f'{arm}_positions'] += pos
    if arm == 'soft':
        counts['numeric_positions'] += 2 * member
        counts['cells'] += len(layout.boundaries)
    return max_error


class _NativeTrace(torch.nn.Module):
    weight = torch.empty(0, dtype=torch.float64)

    def forward(self, ids):
        return torch.stack((torch.zeros_like(ids), ids), dim=-1).to(self.weight.dtype)


class _SlotTrace(ObjectAdapter):
    """Mark both numerical positions with their cell, preserving the actual adapter arguments."""
    def __init__(self, field_frame):
        torch.nn.Module.__init__(self)
        self.field_frame = field_frame

    def forward(self, raw, observed, cell_ids, shape):
        tags = (1 + cell_ids).double()
        return torch.stack((torch.stack((tags, raw), -1), torch.stack((tags, observed), -1)), dim=1)


def _financial_parts(obj, before):
    parts = []
    prefix = before + 'Axes: ' + json.dumps(obj['axes'], ensure_ascii=False) + '\n'
    for source, (definition, field) in zip(obj['fields'], financial_fields(obj), strict=True):
        require((definition, field['field'], field['kind'], field['unit'], field['dates'], field['assets']) ==
                (source['definition'], source['name'], source['kind'], source['unit'], obj['dates'], obj['assets']),
                'financial field identity mismatch')
        for r, row in enumerate(field['values']):
            for c, value in enumerate(row):
                wanted = protocol_cell(obj, source['name'], obj['assets'][c], r)
                active = value if field['kind'] == 'set' else [value]
                decoded = tuple(None if v is None else Fraction(str(v)) for v in active)
                require(decoded == (wanted if field['kind'] == 'set' else (wanted,)), 'active field mask or length mismatch')
        parts.append((prefix + 'Field definition: ' + json.dumps(definition, ensure_ascii=False) + '\n', field))
        prefix = '\n\n'
    require(parts, 'empty financial tensor')
    return parts


def audit_object(obj, tokenizer, before, interval=None, *, adapter=None):
    """Return complete layout counts and the historical raw-input float32 roundoff maximum."""
    mode = getattr(adapter, 'field_frame', 'raw')
    framed = mode == DECIMAL_FRAME
    if interval is None and adapter is not None:
        knots = getattr(getattr(adapter, 'literal', adapter), 'knots', None)
        if knots is not None:
            interval = (knots[0].item(), knots[-1].item())
    counts = Counter(objects=1, cells=0, observed=0, missing=0, observed_zero=0, empty_cells=0, numeric_positions=0)
    if framed:
        counts.update(literal_corrections=0, exact_source_reconstructions=0)
    else:
        counts['float32_roundoff'] = 0
    if interval is not None:
        counts['outside_knot_residuals' if framed else 'outside_knot_interval'] = 0

    @lru_cache(maxsize=2048)
    def decode(ids):
        return tokenizer.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)

    financial = 'fields' in obj
    parts = _financial_parts(obj, before) if financial else [(before, obj)]
    if financial:
        embedding, trace_adapter = _NativeTrace(), _SlotTrace(mode)
    max_error = 0.0
    for arm in ('text', 'soft', 'blank'):
        if financial:
            complete = render_object(obj, tokenizer, arm, before=before, adapter=trace_adapter, embedding=embedding)
        for prefix, field in parts:
            layout = object_layout(field, tokenizer, arm, prefix, adapter=adapter)
            start = counts[f'{arm}_positions']
            error = _audit_layout(field, layout, arm, prefix, decode, counts, interval, framed and arm == 'soft')
            max_error = max(max_error, error)
            if financial:
                segment = layout_embeddings(layout, embedding, trace_adapter)
                require(torch.equal(complete[start:start + len(segment)], segment), 'complete financial render mismatch')
        if financial:
            require(len(complete) == counts[f'{arm}_positions'], 'complete financial position count mismatch')
    return counts, max_error


class ProbeEmbedding(torch.nn.Module):
    """The renderer reads weight dtype/device. Native embeddings never enter a numeric pair."""
    def __init__(self, width):
        super().__init__()
        self.register_buffer('weight', torch.zeros(1, width, dtype=torch.bfloat16))

    def forward(self, ids):
        return self.weight.expand(len(ids), -1)


@torch.inference_mode()
def probe_slots(adapter, tokenizer, before):
    literal = getattr(adapter, 'literal', adapter)
    embedding = ProbeEmbedding(literal.table.shape[-1])
    values = [None, 0, -1, 1, 0.01, 0.010001]
    pairs, coordinates, observed = [], [], []
    for value in values:
        obj = dict(kind='matrix', dates=['d1', 'd2'], assets=['A', 'B'], field='return', unit='pp',
                   values=[[value, 2], [-2, 3]])
        layout = object_layout(obj, tokenizer, 'soft', before, adapter=adapter)
        coordinates.append(layout.raw[0])
        observed.append(layout.observed[0])
        rendered = layout_embeddings(layout, embedding, adapter)
        slot = layout.slots[0]
        pair = rendered[slot:slot+2].clone()
        require(torch.isfinite(pair).all().item(), 'nonfinite BF16 probe pair')
        pairs.append(pair)
    collisions = [[values[i], values[j]] for i in range(len(values)) for j in range(i)
                  if torch.equal(pairs[i], pairs[j])]
    result = dict(values=values, context=[["probe", 2], [-2, 3]], collisions=collisions,
                  zero_and_missing_distinct=not torch.equal(pairs[0], pairs[1]),
                  limitation='Exact BF16 pair equality at one cell with fixed neighbors. Other inputs may collide. '
                             'Native null markers are excluded. Decoder use or numerical accuracy is unmeasured.')
    if getattr(adapter, 'field_frame', 'raw') == DECIMAL_FRAME:
        result.update(rendered_residuals=coordinates, rendered_observed=observed,
                      limitation='BF16 pairs from separately framed objects with fixed neighbors. Pair equality '
                                 'excludes native frame metadata, literal corrections and null markers.')
    return result


@torch.inference_mode()
def measure_resolution(adapter):
    """Apply increments directly in adapter coordinates and measure the center cell's two BF16 slots."""
    observed = torch.ones(15, dtype=torch.bool)
    cells = torch.arange(15)

    def center_pair(values):
        pairs = adapter(values, observed, cells, (5, 3)) if isinstance(adapter, ObjectAdapter) else adapter(values, observed)
        return pairs[7].bfloat16().float().flatten()

    rows = []
    for level in (-4.5, -1., 0., 1., 4.5):
        base = torch.full((15,), level, dtype=torch.float32)
        original = center_pair(base)
        norm = original.norm().item()
        for tick in (.01, .1, 1.):
            changed = base.clone()
            changed[7] += tick
            moved = center_pair(changed)
            difference = moved - original
            cosine = torch.nn.functional.cosine_similarity(moved, original, dim=0).item() if norm and moved.any() else None
            rows.append(dict(baseline=level, increment=tick, changed_components=difference.count_nonzero().item(),
                             total=difference.numel(), l2_relative_to_original=difference.norm().item() / norm if norm else None,
                             cosine_distance=None if cosine is None else 1 - cosine))
    return rows


@torch.inference_mode()
def audit_places(obj, codec):
    from scripts.qwen_perception_places import coefficient_object
    if 'fields' in obj:
        counts = Counter()
        for _, field in financial_fields(obj):
            counts.update(audit_places(field, codec))
        return counts
    native = codec.native_notation
    power, encoded = (0, obj) if native else coefficient_object(obj)
    require({k: v for k, v in encoded.items() if k != 'values'} == {k: v for k, v in obj.items() if k != 'values'},
            'fixed-point axes or field identity changed')
    scale = Fraction(10) ** power
    phases, targets, spans = [], [], []
    for row, integers in zip(obj['values'], encoded['values'], strict=True):
        for cell, coefficients in zip(row, integers, strict=True):
            source = [cell] if obj['kind'] == 'matrix' else cell
            coded = [coefficients] if obj['kind'] == 'matrix' else coefficients
            for raw, number in zip(source, coded, strict=True):
                if raw is None:
                    require(number is None, 'fixed-point visibility changed')
                    continue
                if native:
                    spelling = scalar_text(raw)
                    require(Fraction(spelling) == Fraction(str(raw)), 'native decimal source reconstruction failed')
                    parts = [''.join(ch for ch in part if ch.isdigit()) for part in spelling.split('e')]
                else:
                    require(Fraction(str(raw)) == number * scale, 'fixed-point source reconstruction failed')
                    parts = [str(abs(number))]
                start = len(targets)
                for part in parts:
                    magnitude = int(part)
                    for place, char in enumerate(part):
                        period = 10 ** (len(part) - place)
                        phases.append((2 * (magnitude % period) + 1) / (2 * period))
                        targets.append(int(char))
                spans.append((start, len(targets)))
    correct = []
    if phases:
        predictions = codec(torch.tensor(phases, dtype=codec.linear.weight.dtype)).argmax(dim=-1).tolist()
        correct = [actual == wanted for actual, wanted in zip(predictions, targets, strict=True)]
    complete = sum(all(correct[a:b]) for a, b in spans)
    counts = dict(digit_positions=len(targets), correct_argmax_digits=sum(correct))
    if native:
        return dict(**counts, native_decimal_values=len(spans), correct_argmax_values=complete)
    return dict(**counts, exact_fixed_point_values=len(spans), correct_argmax_coefficients=complete)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokenizer-dir', type=Path, required=True)
    parser.add_argument('--objects', type=Path, action='append', required=True)
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--codec', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    tokenizer = checked_tokenizer(args.tokenizer_dir)
    before, _ = chat_frame(tokenizer)
    report = dict(base=MODEL_9B, revision=REVISIONS[MODEL_9B], splits=[],
                  position_scope='Complete object_layout token positions including chat preamble and header.')
    adapter = interval = None
    framed = False
    if args.adapter:
        adapter = load_adapter(args.adapter)
        framed = getattr(adapter, 'field_frame', 'raw') == DECIMAL_FRAME
        if framed:
            report['field_frame'] = DECIMAL_FRAME
            report['position_scope'] = ('Complete object input positions including chat preamble, field definitions, '
                                        'native frame metadata and literal corrections in the soft arm.')
        knots = getattr(adapter, 'literal', adapter).knots
        interval = [knots[0].item(), knots[-1].item()]
        with args.adapter.open('rb') as src:
            report['adapter_sha256'] = hashlib.file_digest(src, 'sha256').hexdigest()
        report['literal_knot_interval'] = interval
        report['bf16_probe'] = probe_slots(adapter, tokenizer, before)
        report['center_cell_bf16_resolution'] = measure_resolution(adapter)
        report['center_cell_bf16_resolution_scope'] = ('Baseline and increment are adapter-input coordinates supplied '
                                                       'directly to the center cell. Source fields are not reframed.')
    codec = None
    if args.codec:
        from scripts.qwen_perception_places import load_places
        codec = load_places(args.codec, 'cpu')
        with args.codec.open('rb') as src:
            report['codec_sha256'] = hashlib.file_digest(src, 'sha256').hexdigest()
        report['coefficient_scope'] = ('Original decimal notation including exponent digits.' if codec.native_notation
                                       else 'Exact decimal reconstruction of shared integer coefficients.')
        report['coefficient_scope'] += ' Digit scores use the mixture argmax. Qwen receives the soft mixture.'
    for path in args.objects:
        counts = Counter()
        worlds = {}
        max_error = 0.0
        digest = hashlib.sha256()
        with path.open('rb') as src:
            for line_number, line in enumerate(src, 1):
                digest.update(line)
                try:
                    record = json.loads(line)
                    obj = record['obj']
                    local, error = audit_object(obj, tokenizer, before, interval, adapter=adapter)
                    if codec is not None:
                        local.update(audit_places(obj, codec))
                except (ValueError, KeyError, TypeError, OverflowError) as exc:
                    raise ValueError(f'{path}:{line_number}: {exc}') from exc
                counts.update(local)
                if framed and 'world' in record:
                    worlds.setdefault(record['world'], Counter()).update(local)
                max_error = max(max_error, error)
        require(counts['objects'] > 0, f'empty object file {path}')
        split = dict(file=str(path), sha256=digest.hexdigest(), **counts)
        if worlds:
            split['by_world'] = worlds
        if not framed:
            split['max_abs_float32_roundoff'] = max_error
        report['splits'].append(split)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
