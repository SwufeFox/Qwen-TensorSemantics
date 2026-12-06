"""Question-independent row-major tensor rendering for frozen Qwen3.5-9B.

One scalar (including a masked scalar) occupies two continuous slots. Bags are
canonical multisets. The learned residual exchanges latent features within a
cell, across its date, and across its asset without using task labels or facts.
"""
from dataclasses import dataclass
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from scripts.qwen_literal_alignment import ValueAdapter
from tensor_semantics.protocol import Unsupported, panel_axis_labels, visible
from tensor_semantics.qwen import MODEL_9B, REVISIONS

LITERAL_CHECKPOINT = (Path(__file__).resolve().parents[1] / 'records/qwen-evidence/cell-binding'
                      / 'seed741/literal/adapter.pt')
FORMAT = 'qwen-perception-object-v1'
DECIMAL_FRAME = 'decimal-center-v1'
LATENT_WIDTH = 32
PLACE_ARMS = ('place', 'coefficients', 'place_blank')


def _scalar(value):
    if value is None:
        return 'null'
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError('expected a finite JSON number or null')
    if value == 0:
        return '0'
    return str(value).removesuffix('.0')


def cell_members(cell, kind):
    if kind == 'matrix':
        return (cell,)
    if not isinstance(cell, list):
        raise ValueError('each set-valued cell must be a list, including empty cells')
    # Equal big integers and floats can have different native text spellings.
    return sorted(cell, key=lambda x: (x is None, 0 if x is None else x, type(x) is float))


def cell_text(cell, kind):
    parts = [_scalar(x) for x in cell_members(cell, kind)]
    return parts[0] if kind == 'matrix' else '[' + ', '.join(parts) + ']'


@dataclass
class Layout:
    ids: list
    slots: list
    raw: list
    observed: list
    cell_ids: list
    boundaries: list
    shape: tuple


def object_layout(obj, tokenizer, arm, before, *, number_tokens=None, adapter=None):
    if arm not in ('text', 'soft', 'blank'):
        raise ValueError(f'unknown tensor rendering {arm!r}')
    kind, values = obj['kind'], obj['values']
    row_labels, column_labels = panel_axis_labels(obj)
    if kind not in ('matrix', 'set'):
        raise ValueError(f'unknown object kind {kind!r}')
    nr, nc = len(row_labels), len(column_labels)
    if (not nr or not nc or len(values) != nr or any(len(row) != nc for row in values)
            or len(set(row_labels)) != nr or len(set(column_labels)) != nc):
        raise ValueError('expected a rectangular grid with unique nonempty axes')
    ids, slots, raw, observed, cell_ids, boundaries = [], [], [], [], [], []
    pieces = {}

    def append(text):
        if text not in pieces:
            pieces[text] = tokenizer(text, add_special_tokens=False)['input_ids']
        ids.extend(pieces[text])

    quote = lambda s: json.dumps(s, ensure_ascii=False)
    legend = ('Each cell is a scalar.' if kind == 'matrix' else
              'Each cell is an unordered multiset. Repeated members count. [] is empty.')
    explicit_axes = 'dates' not in obj
    if explicit_axes:
        ra, ca = obj['axes']
        axes_text = (f'Row axis: {quote(ra["name"])} ({ra["type"]}). '
                     f'Column axis: {quote(ca["name"])} ({ca["type"]}). '
                     f'Columns follow the displayed label order.\n{quote(ra["name"])} | ')
    else:
        axes_text = 'Rows are dates. Columns are the following assets in order.\nDate | '
    frame = None
    if arm == 'soft' and getattr(adapter, 'field_frame', 'raw') == DECIMAL_FRAME:
        from scripts.qwen_perception_frame import field_frame
        frame = field_frame(obj)
        axes_text = (f'For every numerical slot z, raw = {frame.origin} + {frame.scale} * z. '
                     f'Round to the nearest multiple of {frame.quantum}, ties to even. '
                     'An explicit raw literal gives the exact value. ' + axes_text)
    header = (f'{before}Field: {quote(obj["field"])}. Unit: {quote(obj["unit"])}. {legend} '
              'null means missing. ? means the evidence was withheld. '
              + axes_text + ' | '.join(quote(a) for a in column_labels) + ' |')
    append(header)
    for r, (coordinate, row) in enumerate(zip(row_labels, values, strict=True)):
        append(f'\n{quote(coordinate) if explicit_axes else coordinate} | ')
        for c, cell in enumerate(row):
            if arm == 'blank':
                append('?')
            else:
                if kind == 'set':
                    append('[')
                for j, value in enumerate(cell_members(cell, kind)):
                    if j:
                        append(', ')
                    if number_tokens is not None and arm == 'text':
                        ids.extend(number_tokens(value, len(ids)))
                    elif arm == 'text':
                        append(_scalar(value))
                    else:
                        correction = None
                        if value is None:
                            append('null')
                            encoded = 0.
                        elif frame is not None:
                            encoded, correction = frame.encode(value)
                        elif type(value) in (int, float) and math.isfinite(value):
                            encoded = value
                        else:
                            raise ValueError('expected a finite JSON number or null')
                        slots.append(len(ids))
                        ids.extend((0, 0))  # Both positions are replaced before the LM sees them.
                        raw.append(encoded)
                        observed.append(value is not None)
                        cell_ids.append(r * nc + c)
                        if correction is not None:
                            append(f' (raw {correction})')
                if kind == 'set':
                    append(']')
            append(' |')
            boundaries.append(len(ids) - 1)
    return Layout(ids, slots, raw, observed, cell_ids, boundaries, (nr, nc))


class ObjectAdapter(nn.Module):
    """Two historical slots plus a learned, zero-initialized object-context residual."""

    def __init__(self, literal):
        super().__init__()
        self.literal = literal
        width = literal.table.shape[-1] * 2
        self.encode = nn.Linear(width, LATENT_WIDTH, device=literal.table.device)
        self.mix = nn.Linear(LATENT_WIDTH * 4, LATENT_WIDTH, device=literal.table.device)
        self.decode = nn.Linear(LATENT_WIDTH, width, bias=False, device=literal.table.device)
        nn.init.zeros_(self.decode.weight)

    def forward(self, raw, observed, cell_ids, shape):
        pair = self.literal(raw, observed)
        feature = F.silu(self.encode(F.layer_norm(pair.flatten(1), (pair.shape[1] * pair.shape[2],))))
        nr, nc = shape
        # One vector per cell regardless of how many members its bag contains.
        sums = feature.new_zeros((nr * nc, LATENT_WIDTH)).index_add(0, cell_ids, feature)
        counts = feature.new_zeros(nr * nc).index_add(0, cell_ids, feature.new_ones(len(cell_ids)))
        cells = (sums / counts.clamp_min(1)[:, None]).view(nr, nc, LATENT_WIDTH)
        occupied = counts.view(nr, nc).gt(0)
        by_date = cells.sum(1) / occupied.sum(1).clamp_min(1)[:, None]
        by_asset = cells.sum(0) / occupied.sum(0).clamp_min(1)[:, None]
        context = torch.cat((feature, cells.flatten(0, 1)[cell_ids], by_date[cell_ids // nc],
                             by_asset[cell_ids % nc]), dim=-1)
        return pair + self.decode(F.silu(self.mix(context))).view_as(pair)


def layout_embeddings(layout, embedding, adapter=None):
    device, dtype = embedding.weight.device, embedding.weight.dtype
    native = embedding(torch.tensor(layout.ids, dtype=torch.long, device=device))
    if not layout.slots:
        return native
    if adapter is None:
        raise ValueError('continuous scalar slots require an adapter')
    values = torch.tensor(layout.raw, dtype=torch.float32, device=device)
    mask = torch.tensor(layout.observed, dtype=torch.bool, device=device)
    if isinstance(adapter, ObjectAdapter):
        cell_ids = torch.tensor(layout.cell_ids, dtype=torch.long, device=device)
        pairs = adapter(values, mask, cell_ids, layout.shape)
    else:
        pairs = adapter(values, mask)
    if pairs.shape != (len(values), 2, native.shape[-1]):
        raise ValueError('adapter returned an incompatible pair of scalar embeddings')
    slots = torch.tensor(layout.slots, dtype=torch.long, device=device)
    positions = torch.stack((slots, slots + 1), dim=1).flatten()
    return native.index_copy(0, positions, pairs.flatten(0, 1).to(dtype=dtype))


def financial_fields(obj):
    """Expose every observed Matrix or unordered Vector field in the repository's input format."""
    def observed(value, bit):
        if type(bit) is not bool:
            raise ValueError('expected a Boolean visibility mask')
        return value if visible(value, bit) else None

    for field in obj['fields']:
        kind = field['kind']
        if kind not in ('matrix', 'set'):
            raise Unsupported(f'unsupported field kind {kind!r}')
        rows = []
        for t, (values, masks) in enumerate(zip(field['values'], field['mask'], strict=True)):
            row = []
            for a, (value, mask) in enumerate(zip(values, masks, strict=True)):
                if kind == 'matrix':
                    row.append(observed(value, mask))
                else:
                    length = field['lengths'][t][a]
                    if type(length) is not int or not 0 <= length <= len(value) == len(mask):
                        raise ValueError('invalid active length in unordered field')
                    row.append([observed(value[i], mask[i]) for i in range(length)])
            rows.append(row)
        yield field['definition'], dict(kind=kind, field=field['name'], unit=field['unit'],
                                        dates=obj['dates'], assets=obj['assets'], values=rows)


def render_object(obj, tokenizer, arm, *, adapter, embedding, before):
    """Return [tokens, hidden] for the entire raw object and native user preamble."""
    if 'fields' in obj:
        preamble = before + 'Axes: ' + json.dumps(obj['axes'], ensure_ascii=False) + '\n'
        parts = []
        for definition, field in financial_fields(obj):
            prefix = preamble + 'Field definition: ' + json.dumps(definition, ensure_ascii=False) + '\n'
            parts.append(render_object(field, tokenizer, arm, adapter=adapter, embedding=embedding, before=prefix))
            preamble = '\n\n'
        if not parts:
            raise ValueError('expected at least one field in a financial tensor')
        return torch.cat(parts) if len(parts) > 1 else parts[0]
    if arm in PLACE_ARMS:
        from scripts.qwen_perception_places import render_places
        return render_places(obj, tokenizer, arm, adapter=adapter, embedding=embedding, before=before)
    if arm == 'soft' and adapter is None:
        raise ValueError('soft arm requires an adapter')
    return layout_embeddings(object_layout(obj, tokenizer, arm, before, adapter=adapter), embedding, adapter)


def set_field_frame(adapter, mode):
    if mode not in ('raw', DECIMAL_FRAME):
        raise ValueError(f'unknown numerical field frame {mode!r}')
    adapter.field_frame = mode
    if isinstance(adapter, ObjectAdapter):
        adapter.literal.field_frame = mode


def load_adapter(path=None, device='cpu'):
    """Load an archived two-slot adapter or all weights of a trained object adapter."""
    state = torch.load(LITERAL_CHECKPOINT if path is None else path, map_location=device, weights_only=True)
    if state['base'] != MODEL_9B or state['revision'] != REVISIONS[MODEL_9B]:
        raise ValueError('adapter does not match pinned Qwen3.5-9B')
    weights = state['adapter']
    if 'format' not in state:
        module = ValueAdapter(**weights)
    elif state['format'] == FORMAT:
        literal = ValueAdapter(**{k: weights['literal.' + k] for k in ('knots', 'table', 'missing')})
        module = ObjectAdapter(literal)
        module.load_state_dict(weights, strict=True)
    else:
        raise ValueError(f'unknown adapter format {state["format"]!r}')
    set_field_frame(module, state.get('field_frame', 'raw'))
    return module.requires_grad_(False).eval()
