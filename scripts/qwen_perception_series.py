"""Present all members of each series next to its label, with typed, reversible axes."""
import argparse
import json
from pathlib import Path

from scripts.qwen_perception_interface import financial_fields
from tensor_semantics.protocol import panel_axis_labels


def series_view(obj, *, asset_name='asset', asset_type='nominal'):
    """Transpose panels or unroll same-unit fields of one kind onto a (date, field) axis."""
    rows, columns = panel_axis_labels(obj)
    if 'dates' in obj:
        row_axis = dict(name='date', type='temporal', labels=rows)
        column_axis = dict(name=asset_name, type=asset_type, labels=columns)
    else:
        row_axis, column_axis = obj['axes']
    if 'fields' not in obj:
        if len(obj['values']) != len(rows) or any(len(r) != len(columns) for r in obj['values']):
            raise ValueError('values must cover both labeled axes')
        return dict(kind=obj['kind'], unit=obj['unit'], field=obj['field'], axes=[column_axis, row_axis],
                    values=[list(series) for series in zip(*obj['values'], strict=True)])

    fields = list(financial_fields(obj))
    units = {field['unit'] for _, field in fields}
    definitions = {field['field']: definition for definition, field in fields}
    kinds = {field['kind'] for _, field in fields}
    if len(units) != 1 or len(definitions) != len(fields) or len(kinds) != 1:
        raise ValueError('a shared (date, field) axis requires distinct same-unit fields of one kind')
    if any(len(f['values']) != len(rows) or any(len(row) != len(columns) for row in f['values']) for _, f in fields):
        raise ValueError('all fields must cover both labeled axes')
    labels = [json.dumps([day, name], ensure_ascii=False, separators=(',', ':')) for day in rows for name in definitions]
    values = [[f['values'][i][j] for i in range(len(rows)) for _, f in fields] for j in range(len(columns))]
    description = ('Time and field pairs in chronological order. Field definitions: '
                   + json.dumps(definitions, ensure_ascii=False) + '. Source axes: ' + json.dumps(obj['axes'], ensure_ascii=False))
    return dict(kind=next(iter(kinds)), field=description, unit=next(iter(units)), values=values,
                axes=[column_axis, dict(name='(date, field)', type='ordinal', labels=labels)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('object', type=Path)
    parser.add_argument('--asset-name', default='asset')
    parser.add_argument('--asset-type', choices=['nominal', 'ordinal', 'temporal', 'quantitative'], default='nominal')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    panel = json.loads(args.object.read_bytes())
    result = series_view(panel, asset_name=args.asset_name, asset_type=args.asset_type)
    args.out.write_bytes((json.dumps(result, ensure_ascii=False, allow_nan=False) + '\n').encode())
