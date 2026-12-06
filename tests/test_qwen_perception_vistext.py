from collections import Counter
from decimal import Decimal
import json

import pytest

from scripts import qwen_perception_vistext as vistext


@pytest.mark.parametrize('path', ['multiColumn/data/123.tsv', 'data/../123.tsv', 'data/123.tsv?x', 'https://example.org/data/123.tsv'])
def test_only_pinned_single_series_path_can_supply_a_csv_id(path):
    with pytest.raises(vistext.Ineligible):
        vistext.source_id({'data': {'url': path}})


def test_reversed_headers_percent_and_nominal_missing_coordinates():
    raw = b'Region,Rate\nA,0%\nB,\nC,6.25%\nD,-1%\n'
    fields = ['Rate', 'Region']
    table, _, _, notation = vistext.read_table(raw, fields, 0, 'nominal')
    assert list(table.items()) == [('A', Decimal(0)), ('B', None), ('C', Decimal('.0625')), ('D', Decimal('-.01'))]
    assert [vistext.json_number(value, notation) for value in table.values()] == [0, None, 6.25, -1]
    # Horizontal bars publish the quantitative coordinate first and may use a different display order.
    coords = [('0.0625', 'C'), ('null', 'B'), ('−0.01', 'D'), ('0', 'A')]
    items = [{'description': f'Rate: {value}; Region: {label}'} for value, label in coords]
    graph = {'role': 'mark', 'marktype': 'rect', 'items': items}
    text = 'Rates <s> Rate Region 0.0625 C null B −0.01 D 0 A'
    assert vistext.verify_marks(graph, {'title': ['Rates']}, text, table, fields, fields, 0, 'nominal')[1] == 'literal nominal label'
    changed, _ = vistext.change(list(table.values()), 'nominal', '00')
    assert changed == [Decimal('.0625'), None, Decimal('-.01'), Decimal(0)]
    items[1]['description'] = 'Rate: 0; Region: B'
    with pytest.raises(vistext.Ineligible, match='label/value pairs'):
        vistext.verify_marks(graph, {'title': 'Rates'}, text, table, fields, fields, 0, 'nominal')


def test_each_annual_overlay_confirms_same_source_year_convention():
    fields = ['Year', 'Value']
    table, _, _, _ = vistext.read_table(b'Year,Value\n2021,9\n2020,5\n2019,5\n2018,2\n', fields, 1, 'annual')
    items = [{'description': f'Year: Dec 31, {int(y)-1}; Value: {v}'} for y, v in sorted(table.items())]
    text = 'Fiscal data <s> Year Value Dec 31, 2017 2 Dec 31, 2018 5 Dec 31, 2019 5 Dec 31, 2020 9'
    graph = {'items': [{'role': 'mark', 'marktype': kind, 'items': [dict(i) for i in items]} for kind in ('area', 'line')]}
    args = (graph, {'title': ['Fiscal', 'data']}, text, table, fields, fields, 1, 'annual')
    assert vistext.verify_marks(*args)[1] == 'Dec 31 of previous year'
    second_layer = graph['items'][1]['items']
    second_layer[-1]['description'] = 'Year: Dec 31, 2021; Value: 9'
    with pytest.raises(vistext.Ineligible, match='consistent verified year convention'):
        vistext.verify_marks(*args)
    second_layer.pop()
    with pytest.raises(vistext.Ineligible, match='different row counts'):
        vistext.verify_marks(*args)


@pytest.mark.parametrize('bad_row', [b'2018,2,3', b'2018,"1,2"', b'2018,NaN', b'2018*,7', b'2017,4', b''])
def test_one_bad_row_disqualifies_whole_source_table(bad_row):
    raw = b'Year,Value\n2015,0\n2016,9\n2017,12\n' + bad_row + b'\n'
    with pytest.raises(vistext.Ineligible):
        vistext.read_table(raw, ['Year', 'Value'], 1, 'annual')


@pytest.mark.parametrize('confirmatory', [False, True], ids=['transfer', 'confirmation'])
def test_pinned_source_replay_reproduces_frozen_inference_inputs(tmp_path, confirmatory):
    root = vistext.CONFIRMATORY if confirmatory else vistext.STUDY
    frozen = json.loads((root / 'enrollment.json').read_bytes())
    cache = vistext.RELEASE
    inputs = [cache / (name + '.zip') for name in frozen['archives']]
    inputs.extend(cache / 'raw' / (source + '.csv') for source in frozen['csv_sha256'])
    if any(not path.exists() for path in inputs):
        pytest.skip('requires the complete official source cache for this cohort')
    replay = vistext.generate(cache, tmp_path, offline=True, confirmatory=confirmatory)
    assert replay['output_sha256'] == frozen['output_sha256']
    assert replay['enrolled'] == frozen['enrolled']
    assert replay['rejected'] == frozen['rejected']


def test_confirmation_has_disjoint_sources_full_vectors_and_first_open_pairs():
    prior = json.loads((vistext.STUDY / 'source-index.json').read_bytes())
    root = vistext.CONFIRMATORY
    cohort = json.loads((root / 'source-index.json').read_bytes())
    combined = [*prior.values(), *cohort.values()]
    assert Counter(e['stratum'] for e in cohort.values()) == {'annual': 8, 'nominal': 8}
    for key in ['img_id', 'upstream_id', 'csv_sha256']:
        assert len({row[key] for row in combined}) == len(combined)

    vectors = set()
    open_objects = []
    for index, directory in [(prior, vistext.STUDY), (cohort, root)]:
        rows = [json.loads(line) for line in (directory / 'panel/test.objects.jsonl').read_bytes().splitlines()]
        assert {(row['scene'], row['world']) for row in rows} == {(s, w) for s in index for w in ('original', 'changed')}
        for row in rows:
            entry = index[row['scene']]
            values = [v for [v] in row['obj']['values']]
            assert len(values) == len(entry['source_rows'])
            signature = vistext.digest(vistext.encoded(values))
            assert signature == entry['numeric_sha256'][row['world']]
            assert signature not in vectors
            vectors.add(signature)
            if directory == root and entry['stratum_index'] == 1:
                open_objects.append(row)
    assert len(open_objects) == 4
    assert open_objects == [json.loads(line) for line in (root / 'open/test.objects.jsonl').read_bytes().splitlines()]


def test_published_open_objects_reject_truncation_and_changed_units():
    root = vistext.CONFIRMATORY
    index = json.loads((root / 'source-index.json').read_bytes())
    original, changed, *_ = [json.loads(line) for line in (root / 'open/test.objects.jsonl').read_bytes().splitlines()]
    entry, before, after = index[original['scene']], original['obj'], changed['obj']
    with pytest.raises(ValueError, match='complete source CSV'):
        vistext.verify_pair(entry, dict(before, values=before['values'][:-1]), after)
    with pytest.raises(ValueError, match='metadata'):
        vistext.verify_pair(entry, before, dict(after, unit=''))
    with pytest.raises(ValueError, match='missing mask or value multiset'):
        vistext.verify_pair(entry, before, dict(after, values=after['values'][:-1]))
