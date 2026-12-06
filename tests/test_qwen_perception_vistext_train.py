from collections import Counter, defaultdict
import csv
from io import StringIO
import json
from zipfile import ZipFile

from scripts import qwen_perception_vistext_train as train


vt = train.vt


def read_jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def test_replay_from_official_train_and_exact_published_captions(tmp_path):
    root = train.DATA
    enrolled = json.loads((root / 'enrollment.json').read_bytes())
    replay = train.generate(vt.RELEASE, tmp_path, offline=True)
    assert replay['output_sha256'] == enrolled['output_sha256']
    assert replay['rejected'] == enrolled['rejected']
    assert replay['enrolled'] == enrolled['enrolled']
    assert replay['exposure'] == enrolled['exposure']
    for filename, sha in enrolled['output_sha256'].items():
        assert vt.digest((root / filename).read_bytes()) == sha

    index = json.loads((root / 'source-index.json').read_bytes())
    held = json.loads((root / 'source-exclusions.json').read_bytes())
    objects = read_jsonl(root / 'objects.jsonl')
    captions = read_jsonl(root / 'captions.jsonl')
    assert [r['id'] for r in objects] == [r['id'] for r in captions] == list(index)
    assert Counter(e['stratum'] for e in index.values()) == {'annual': 32, 'nominal': 32}
    with ZipFile(vt.RELEASE / 'tabular.zip') as tabular, ZipFile(vt.RELEASE / 'vl_spec.zip') as specs:
        training = defaultdict(dict)
        for row in json.loads(tabular.read('data_train.json')):
            training[row['img_id']][row['caption_id']] = row['caption_L2L3']
        ranks = sorted(training, key=lambda image: (vt.digest(('published-training-754/' + image).encode()), image))
        held_images = {r['img_id'] for member in ('data_validation.json', 'data_test.json',
                       'data_validation_altseed.json', 'data_test_altseed.json') for r in json.loads(tabular.read(member))}
        held_urls = {json.loads(specs.read(f'vl_spec/{img}.vl.json'))['data']['url'] for img in held_images}
        tested_captions = {train.caption_key(r['caption_L2L3']) for member in ('data_test.json', 'L2L3_captions.json')
                           for r in json.loads(tabular.read(member)) if str(r['img_id']) in held['tested']}
    assert set(held['held_images']) == held_images
    assert set(held['tested_caption_key_sha256']) == tested_captions
    assert {e['data_url'] for e in index.values()}.isdisjoint(held_urls)
    assert {e['img_id'] for e in index.values()}.isdisjoint(held_images)
    assert sorted([e['rank'] for e in index.values()] + [r['rank'] for r in enrolled['rejected']]) == list(range(1, enrolled['ranks_visited'] + 1))
    for item in captions:
        entry = index[item['id']]
        chart = training[entry['img_id']]
        assert ranks[entry['rank'] - 1] == entry['img_id']
        assert entry['caption_id'] == min(chart)
        assert item == {'id': item['id'], 'caption': chart[min(chart)]}
        assert train.caption_key(item['caption']) not in tested_captions


def test_every_exposed_coordinate_and_source_signature():
    root = train.DATA
    index = json.loads((root / 'source-index.json').read_bytes())
    fidelity = json.loads((root / 'input-fidelity.json').read_bytes())
    combined = list(index.values())
    for directory, _, _ in train.PRIOR:
        combined.extend(json.loads((directory / 'source-index.json').read_bytes()).values())
    for key in ('upstream_id', 'csv_sha256', 'img_id'):
        assert len({e[key] for e in combined}) == len(combined) == 112
    assert len({sha for e in combined for sha in e['numeric_sha256'].values()}) == 224
    for pair in read_jsonl(root / 'objects.jsonl'):
        assert set(pair) == {'id', 'original', 'changed'}
        e = index[pair['id']]
        raw = (root / 'upstream' / (e['upstream_id'] + '.csv')).read_bytes()
        assert vt.digest(raw) == e['csv_sha256']
        header, *rows = csv.reader(StringIO(raw.decode('utf-8-sig'), newline=''), strict=True)
        assert header == e['source_header'] and rows == e['source_rows']
        original, changed = pair['original'], pair['changed']
        assert set(original) == set(changed) == {'kind', 'field', 'unit', 'axes', 'values'}
        assert original['axes'][1]['labels'] == [e['measurement_axis']]
        assert original['unit'] == (e['measurement_axis'] + ' (percent as printed, %)'
                                    if e['source_numeric_notation'] == 'percent' else e['measurement_axis'])
        assert all(set(axis) == {'name', 'type', 'labels'} for axis in original['axes'])
        checks = vt.verify_pair(e, original, changed)
        assert all(checks[k] == v for k, v in fidelity[pair['id']].items() if k in checks)
        nulls = [row[header.index(e['source_dimension_field'])] for row in rows
                 if not row[header.index(e['source_measurement_field'])].strip()]
        assert set(nulls) == set(fidelity[pair['id']]['missing_dimension_labels'])
