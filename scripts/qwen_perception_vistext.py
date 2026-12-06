"""Enroll the frozen VisText transfer cohort from the official standard test split."""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
from decimal import Decimal, localcontext
import hashlib
import io
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / 'records/qwen-evidence/perception-744/vistext-transfer'
CONFIRMATORY = STUDY.parent / 'field-frame/public'
RELEASE = ROOT / 'runs/vistext-official'
VERSION = '1.1'
PREFIX = 'vistext-transfer-752/'
QUESTION = ('In three sentences, describe the measurements to a colleague who cannot see them. '
            'Choose the relationships, changes or exceptions you consider important and support your account with the data.')
CSV_ROOT = 'https://raw.githubusercontent.com/vis-nlp/Chart-to-text/{}/statista_dataset/dataset/data/'
NUMBER = re.compile(r'[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?')


class Ineligible(ValueError):
    """An observable source constraint excludes this chart."""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()


def require(condition, message):
    if not condition:
        raise Ineligible(message)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    Path(tmp.name).replace(path)


def source_id(spec):
    match = re.fullmatch(r'data/([0-9]+)\.tsv', spec.get('data', {}).get('url', ''))
    require(match, 'spec does not identify a single-column Statista series in data/[digits].tsv')
    return match[1]


def axes(spec):
    encoding = spec['encoding']
    require(all(key in ('x', 'y') or 'value' in e for key, e in encoding.items()) and not spec.get('transform'),
            'additional data encoding or transform')
    require('x' in encoding and 'y' in encoding, 'missing position axis')
    channels = [encoding[a] for a in ('x', 'y')]
    kinds = [e['type'] for e in channels]
    require(kinds.count('quantitative') == 1, 'requires one quantitative axis')
    q = kinds.index('quantitative')
    mark = spec['mark']
    if mark == 'bar' and kinds[1-q] == 'nominal':
        stratum = 'nominal'
    elif mark in ('line', 'area') and kinds[1-q] == 'temporal':
        stratum = 'annual'
    else:
        raise Ineligible('requires nominal bars or temporal line/area')
    require(all(not any(e.get(t) for t in ('aggregate', 'bin', 'timeUnit')) for e in channels), 'derived position axis')
    fields = [e['field'].replace('\\.', '.') for e in channels]
    require(all(fields) and fields[0] != fields[1], 'ambiguous position fields')
    titles = [e.get('axis', {}).get('title', f) for e, f in zip(channels, fields)]
    require(all(isinstance(t, str) and t.strip() for t in titles), 'missing axis wording')
    return stratum, q, fields, titles


def number(text, *, rendered=False):
    """Return a chart-scale decimal and its source notation. Empty cells alone imply missing CSV data."""
    value = text.strip().replace('−', '-')
    if value == '' or (rendered and value in ('null', 'NaN')):
        return None, None
    percent = value.endswith('%')
    numeric = value[:-1] if percent else value
    require(NUMBER.fullmatch(numeric), f'ambiguous numeric cell {text!r}')
    val = Decimal(numeric.replace(',', ''))
    if percent:
        with localcontext() as context:
            context.prec = len(val.as_tuple().digits)
            val = val.scaleb(-2)
    return val, 'percent' if percent else 'number'


def read_table(raw, fields, q, stratum):
    try:
        csv_rows = list(csv.reader(io.StringIO(raw.decode('utf-8-sig'), newline=''), strict=True))
    except (UnicodeDecodeError, csv.Error) as exc:
        raise Ineligible('invalid UTF-8 CSV') from exc
    require(csv_rows and sorted(csv_rows[0]) == sorted(fields), 'CSV headers do not map one-to-one to the two fields')
    header, *rows = csv_rows
    require(4 <= len(rows) <= 40, 'outside 4–40 complete source rows')
    dcol, qcol = (header.index(field) for field in (fields[1-q], fields[q]))
    table, formats = {}, set()
    for row in rows:
        require(len(row) == 2, 'malformed CSV row width')
        label = row[dcol]
        require(label.strip() and label not in table, 'empty or duplicate source dimension label')
        if stratum == 'annual':
            require(re.fullmatch(r'[0-9]{4}', label), 'source temporal labels are not four-digit years')
        value, fmt = number(row[qcol])
        table[label] = value
        if fmt is not None:
            formats.add(fmt)
    require(len(formats) <= 1, 'mixed source numeric notation')
    require(len(set(table.values()) - {None}) >= 2, 'requires distinct observed values')
    return table, rows, header, formats.pop()


def mark_groups(node):
    if node.get('role') == 'mark':
        yield node
    for item in node.get('items', []):
        yield from mark_groups(item)


def decode_description(item, fields):
    description = item.get('description', '')
    prefix, sep = fields[0] + ': ', '; ' + fields[1] + ': '
    require(description.startswith(prefix) and description.count(sep) == 1, 'ambiguous or missing mark description')
    return description[len(prefix):].split(sep)


def date_conventions(label):
    if re.fullmatch(r'[0-9]{4}', label):
        return {'four-digit year': label}
    match = re.fullmatch(r'(Jan (?:01|1)|Dec 31), ([0-9]{4})', label)
    require(match, 'unrecognized annual mark label')
    if match[1] == 'Dec 31':
        return {'Dec 31 of source year': match[2], 'Dec 31 of previous year': str(int(match[2])+1).zfill(4)}
    return {'Jan 1 of source year': match[2]}


def verify_marks(graph, spec, datatable, table, fields, titles, q, stratum):
    """Match each complete mark layer by coordinates. Repeated area/line outlines must agree too."""
    groups = list(mark_groups(graph))
    require(groups, 'missing scene graph marks')
    title = spec['title']
    title = ' '.join(title) if isinstance(title, list) else title
    require(isinstance(title, str) and title.strip(), 'missing published title')
    conventions = None
    table_strings = set()
    for group in groups:
        require(group.get('marktype') in ({'rect'} if stratum == 'nominal' else {'line', 'area'}), 'unexpected data mark type')
        items = group.get('items', [])
        require(len(items) == len(table), 'source and mark layer have different row counts')
        coords = [decode_description(item, fields) for item in items]
        table_strings.add(' '.join([title, '<s>', *titles, *(s for coord in coords for s in coord)]))
        layer = {}
        for coord in coords:
            label = coord[1-q]
            require(label not in layer, 'duplicate mark dimension label')
            layer[label] = number(coord[q], rendered=True)[0]
        if stratum == 'nominal':
            require(layer == table, 'nominal label/value pairs differ between marks and CSV')
            continue
        mapped = [date_conventions(label) for label in layer]
        possible = set.intersection(*(set(m) for m in mapped))
        valid = {name for name in possible if {m[name]: val for m, val in zip(mapped, layer.values())} == table}
        conventions = valid if conventions is None else conventions & valid
        require(len(conventions) == 1, 'annual label/value pairs lack a consistent verified year convention')
    require(datatable in table_strings, 'published test datatable does not match the full labelled marks')
    return title, next(iter(conventions)) if conventions else 'literal nominal label'


def json_number(value, notation):
    if value is None:
        return None
    if notation == 'percent':
        sign, digits, exponent = value.as_tuple()
        value = Decimal((sign, digits, exponent + 2))
    if value == value.to_integral_value():
        return int(value)
    result = float(value)
    require(Decimal(str(result)) == value, 'numeric JSON conversion would lose precision')
    return result


def change(values, stratum, rank_hash):
    observed = [v for v in values if v is not None]
    if stratum == 'annual':
        rotated = observed[::-1]
        operation = {'operation': 'reverse chronological observed values'}
    else:
        offset = 1 + int(rank_hash, 16) % (len(observed)-1)
        rotated = observed[offset:] + observed[:offset]
        operation = {'operation': 'rotate observed values left', 'offset': offset}
    require(rotated != observed, 'intervention yields identical coordinates')
    changed = iter(rotated)
    return [None if v is None else next(changed) for v in values], operation


def read_pinned(path, sha256):
    data = (ROOT / path).read_bytes()
    if digest(data) != sha256:
        raise ValueError(f'{path} SHA-256 differs from the confirmatory protocol')
    return json.loads(data)


def verify_pair(entry, original, changed):
    header = entry['source_header']
    dimension = header.index(entry['source_dimension_field'])
    measure = header.index(entry['source_measurement_field'])
    rows = entry['source_rows']
    if entry['stratum'] == 'annual':
        rows = sorted(rows, key=lambda row: row[dimension])
    labels = [row[dimension] for row in rows]
    values = [json_number(number(row[measure])[0], entry['source_numeric_notation']) for row in rows]
    metadata = {key: value for key, value in original.items() if key != 'values'}
    if metadata != {key: value for key, value in changed.items() if key != 'values'}:
        raise ValueError('world metadata differs')
    if original['axes'][0]['labels'] != labels or original['values'] != [[v] for v in values]:
        raise ValueError('original coordinates differ from the complete source CSV')
    if any(len(row) != 1 for row in changed['values']):
        raise ValueError('changed object does not have one measurement per row')
    altered = [row[0] for row in changed['values']]
    missing = [i for i, value in enumerate(values) if value is None]
    if missing != [i for i, value in enumerate(altered) if value is None] or Counter(values) != Counter(altered):
        raise ValueError('intervention changes the missing mask or value multiset')
    if altered == values or altered != change(values, entry['stratum'], entry['rank_sha256'])[0]:
        raise ValueError('changed coordinates differ from the prescribed intervention')
    for world, vector in [('original', values), ('changed', altered)]:
        if digest(encoded(vector)) != entry['numeric_sha256'][world]:
            raise ValueError(f'{world} vector differs from source index')
    return dict(source_rows=len(rows), original_rows=len(values), changed_rows=len(altered),
                missing_rows_zero_based=missing, complete_source_coordinates=True,
                same_metadata=True, same_value_multiset=True, same_missing_mask=True,
                prescribed_intervention=True)


def generate(source_dir, out, offline=False, *, confirmatory=False):
    study = CONFIRMATORY if confirmatory else STUDY
    if confirmatory and out.resolve().is_relative_to(STUDY.resolve()):
        raise ValueError('confirmatory output must be outside the frozen transfer cohort')
    protocol_bytes = (study / 'protocol.json').read_bytes()
    rules = json.loads(protocol_bytes)
    protocol = rules['sources']
    prefix, per_stratum, open_per_stratum = PREFIX, 16, 2
    prior = {}
    if confirmatory:
        prior_rules = read_pinned(rules['prior_protocol'], rules['prior_protocol_sha256'])
        if prior_rules['sources'] != protocol:
            raise ValueError('confirmatory and transfer source releases differ')
        prior = read_pinned(rules['exclusion_index'], rules['exclusion_index_sha256'])
        prefix, per_stratum, open_per_stratum = rules['rank_prefix'], rules['per_stratum'], rules['open_per_stratum']
    revision = protocol['upstream_revision']
    csv_root = CSV_ROOT.format(revision)
    old_manifest = out / 'enrollment.json'
    known = json.loads(old_manifest.read_bytes())['csv_sha256'] if old_manifest.exists() else {}
    index, sentences, objects, open_objects, cases, rejected = {}, [], [], [], [], []
    archive_info, csv_hashes = {}, {}
    counts = Counter()
    prior_images = {row['img_id'] for row in prior.values()}
    used_ids = {row['upstream_id'] for row in prior.values()}
    used_csv_hashes = {row['csv_sha256'] for row in prior.values()}
    signatures = {sha for row in prior.values() for sha in row['numeric_sha256'].values()}
    fidelity = {}
    with ExitStack() as stack:
        archives = {}
        for name in ('tabular', 'vl_spec', 'scenegraphs'):
            p = source_dir / (name + '.zip')
            sha = digest(p.read_bytes())
            if sha != protocol[name + '_sha256']:
                raise ValueError(f'{name} archive SHA-256 differs from frozen protocol')
            archives[name] = stack.enter_context(ZipFile(p))
            archive_info[name] = dict(sha256=sha, url='https://vis.csail.mit.edu/vistext/' + p.name)
        test = json.loads(archives['tabular'].read('data_test.json'))
        first = {}
        for record in test:
            img = record['img_id']
            if record['split'] != 'test' or not re.fullmatch(r'[0-9]+', img):
                raise ValueError('unexpected official test identifier or split')
            if img not in first or record['caption_id'] < first[img]['caption_id']:
                first[img] = record
        ranked = sorted((digest((prefix + img).encode()), img) for img in first)
        rank = 0
        for rank, (rank_hash, img) in enumerate(ranked, 1):
            record = first[img]
            spec_member = f'vl_spec/{img}.vl.json'
            graph_member = f'scenegraphs/{img}.json'
            spec = json.loads(archives['vl_spec'].read(spec_member))
            candidate = dict(rank=rank, img_id=img, caption_id=record['caption_id'], data_url=spec['data'].get('url'))
            try:
                stratum, q, fields, titles = axes(spec)
                candidate['stratum'] = stratum
                require(counts[stratum] < per_stratum, 'stratum already filled; eligibility not evaluated')
                require(img not in prior_images, 'chart ID in prior exclusion index')
                upstream = source_id(spec)
                require(upstream not in used_ids, 'duplicate enrolled upstream table')
                csv_url = csv_root + upstream + '.csv'
                cache = source_dir / 'raw' / (upstream + '.csv')
                if cache.exists():
                    raw = cache.read_bytes()
                elif offline:
                    raise FileNotFoundError(f'offline replay requires {cache}')
                else:
                    with urlopen(csv_url, timeout=45) as response:
                        raw = response.read()
                    save(cache, raw)
                csv_hashes[upstream] = digest(raw)
                if upstream in known and known[upstream] != csv_hashes[upstream]:
                    raise ValueError(f'cached CSV hash differs from previous enrollment for {upstream}')
                if confirmatory:
                    require(csv_hashes[upstream] not in used_csv_hashes, 'duplicate enrolled source CSV bytes')
                table, raw_rows, header, notation = read_table(raw, fields, q, stratum)
                graph = json.loads(archives['scenegraphs'].read(graph_member))
                title, convention = verify_marks(graph, spec, record['datatable'], table, fields, titles, q, stratum)
                labels = sorted(table) if stratum == 'annual' else list(table)
                values = [json_number(table[label], notation) for label in labels]
                unit = f'{titles[q]} (percent as printed, %)' if notation == 'percent' else titles[q]
                altered, operation = change(values, stratum, rank_hash)
                hashes = {world: digest(encoded(series)) for world, series in [('original', values), ('changed', altered)]}
                require(signatures.isdisjoint(hashes.values()), 'numeric vector duplicates an enrolled world')
            except Ineligible as exc:
                rejected.append(dict(candidate, reason=str(exc)))
                continue
            counts[stratum] += 1
            signatures.update(hashes.values())
            used_ids.add(upstream)
            if confirmatory:
                used_csv_hashes.add(csv_hashes[upstream])
            scene = 'vistext-' + img
            caption = record['caption_L2L3']
            if not isinstance(caption, str) or not caption.strip():
                raise ValueError(f'missing published caption at {scene}')
            index[scene] = dict(candidate, upstream_id=upstream, url=csv_url, csv_sha256=csv_hashes[upstream],
                                spec_member=spec_member, graph_member=graph_member, rank_sha256=rank_hash,
                                stratum_index=counts[stratum], title=title, unit=unit, measurement_axis=titles[q],
                                source_header=header, source_rows=raw_rows, source_numeric_notation=notation,
                                row_order='ascending source year' if stratum == 'annual' else 'source CSV order',
                                rendered_labels=convention, numeric_sha256=hashes, intervention=operation,
                                caption_sha256=digest(caption.encode()))
            if confirmatory:
                index[scene].update(source_dimension_field=fields[1-q], source_measurement_field=fields[q])
            sentences.append(dict(id=record['caption_id'], scene=scene, alternatives=[caption]))
            axis_list = [dict(name=titles[1-q], type='temporal' if stratum == 'annual' else 'nominal', labels=labels),
                         dict(name='measurement', type='nominal', labels=[titles[q]])]
            for world, series in [('original', values), ('changed', altered)]:
                obj = dict(kind='matrix', field=title, unit=unit, axes=axis_list, values=[[v] for v in series])
                row = dict(scene=scene, world=world, obj=obj, facts='')
                objects.append(row)
                if counts[stratum] <= open_per_stratum:
                    open_objects.append(row)
                    cases.append(dict(id=f'{scene}/{world}/open', scene=scene, world=world,
                                      family='open_source', question=QUESTION, gold=None))
            if confirmatory:
                fidelity[scene] = verify_pair(index[scene], objects[-2]['obj'], objects[-1]['obj'])
            if counts['annual'] == counts['nominal'] == per_stratum:
                break
    if len(index) != 2 * per_stratum:
        raise ValueError(f'exhausted all {rank} ranked charts: annual={counts["annual"]}, '
                         f'nominal={counts["nominal"]}, required={per_stratum} each')
    outputs = {}
    for filename, rows in [('panel/test.objects.jsonl', objects), ('open/test.objects.jsonl', open_objects),
                           ('open/test.cases.jsonl', cases), ('sentences.jsonl', sentences)]:
        outputs[filename] = b''.join(encoded(row) + b'\n' for row in rows)
    outputs['source-index.json'] = json.dumps(index, ensure_ascii=False, indent=2).encode() + b'\n'
    if confirmatory:
        audit = dict(exclusion_index_sha256=rules['exclusion_index_sha256'], prior_charts=len(prior),
                     new_charts=len(index), distinct_images_across_cohorts=len(prior_images | {e['img_id'] for e in index.values()}),
                     distinct_upstream_ids_across_cohorts=len(used_ids), distinct_csv_hashes_across_cohorts=len(used_csv_hashes),
                     distinct_world_vectors_across_cohorts=len(signatures), charts=fidelity)
        outputs['input-fidelity.json'] = json.dumps(audit, ensure_ascii=False, indent=2).encode() + b'\n'
    manifest = dict(program='scripts/qwen_perception_vistext.py', version='1.2' if confirmatory else VERSION,
                    program_sha256=digest(Path(__file__).read_bytes()), protocol_sha256=digest(protocol_bytes),
                    citations=['Tang, Boggust & Satyanarayan (ACL 2023), VisText: A Benchmark for Semantically Rich Chart Captioning. https://aclanthology.org/2023.acl-long.401/',
                               'Kantharaj et al. (ACL 2022), Chart-to-Text: A Large-Scale Benchmark for Chart Summarization. https://aclanthology.org/2022.acl-long.277/'],
                    archives=archive_info, test_member='data_test.json', upstream_revision=revision, csv_url_base=csv_root,
                    csv_sha256=csv_hashes, test_captions=len(test), unique_test_images=len(first), rank_prefix=prefix,
                    ranks_visited=rank, later_ranks_not_examined=len(first)-rank, counts=dict(counts),
                    enrolled=list(index), rejected=rejected, open_scenes=[r['scene'] for r in open_objects if r['world']=='original'],
                    numeric_encoding='Compare CSV percentages to MIT marks as exact fractions, then expose the original printed percentage magnitude and its % unit. Empty source cells require a matching missing mark. JSON null preserves missing and zero is observed.',
                    numeric_hash_encoding='SHA-256 of compact UTF-8 JSON vector of all exposed values in object row order, including nulls.',
                    output_sha256={name: digest(data) for name, data in outputs.items()})
    if confirmatory:
        manifest.update(exclusion_index=rules['exclusion_index'], exclusion_index_sha256=rules['exclusion_index_sha256'])
        if out.resolve() != study.resolve():
            save(out / 'protocol.json', protocol_bytes)
    for name, data in outputs.items():
        save(out / name, data)
    save(out / 'enrollment.json', json.dumps(manifest, ensure_ascii=False, indent=2).encode() + b'\n')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, default=RELEASE)
    parser.add_argument('--out', type=Path, help='output directory (defaults to the selected cohort)')
    parser.add_argument('--confirmatory', action='store_true', help='enroll the disjoint field-frame confirmation panel')
    parser.add_argument('--offline', action='store_true', help='require each needed pinned CSV in the source cache')
    args = parser.parse_args()
    out = args.out or (CONFIRMATORY if args.confirmatory else STUDY)
    result = generate(args.source_dir, out, args.offline, confirmatory=args.confirmatory)
    print(json.dumps({k: result[k] for k in ('counts', 'ranks_visited', 'open_scenes', 'output_sha256')}, indent=2))
