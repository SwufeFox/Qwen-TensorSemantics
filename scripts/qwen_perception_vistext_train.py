"""Enroll the published-grounding cohort from official standard VisText training annotations."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
import re
from urllib.request import urlopen
from zipfile import ZipFile

if __package__:
    from . import qwen_perception_vistext as vt
else:
    import qwen_perception_vistext as vt


DATA = vt.STUDY.parent / 'published-grounding/data'
PREFIX = 'published-training-754/'
PER_STRATUM = 32
PROTOCOL_SHA = 'd875c14a1945368096784f1a9c1a6f409768263581f1b1f489a37f39425fce62'
PRIOR = ((vt.STUDY, 32, '44d79d424a3f2e17180e2d2fa738c90a3073f2b3b5b109df345dbda5554eca17'),
         (vt.CONFIRMATORY, 16, '1d48a4d2853ddfa2f5103ff3a8e9e6aaad0ddc95a65513d133275bbaff729d7c'))
HELD = ('data_validation.json', 'data_test.json', 'data_validation_altseed.json', 'data_test_altseed.json')
TRAIN = 'data_train.json'
CATALOG = 'L2L3_captions.json'


def pretty(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2).encode() + b'\n'


def caption_key(text):
    return vt.digest(' '.join(text.split()).casefold().encode())


def load_splits(archive):
    indexed = set(archive.namelist())
    result, inventory = {}, {}
    for name in (*HELD, TRAIN, CATALOG):
        if name not in indexed:
            raise ValueError(f'official archive is missing {name}')
        raw = archive.read(name)
        rows = json.loads(raw)
        if name != CATALOG:
            split = name.split('_')[1].split('.')[0]
            seen_captions = set()
            for row in rows:
                image, caption_id = row['img_id'], row['caption_id']
                if (row['split'] != split or not re.fullmatch(r'[0-9]+', image)
                        or not re.fullmatch(re.escape(image) + r'_[0-9]{2}', caption_id)
                        or caption_id in seen_captions):
                    raise ValueError(f'inconsistent split or caption identity in {name}: {caption_id}')
                seen_captions.add(caption_id)
        result[name] = rows
        inventory[name] = dict(sha256=vt.digest(raw), annotations=len(rows),
                               images=len({str(r['img_id']) for r in rows}))
    return result, inventory


def source_exclusions(splits, specs):
    by_image = defaultdict(list)
    for member in HELD:
        for image in sorted({r['img_id'] for r in splits[member]}):
            by_image[image].append(member)
    held_images = {}
    held_tables = set()
    for image, members in sorted(by_image.items()):
        name = f'vl_spec/{image}.vl.json'
        url = json.loads(specs.read(name))['data'].get('url') if name in specs.NameToInfo else None
        # Single- and multi-column datasets have separate upstream directories and overlapping filenames.
        resolvable = bool(isinstance(url, str) and re.fullmatch(r'(?:multiColumn/)?data/[0-9]+\.tsv', url))
        if resolvable:
            held_tables.add(url)
        held_images[image] = dict(members=members, data_url=url, resolved=resolvable)

    prior, index_hashes = {}, {}
    for directory, count, sha in PRIOR:
        path = directory / 'source-index.json'
        index = vt.read_pinned(path, sha)
        if len(index) != count:
            raise ValueError(f'unexpected chart count in {path}')
        index_hashes[path.relative_to(vt.ROOT).as_posix()] = sha
        for entry in index.values():
            img = entry['img_id']
            if (img in prior or img not in held_images or 'data_test.json' not in held_images[img]['members']
                    or held_images[img]['data_url'] != f"data/{entry['upstream_id']}.tsv"):
                raise ValueError(f'tested chart {img} is inconsistent with official sources')
            prior[img] = {k: entry[k] for k in ('caption_id', 'caption_sha256', 'upstream_id', 'csv_sha256', 'numeric_sha256')}
            prior[img]['published_caption_sha256'] = {}
            prior[img]['catalog_caption_sha256'] = []

    caption_keys = set()
    for member in (*HELD, TRAIN, CATALOG):
        for row in splits[member]:
            img = str(row['img_id'])
            if img not in prior:
                continue
            text = row['caption_L2L3']
            sha = vt.digest(text.encode())
            caption_keys.add(caption_key(text))
            if member == CATALOG:
                prior[img]['catalog_caption_sha256'].append(sha)
            else:
                captions = prior[img]['published_caption_sha256']
                if captions.setdefault(row['caption_id'], sha) != sha:
                    raise ValueError(f'conflicting split texts for {row["caption_id"]}')
    for image, entry in prior.items():
        if (entry['published_caption_sha256'].get(entry['caption_id']) != entry['caption_sha256'] or
                len(entry['catalog_caption_sha256']) != len(entry['published_caption_sha256'])):
            raise ValueError(f'inconsistent published caption inventory for {image}')
    audit = dict(split_members=list(HELD), held_images=held_images, held_table_ids=len(held_tables),
                 tested_source_index_sha256=index_hashes, tested=prior,
                 tested_caption_key_sha256=sorted(caption_keys),
                 caption_key='SHA-256 of UTF-8 casefolded L2L3 after whitespace collapse; saved captions are verbatim.')
    return audit, held_tables, caption_keys


def source_csv(source_dir, cache_dir, upstream, url, offline, known):
    filename = upstream + '.csv'
    for candidate in (cache_dir / filename, source_dir / 'raw' / filename):
        if candidate.exists():
            raw = candidate.read_bytes()
            break
    else:
        if offline:
            raise FileNotFoundError(f'offline replay requires {filename} in {cache_dir} or {source_dir / "raw"}')
        with urlopen(url, timeout=45) as response:
            raw = response.read()
    sha = vt.digest(raw)
    if upstream in known and known[upstream] != sha:
        raise ValueError(f'upstream CSV bytes differ from enrollment for {upstream}')
    if not (cache_dir / filename).exists():
        vt.save(cache_dir / filename, raw)
    return raw, sha


def make_pair(spec, graph, record, raw, stratum, q, fields, titles, rank_hash):
    table, raw_rows, header, notation = vt.read_table(raw, fields, q, stratum)
    title, convention = vt.verify_marks(graph, spec, record['datatable'], table, fields, titles, q, stratum)
    labels = sorted(table) if stratum == 'annual' else list(table)
    values = [vt.json_number(table[label], notation) for label in labels]
    altered, operation = vt.change(values, stratum, rank_hash)
    unit = f'{titles[q]} (percent as printed, %)' if notation == 'percent' else titles[q]
    axis_list = [dict(name=titles[1-q], type='temporal' if stratum == 'annual' else 'nominal', labels=labels),
                 dict(name='measurement', type='nominal', labels=[titles[q]])]
    pair, signatures = {}, {}
    for world, series in [('original', values), ('changed', altered)]:
        pair[world] = dict(kind='matrix', field=title, unit=unit, axes=axis_list, values=[[v] for v in series])
        signatures[world] = vt.digest(vt.encoded(series))
    entry = dict(stratum=stratum, rank_sha256=rank_hash, title=title, unit=unit, measurement_axis=titles[q],
                 source_dimension_field=fields[1-q], source_measurement_field=fields[q], source_header=header,
                 source_rows=raw_rows, source_numeric_notation=notation, rendered_labels=convention,
                 row_order='ascending source year' if stratum == 'annual' else 'source CSV order',
                 mark=spec['mark'], mark_layers=sum(1 for _ in vt.mark_groups(graph)),
                 datatable_sha256=vt.digest(record['datatable'].encode()), numeric_sha256=signatures,
                 intervention=operation)
    verification = vt.verify_pair(entry, **pair)
    missing = verification['missing_rows_zero_based']
    verification.update(source_dimension_wording=titles[1-q], source_measurement_wording=titles[q],
                        exposed_unit=unit, printed_numeric_notation=notation, total_cells=len(values),
                        observed_cells=len(values)-len(missing), missing_cells=len(missing),
                        missing_dimension_labels=[labels[i] for i in missing],
                        observed_zero_cells=values.count(0))
    return pair, entry, verification


def generate(source_dir, out, offline=False, cache_dir=None):
    out = out.resolve()
    cache_dir = (cache_dir or DATA / 'upstream').resolve()
    for path in [out, cache_dir]:
        if (any(path.is_relative_to(d.resolve()) or d.resolve().is_relative_to(path) for d, _, _ in PRIOR)
                or path.is_relative_to(source_dir.resolve())):
            raise ValueError('use a separate training output and cache outside the frozen source directories')
    release = vt.read_pinned(vt.STUDY / 'protocol.json', PROTOCOL_SHA)['sources']
    csv_root = vt.CSV_ROOT.format(release['upstream_revision'])
    frozen = DATA / 'enrollment.json'
    known = json.loads(frozen.read_bytes())['csv_sha256'] if frozen.exists() else {}
    objects, captions, index, fidelity, rejects = [], [], {}, {}, []
    counts, csv_hashes, archive_info = Counter(), {}, {}
    with ExitStack() as stack:
        archives = {}
        for name in ('tabular', 'vl_spec', 'scenegraphs'):
            path = source_dir / (name + '.zip')
            sha = vt.digest(path.read_bytes())
            if sha != release[name + '_sha256']:
                raise ValueError(f'{name} archive differs from pinned release')
            archives[name] = stack.enter_context(ZipFile(path))
            archive_info[name] = dict(sha256=sha, url='https://vis.csail.mit.edu/vistext/' + path.name)
        splits, inventory = load_splits(archives['tabular'])
        exclusions, held_tables, held_captions = source_exclusions(splits, archives['vl_spec'])
        first = {}
        for row in splits[TRAIN]:
            img = row['img_id']
            if img not in first or row['caption_id'] < first[img]['caption_id']:
                first[img] = row
        prior_entries = exclusions['tested'].values()
        used_ids = {e['upstream_id'] for e in prior_entries}
        used_csv = {e['csv_sha256'] for e in prior_entries}
        signatures = {s for e in prior_entries for s in e['numeric_sha256'].values()}
        ranked = sorted((vt.digest((PREFIX + img).encode()), img) for img in first)
        for rank, (rank_hash, img) in enumerate(ranked, 1):
            row = first[img]
            candidate = dict(rank=rank, rank_sha256=rank_hash, img_id=img, caption_id=row['caption_id'])
            spec_member = f'vl_spec/{img}.vl.json'
            graph_member = f'scenegraphs/{img}.json'
            try:
                vt.require(img not in exclusions['held_images'], 'chart in official validation or test')
                spec_raw = archives['vl_spec'].read(spec_member)
                spec = json.loads(spec_raw)
                candidate['data_url'] = spec['data'].get('url')
                vt.require(candidate['data_url'] not in held_tables, 'upstream table in official validation or test')
                stratum, q, fields, titles = vt.axes(spec)
                candidate['stratum'] = stratum
                vt.require(counts[stratum] < PER_STRATUM, 'stratum already filled; eligibility not evaluated')
                upstream = vt.source_id(spec)
                vt.require(upstream not in used_ids, 'duplicate tested or enrolled upstream table')
                caption = row['caption_L2L3']
                vt.require(isinstance(caption, str) and caption.strip(), 'empty published caption')
                vt.require(caption_key(caption) not in held_captions, 'published caption of tested table')
                url = csv_root + upstream + '.csv'
                raw, csv_hash = source_csv(source_dir, cache_dir, upstream, url, offline, known)
                csv_hashes[upstream] = csv_hash
                vt.require(csv_hash not in used_csv, 'duplicate tested or enrolled CSV bytes')
                graph_raw = archives['scenegraphs'].read(graph_member)
                pair, entry, checks = make_pair(spec, json.loads(graph_raw), row, raw, stratum, q, fields, titles, rank_hash)
                hashes = entry['numeric_sha256'].values()
                vt.require(signatures.isdisjoint(hashes), 'numeric vector duplicates tested or enrolled world')
            except vt.Ineligible as exc:
                rejects.append(dict(candidate, reason=str(exc)))
                continue
            counts[stratum] += 1
            used_ids.add(upstream)
            used_csv.add(csv_hash)
            signatures.update(hashes)
            scene = 'vistext-' + img
            objects.append(dict(id=scene, **pair))
            captions.append(dict(id=scene, caption=caption))
            index[scene] = dict(candidate, **{key: value for key, value in entry.items() if key not in candidate},
                                stratum_index=counts[stratum], upstream_id=upstream, url=url, csv_sha256=csv_hash,
                                spec_member=spec_member, spec_sha256=vt.digest(spec_raw), graph_member=graph_member,
                                graph_sha256=vt.digest(graph_raw), split_member=TRAIN, caption_sha256=vt.digest(caption.encode()))
            fidelity[scene] = checks
            if counts['annual'] == counts['nominal'] == PER_STRATUM:
                break
    if len(index) != 2 * PER_STRATUM:
        raise ValueError(f'exhausted official standard train with {dict(counts)}')
    if len(used_ids) != 48+len(index) or len(used_csv) != len(used_ids) or len(signatures) != 2*len(used_ids):
        raise ValueError('nonunique upstream, byte or world signature across training and prior cohorts')
    outputs = {'objects.jsonl': b''.join(vt.encoded(r) + b'\n' for r in objects),
               'captions.jsonl': b''.join(vt.encoded(r) + b'\n' for r in captions),
               'source-index.json': pretty(index), 'source-exclusions.json': pretty(exclusions),
               'input-fidelity.json': pretty(fidelity)}
    exposure = dict(training_charts=len(objects), published_captions=len(captions), object_worlds=2*len(objects),
                    source_rows=sum(c['source_rows'] for c in fidelity.values()),
                    observed_measurements=sum(c['observed_cells'] for c in fidelity.values()),
                    missing_measurements=sum(c['missing_cells'] for c in fidelity.values()),
                    observed_zeros=sum(c['observed_zero_cells'] for c in fidelity.values()))
    manifest = dict(program='scripts/qwen_perception_vistext_train.py', program_sha256=vt.digest(Path(__file__).read_bytes()),
                    source_helper='scripts/qwen_perception_vistext.py', source_helper_sha256=vt.digest(Path(vt.__file__).read_bytes()),
                    release_protocol_sha256=PROTOCOL_SHA, release=release, archives=archive_info,
                    split_inventory=inventory, train_member=TRAIN, rank_prefix=PREFIX, ranks_visited=rank,
                    unvisited_train_charts=len(first)-rank, per_stratum=PER_STRATUM, counts=dict(counts),
                    enrolled=list(index), rejected=rejects, exposure=exposure, csv_sha256=csv_hashes,
                    csv_cache='upstream/<upstream_id>.csv', csv_url_base=csv_root,
                    selection='Minimum published caption_id for each standard train image; ascending rank SHA-256 then image ID. Held-out image and upstream identity exclusions include both official seeds.',
                    input_scope='Title, axis wording, printed unit, complete dimension labels and one measurement per source row. Blank CSV cells map to null only with verified corresponding missing marks. Zero is observed. The published caption is a separate training target.',
                    numeric_hash_encoding='SHA-256 of compact UTF-8 JSON of the complete object-order vector, including nulls.',
                    output_sha256={name: vt.digest(data) for name, data in outputs.items()})
    for name, data in outputs.items():
        vt.save(out / name, data)
    vt.save(out / 'enrollment.json', pretty(manifest))
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, default=vt.RELEASE)
    parser.add_argument('--out', type=Path, default=DATA)
    parser.add_argument('--cache-dir', type=Path, default=DATA / 'upstream')
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    result = generate(args.source_dir, args.out, args.offline, args.cache_dir)
    print(json.dumps({k: result[k] for k in ('counts', 'ranks_visited', 'exposure', 'output_sha256')}, indent=2))
