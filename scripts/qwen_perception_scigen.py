"""Prepare an evaluation-only sample of complete numeric tables from the official SciGen test splits."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from scripts.qwen_perception_open_panel import QUESTION
from scripts.qwen_perception_vistext import Ineligible, json_number, number, require


REVISION = 'e4c169d910c076bbe5fd2e90e7c809d8ae2f7227'
SPLITS = {'CL': 'e52581a2d35bd1bbdc5866c3fdf64809912cbc79da571ff5603025bcde860e48',
          'Other': '626e3880164d3a91ddbc270beb6abdec6e3baa5a97d891c71effb620db56a14e'}
UPSTREAM = 'https://github.com/UKPLab/SciGen'
LICENSE = 'CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)'
ATTRIBUTION = 'SciGen, Moosavi, Rücklé, Roth and Gurevych (2021), and the cited paper authors.'


def fingerprint(value):
    return sha256(json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def label_name(value):
    return value.strip().removeprefix('[BOLD]').strip() if isinstance(value, str) else ''


def table(entry):
    header, rows = entry['table_column_names'], entry['table_content_values']
    require(isinstance(header, list) and len(header) >= 3 and isinstance(header[0], str), 'fewer than two named measurement columns')
    columns = [label_name(v) for v in header[1:]]
    require(all(columns) and all('[EMPTY]' not in c for c in columns) and len(set(columns)) == len(columns), 'missing or duplicate measurement header')
    require(isinstance(rows, list) and len(rows) >= 2 and len(rows) * len(columns) <= 512, 'matrix size outside enrolled range')
    require(all(isinstance(r, list) and len(r) == len(header) for r in rows), 'irregular complete table width')
    labels = [r[0] for r in rows]
    names = [label_name(label) for label in labels]
    require(all(n and '[EMPTY]' not in n and any(c.isalpha() for c in n) for n in names)
            and len(set(names)) == len(names), 'requires distinct named row categories')
    notation = {}
    values = []
    for row in rows:
        numerical = []
        for j, cell in enumerate(row[1:]):
            require(isinstance(cell, str), 'non-string source cell')
            try:
                value, fmt = number(cell)
            except Ineligible:
                raise Ineligible('qualified, missing or non-numeric measurement') from None
            require(value is not None, 'missing measurement in complete-matrix cohort')
            require(notation.setdefault(j, fmt) == fmt, 'mixed numeric notation within one column')
            numerical.append(json_number(value, fmt))
        values.append(numerical)
    require(any(row != values[0] for row in values[1:]), 'row reassignment is unobservable')
    require(isinstance(entry['table_caption'], str) and entry['table_caption'].strip(), 'absent published table caption')
    percentages = [header[j + 1] for j, fmt in notation.items() if fmt == 'percent']
    unit = 'Values on the printed scale of each column.'
    if percentages:
        unit += ' Percent signs appear in these source columns: ' + json.dumps(percentages, ensure_ascii=False) + '.'
    row_axis = header[0] if label_name(header[0]) not in ('', '[EMPTY]') else 'source row labels (unlabeled header)'
    axes = [dict(name=row_axis, type='nominal', labels=labels), dict(name='reported columns', type='nominal', labels=header[1:])]
    original = dict(kind='matrix', field=entry['table_caption'], unit=unit, axes=axes, values=values)
    return original, {**original, 'values': [values[-1], *values[:-1]]}


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def lines(path, entries):
    path.write_bytes(''.join(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n' for r in entries).encode())


def generate(source, out, *, exclude_index=None):
    index, ledger, refs, objects, open_objects, questions = {}, [], [], [], [], []
    previous = json.loads(exclude_index.read_text(encoding='utf-8')).values() if exclude_index else ()
    papers = {re.sub(r'v\d+$', '', item['source']['paper_id']) for item in previous}
    grids = {item['raw_grid_sha256'] for item in previous}
    texts = {item['description_sha256'] for item in previous}
    coverage = {}
    for split, checksum in SPLITS.items():
        name = f'test-{split}.json'
        content = (source / name).read_bytes()
        if sha256(content).hexdigest() != checksum:
            raise ValueError(f'{name} differs from the pinned SciGen split')
        data = json.loads(content)
        enrolled = eligible = 0
        reasons = Counter()
        ranked = sorted((sha256(f'expert-tables/760|{split}|{i}'.encode()).hexdigest(), i) for i in data)
        for rank, (rank_hash, i) in enumerate(ranked, 1):
            row = data[i]
            try:
                original, changed = table(row)
                require(isinstance(row['text'], str) and row['text'].strip(), 'no expert description')
                require(isinstance(row['paper_id'], str) and row['paper_id'].strip(), 'no source paper identifier')
            except Ineligible as error:
                reason = str(error)
            else:
                eligible += 1
                paper = re.sub(r'v\d+$', '', row['paper_id'])
                grid, text = fingerprint(original['values']), sha256(row['text'].encode()).hexdigest()
                if paper in papers or grid in grids or text in texts:
                    reason = 'already enrolled paper, numerical grid or description'
                elif enrolled == 8:
                    reason = 'split quota filled'
                else:
                    reason = 'enrolled'
                    enrolled += 1
                    papers.add(paper)
                    grids.add(grid)
                    texts.add(text)
                    scene = f'scigen-{split}-{i}'
                    index[scene] = dict(stratum=split, index=enrolled, source_id=i, rank=rank, rank_sha256=rank_hash,
                                        source_url=f'{UPSTREAM}/blob/{REVISION}/dataset/test/{name}',
                                        paper_url='https://arxiv.org/abs/' + row['paper_id'], source=row,
                                        raw_grid_sha256=grid, description_sha256=text,
                                        change='Each numeric row moves to the next named row, wrapping the last to the first.')
                    refs.append(dict(scene=scene, id=scene + '/author', alternatives=[row['text']]))
                    for world, obj in [('original', original), ('changed', changed)]:
                        sample = dict(scene=scene, world=world, obj=obj, facts='')
                        objects.append(sample)
                        if enrolled <= 2:
                            open_objects.append(sample)
                            questions.append(dict(id=f'{scene}/{world}/open', scene=scene, world=world,
                                                  question=QUESTION, family='open_source', gold=None))
            reasons[reason] += 1
            ledger.append(dict(split=split, source_id=i, rank=rank, rank_sha256=rank_hash, disposition=reason))
        coverage[split] = dict(published=len(data), structurally_eligible=eligible, enrolled=enrolled, reasons=dict(reasons))
    if not index:
        raise ValueError('no eligible complete scientific table')
    for sub in ('panel', 'open'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    lines(out / 'panel/test.objects.jsonl', objects)
    lines(out / 'open/test.objects.jsonl', open_objects)
    lines(out / 'open/test.cases.jsonl', questions)
    lines(out / 'sentences.jsonl', refs)
    lines(out / 'enrollment.jsonl', ledger)
    save(out / 'source-index.json', index)
    files = ('panel/test.objects.jsonl', 'open/test.objects.jsonl', 'open/test.cases.jsonl', 'sentences.jsonl', 'enrollment.jsonl', 'source-index.json')
    result = dict(revision=REVISION, official_test_sha256=SPLITS, coverage=coverage, distinct_papers=len(index),
                  source_scalars=sum(len(r['obj']['values']) * len(r['obj']['axes'][1]['labels']) for r in objects if r['world']=='original'),
                  attribution=ATTRIBUTION, dataset_license=LICENSE, dataset=UPSTREAM,
                  adaptation='Original text labels, published caption and original-scale values. Added complete row-vector reassignments as research controls. Both axes retain named source coordinates.',
                  artifacts={f: sha256((out / f).read_bytes()).hexdigest() for f in files})
    if exclude_index:
        result['excluded_prior_index_sha256'] = sha256(exclude_index.read_bytes()).hexdigest()
    save(out / 'manifest.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='directory containing the two pinned official JSON files')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--exclude-index', type=Path, help='exclude all papers, numeric grids and claims from a prior cohort')
    args = parser.parse_args()
    print(json.dumps(generate(args.source, args.out, exclude_index=args.exclude_index)['coverage'], indent=2))
