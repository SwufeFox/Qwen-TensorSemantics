"""Compare native probabilities of the same human caption on its original and changed table."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, median


STRATA = ('annual', 'nominal')
WORLDS = ('original', 'changed')


def unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f'duplicate JSON key {key!r}')
        obj[key] = value
    return obj


def records(path, expected_digest=None):
    checksum = sha256() if expected_digest is not None else None
    with path.open('rb') as stream:
        for line in stream:
            if checksum is not None:
                checksum.update(line)
            if line.strip():
                yield json.loads(line, object_pairs_hook=unique_keys)
    if checksum is not None and checksum.hexdigest() != expected_digest:
        raise ValueError(f'{path.name} SHA-256 differs from native summary')


def summarize(rows):
    margins = [r['margin_nats_per_token'] for r in rows]
    return dict(charts=len(margins), positive=sum(x > 0 for x in margins),
                zero=sum(x == 0 for x in margins), negative=sum(x < 0 for x in margins),
                mean_nats_per_token=mean(margins) if margins else None,
                median_nats_per_token=median(margins) if margins else None)


def score(directory, sentences, index, audit, *, strata=STRATA):
    if not strata or any(not isinstance(s, str) or not s.strip() for s in strata) or len(set(strata)) != len(strata):
        raise ValueError('expected distinct registered source strata')
    summary = json.loads((directory / 'summary.json').read_bytes(), object_pairs_hook=unique_keys)
    arms = summary['arms']
    if not isinstance(arms, dict) or not arms:
        raise ValueError('native summary needs a nonempty model registry')
    for field in ('sentences_sha256', 'likelihoods_sha256'):
        if not isinstance(summary[field], str):
            raise ValueError(f'invalid native summary field {field}')

    captions = {}
    ids = set()
    for row in records(sentences, summary['sentences_sha256']):
        scene, identity, alternatives = row['scene'], row['id'], row['alternatives']
        if (scene in captions or identity in ids or not isinstance(alternatives, list)
                or len(alternatives) != 1 or not isinstance(alternatives[0], str) or not alternatives[0].strip()):
            raise ValueError(f'expected one unique caption per scene, found {identity!r} for {scene!r}')
        captions[scene] = identity, alternatives[0]
        ids.add(identity)

    sources = json.loads(index.read_bytes(), object_pairs_hook=unique_keys)
    if not captions or not isinstance(sources, dict) or sources.keys() != captions.keys():
        raise ValueError('source index and sentences must cover the same nonempty set of scenes')
    for scene, source in sources.items():
        if source['stratum'] not in strata:
            raise ValueError(f'unregistered stratum for {scene!r}')

    audits = {}
    for row in records(audit):
        scene = row['scene']
        if (scene in audits or row['choice'] not in (*WORLDS, 'undetermined')
                or row['basis'] not in ('relationship', 'coordinate', 'none')
                or type(row['original_contradicted']) is not bool):
            raise ValueError(f'duplicate or invalid human audit for {scene!r}')
        audits[scene] = {key: row[key] for key in ('choice', 'basis', 'original_contradicted')}
    if audits.keys() != captions.keys():
        raise ValueError('audit and sentences must cover the same scenes')

    tokens = {}
    pairs = defaultdict(dict)
    for row in records(directory / 'likelihoods.jsonl', summary['likelihoods_sha256']):
        model, scene, world = row['model'], row['scene'], row['world']
        if (model not in arms or scene not in captions or world not in WORLDS
                or type(row['option']) is not int or row['option'] != 0
                or (row['id'], row['sentence']) != captions[scene]):
            raise ValueError(f'unregistered native score or caption mismatch for {(model, scene, world)}')
        token_ids, logps = row['token_ids'], row['token_logps']
        if (not isinstance(token_ids, list) or not token_ids
                or any(type(t) is not int or t < 0 for t in token_ids)
                or not isinstance(logps, list) or len(logps) != len(token_ids)
                or any(type(p) not in (int, float) or not math.isfinite(p) or p > 0 for p in logps)):
            raise ValueError(f'invalid native token scores for {(model, scene, world)}')
        if tokens.setdefault(scene, token_ids) != token_ids:
            raise ValueError(f'native token sequence differs for {scene!r}')
        value = mean(logps)
        if type(row['mean_logp']) not in (int, float) or row['mean_logp'] != value:
            raise ValueError(f'saved native mean differs for {(model, scene, world)}')
        pair = pairs[model, scene]
        if world in pair:
            raise ValueError(f'duplicate native score for {(model, scene, world)}')
        pair[world] = value

    per_chart = []
    results = {}
    for model, metadata in arms.items():
        rows = []
        for scene, (identity, _) in captions.items():
            pair = pairs.get((model, scene), {})
            if len(pair) != len(WORLDS):
                raise ValueError(f'incomplete native score pair for {(model, scene)}')
            rows.append(dict(model=model, scene=scene, id=identity, stratum=sources[scene]['stratum'],
                             audit=audits[scene], tokens=len(tokens[scene]), original_mean_logp=pair['original'],
                             changed_mean_logp=pair['changed'], margin_nats_per_token=pair['original'] - pair['changed']))
        if metadata['rows'] != len(WORLDS) * len(rows):
            raise ValueError(f'native summary row count differs for {model!r}')
        relational = [r for r in rows if r['audit']['choice'] == 'original' and r['audit']['basis'] == 'relationship']
        results[model] = dict(overall=summarize(rows),
                              by_stratum={s: summarize(r for r in rows if r['stratum'] == s) for s in strata},
                              relational=summarize(relational),
                              clean_relational_count=sum(not r['audit']['original_contradicted'] for r in relational),
                              numeric_sha256=metadata['numeric_sha256'], language_sha256=metadata['language_sha256'])
        per_chart.extend(rows)
    return dict(arms=results, per_chart=per_chart, sentences_sha256=summary['sentences_sha256'],
                likelihoods_sha256=summary['likelihoods_sha256'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('directory', 'sentences', 'index', 'audit', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--strata', nargs='+', default=STRATA, help='registered source partitions, in report order')
    args = parser.parse_args()
    result = score(args.directory, args.sentences, args.index, args.audit, strata=args.strata)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
