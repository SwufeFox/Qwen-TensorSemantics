"""Replay corrected 756 decisions and 757 minimal pairs using only saved raw outputs."""
from collections import Counter, defaultdict
import json
from math import fsum
from pathlib import Path
import runpy
from statistics import fmean


ROOT = Path(__file__).resolve().parents[2]
PRIOR = ROOT.parent / 'perception-view-756'
OLD = PRIOR / 'gpu/transfer756'
NEW = ROOT / 'gpu/transfer757'
SCORING = runpy.run_path(str(PRIOR / 'evaluation/workers/score.py'))


def read(path):
    return json.loads(path.read_bytes())


def grouped(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return groups


def amended():
    references = read(ROOT / 'evaluation/fields/references.json')
    patch = [v for mode in ('fields', 'fields-text') for v in read(NEW / (mode+'.json'))['choices']]
    assert len(patch) == 80
    result = {}
    for mode, previous in [('whole', 'continuations'), ('digits', 'digits'), ('both', 'both')]:
        expected = {s['scene'] for s in references[mode]}
        redo = {s['scene'] for s in references[mode+'_delta']}
        pair = ['continuations', 'text'] if previous == 'continuations' else [previous, previous+'-text']
        cached = [r for key in pair for r in read(OLD / (key+'.json'))['choices'] if r['scene'] in expected - redo]
        tasks = set(references[mode][0]['examples'])
        fresh = [r for r in patch if r['scene'] in redo and r['task'] in tasks]
        joined = cached + fresh
        keys = {(r['arm'], r['scene'], r['task'], r['layout'], r['world']) for r in joined}
        assert len(keys) == len(joined) == 5 * len(expected) * len(tasks) * 4
        assert {r['scene'] for r in joined} == expected and {r['task'] for r in joined} == tasks
        if mode != 'whole':
            blocked = defaultdict(list)
            for r in joined:
                if r['arm'] == 'masked':
                    blocked[r['scene'], r['task'], r['layout']].append((r['option_logits'], r['top1']))
            assert len(blocked) == len(expected)*4 and all(a == b for a, b in blocked.values())
        scores = SCORING['continuations'](joined)
        result[mode] = dict(cached=len(cached), new=len(fresh), scores=scores)
        if mode == 'both':
            result['paired'] = SCORING['paired_order'](scores)
            result['visible'] = joined
    return result


def sign(value):
    return int(value > 0) - int(value < 0)


def compare_scores(record, previous):
    a, b = record['candidates']
    i = int(record['world'] == 'changed')
    assert a['ids'][1:] == b['ids'][1:] and a['ids'][0] != b['ids'][0]
    assert previous['options'] == [a['ids'][0], b['ids'][0]] and previous['shared'] == len(record['shared'])
    assert len(a['logp']) == len(b['logp']) == len(a['ids']) == len(b['ids'])
    # The two complete continuations have equal lengths. Summed and length-normalized scores agree in sign.
    correct, other = (b, a) if i else (a, b)
    gaps = [p - q for p, q in zip(correct['logp'], other['logp'], strict=True)]
    first = previous['option_logits'][i] - previous['option_logits'][1-i]
    scores = dict(previous=first, first=gaps[0], sentence=fsum(gaps[:-1]), eos=fsum(gaps))
    return dict(arm=previous['arm'], scene=previous['scene'], task=record['task'], world=i,
                layout=previous['layout'], scores=scores, suffix=fsum(gaps[1:-1]), end=gaps[-1],
                fork_equal=a['option_logits'] == b['option_logits'] and a['top1'] == b['top1'],
                top_changed=a['top1'] != previous['top1'], first_score_change=gaps[0]-first,
                continuation_first=record['continuation']['token_ids'][0] if 'continuation' in record else None,
                top1=previous['top1'], options=previous['options'])


def summarize(rows, key):
    windows = grouped(rows, 'scene')
    output = {}
    for name, group in windows.items():
        assert len(group) == 8
        ordered = {(r['task'], r['layout'], r['world']): r['scores'][key] for r in group}
        assert len(ordered) == 8
        comparisons = [[ordered[task, layout, world] for world in (0, 1)]
                       for task in ('forward', 'reverse') for layout in (0, 1)]
        reverse = [[ordered[task, layout, world] for task in ('forward', 'reverse')]
                   for layout in (0, 1) for world in (0, 1)]
        margins = list(ordered.values())
        output[name] = dict(correct=sum(v > 0 for v in margins), ties=margins.count(0),
                            positive=sum(a+b > 0 for a, b in comparisons), both=sum(min(q) > 0 for q in comparisons),
                            subject_both=sum(min(q) > 0 for q in reverse), strict_eight=int(min(margins) > 0))
    totals = {field: sum(x[field] for x in output.values()) for field in next(iter(output.values()))}
    return dict(**totals, windows=output)


def interior():
    scores = {}
    rows = []
    for arm in read(ROOT / 'evaluation/inference-plan.json')['arms']:
        group = []
        for r in read(NEW / 'interior' / (arm + '.json'))['scored']:
            left, right = r['candidates']
            assert left['ids'][0] != right['ids'][0] and left['ids'][1:] == right['ids'][1:]
            assert left['option_logits'] == right['option_logits'] and left['top1'] == right['top1']
            assert len(left['logp']) == len(left['ids']) == len(right['logp'])
            i = int(r['world'] == 'changed')
            signum = 1 - 2*i
            diff = [signum * (a - b) for a, b in zip(left['logp'], right['logp'], strict=True)]
            row = dict(arm=arm, scene=r['scene'].removeprefix('permuted-'), task=r['task'],
                       layout=int(r['scene'].startswith('permuted-')), world=i,
                       scores=dict(first=diff[0], sentence=fsum(diff[:-1]), eos=fsum(diff)))
            group.append(row)
        assert len(group) == 64
        rows.extend(group)
        scores[arm] = {k: summarize(group, k) for k in ('first', 'sentence', 'eos')}
    return dict(score=scores, records=rows)


def replay():
    old = amended()
    index = {(r['arm'], r['scene'], r['task'], r['world'], r['layout']): r for r in old['visible']}
    records = []
    scores = {}
    for arm in old['paired']:
        rows = []
        for r in read(NEW / (arm+'.json'))['scored']:
            layout = int(r['scene'].startswith('permuted-'))
            source = r['scene'].removeprefix('permuted-')
            w = int(r['world'] == 'changed')
            ref = index.pop((arm, source, r['task'], w, layout))
            rows.append(compare_scores(r, ref))
        assert len(rows) == 64
        if arm == 'masked':
            masked = {(r['scene'], r['task'], r['layout'], r['world']): r['scores'] for r in rows}
            for (s, t, j, k), values in masked.items():
                assert all(v == -masked[s, t, j, 1-k][key] for key, v in values.items())
        audits = dict(forks_identical=sum(r['fork_equal'] for r in rows),
                      changed_top=sum(r['top_changed'] for r in rows),
                      first_sign_delta=sum(sign(r['scores']['previous']) != sign(r['scores']['first']) for r in rows),
                      mean_first_abs_change=fmean(abs(r['first_score_change']) for r in rows),
                      sentence_gained=sum(r['scores']['sentence'] > 0 >= r['scores']['first'] for r in rows),
                      sentence_lost=sum(r['scores']['first'] > 0 >= r['scores']['sentence'] for r in rows),
                      prior_first_matches=sum(r['continuation_first'] == r['top1'] for r in rows),
                      unrestricted_first_is_option=sum(r['continuation_first'] in r['options'] for r in rows),
                      unrestricted_first_counts=Counter(r['continuation_first'] for r in rows if r['continuation_first'] is not None))
        scores[arm] = dict(audit=audits, **{k: summarize(rows, k) for k in ('previous', 'first', 'sentence', 'eos')})
        assert scores[arm]['previous']['strict_eight'] == old['paired'][arm]['strict_eight']
        records.extend(rows)
    assert not index
    return dict(corrected=old, score=scores, records=records, interior=interior())


if __name__ == '__main__':
    print(json.dumps(replay(), ensure_ascii=False, indent=2, allow_nan=False))
