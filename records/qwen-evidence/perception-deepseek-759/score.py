"""Replay 759 from archived responses and anonymous verdicts without serving any model."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import runpy
from statistics import median

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / 'perception-recheck-758'
FROZEN = ROOT.parent / 'perception-judgment-757/gpu/transfer757/text.json'
scoring = runpy.run_path(str(PRIOR / 'evaluation/workers/score.py'))
read, rows = scoring['read'], scoring['rows']


def groups(seq, key):
    result = defaultdict(list)
    for item in seq:
        result[item[key]].append(item)
    return result


def ledger():
    plan = read(ROOT / 'protocol.json')
    budgets = read(ROOT / 'budgets.json')
    records = rows(ROOT / 'responses.jsonl')
    stored = {r['request']: r for r in records}
    assert len(stored) == len(records)
    assert all(r['model'] == plan['base'] and r['finish'] in ('stop', 'length') for r in records)
    assert sha256((ROOT / 'protocol.json').read_bytes()).hexdigest() == budgets['protocol']
    for path, digest in [(ROOT / 'run.py', budgets['worker']), (ROOT / 'model.json', budgets['model_sha256']),
                         (Path(plan['source']), plan['protocol_sha256']),
                         (FROZEN, read(ROOT / 'review/rubrics.json')['frozen'])]:
        assert sha256(path.read_bytes()).hexdigest() == digest
    result = []
    for level, spec in budgets['conditions'].items():
        order = plan['bindings'] if level in ('direct', 'max') else [x for x in plan['bindings'] if x['arm'] == 'open']
        for binding, key in zip(order, spec['requests'], strict=True):
            result.append({**binding, **stored[key], 'level': level, 'id': level + '/' + binding['id']})
    assert set(stored) == {v['request'] for v in result}
    return result


def deliveries(records):
    items = []
    for r in records:
        text = (r['response'] or '').strip()
        marker, text = scoring['parse'](text) if r['draft'] else (None, text)
        items.append(dict(id=r['id'], arm=r['level'] + '/' + r['arm'], draft=r['draft'],
                          scene=r['scene'], world=r['world'], same=r['same'], decision=marker, text=text,
                          stop='eos' if r['finish'] == 'stop' else r['finish']))
    for r in read(FROZEN)['open']:
        items.append(dict(id='qwen/' + r['id'], arm='qwen/open', scene=r['scene'], world=r['world'],
                          draft=None, text=r['response'].strip(), stop=r['stop_reason']))
    assert len(items) == len({r['id'] for r in items})
    return items


def evidence_checks(items):
    checks = list(items)
    for v in items:
        if v['arm'].endswith('/open'):
            other = 'changed' if v['world'] == 'original' else 'original'
            checks.append(dict(v, id='cross/' + v['id'], world=other))
    return checks


def usage(records):
    bins = defaultdict(dict)
    for r in records:
        bins[r['level'] + '/' + r['arm']][r['request']] = r
    result = {}
    for key, unique in bins.items():
        v = list(unique.values())
        used = [t['usage'] for t in v]
        reason = [u['completion_tokens_details']['reasoning_tokens'] for u in used]
        visible = [u['completion_tokens'] - n for u, n in zip(used, reason, strict=True)]
        result[key] = dict(requests=len(v), stopped=sum(t['finish'] == 'stop' for t in v),
                           empty=sum(not (t['response'] or '').strip() for t in v),
                           input_tokens=sum(u['prompt_tokens'] for u in used),
                           reasoning_tokens=sum(reason), median_reasoning=median(reason), max_reasoning=max(reason),
                           remaining_completion_tokens=sum(visible), median_remaining_completion=median(visible),
                           request_seconds=sum(t['seconds'] for t in v), median_seconds=median(t['seconds'] for t in v),
                           api_cost=sum(u['cost'] for u in used), list_cost=sum(u['opencode']['list_cost'] for u in used),
                           allowance=sum(u['opencode']['allowance'] for u in used))
    return result


def openings(items, marks, role):
    results, by_window = {}, {}
    for arm, entries in groups((x for x in items if not x['draft']), 'arm').items():
        totals = Counter(n=len(entries))
        counts = defaultdict(int)
        pairs = defaultdict(list)
        four = defaultdict(list)
        for item in entries:
            i, scene = item['id'], item['scene']
            right = marks[role, i]
            usable = right['factual']
            window = scene.removeprefix('permuted-')
            counts[window] += usable
            pairs[scene].append(usable)
            four[window].append(usable)
            totals.update(dict(factual=usable, concise=usable and right['within_limit'],
                               delivered=bool(item['text']) and item['stop'] == 'eos',
                               bad_quote=right['false_quote'], scope=right['false_direction_or_scope'],
                               unsupported=right['unsupported_inference']))
            if arm.endswith('/open'):
                other = marks[role, 'cross/' + i]['factual']
                totals.update(dict(other_table=other, own_only=usable and not other,
                                   other_only=other and not usable, both_tables=usable and other))
        assert len(pairs) == 12 and all(len(v) == 2 for v in pairs.values())
        assert len(four) == 6 and all(len(v) == 4 for v in four.values())
        by_window[arm] = dict(counts)
        results[arm] = dict(totals, both_values=sum(map(all, pairs.values())),
                            all_four=sum(map(all, four.values())), by_window=dict(counts))
    diffs = {arm: scoring['signflip']({k: n - counts[k] for k, n in by_window['max/open'].items()})
             for arm, counts in by_window.items() if arm.endswith('/open') and arm != 'max/open'}
    return dict(arms=results, maximum_minus=diffs)


def revisions(outputs, before, marks, topics, role):
    result = {}
    for arm, entries in groups(outputs, 'arm').items():
        rows_by_draft = defaultdict(dict)
        totals = Counter(n=len(entries))
        for v in entries:
            key, uid = v['id'], v['draft']
            prior = before[role, uid + '-' + v['world']]['factual']
            after = marks[role, key]['factual']
            retained = topics[key]['retained']
            flag, keep = v['decision'] == 'REVISE', v['decision'] == 'KEEP'
            rows_by_draft[uid][v['same']] = dict(old=prior, revised=flag, kept=keep,
                                                grounded=after and retained)
            totals.update(dict(valid=flag or keep, original_valid=prior, detected=flag and not prior,
                               correct_keep=prior and keep, unnecessary=flag and prior,
                               missed=not prior and keep, factual=after, retained=retained,
                               corrected=not prior and after and retained,
                               detected_and_corrected=flag and not prior and after and retained,
                               changed_subject=after and not retained, corrupted=prior and not after,
                               preserved=prior and after and retained))
        eligible = [(a[True], a[False]) for a in rows_by_draft.values() if a[True]['old'] and not a[False]['old']]
        result[arm] = dict(totals, switches=len(eligible),
                           correct_switch=sum(a['kept'] and b['revised'] for a, b in eligible),
                           faithful_switch=sum(a['kept'] and a['grounded'] and b['revised'] and b['grounded']
                                               for a, b in eligible))
    return result


def reviewed(items, folder, tables):
    packets = read(folder / 'packets.json')
    for name, info in read(folder / 'key.json').items():
        assert packets[name]['table'] == tables[info['scene'], info['world']]
    return scoring['ratings'](folder, items)


def evidence_tables():
    # Reuse the exact human-readable tables that were used for grading the initial drafts.
    folder = PRIOR / 'review/drafts'
    original = read(folder / 'packets.json')
    audit = runpy.run_path(str(ROOT / 'audit.py'))
    panels = audit['tables']()
    assert audit['inventory']() == read(ROOT / 'interventions.json')
    note = ('\nIndependent numerical check of this table for the reviewer only. minus_zero_plus = number '
            'negative, zero and positive, in this order. F and G definitions follow the original table. '
            'Values rounded to five decimal places.\n')
    tables = {}
    for name, info in read(folder / 'key.json').items():
        key = info['scene'], info['world']
        numbers = audit['checks'](panels[key])
        tables[key] = original[name]['table'] + note + json.dumps(numbers, separators=(',', ':'))
    assert tables.keys() == panels.keys()
    return tables


def score():
    records = ledger()
    outputs = deliveries(records)
    first = evidence_checks([x for x in outputs if not x['draft']])
    followups = [x for x in outputs if x['draft']]
    checks = first + followups
    drafts, _, before = scoring['baseline']()
    tables = evidence_tables()
    facts = reviewed(first, ROOT / 'review/open', tables)
    facts.update(reviewed(followups, ROOT / 'review/revised', tables))
    topics = scoring['compare_topics'](ROOT / 'review/topic', drafts, followups)
    reports = {role: dict(open=openings(outputs, facts, role),
                          review=revisions(followups, before, facts, topics, role))
               for role in scoring['READINGS']}
    return dict(usage=usage(records), readings=reports,
                factual_agreement=sum(facts['primary', t['id']]['factual'] == facts['replicate', t['id']]['factual']
                                      for t in checks), checks=len(checks))


if __name__ == '__main__':
    print(json.dumps(score(), ensure_ascii=False, indent=2, allow_nan=False))
