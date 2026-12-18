"""Replay broad-claim recognition for unordered collections under the 762 rubric."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent / 'perception-interior-762'
external = runpy.run_path(str(ROOT.parent/'perception-open-775/score.py'))
earlier = runpy.run_path(str(PREV/'score.py'))
read, digest, rows = external['read'], external['digest'], external['rows']


def sources():
    plan = read(ROOT / 'protocol.json')
    recovery = read(ROOT/'evaluation/gpu-recovery.json')
    assert recovery['protocol'] == digest(ROOT/'protocol.json')
    assert recovery['corrected_launcher'] == digest(ROOT/'launch.py')
    tpu = read(ROOT/'evaluation/tpu-resources.json')['source_sha256'].copy()
    assert tpu.pop('records/qwen-evidence/perception-vector-778/launch.py') == recovery['original_launcher']
    assert all(digest(p) == h for p,h in tpu.items())
    inputs = plan['inputs'].copy()
    assert inputs[recovery['path']] == recovery['original']
    assert recovery['path'] == 'records/qwen-evidence/perception-open-775/gpu.py'
    inputs[recovery['path']] = recovery['corrected']
    assert all(digest(p)==h for p,h in inputs.items())
    cfg, panels = earlier['inputs']()
    assert all(plan[k]==cfg[k] for k in ('seed','worlds','sampling','context','question'))
    tables = read(ROOT/'objects.json')['industry']
    assert tables == {v['world']:v['obj'] for v in rows(PREV/'data/objects.jsonl') if v['scene']=='industry'}
    a,b = (tables[w] for w in plan['worlds'])
    assert a['kind'] == 'set' and dict(b,values=None) == dict(a,values=None)
    changes = 0
    for left,right in zip(a['values'],b['values'], strict=True):
        assert Counter(x for cell in left for x in cell) == Counter(x for cell in right for x in cell)
        assert list(map(len,left)) == list(map(len,right))
        changes += sum(Counter(l)!=Counter(r) for l,r in zip(left,right,strict=True))
    values = [x for row in a['values'] for cell in row for x in cell]
    facts = read(PREV/'data/audit.json')['industry']
    assert (len(values),values.count(0),changes)==(facts['observations'],facts['zeros'],facts['changed_cells'])
    return plan,panels


def verify(model):
    plan,_ = sources()
    data = external['verify_collection'](model,ROOT,plan)
    if model == '9B':
        new = read(ROOT/'output/tpu/summary.json')
        old = read(PREV/'output/summary.json')
        assert new['suffix']==old['suffix'] and new['eos']==old['eos']
        for world,entry in new['checks']['industry'].items():
            for k in ('text','soft'):
                assert entry['embedding_sha256'][k] == old['checks']['industry'][world]['embedding_sha256'][k]
    return data


def score(tpu_only=False):
    cfg, tables = sources()
    answers = verify('9B')
    if not tpu_only:
        answers.update(verify('27B'))
    old = earlier['score']()['assignments']
    review = read(ROOT/'review/rule.json')
    assert review['protocol']==digest(ROOT/'protocol.json') and review['source_sha256']==digest(PREV/'review/rubric.json')
    review_data = read(ROOT/'review/tpu-audit.json')
    if not tpu_only:
        for field, items in read(ROOT/'review/gpu-audit.json').items():
            assert not (items.keys() & review_data[field].keys())
            review_data[field].update(items)
    keys, votes, audit = [review_data[k] for k in ('keys','votes','manual')]
    assert keys.keys()==votes.keys() and set(answers)==set(audit)
    assert set(keys)=={key+'|'+role for key in answers for role in review['roles']}
    groups = {('Max' if k=='max' else '9B/'+k):v['industry'] for k,v in old.items()}
    for key, row in answers.items():
        assert audit[key]['sha256'] == sha256(row['response'].strip().encode()).hexdigest()
        sides, ballots, correct = set(), [], []
        for role in review['roles']:
            reader = key + '|' + role
            mapping, rating = keys[reader], votes[reader]
            assert mapping['id']==key and {mapping['A'],mapping['B']}==set(cfg['worlds'])
            sides.add(mapping['A'])
            packet = dict(A=tables['industry/'+mapping['A']], B=tables['industry/'+mapping['B']],answer=row['response'].strip())
            assert sha256(json.dumps(packet,ensure_ascii=False,allow_nan=False).encode()).hexdigest()==mapping['sha256']
            ballots.append(mapping.get(rating['choice'],rating['choice']))
            correct.append(rating['factual_A' if row['world']==mapping['A'] else 'factual_B'])
        assert sides==set(cfg['worlds'])
        vote = ballots[0] if ballots[0]==ballots[1] else 'DISAGREE'
        item = dict(selection=vote)
        if not row.get('mask'):
            delivered = row['stop']=='eos' and bool(row['response'].strip())
            item.update(own=delivered and vote==row['world'], factual_both_orders=delivered and all(correct))
        arm = key.split('|')[0]+'/'+row['id'].split('/')[0]
        groups.setdefault(arm,{})[row['world']] = item
    pair = {k:all(r['own'] for r in records.values()) for k,records in groups.items() if set(records)==set(cfg['worlds'])}
    return dict(scope='tpu_only' if tpu_only else 'complete', physical_new=len(answers), eos=sum(v['stop']=='eos' for v in answers.values()),
                observations=read(PREV/'data/audit.json')['industry'], assignments=groups,paired=pair)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tpu-only', action='store_true', help='Replay the 9B Vector results and existing references.')
    print(json.dumps(score(parser.parse_args().tpu_only),ensure_ascii=False,indent=2,allow_nan=False))
