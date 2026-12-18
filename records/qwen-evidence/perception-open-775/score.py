"""Check the paired external cohorts without using a single reference answer as the target."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from struct import pack

ROOT = Path(__file__).resolve().parent
REF = ROOT.parent / 'perception-qwen27-771'
PREV = ROOT.parent / 'perception-744'


def read(path):
    return json.loads(Path(path).read_bytes())


def rows(path):
    return list(map(json.loads,Path(path).read_bytes().splitlines()))


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def sources():
    cfg = read(ROOT / 'protocol.json')
    assert all(digest(n) == expected for n, expected in cfg['inputs'].items())
    data = read(ROOT / 'objects.json')
    for scene, source in zip(cfg['scenes'], [PREV / 'vistext-transfer',PREV / 'scigen-transfer/data'], strict=True):
        candidates = rows(source / 'panel/test.objects.jsonl')
        used = {v['scene'] for v in rows(source / 'open/test.objects.jsonl')}
        assert scene == next(v['scene'] for v in candidates if v['scene'] not in used and v['world'] == 'original'
                             and (v['obj']['axes'][0]['type'] == 'temporal' if scene.startswith('vistext')
                                  else v['obj']['axes'][0]['type'] == 'nominal' and len(v['obj']['values'][0]) > 1))
        assert data[scene] == {v['world']:v['obj'] for v in candidates if v['scene']==scene}
        a, b = (data[scene][w] for w in cfg['worlds'])
        assert dict(a, values=None) == dict(b, values=None)
        x = a['values']
        assert b['values'] == (x[::-1] if scene.startswith('vistext') else x[-1:] + x[:-1])
    return cfg,data


def archive(dest):
    summary = read(dest / 'summary.json')
    assert all(digest(dest / n) == h for n,h in read(dest/'receipt.json')['remote_sha256'].items())
    assert digest(dest/'predictions.jsonl') == summary['predictions']
    outputs = rows(dest/'predictions.jsonl')
    assert summary['completed'] == [v['id'] for v in outputs] and len(set(summary['completed'])) == len(outputs)
    return summary, outputs


def token_checks(row, cfg, meta):
    assert row['seed'] == cfg['seed'] and row['thinking']
    assert row['input_positions'] + row['generation_budget'] == cfg['context'] == 262144
    assert row['output_tokens'] == row['reasoning_tokens'] + row['visible_tokens'] + int(row['thinking_final_start'] is not None) + int(row['stop']=='eos')
    assert row['visible_tokens'] == len(row['final_ids']) and row['output_tokens'] <= row['generation_budget']
    assert (row['stop'] == 'eos') == (row['eos_id'] in meta['eos'])
    assert row['stop'] == 'eos' or (row['stop']=='context' and row['output_tokens']==row['generation_budget'])


def verify(model):
    cfg, _ = sources()
    return verify_collection(model, ROOT, cfg)


def verify_collection(model, folder, cfg):
    prompts = read(folder / 'evaluation/prompts.json')
    tpu = model == '9B'
    dest = folder / 'output' / ('tpu' if tpu else 'gpu')
    meta, observations = archive(dest)
    assert meta['protocol'] == digest(folder/'protocol.json') and meta['objects'] == digest(folder/'objects.json')
    assert meta['prompts'] == digest(folder/'evaluation/prompts.json')
    assert set(meta['eos']) == set(prompts['eos']) == {248044,248046}
    if tpu:
        assert read(dest/'calibration.json') == read(ROOT.parent/'perception-labels-772/output/calibration.json')
        assert meta['suffix'] == prompts['suffix']
    else:
        weights = read(REF/'protocol.json')['weights']
        assert meta['weights']['sha256'] == weights['sha256']
        assert meta['weights']['bytes'] == weights['size']
        assert meta['engine'] == read(REF/'protocol.json')['engine']
        assert all(d['cosine'] > 0.999 and d['total_variation'] < 0.01
                   for d in read(dest/'calibration.json')['native_transfer'].values())
    plan = [(name,scene,w) for name in cfg['arms'][model] for scene in cfg['scenes']
            for w in (cfg['worlds'][:1] if name=='hidden' else cfg['worlds'])]
    values = {}
    for row, (name,scene,world) in zip(observations, plan, strict=True):
        masked = name == 'hidden'
        panel = f"{scene}/{'hidden' if masked else world}/single"
        assert row['world'] == world and row['scene'] == scene
        ids = prompts['ids'][panel]
        assert ids[-len(prompts['suffix']):] == prompts['suffix']
        if tpu:
            assert row['id']==f'{name}/{scene}/{world}/open' and row['label']==name and not row['language']
            assert row['arm']==dict(text='text', continuous='soft',digits='place')[name]
            a,b = (meta['checks'][scene][w] for w in cfg['worlds'])
            assert a['embedding_sha256'][row['arm']] != b['embedding_sha256'][row['arm']]
            assert row['object_positions'] == a['positions'][row['arm']] == b['positions'][row['arm']]
            assert row['input_positions'] == row['object_positions'] + len(prompts['suffix'])
        else:
            assert row['condition'] == name and row['id'] == name + '/' + panel and row['mask'] == masked
            field = 'carrier_ids_sha256' if name == 'digits' else 'prompt_uint32_le_sha256'
            assert row[field] == sha256(pack(f'<{len(ids)}I',*ids)).hexdigest()
            if name == 'digits':
                assert row['vector_sha256'] == meta['checks'][panel]['sha256']
        if name != 'continuous':
            assert len(ids) == row['input_positions']
        token_checks(row,cfg,meta)
        values[model+'|'+row['id']] = row
    return values


def facts(obj):
    rows = obj['values']
    labels = obj['axes'][0]['labels']
    if obj['axes'][0]['type'] == 'temporal':
        series = [v[0] for v in rows]
        return dict(nonpositive={k:v for k,v in zip(labels,series,strict=True) if v <= 0},
                    positive=sum(v > 0 for v in series), count=len(series),
                    peak=labels[series.index(max(series))], trough=labels[series.index(min(series))])
    def direction(row):
        if all(x < y for x,y in zip(row,row[1:])):
            return '+'
        if all(x > y for x,y in zip(row,row[1:])):
            return '-'
        return '~'
    return dict(trends=''.join(direction(row) for row in rows), endpoints=[[v[0],v[-1]] for v in rows])


def grade(values, folder=ROOT):
    data = read(ROOT/'objects.json')
    tags, votes = {}, {}
    for model in {k.split('|')[0].lower() for k in values}:
        tags.update(read(folder / 'review' / f'claims-{model}.json'))
        votes.update(read(folder / 'review' / f'readings-{model}.json'))
    assert set(values)==set(tags)==set(votes)
    expected = read(folder / 'review/rule.json')['roles']
    assert len(expected) == 2 and len(set(expected)) == 2
    outputs, decisions = {}, {}
    for key,v in values.items():
        model, response_id = key.split('|')
        claim = tags[key]
        assert sha256(v['response'].strip().encode()).hexdigest()==claim['sha256']
        assert set(votes[key]) == set(expected)
        hidden = v.get('mask',False)
        vote_support = []
        for role, dec in votes[key].items():
            odd = sha256(('775|'+key+'|'+role).encode()).digest()[0]%2
            order = ('original','changed')[::(-1 if odd else 1)]
            assert order[0] == dec['table_x']
            code = dec['reading']['choice']
            assert dec['choice'] == dict(zip('XY',order)).get(code,code)
            vote_support.append(dec['choice'] == v['world'])
        good = not hidden and claim['identifies']==v['world'] and v['stop']=='eos'
        scene = v['scene']
        label = model + '/' + response_id.split('/')[0]
        item = dict(grounded=good,strict=good and not claim['errors'],both_readers=not hidden and all(vote_support),
                    input_positions=v['input_positions'],output_tokens=v['output_tokens'],seconds=v['seconds'],stop=v['stop'])
        if scene.startswith('scigen') and not hidden:
            # Secondary, after inspecting the replies. Count all five rows to expose one-row successes.
            truth = facts(data[scene][v['world']])['trends']
            trends = claim['trends']
            assert len(trends)==len(truth) and set(trends) <= set('+-~?0')
            item.update(rows_correct=sum(a==b for a,b in zip(truth,trends,strict=True)),
                        rows_mentioned=sum(a!='?' for a in trends), trends=trends)
        outputs.setdefault(label,{}).setdefault(scene,{})['hidden' if hidden else v['world']] = item
    for label,panels in outputs.items():
        if label.endswith('/hidden'):
            assert all(list(views)==['hidden'] for views in panels.values())
            continue
        for scene,views in panels.items():
            assert set(views)=={'original','changed'}
            decisions.setdefault(label,{})[scene] = {k: all(v[k] for v in views.values()) for k in ('grounded','strict','both_readers')}
    return dict(answers=outputs, paired=decisions, evidence={scene:{name:facts(obj) for name,obj in views.items()} for scene,views in data.items()},
                calls=len(values),eos=sum(v['stop']=='eos'for v in values.values()))


def score(models=('9B', '27B')):
    return grade({k:v for model in models for k,v in verify(model).items()})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--model', choices=('9B', '27B'), help='only replay this remote cohort')
    args = cli.parse_args()
    result = score([args.model]) if args.model else score()
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
