"""Small zero-training ChatTS transfer study on full, date-labelled matrices and one unordered set fixture."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.chatts_finance_panel import finance_cases, score_response
from scripts.chatts_inference import TS, finance_input, generate_answer, load_chatts, wire_fingerprint
from scripts.qwen_market_preflight import digest, read_industry_rows
from tensor_semantics.dataset import records


MODEL = 'bytedance-research/ChatTS-8B'
REVISION = '7216a84034063c2d394901fe45d20a1e8d773a1f'
SOURCE = 'e9278f00793c8b6d59f2ef6fd813af97d02ec601bfe8a835b111c6b65c1b24c6'


def json_file(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def longer_cases(path):
    from datetime import date

    if digest(path) != SOURCE:
        raise ValueError('industry ZIP checksum mismatch')
    names, rows, _ = read_industry_rows(path, date(2025, 1, 1), date(2025, 12, 31))
    dates, values = zip(*rows[:128], strict=True)
    raw = np.asarray(values, dtype=np.float64)
    if raw.shape != (128, 30) or not np.isfinite(raw).all():
        raise ValueError('expected the 128 actual, completely observed trading sessions')
    delta = raw[-1] - raw[0]
    trend = (int(np.flatnonzero(delta > 0)[0]), int(np.flatnonzero(delta < 0)[0]))
    corr = (1, len(names) - 1)
    order = np.argsort(raw[1:-1, 0], kind='stable') + 1
    day = dates[-1].isoformat()
    cases = []
    for task, targets in [('trend', trend), ('correlation', corr)]:
        for world in (0, 1):
            matrix = raw.copy()
            if task == 'trend' and world:
                matrix[:, targets] = raw[:, targets[::-1]]
            if task == 'correlation':
                for q, col in enumerate(targets):
                    interior = np.sort(raw[1:-1, col])
                    matrix[order, col] = interior if q == world else interior[::-1]
            for q, col in enumerate(targets):
                if task == 'trend':
                    question = f'Did the final trading day return exceed the first trading day return for {names[col]}?'
                    gold = bool(matrix[-1,col] > matrix[0,col]); coords = {'first':(0,col),'last':(127,col)}
                else:
                    question = f'Is the Spearman rank correlation of daily returns for {names[0]} and {names[col]} positive over these trading sessions? Use average ranks for ties.'
                    ranks = []
                    for series in (matrix[:,0], matrix[:,col]):
                        _, inv, counts = np.unique(series, return_inverse=True, return_counts=True)
                        ranks.append((np.cumsum(counts) - (counts + 1)/2)[inv])
                    rho = np.corrcoef(ranks)[0,1]; gold = bool(rho > 0); coords = {}
                    if abs(rho) < .8 or gold != (q == world):
                        raise ValueError('the interior-rank intervention failed')
                cases.append(dict(id=f'128/{day}/{task}/{world}/{q}', day=day, task=task, variant=world,
                                  question_index=q, question=question, dates=dates, assets=tuple(names), values=matrix,
                                  gold=gold, coords=coords, operands=(), units='percentage points',
                                  source='128 actual 2025 sessions; whole-column trend swap or endpoint-preserving interior rank reordering'))
    return cases


def matrix_id(values):
    mask = np.isfinite(values)
    cents = np.rint(np.where(mask, values, 0.) * 100).astype('<i4')
    return sha256(np.asarray(values.shape,dtype='<i4').tobytes() + cents.tobytes() + mask.tobytes()).hexdigest()


def archive_matrices(cases, out):
    matrices, index = {}, {}
    for case in cases:
        raw = case['values']; key = matrix_id(raw)
        if key not in matrices:
            matrices[key] = np.asarray(raw, dtype=np.float64)
            matrices[key+'_observed'] = np.isfinite(raw)
            index[key] = dict(dates=[d.isoformat() for d in case['dates']], industries=case['assets'], units=case['units'])
    np.savez_compressed(out/'matrices.npz', **matrices)
    json_file(out/'axes.json', index)


def selected(case, arm, days):
    if case['id'].startswith('128/'):
        return arm in ('native', 'summary')
    if arm == 'native':
        return True
    if arm == 'text':
        return case['task'] == 'compare' or case['day'] in days[case['task']][:2]
    return case['day'] == days[case['task']][0]


def vectors(model, tokenizer, processor, out):
    result = []
    for r in records('extension', {'train':1}):
        if r['family'] != 'vector' or r['condition'] not in ('base','elements','empty'):
            continue
        prompt = ('The element axis consists of unordered institutional estimates. The length at each date and asset '
                  'excludes padding. Ignore missing estimates inside the length and retain observed zero. '
                  'Evaluate vec_mean over those observed elements and report null for an empty set.\n'
                  + json.dumps(r['input'], separators=(',',':')) + '\nExpression: ' + json.dumps(r['query']['ast'])
                  + '\nReply with a JSON field "value" containing the result.')
        output = generate_answer(model, tokenizer, processor, prompt, [], max_new_tokens=128)
        gold = r['target']['answer']
        result.append(dict(id=r['id'], condition=r['condition'], raw_input=r['input'], ast=r['query']['ast'],
                           gold=gold, path='text-only unordered set', **output,
                           score=score_response({'task':'readback','gold':gold},output['completion'])))
    json_file(out/'vector.json',result)


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    cases = finance_cases(args.panel) + longer_cases(args.industry_zip)
    archive_matrices(cases, args.out)
    days = {t: sorted({c['day'] for c in cases if c['task']==t and not c['id'].startswith('128/')})
            for t in ('trend','correlation','compare','readback')}
    start = perf_counter(); model,tok,proc = load_chatts(args.source)
    loaded = perf_counter()-start
    preds = args.out/'predictions.jsonl'; counts = {}; cache = {}; reference_128 = {}
    first = next(c for c in cases if c['id'].startswith('128/'))
    full_text, _, _ = finance_input(first, 'text', proc)
    reference_128['full_text_input_tokens'] = wire_fingerprint(tok,proc,full_text,[])['text_tokens']
    reference_128['checkpoint_context_limit'] = model.config.max_position_embeddings
    with preds.open('w',encoding='utf-8') as stream:
        for arm in ('native','summary','blank','text'):
            completed = 0
            for case in cases:
                if not selected(case, arm, days):
                    continue
                prompt, series, meta = finance_input(case, arm, proc)
                prompt_hash = sha256(prompt.encode()).hexdigest()
                key = arm,prompt_hash
                reused = not series and arm in ('summary','blank') and key in cache
                if reused:
                    from_id, output = cache[key]
                else:
                    from_id = None
                    output = generate_answer(model,tok,proc,prompt,series,max_new_tokens=192)
                    if not series and arm in ('summary','blank'):
                        cache[key] = (case['id'],output)
                row = {k:case[k] for k in ('id','day','task','variant','question_index','question','gold','operands','coords','source')}
                row.update(arm=arm,matrix=matrix_id(case['values']),days=len(case['dates']),industries=len(case['assets']),
                           operand_routes={k:meta['industry_routes'][case['assets'][col]] for k,(_,col) in case['coords'].items()},
                           prompt_sha256=prompt_hash,cache_source=from_id,input_meta=meta,**output,
                           score=score_response(case,output['completion']))
                stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n'); stream.flush();completed+=1
                if completed % 12 == 0:
                    print('FINANCE_CASES',arm,completed,flush=True)
            counts[arm] = completed
            print('ARM_DONE',arm,completed,flush=True)
    vectors(model,tok,proc,args.out)
    json_file(args.out/'run.json', dict(model=MODEL, revision=REVISION, training_steps=0, counts=counts,
              source_sha256=digest(args.industry_zip), panel_sha256=digest(args.panel/'panel.npz'),
              matrix_sha256=digest(args.out/'matrices.npz'), predictions_sha256=digest(preds),
              reference_128=reference_128,load_seconds=loaded,wall_seconds=perf_counter()-start))
    print('FINANCE_DONE',counts,flush=True)


def width_control(args):
    args.out.mkdir(parents=True, exist_ok=True)
    model, tokenizer, processor = load_chatts(args.source)
    step = np.zeros(128)
    step[1:64], step[64:127] = -2., 2.
    opposite = np.where(step == 0, 0., -step)
    rng = np.random.default_rng(741)
    background = np.stack([np.r_[0., rng.permutation(step[1:-1]), 0.] for _ in range(30)])
    anchor, targets = 3, (14, 26)
    names = [f'Channel{i+1:02}' for i in range(30)]
    rows, payloads = [], {}
    for width, columns in [(3, [anchor, *targets]), (30, list(range(30)))]:
        for world in (0, 1):
            full = background.copy()
            full[anchor] = step
            full[targets[world]] = step
            full[targets[1-world]] = opposite
            values = full[columns]
            payloads[f'w{width}_v{world}'] = values
            prefix = 'The following signals share 128 ordered sampling times and the same units.\n'
            prefix += '\n'.join(f'{names[c]}: {TS}' for c in columns)
            for q, target in enumerate(targets):
                question = f'Is the correlation of {names[anchor]} and {names[target]} positive? Briefly describe their patterns, then finish with one JSON object containing the Boolean field "answer".'
                gold = bool(np.corrcoef(full[anchor], full[target])[0,1] > 0)
                observation = generate_answer(model,tokenizer,processor,prefix+'\n'+question,list(values),max_new_tokens=256)
                rows.append(dict(width=width, variant=world, question_index=q, question=question,
                                 series_order=[names[c] for c in columns], gold=gold, **observation,
                                 score=score_response({'task':'correlation','gold':gold},observation['completion'])))
        print('WIDTH_DONE',width,flush=True)
    for width in (3,30):
        for q in (0,1):
            a,b = [r for r in rows if r['width']==width and r['question_index']==q]
            if a['gold']==b['gold'] or a['input_ids_sha256']!=b['input_ids_sha256'] or a['ts_hidden_sha256']==b['ts_hidden_sha256']:
                raise ValueError('the number-of-series control failed to isolate the numeric input')
    np.savez_compressed(args.out/'signals.npz',**payloads)
    json_file(args.out/'predictions.json',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--industry-zip',type=Path)
    p.add_argument('--panel',type=Path)
    p.add_argument('--width-control',action='store_true')
    args=p.parse_args()
    if args.width_control:
        width_control(args)
    elif args.industry_zip and args.panel:
        run(args)
    else:
        p.error('financial evaluation requires --industry-zip and --panel')
