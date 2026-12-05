"""Frozen 4B/9B full-matrix readout, with label-free transfer and offline diagnostic probes."""
import argparse
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import date
import gc
import json
import re
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import torch
from transformers import AutoTokenizer

from scripts.qwen_market_preflight import digest, market_prompt_parts
from scripts.qwen_market_ranker import MARKET_LAYERS, _market_blocks
from scripts.qwen_modal_panel import decimal_window, make_panel
from scripts.qwen_patch_transfer import bridge, injected, input_rows, projectors, reconstruction
from scripts.qwen_reader_attribution import without_adapters
from scripts.qwen_readout import ridge, saved_layer
from scripts.qwen_sense_train import protected_rows, restore, write_json
from tensor_semantics.qwen import MODEL_ID, MODEL_9B, REVISIONS, chat_frame, load_qwen


def native_boolean(text):
    match = re.fullmatch(r'[ \t\r\n]*(true|false)[ \t\r\n]*\}?[ \t\r\n]*', text)
    return (match[1] == 'true') if match else None


@dataclass
class Request:
    day: str
    task: str
    variant: int
    question: int
    gold: bool
    before: list
    after: list
    blocks: torch.Tensor
    text: list | None
    positions: list | None = None


def tagged_payload(assets, days, values, encode, header):
    prefix, positions, text = list(header), [], []
    marker, = encode('@')
    for column, name in enumerate(assets):
        for start in range(0, len(days), 10):
            dates = [day.isoformat() for day in days[start:start + 10]]
            label = '\n' + name + ' | '
            prefix.extend(encode(label + ', '.join(dates) + ' = '))
            positions.append(len(prefix))
            prefix.append(marker)
            quotes = [row[column] for row in values[start:start + 10]]
            text.append(label + ', '.join(f'{d}={"null" if v is None else format(v, "f")}'
                                         for d, v in zip(dates, quotes, strict=True)))
    return prefix, positions, ''.join(text)


def encode_panel(groups, tokenizer, center, scale, text_days, *, tagged=False):
    before, after = chat_frame(tokenizer)
    encode = lambda s: tokenizer.encode(s, add_special_tokens=False)
    rows = []
    for group in groups:
        for variant in (0, 1):
            days, values = zip(*decimal_window(group, variant), strict=True)
            axes, payload, _ = market_prompt_parts(days, group.assets, values if group.day in text_days else None, center, scale)
            prefix = encode(before + axes)
            blocks = _market_blocks(values, center, scale)
            positions = None
            if tagged:
                prefix, positions, payload = tagged_payload(group.assets, days, values, encode, prefix)
            for j, question in enumerate(group.questions):
                suffix = '\n' + question + '\nReply with JSON using the Boolean field "answer".' + after + '{"answer":'
                text = encode(before + axes + payload + suffix) if group.day in text_days else None
                rows.append(Request(group.day, group.task, variant, j, group.gold[variant][j], prefix, encode(suffix), blocks, text, positions))
    return rows


def measure(rows, field='native', margin='margin'):
    result = {}
    for task in sorted({r['task'] for r in rows}):
        selected = [r for r in rows if r['task'] == task]
        groups = {}
        for r in selected:
            key = r['variant'], r['question']
            cells = groups.setdefault(r['day'], {})
            if key in cells:
                raise ValueError('duplicate tensor-question corner')
            cells[key] = r
        correct = lambda r: r[field] is not None and r[field] == r['gold']
        counts = dict(rows=len(selected), correct=sum(map(correct, selected)), invalid=sum(r[field] is None for r in selected),
                      groups=len(groups), all_four=0, numeric_pairs=0, query_pairs=0, pairs_per_axis=2*len(groups),
                      numeric_margin_order=0, numeric_margin_ties=0)
        for cells in groups.values():
            if set(cells) != {(0,0),(1,0),(0,1),(1,1)}:
                raise ValueError('incomplete tensor-question quartet')
            counts['all_four'] += all(map(correct, cells.values()))
            for j in (0, 1):
                a, b = cells[0,j], cells[1,j]
                if a['gold'] == b['gold'] or cells[j,0]['gold'] == cells[j,1]['gold']:
                    raise ValueError('unbalanced tensor or query intervention')
                counts['numeric_pairs'] += correct(a) and correct(b)
                counts['query_pairs'] += correct(cells[j,0]) and correct(cells[j,1])
                delta = (a[margin] - b[margin]) * (1 if a['gold'] else -1)
                counts['numeric_margin_order'] += delta > 0
                counts['numeric_margin_ties'] += delta == 0
        result[task] = counts
    return result


@torch.inference_mode()
def score(lm, tokenizer, cases, *, projector, mapping, norms, mode, traces, batch_size):
    device = lm.get_input_embeddings().weight.device
    embedding = lm.get_input_embeddings()
    ids = [tokenizer.encode(s, add_special_tokens=False) for s in ('true','false')]
    if any(len(x) != 1 for x in ids):
        raise ValueError('the native Boolean choices must each be one token')
    yes, no = (x[0] for x in ids)
    rows, hidden = [], {'before_lora': [], 'final': []}
    for start in range(0, len(cases), batch_size):
        batch = cases[start:start+batch_size]
        inputs, cache = [], {}
        for s in batch:
            if mode == 'text':
                inputs.append(embedding(torch.tensor(s.text, device=device)))
                continue
            if id(s.blocks) not in cache:
                if mode == 'blank':
                    numeric = embedding.weight.new_zeros((len(s.blocks), embedding.embedding_dim))
                else:
                    numeric = injected(projector, s.blocks.to(device), norms[0], norms[1], mapping)
                cache[id(s.blocks)] = numeric
            left, right = (embedding(torch.tensor(v, device=device)) for v in (s.before, s.after))
            if s.positions is None:
                inputs.append(torch.cat((left, cache[id(s.blocks)], right)))
            else:
                left[torch.tensor(s.positions, device=device)] = cache[id(s.blocks)]
                inputs.append(torch.cat((left, right)))
        lengths = torch.tensor([len(x) for x in inputs], device=device)
        x = torch.nn.utils.rnn.pad_sequence(inputs, batch_first=True)
        index = torch.arange(len(batch), device=device)
        mask = torch.arange(x.shape[1], device=device) < lengths[:, None] if len(batch) > 1 else None
        captured = []
        hook = saved_layer(lm.model.layers[MARKET_LAYERS[0]-1], captured) if traces else nullcontext()
        with hook:
            final = lm.model(inputs_embeds=x, attention_mask=mask, use_cache=False).last_hidden_state[index, lengths-1]
        if traces:
            earlier = captured.pop()
            earlier = earlier[0] if isinstance(earlier, tuple) else earlier
            hidden['before_lora'].append(earlier[index, lengths-1].float().cpu())
            hidden['final'].append(final.float().cpu())
        logits = lm.get_output_embeddings()(final).float()
        tokens = logits.argmax(1).tolist()
        margins = (logits[:, yes]-logits[:, no]).tolist()
        for s, token, diff, length in zip(batch, tokens, margins, lengths.tolist(), strict=True):
            spelling = tokenizer.decode([token], clean_up_tokenization_spaces=False)
            rows.append({'day':s.day,'task':s.task,'variant':s.variant,'question':s.question,'gold':s.gold,
                         'token_id':token, 'token_text':spelling, 'native':native_boolean(spelling),
                         'choice':diff>0 if diff else None, 'margin':diff, 'tokens':length})
    return rows, {k:torch.cat(x) for k,x in hidden.items() if x}


def probes(train, test, train_states, test_states, seed):
    reports = {}
    for layer, numbers in train_states.items():
        by_control = {'true_labels': [], 'shuffled': [], 'paired_difference': [], 'paired_difference_shuffled': []}
        for task in sorted({r['task'] for r in train}):
            tr = [i for i,r in enumerate(train) if r['task']==task]
            te = [i for i,r in enumerate(test) if r['task']==task]
            labels = torch.tensor([1. if train[i]['gold'] else -1. for i in tr])
            dates = sorted({train[i]['day'] for i in tr}); flips=set(Random(f'{seed}:{task}').sample(dates,len(dates)//2))
            sign = torch.tensor([-1. if train[i]['day'] in flips else 1. for i in tr])
            x, z = numbers[tr], test_states[layer][te]
            def paired_differences(a):
                # Each quartet is ordered [variant, question]. This probe requires both counterfactual inputs at test time.
                a = a.reshape(-1,2,2,a.shape[-1]);return (a - a.flip(1)).flatten(0,2)
            for name, paired, target in [('true_labels',False,labels),('shuffled',False,labels*sign),
                                         ('paired_difference',True,labels),('paired_difference_shuffled',True,labels*sign)]:
                scores = ridge(paired_differences(x) if paired else x, target[:,None], paired_differences(z) if paired else z).flatten().tolist()
                for idx, value in zip(te,scores,strict=True):
                    r=test[idx];r[f'{layer}_{name}']=value
                    by_control[name].append({**r,'probe':value>0 if value else None,'probe_margin':value})
        reports[layer] = {k:measure(v,'probe','probe_margin') for k,v in by_control.items()}
    return reports


def archive_panel(groups, out):
    values = np.stack([g.values for g in groups]); np.savez_compressed(out/'panel.npz', values=values, observed=np.isfinite(values))
    write_json(out/'panel.json',{'units':'percentage points','missing':'unobserved, explicit bit per cell',
               'values_sha256':digest(out/'panel.npz'),'groups':[{'day':g.day,'task':g.task,'dates':[d.isoformat() for d in g.dates],
               'assets':g.assets,'questions':g.questions,'gold':g.gold} for g in groups]})


def address_control(args, groups, settings, tokenizer, projector, mapping, norms, center, scale, device):
    days = set(sorted({g.day for g in groups})[:settings['native_text_windows']])
    groups = [g for g in groups if g.day in days and g.task in ('level', 'missing')]
    cases = encode_panel(groups, tokenizer, center, scale, days, tagged=True)
    lm = load_qwen(str(args.base9), REVISIONS[MODEL_9B], device, MARKET_LAYERS, False, attention_lora=True)
    lm.requires_grad_(False).eval()
    result = {'windows': sorted(days), 'runs': {}, 'wall_seconds': {}}
    path = args.out / 'predictions.jsonl'
    with without_adapters(lm), path.open('w', encoding='utf-8') as stream:
        for mode in ('trained', 'text'):
            start = perf_counter()
            rows, _ = score(lm, tokenizer, cases, projector=projector, mapping=mapping, norms=norms,
                            mode=mode, traces=False, batch_size=1)
            for r in rows:
                stream.write(json.dumps({'arm':'9b_tagged_' + mode, **r}, allow_nan=False) + '\n')
            result['runs'][mode] = measure(rows)
            result['wall_seconds'][mode] = perf_counter() - start
    result['predictions_sha256'] = digest(path)
    write_json(args.out / 'summary.json', result)
    print('ADDRESS_COMPLETE', result['runs'], flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('design','projectors','industry-zip','base4','base9','axis9','out'):
        p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--address-control', action='store_true', help='only the frozen 9B local-axis-label contrast')
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    design=json.loads(args.design.read_text());seed=design['seed'];device=torch.device('cuda');began=perf_counter()
    if digest(args.projectors)!=design['projectors_npz_sha256'] or digest(args.axis9)!=design['origin_9b']:
        raise ValueError('frozen projector or 9B checkpoint mismatch')
    panels={}
    for split in (('eval',) if args.address_control else ('fit','eval')):
        s=design[split];assets,rows=protected_rows(args.industry_zip,date.fromisoformat(s['start']),date.fromisoformat(s['end']))
        panels[split]=make_panel(assets,rows,count=s['disjoint_windows'],seed=seed)
    if not args.address_control:
        archive_panel(panels['eval'],args.out)
    sources=[args.base4,args.base9];models=[MODEL_ID,MODEL_9B]
    tokenizers=[AutoTokenizer.from_pretrained(str(src),revision=REVISIONS[name],use_fast=True) for src,name in zip(sources,models,strict=True)]
    norm=[]
    for src,tok in zip(sources,tokenizers,strict=True):
        at=tok.encode('@',add_special_tokens=False);assert len(at)==1
        norm.append(input_rows(src,at).norm().item())
    mapping,arbitrary,bridge_report=bridge(sources,tokenizers,design['bridge'],seed,device)
    weights=projectors(args.projectors,device)
    params=design['projectors']['trained']['normalization'];center,scale=params['center'],params['scale']
    if args.address_control:
        return address_control(args, panels['eval'], design, tokenizers[1], weights['trained'], mapping,
                               norm, center, scale, device)
    report={'seed':seed,'updates_to_lm_or_encoder':0,'bridge':bridge_report,'tasks_supervised_on_old_projector':['correlation'],
            'source_sha256':digest(args.industry_zip),'projectors_sha256':digest(args.projectors),'runs':{},'probes':{},'durations_seconds':{}}
    report['decision_protocol'] = 'Native argmax decoded with JSON whitespace; choice and margin use only bare true and false token IDs.'
    report['reconstruction']=reconstruction(panels['fit'],panels['eval'],weights,center,scale,norm,mapping,seed,device)
    write_json(args.out/'summary.json',report);print('REPRESENTATION',json.dumps(bridge_report),flush=True)
    text_days=set(sorted({g.day for g in panels['eval']})[:design['native_text_windows']]);output=args.out/'predictions.jsonl'
    with output.open('w',encoding='utf-8') as stream:
        for i,(name,src,tok) in enumerate(zip(models,sources,tokenizers,strict=True)):
            label='4b' if i==0 else '9b'; print('BACKBONE',label,flush=True)
            lm=load_qwen(str(src),REVISIONS[name],device,MARKET_LAYERS,False,attention_lora=True)
            lora={n:v for n,v in lm.named_parameters() if v.requires_grad};lm.requires_grad_(False).eval()
            train=encode_panel(panels['fit'],tok,center,scale,set());test=encode_panel(panels['eval'],tok,center,scale,text_days)
            def forward(cases,mode,*,capture=False):
                proj=weights['random' if mode=='random' else 'trained']; align=(arbitrary if mode=='arbitrary' else mapping) if i else None
                return score(lm,tok,cases,projector=proj,mapping=align,norms=norm,mode=mode,traces=capture,batch_size=1 if mode=='text' else 8)
            def record(mode, scored, started):
                k=label+'_'+mode
                for row in scored: stream.write(json.dumps({'arm':k,**row},allow_nan=False)+'\n')
                stream.flush();report['runs'][k]={'native':measure(scored), 'binary_choice':measure(scored,'choice')}
                report['durations_seconds'][k]=perf_counter()-started;write_json(args.out/'summary.json',report)
                print('SCORED',k,{t:m['all_four'] for t,m in report['runs'][k]['native'].items()},flush=True)
            with without_adapters(lm):
                started=perf_counter();train_rows,train_h=forward(train,'trained',capture=True);test_rows,test_h=forward(test,'trained',capture=True)
                report['probes'][label]=probes(train_rows,test_rows,train_h,test_h,seed);record('trained',test_rows,started)
                for mode in (['blank','random','text'] if i==0 else ['blank','random','arbitrary','text']):
                    started=perf_counter();subset=[r for r in test if r.day in text_days] if mode=='text' else test
                    scored,_=forward(subset,mode);record(mode,scored,started)
            if i:
                state=torch.load(args.axis9,weights_only=True,map_location='cpu')
                restore(lora,{k.removeprefix('qa.lm.'):v for k,v in state['weights'].items() if k.startswith('qa.lm.')})
                del state
                started=perf_counter();scored,_=forward(test,'trained');record('specialist_lora_on_generic_blocks',scored,started)
            del lm,lora,train_h,test_h;gc.collect();torch.cuda.empty_cache()
    report['predictions_sha256']=digest(output);report['wall_seconds']=perf_counter()-began
    write_json(args.out/'summary.json',report);print('GENERIC_COMPLETE',report['predictions_sha256'],flush=True)


if __name__=='__main__':main()
