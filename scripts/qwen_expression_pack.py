"""Freeze source matrices, independent answer keys and actual model inputs for the mean/delta pilot."""
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from scripts.qwen_expression_panel import build_panel, matrix_view
from scripts.qwen_literal_alignment import load_value_adapter, spelling
from scripts.qwen_market_preflight import digest
from scripts.qwen_tensor_layout import Layout, decode_text_layout, render_layout
from tensor_semantics.qwen import MODEL_9B, REVISIONS, chat_frame


ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / 'records/qwen-evidence'
PREPARED = STUDIES / 'expression-transfer/seed743'
BASE_MANIFEST = STUDIES / 'full-matrix-qa/9b-a100-seed741/download.json'
OLD_ADAPTER = STUDIES / 'cell-binding/seed741/literal/adapter.pt'
ADAPTER_SHA = 'ad06563cfaacaa230e75d5919a51196642db9528cd853820b6118cf3332adc03'
MAIN_LAYOUT = 'grid'
TOKENIZER_FILES = ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja')
TRACE_INSTRUCTION = ('\nGive the two numerical operands in question order in the JSON fields "left" and "right", '
                     'then give the Boolean result of the requested comparison in "answer". Use raw percentage points.')
POINT_INSTRUCTION = '\nGive the return in percentage points in the JSON field "value", or null if it is missing.'


def json_read(path):
    return Path(path).read_text(encoding='utf-8')


def save_json(path, value):
    path.write_bytes((json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode())


def save_rows(path, rows):
    path.write_bytes(''.join(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n' for row in rows).encode())


def read_rows(path):
    return [json.loads(line) for line in json_read(path).splitlines()]


def checked_tokenizer(directory):
    from transformers import PreTrainedTokenizerFast

    archive = json.loads(json_read(BASE_MANIFEST))
    if archive['revision'] != REVISIONS[MODEL_9B]:
        raise ValueError('9B source manifest revision mismatch')
    for name in TOKENIZER_FILES:
        if digest(directory / name) != archive['artifacts'][name]['sha256']:
            raise ValueError(f'{name} differs from the pinned 9B snapshot')
    config = json.loads(json_read(directory / 'tokenizer_config.json'))
    return PreTrainedTokenizerFast(tokenizer_file=str(directory / 'tokenizer.json'),
                                   eos_token=config['eos_token'], pad_token=config['pad_token'],
                                   chat_template=json_read(directory / 'chat_template.jinja'))


def prefix_key(request):
    return 'w{}i{}e{}p{}'.format(request['window'], request['interior'], request['endpoints'], int(request['permuted']))


def view_for(arrays, meta, request):
    return matrix_view(arrays, meta, request['window'], request['interior'], request['endpoints'], request['permuted'])


def tail(request, before, after):
    point = request['kind'] == 'point'
    priming = '{"value":' if point else '{"left":'
    lead = before if request['kind'] == 'scalar' else '\n'
    return lead + request['question'] + (POINT_INSTRUCTION if point else TRACE_INSTRUCTION) + after + priming, priming


def check_soft_substitution(text, soft, raw, encode):
    if text.cells != soft.cells or sorted(soft.cells) != list(range(raw.size)):
        raise ValueError('a full-matrix coordinate is missing, duplicated or misordered')
    restored, prev = [], 0
    slots = [*encode('@'), *encode('@')]
    for pos, cell in zip(soft.slots, soft.cells, strict=True):
        if soft.ids[pos:pos+2] != slots:
            raise ValueError('incorrect numeric slot position')
        val = raw.flat[cell]
        quote = spelling(int(round(float(val)*100)) if np.isfinite(val) else None)
        restored.extend(soft.ids[prev:pos])
        restored.extend(encode(quote))
        prev = pos + 2
    restored.extend(soft.ids[prev:])
    if restored != text.ids:
        raise ValueError('text and continuous arms disagree outside the encoded scalar spellings')


def adapter_report(arrays, path):
    if digest(path) != ADAPTER_SHA:
        raise ValueError('the baseline is the archived literal-only adapter')
    # Encode each distinct source quote once. Check the actual BF16 representation used by the decoder.
    mask = np.broadcast_to(arrays['observed'][:, None, None], arrays['cents'].shape)
    observed = np.unique(arrays['cents'][mask])
    source_values = [int(x) / 100 for x in observed]
    diagnostic = [*source_values, 0., float('nan')]
    model = load_value_adapter(path, 'cpu')
    if model.knots.device.type != 'cpu' or any(p.requires_grad for p in model.parameters()):
        raise ValueError('expected the frozen CPU value adapter')
    fingerprints = []
    with torch.inference_mode():
        for start in range(0, len(diagnostic), 64):
            batch = torch.tensor(diagnostic[start:start+64], dtype=torch.float32)
            pairs = model(batch, torch.isfinite(batch)).to(torch.bfloat16)
            if pairs.shape != (len(batch), 2, 4096) or not torch.isfinite(pairs).all():
                raise ValueError('invalid actual two-slot vectors')
            for pair in pairs.contiguous().view(torch.int16).numpy():
                fingerprints.append(hashlib.sha256(pair.tobytes()).hexdigest())
    return dict(checkpoint_sha256=ADAPTER_SHA, distinct_observed_quotes=len(observed),
                distinct_bf16_pairs=len(set(fingerprints[:len(observed)])),
                observed_zero_distinct_from_missing=fingerprints[-2] != fingerprints[-1],
                missing_collides_with_observed=fingerprints[-1] in fingerprints[:len(observed)],
                adapter_parameters=sum(p.numel() for p in model.parameters()), output_slots=2, width=4096)


def token_package(arrays, meta, requests, tokenizer):
    before, after = chat_frame(tokenizer)
    encode = lru_cache(maxsize=32768)(lambda s: tokenizer.encode(s, add_special_tokens=False))
    cache, index, prefix_costs = {}, {}, {}
    costs = defaultdict(lambda: defaultdict(list))
    for request in requests:
        kind = request['kind']
        key = None if kind == 'scalar' else prefix_key(request)
        if key is not None and key not in prefix_costs:
            dates, assets, raw = view_for(arrays, meta, request)
            text = render_layout(dates, assets, raw, encode, before, MAIN_LAYOUT, soft=False)
            soft = render_layout(dates, assets, raw, encode, before, MAIN_LAYOUT, soft=True)
            check_soft_substitution(text, soft, raw, encode)
            labels, names, recovered = decode_text_layout(tokenizer.decode(text.ids, skip_special_tokens=False,
                                                                          clean_up_tokenization_spaces=False), MAIN_LAYOUT)
            if labels != tuple(dates) or names != tuple(assets) or not np.array_equal(recovered, raw, equal_nan=True):
                raise ValueError('native-token decoder failed full matrix roundtrip')
            for suffix, data in [('text',text.ids),('soft',soft.ids),('slots',soft.slots)]:
                cache[f'{key}_{suffix}'] = np.asarray(data, dtype=np.int32)
            if 'cells' not in cache:
                cache['cells'] = np.asarray(soft.cells, dtype=np.int32)
            elif not np.array_equal(cache['cells'], soft.cells):
                raise ValueError('unexpected coordinate order for the fixed grid')
            lengths = {'text':len(text.ids), 'soft':len(soft.ids)}
            for style in ('keyed','verbose'):
                lengths[style + '_text'] = len(render_layout(dates, assets, raw, encode, before, style, soft=False).ids)
            prefix_costs[key] = lengths
        suffix_text, priming = tail(request, before, after)
        tokens = np.asarray(encode(suffix_text), dtype=np.int32)
        suffix_key = 's' + hashlib.sha256(tokens.astype('<i4',copy=False).tobytes()).hexdigest()
        cache.setdefault(suffix_key, tokens)
        index[request['id']] = dict(prefix=key, suffix=suffix_key, priming=priming)
        for arm,n in (prefix_costs[key] if key else {'scalar':0}).items():
            costs[kind][arm].append(n + len(tokens))
    summary = {}
    for kind, by_arm in costs.items():
        summary[kind] = {arm:dict(requests=len(v), total=sum(v), minimum=min(v), maximum=max(v), mean=sum(v)/len(v))
                         for arm,v in by_arm.items()}
        if 'soft' in by_arm:
            summary[kind]['reduction_vs_matched_compact_text'] = 1 - sum(by_arm['soft'])/sum(by_arm['text'])
    return cache, index, dict(full_input_positions=summary, distinct_matrix_views=len(prefix_costs),
                              decoded_matrix_cell_exposures=len(prefix_costs)*len(cache['cells']),
                              native_chat_prefix=before, native_chat_suffix=after)


def load_arrays(path):
    with np.load(path,allow_pickle=False) as data:
        return {key:data[key] for key in data.files}


def checked_files(directory, names=None):
    manifest = json.loads(json_read(directory/'manifest.json'))
    for name in manifest['files_sha256'] if names is None else names:
        if digest(directory/name) != manifest['files_sha256'][name]:
            raise ValueError(f'archive checksum mismatch for {name}')
    return manifest


def prepare(source, tokenizer_dir, out, seed=743, adapter=OLD_ADAPTER):
    from scripts.qwen_expression_score import summarize

    tokenizer = checked_tokenizer(tokenizer_dir)
    arrays, meta, requests, golds = build_panel(source, seed=seed)
    ids = [r['id'] for r in requests]
    if len(set(ids)) != len(ids) or set(ids) != {r['id'] for r in golds}:
        raise ValueError('public requests and private labels do not join one to one')
    # An empty prediction set exercises all planned denominators without simulating a model.
    empty_report = summarize(golds, [])
    cache, index, preflight = token_package(arrays, meta, requests, tokenizer)
    preflight['requests_by_kind'] = {kind: counts['total'] for kind, counts in empty_report['by_kind'].items()}
    preflight['core_true_by_expression'] = {
        op: sum(r['gold'] for r in golds if r['kind'] == 'core' and r['op'] == op) for op in ('mean', 'delta')
    }
    preflight.update(adapter=adapter_report(arrays, adapter), model_generations=0, optimizer_steps=0,
                     factual_missing_cells=int((~arrays['observed']).sum()),
                     factual_observed_zeros=int(((arrays['cents'][:,0,0] == 0) & arrays['observed']).sum()))
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / 'prepared'
        stage.mkdir()
        np.savez_compressed(stage/'matrices.npz', **arrays)
        np.savez_compressed(stage/'tokens.npz', **cache)
        save_json(stage / 'panel.json', meta)
        save_rows(stage / 'requests.jsonl', requests)
        save_rows(stage / 'gold.jsonl', golds)
        save_json(stage / 'input-index.json', index)
        save_json(stage / 'preflight.json', preflight)
        archive = json.loads(json_read(BASE_MANIFEST))
        manifest = dict(format_version=1, state='CPU prepared', seed=seed, model=MODEL_9B, revision=REVISIONS[MODEL_9B],
                        industry_zip_sha256=meta['source_sha256'], adapter_sha256=ADAPTER_SHA, layout=MAIN_LAYOUT,
                        tokenizer_sha256={n:archive['artifacts'][n]['sha256'] for n in TOKENIZER_FILES},
                        generation=dict(decoding='full-vocabulary greedy', thinking=False, max_new_tokens=48,
                                        model_updates=0, evidence='two operands first, answer graded independently'),
                        files_sha256={p.name:digest(p) for p in sorted(stage.iterdir())})
        save_json(stage/'manifest.json',manifest)
        if (out/'manifest.json').exists():
            if checked_files(out) != manifest:
                raise ValueError('existing frozen package differs; choose another output directory')
        elif out.exists():
            if any(out.iterdir()):
                raise ValueError('output contains files without a complete expression manifest')
            # Publish the ready marker last when the caller supplied an existing empty directory.
            for name in [*manifest['files_sha256'],'manifest.json']:
                (stage/name).replace(out/name)
        else:
            stage.rename(out)
    return preflight


def packed_layout(cache, key, arm):
    if arm == 'text':
        return Layout(cache[key+'_text'], (), (), ())
    if arm == 'soft':
        return Layout(cache[key+'_soft'], cache['cells'], cache[key+'_slots'].tolist(), ())
    raise ValueError(f'no matrix layout for {arm}')
