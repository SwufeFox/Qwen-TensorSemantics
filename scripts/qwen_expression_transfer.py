"""Prepare, run or independently score the frozen Qwen3.5-9B mean/delta experiment."""
import argparse
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from scripts.qwen_expression_pack import (
    ADAPTER_SHA, BASE_MANIFEST, OLD_ADAPTER, PREPARED, checked_files, checked_tokenizer, load_arrays,
    packed_layout, prepare, read_rows, save_json, save_rows, view_for,
)
from scripts.qwen_expression_score import summarize
from scripts.qwen_literal_alignment import load_value_adapter
from scripts.qwen_market_preflight import digest
from scripts.qwen_tensor_layout import layout_embeddings
from tensor_semantics.qwen import MODEL_9B, REVISIONS, model_source


ARMS = ('scalar', 'text', 'soft')
AVAILABLE_ARMS = (*ARMS, 'context')


def planned(rows, arm):
    if arm not in AVAILABLE_ARMS:
        raise ValueError(f'unknown arm {arm!r}')
    return [r for r in rows if (r['kind'] == 'scalar') == (arm == 'scalar')]


def prompt_embeddings(request, arm, entry, cache, arrays, panel, embedding, adapter):
    """Construct exactly one public prompt, using the column order shown to the model."""
    device = embedding.weight.device
    suffix = embedding(torch.as_tensor(cache[entry['suffix']], dtype=torch.long, device=device))
    if arm == 'scalar':
        if entry['prefix'] is not None or request['kind'] != 'scalar':
            raise ValueError('scalar control must contain only its own language prompt')
        return suffix
    layout_arm = 'soft' if arm == 'context' else arm
    layout = packed_layout(cache, entry['prefix'], layout_arm)
    raw = view_for(arrays, panel, request)[2] if layout_arm == 'soft' else None
    if arm == 'context':
        cells = torch.as_tensor(layout.cells, dtype=torch.long, device=device)
        adapter = partial(adapter, cell_ids=cells, shape=raw.shape)
    prefix = layout_embeddings(layout, raw, embedding, adapter)
    return torch.cat((prefix, suffix))


def existing_rows(path, arm, package_sha, expected):
    rows = read_rows(path)
    ids = {r['id'] for r in rows}
    if len(ids) != len(rows) or not ids <= {r['id'] for r in expected}:
        raise ValueError(f'duplicate or unplanned prediction in {path}')
    if any(r['arm'] != arm or r['package_sha256'] != package_sha for r in rows):
        raise ValueError(f'predictions in {path} belong to a different arm or input package')
    return rows


def snapshot_directory(path, revision):
    source = Path(model_source(path, MODEL_9B))
    archived = json.loads(BASE_MANIFEST.read_text(encoding='utf-8'))
    if revision != REVISIONS[MODEL_9B] or revision != archived['revision']:
        raise ValueError('package and pinned Qwen3.5-9B revision differ')
    for name, record in archived['artifacts'].items():
        if name == 'config.json' or name.startswith('model.safetensors') or name.startswith('model-'):
            if digest(source / name) != record['sha256']:
                raise ValueError(f'{name} differs from the pinned 9B snapshot')
    return source


@torch.inference_mode()
def infer(args):
    from filelock import FileLock
    from transformers import __version__ as transformers_version

    from scripts.qwen_cell_comparison_trace import generate
    from scripts.qwen_market_ranker import MARKET_LAYERS
    from scripts.qwen_reader_attribution import without_adapters
    from tensor_semantics.qwen import load_qwen

    package, out = args.package, args.out
    manifest = checked_files(package, ('requests.jsonl', 'input-index.json', 'tokens.npz', 'panel.json', 'matrices.npz'))
    package_sha = digest(package / 'manifest.json')
    requests = read_rows(package / 'requests.jsonl')
    index = json.loads((package / 'input-index.json').read_text(encoding='utf-8'))
    panel = json.loads((package / 'panel.json').read_text(encoding='utf-8'))
    tokens, arrays = load_arrays(package / 'tokens.npz'), load_arrays(package / 'matrices.npz')
    device = torch.device('cuda')
    if not torch.cuda.is_available():
        raise RuntimeError('inference requires a local native-BF16 CUDA device')
    source = snapshot_directory(args.base9, manifest['revision'])
    tokenizer = checked_tokenizer(source)
    adapters, numeric_hashes = {}, {}
    if 'soft' in args.arms:
        if digest(args.adapter) != ADAPTER_SHA or manifest['adapter_sha256'] != ADAPTER_SHA:
            raise ValueError('soft arm must use the archived literal-only checkpoint')
        adapters['soft'] = load_value_adapter(args.adapter, device)
        numeric_hashes['soft'] = ADAPTER_SHA
    if 'context' in args.arms:
        from scripts.qwen_perception_interface import ObjectAdapter, load_adapter
        if args.context_adapter is None:
            raise ValueError('the context arm requires --context-adapter')
        adapters['context'] = load_adapter(args.context_adapter, device)
        if not isinstance(adapters['context'], ObjectAdapter):
            raise ValueError('expected a complete trained object adapter')
        numeric_hashes['context'] = digest(args.context_adapter)
    lm = load_qwen(str(source), manifest['revision'], device, MARKET_LAYERS, False,
                   attention_lora=True).requires_grad_(False).eval()
    embedding = lm.get_input_embeddings()
    runtime = dict(gpu=torch.cuda.get_device_name(device), torch=str(torch.__version__),
                   transformers=transformers_version, dtype=str(embedding.weight.dtype))
    out.mkdir(parents=True, exist_ok=True)
    with without_adapters(lm), TemporaryDirectory(dir=out) as staging:
        for arm in args.arms:
            expected = planned(requests, arm)
            path = out / f'{arm}.predictions.jsonl'
            with FileLock(str(out / f'{arm}.lock'), timeout=0):
                rows = existing_rows(path, arm, package_sha, expected) if path.exists() else []
                if arm == 'context' and any(r.get('adapter_sha256') != numeric_hashes[arm] for r in rows):
                    raise ValueError('existing context predictions use a different numeric checkpoint')
                done = {r['id'] for r in rows}
                for request in expected:
                    key = request['id']
                    if key in done:
                        continue
                    entry = index[key]
                    torch.cuda.synchronize(device)
                    start = perf_counter()
                    prompt = prompt_embeddings(request, arm, entry, tokens, arrays, panel, embedding, adapters.get(arm))
                    generated = generate(lm, tokenizer, prompt)
                    torch.cuda.synchronize(device)
                    seconds = perf_counter() - start
                    decoded = tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    stop = 'eos' if generated[-1] == tokenizer.eos_token_id else ('brace' if '}' in decoded else 'length')
                    rows.append(dict(id=key, arm=arm, package_sha256=package_sha, input_positions=len(prompt),
                                     generated_ids=generated, stop=stop, completion=entry['priming'] + decoded,
                                     seconds=seconds, runtime=runtime, adapter_sha256=numeric_hashes.get(arm)))
                    del prompt
                    temporary = Path(staging) / path.name
                    save_rows(temporary, rows)
                    temporary.replace(path)
                print(f'{arm} {len(rows)}/{len(expected)}', flush=True)


def score_run(package, run, arms):
    checked_files(package, ('gold.jsonl', 'panel.json'))
    windows = json.loads((package / 'panel.json').read_text(encoding='utf-8'))['windows']
    package_sha = digest(package / 'manifest.json')
    golds = read_rows(package / 'gold.jsonl')
    result = dict(package_sha256=package_sha, arms={})
    for arm in arms:
        expected = planned(golds, arm)
        rows = existing_rows(run / f'{arm}.predictions.jsonl', arm, package_sha, expected)
        scores = summarize(expected, rows)
        if arm == 'context' and rows:
            hashes = {r['adapter_sha256'] for r in rows}
            if len(hashes) != 1 or not all(hashes):
                raise ValueError('context predictions mix checkpoint identities')
            scores['adapter_sha256'] = hashes.pop()
        scores['measured'] = dict(responses=len(rows), input_positions=sum(r['input_positions'] for r in rows),
                                  generated_tokens=sum(len(r['generated_ids']) for r in rows),
                                  seconds=sum(r['seconds'] for r in rows))
        if arm != 'scalar':
            scores['core_by_window'] = []
            for w, window in enumerate(windows):
                cases = [scores['by_id'][r['id']] for r in expected if r['kind'] == 'core' and r['window'] == w]
                scores['core_by_window'].append(dict(first=window['dates'][0], last=window['day'],
                                                     holdout=window['holdout'], total=len(cases),
                                                     correct=sum(r['correct'] for r in cases),
                                                     strict=sum(r['strict'] for r in cases)))
        result['arms'][arm] = scores
    if {'text', 'soft'} <= result['arms'].keys():
        matrix_pairs = {}
        outcome = {(True, True): 'both_correct', (True, False): 'text_only',
                   (False, True): 'soft_only', (False, False): 'neither'}
        for kind in ('core', 'permutation', 'point'):
            partition = [r['id'] for r in golds if r['kind'] == kind]
            counts = dict(total=len(partition), both_correct=0, text_only=0, soft_only=0, neither=0)
            for key in partition:
                a, b = (result['arms'][arm]['by_id'][key]['correct'] for arm in ('text', 'soft'))
                counts[outcome[a, b]] += 1
            matrix_pairs[kind] = counts
        result['paired_correctness'] = matrix_pairs
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    build = subs.add_parser('prepare', help='freeze the CPU package using only local artifacts')
    build.add_argument('--industry-zip', type=Path, required=True)
    build.add_argument('--tokenizer-dir', type=Path, required=True)
    build.add_argument('--adapter', type=Path, default=OLD_ADAPTER)
    build.add_argument('--out', type=Path, default=PREPARED)
    run = subs.add_parser('infer', help='generate from public inputs on a local CUDA device')
    run.add_argument('--base9', type=Path, required=True)
    run.add_argument('--adapter', type=Path, default=OLD_ADAPTER)
    run.add_argument('--context-adapter', type=Path, help='optional trained two-slot object checkpoint')
    run.add_argument('--out', type=Path, required=True)
    score = subs.add_parser('score', help='score a prediction directory offline against the frozen keys')
    score.add_argument('--run', type=Path, required=True)
    score.add_argument('--out', type=Path, help='defaults to scores.json in the run directory')
    for command in (run, score):
        command.add_argument('--package', type=Path, default=PREPARED)
        command.add_argument('--arms', choices=AVAILABLE_ARMS, nargs='+', default=ARMS)
    args = parser.parse_args()
    if args.command == 'prepare':
        report = prepare(args.industry_zip, args.tokenizer_dir, args.out, adapter=args.adapter)
        print(json.dumps(report, ensure_ascii=False))
    elif args.command == 'infer':
        infer(args)
    else:
        report = score_run(args.package, args.run, args.arms)
        path = args.out or args.run / 'scores.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        save_json(path, report)
        print(json.dumps({arm: data['by_kind'] for arm, data in report['arms'].items()}))


if __name__ == '__main__':
    main()
