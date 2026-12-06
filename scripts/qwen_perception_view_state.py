"""Extract the native pre-answer Qwen state and compare four views of each object."""
import argparse
import base64
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
import torch

from scripts.qwen_market_preflight import digest
from scripts.qwen_perception_eval import _prefill, decoder_context
from scripts.qwen_perception_interface import load_adapter, render_object
from scripts.qwen_perception_open_fit import base_identity
from scripts.qwen_perception_places import load_places
from scripts.qwen_perception_recognition import records
from scripts.qwen_sense_train import write_json
from tensor_semantics.qwen import HIDDEN_SIZES, MODEL_9B, REVISIONS, chat_frame, load_qwen, model_source


QUERY = '\nDescribe these measurements.'
WORLDS = ('original', 'changed', 'permuted', 'changed_permuted')
WIDTH = HIDDEN_SIZES[MODEL_9B]
OBJECTS = 'views.objects.jsonl'
CONDITIONS = 'conditions.json'
STATES = 'states.jsonl'
SUMMARY = 'summary.json'
DTYPES = {'bfloat16': '<u2', 'float16': '<f2', 'float32': '<f4', 'float64': '<f8'}


def json_hash(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return sha256(data.encode('utf-8')).hexdigest()


def object_views(path):
    scenes = defaultdict(dict)
    for row in records(path):
        scene, world = row['scene'], row['world']
        if not isinstance(scene, str) or not scene or world not in WORLDS or world in scenes[scene]:
            raise ValueError(f'invalid or duplicate scene/world: {scene!r}, {world!r}')
        scenes[scene][world] = row['obj']
    if not scenes or any(view.keys() != set(WORLDS) for view in scenes.values()):
        raise ValueError('expected all four worlds of each scene')
    return scenes


def arm_configuration(path):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError('duplicate condition name or configuration field')
        return result

    arms = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique)
    if not arms:
        raise ValueError('expected at least one condition')
    for name, cond in arms.items():
        arm = cond['arm']
        if (arm not in ('text', 'blank', 'place', 'soft') or (arm in ('place', 'soft')) != bool(cond.get('numeric'))
                or (cond.get('language') and not cond.get('numeric'))):
            raise ValueError(f'inconsistent numerical or language configuration for {name}')
    return arms


def snapshot(source, target):
    expected = digest(source)
    if source.resolve() != target.resolve():
        temp = target.with_suffix(target.suffix + '.tmp')
        shutil.copyfile(source, temp)
        if digest(temp) != expected:
            raise ValueError(f'{source} changed while copying')
        temp.replace(target)
    return expected


def encode_state(vector):
    dtype = str(vector.dtype).removeprefix('torch.')
    if dtype not in DTYPES or vector.shape != (WIDTH,):
        raise ValueError(f'expected one {WIDTH}-element native floating-point state')
    cpu = vector.detach().cpu().contiguous()
    if not torch.isfinite(cpu).all() or not cpu.ne(0).any():
        raise ValueError('expected a finite nonzero native state')
    # NumPy has no native BF16 dtype. Reinterpret its bits before moving to the wire dtype.
    values = cpu.view(torch.uint16) if dtype == 'bfloat16' else cpu
    raw = values.numpy().astype(DTYPES[dtype], copy=False).tobytes()
    return dict(dtype=dtype, dimensions=WIDTH, byteorder='little', state_sha256=sha256(raw).hexdigest(),
                state_b64=base64.b64encode(raw).decode('ascii'))


def decode_state(row):
    dtype = row['dtype']
    if dtype not in DTYPES or row['byteorder'] != 'little' or row['dimensions'] != WIDTH:
        raise ValueError('invalid native state dtype, byte order, or dimensions')
    raw = base64.b64decode(row['state_b64'], validate=True)
    wire = np.dtype(DTYPES[dtype])
    if len(raw) != WIDTH * wire.itemsize or sha256(raw).hexdigest() != row['state_sha256']:
        raise ValueError('native state byte length or SHA-256 differs')
    vector = np.frombuffer(raw, dtype=wire)
    if dtype == 'bfloat16':
        vector = (vector.astype(np.uint32) << 16).view(np.float32)
    return vector.astype(np.float64, copy=False)


def final_prompt_state(lm, prefix, suffix_ids):
    output = _prefill(lm, prefix, suffix_ids, use_cache=False)
    return encode_state(output.last_hidden_state[0, -1])


def run(args):
    import transformers
    from scripts.qwen_market_ranker import MARKET_LAYERS

    directory = args.out
    directory.mkdir(parents=True, exist_ok=True)
    objects_hash = snapshot(args.objects, directory / OBJECTS)
    arms_hash = snapshot(args.arms, directory / CONDITIONS)
    scenes = object_views(directory / OBJECTS)
    conditions = arm_configuration(directory / CONDITIONS)
    revision = REVISIONS[MODEL_9B]
    source = model_source(args.base9, MODEL_9B)
    base = dict(model=MODEL_9B, **base_identity(source))
    device = torch.device('cuda')
    tok = transformers.AutoTokenizer.from_pretrained(source, revision=revision, use_fast=True)
    before, after = chat_frame(tok)
    suffix = QUERY + after
    suffix_ids = tok.encode(suffix, add_special_tokens=False)
    if not suffix_ids:
        raise ValueError('empty native chat suffix')
    prompt = dict(query=QUERY, before=before, after=after, suffix=suffix, suffix_token_ids=suffix_ids)
    lm = load_qwen(source, revision, device, MARKET_LAYERS, False, attention_lora=True).requires_grad_(False).eval()
    base['loader_commit'] = getattr(lm.config, '_commit_hash', None)
    if base['loader_commit'] not in (None, revision):
        raise ValueError('loaded Qwen revision differs from the pinned 9B revision')
    metadata = dict(base=base, prompt=prompt, objects_sha256=objects_hash, configuration_sha256=arms_hash,
                    source=str(source), torch=torch.__version__, transformers=transformers.__version__,
                    gpu=torch.cuda.get_device_name(device), arms={})
    object_hashes = {(s, w): json_hash(obj) for s, views in scenes.items() for w, obj in views.items()}
    tmp = directory / (STATES + '.tmp')
    with torch.inference_mode(), tmp.open('w', encoding='utf-8') as stream:
        for name, cond in conditions.items():
            arm = cond['arm']
            numeric = Path(cond['numeric']) if cond.get('numeric') else None
            language = Path(cond['language']) if cond.get('language') else None
            identity = dict(model=name, configuration=cond, base_sha256=json_hash(base), prompt_sha256=json_hash(prompt),
                            numeric_sha256=digest(numeric) if numeric else None,
                            language_sha256=digest(language) if language else None)
            identity_hash = json_hash(identity)
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            adapter = None
            if arm == 'soft':
                adapter = load_adapter(numeric, device)
            elif arm == 'place':
                adapter = load_places(numeric, device)
            written = 0
            with decoder_context(lm, language, numeric):
                for scene, views in scenes.items():
                    for world in WORLDS:
                        prefix = render_object(views[world], tok, arm, adapter=adapter,
                                               embedding=lm.get_input_embeddings(), before=before)
                        state = final_prompt_state(lm, prefix, suffix_ids)
                        positions = len(prefix) + len(suffix_ids)
                        row = dict(model=name, scene=scene, world=world, identity_sha256=identity_hash,
                                   object_sha256=object_hashes[scene, world], object_positions=len(prefix),
                                   suffix_positions=len(suffix_ids), input_positions=positions,
                                   state_position=positions - 1, **state)
                        stream.write(json.dumps(row, allow_nan=False) + '\n')
                        written += 1
                        del prefix
            torch.cuda.synchronize(device)
            metadata['arms'][name] = dict(identity=identity, identity_sha256=identity_hash, rows=written,
                                          seconds=perf_counter() - start,
                                          peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device))
            del adapter
            stream.flush()
            print('VIEW_STATE', name, written, flush=True)
    tmp.replace(directory / STATES)
    metadata['states_sha256'] = digest(directory / STATES)
    write_json(directory / SUMMARY, metadata)


def geometry(states):
    """Native float64 cosines. Each comparison uses only the four states of one scene and arm."""
    unit = {}
    for world in WORLDS:
        vector = np.asarray(states[world], dtype=np.float64)
        if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all() or not np.any(vector):
            raise ValueError('expected a finite nonzero vector for ' + world)
        # Scale cancels in the cosine and keeps the Euclidean norm representable for all finite inputs.
        scaled = vector / np.max(np.abs(vector))
        unit[world] = scaled / np.linalg.norm(scaled)
    matrix = [[float(np.dot(unit[q], unit[c])) for c in WORLDS[2:]] for q in WORLDS[:2]]
    (a, b), (c, d) = matrix
    delta = math.fsum((a, d, -b, -c))
    rows = [a - b, d - c]
    cols = [a - c, d - b]
    return dict(cosines=matrix, delta=delta, outcome='positive' if delta > 0 else 'negative' if delta < 0 else 'tie',
                row_margins=rows, column_margins=cols, row_ties=rows.count(0.), column_ties=cols.count(0.),
                both_rows_correct=min(rows) > 0, both_columns_correct=min(cols) > 0,
                strict_full_retrieval=min(*rows, *cols) > 0)


def score(directory):
    meta = json.loads((directory / SUMMARY).read_text(encoding='utf-8'))
    for filename, field in ((OBJECTS, 'objects_sha256'), (CONDITIONS, 'configuration_sha256'), (STATES, 'states_sha256')):
        if digest(directory / filename) != meta[field]:
            raise ValueError(f'SHA-256 differs for {filename}')
    conditions = arm_configuration(directory / CONDITIONS)
    scenes = object_views(directory / OBJECTS)
    objects = {(s, w): json_hash(obj) for s, views in scenes.items() for w, obj in views.items()}
    prompt, base = meta['prompt'], meta['base']
    if (conditions.keys() != meta['arms'].keys() or base['model'] != MODEL_9B or base['revision'] != REVISIONS[MODEL_9B]
            or base['loader_commit'] not in (None, base['revision']) or prompt['query'] != QUERY
            or prompt['suffix'] != QUERY + prompt['after'] or not prompt['suffix_token_ids']):
        raise ValueError('inconsistent model, condition registry or neutral query')
    for name, cond in conditions.items():
        arm = meta['arms'][name]
        identity = arm['identity']
        if (identity['model'] != name or identity['configuration'] != cond or arm['rows'] != len(objects)
                or identity['base_sha256'] != json_hash(base) or identity['prompt_sha256'] != json_hash(prompt)
                or arm['identity_sha256'] != json_hash(identity)):
            raise ValueError(f'inconsistent identity or scene count for {name}')
    pending = defaultdict(dict)
    results = {}
    dtypes = {}
    suffix_length = len(prompt['suffix_token_ids'])
    with (directory / STATES).open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            name, scene, world = row['model'], row['scene'], row['world']
            key = name, scene
            if (name not in conditions or (scene, world) not in objects or row['object_sha256'] != objects[scene, world]
                    or row['identity_sha256'] != meta['arms'][name]['identity_sha256']
                    or row['dtype'] != dtypes.setdefault(name, row['dtype'])):
                raise ValueError(f'inconsistent state identity for {key}, {world}')
            if (type(row['object_positions']) is not int or row['object_positions'] < 1
                    or row['suffix_positions'] != suffix_length or row['input_positions'] != row['object_positions'] + suffix_length
                    or row['state_position'] != row['input_positions'] - 1):
                raise ValueError(f'inconsistent final prompt position for {key}, {world}')
            if key in results or world in pending[key]:
                raise ValueError(f'duplicate state for {key}, {world}')
            pending[key][world] = decode_state(row)
            if len(pending[key]) == len(WORLDS):
                results[key] = dict(model=name, scene=scene, **geometry(pending.pop(key)))
    if pending or len(results) != len(conditions) * len(scenes):
        raise ValueError('incomplete set of states for the planned conditions and scenes')
    arms = {}
    for name in conditions:
        group = [results[name, scene] for scene in scenes]
        counts = {k: sum(row[k] for row in group) for k in
                  ('both_rows_correct', 'both_columns_correct', 'strict_full_retrieval', 'row_ties', 'column_ties')}
        arms[name] = dict(scenes=len(group), positive=sum(row['delta'] > 0 for row in group),
                          ties=sum(row['delta'] == 0 for row in group), negative=sum(row['delta'] < 0 for row in group),
                          mean_delta=math.fsum(row['delta'] for row in group) / len(group), **counts)
    return dict(arms=arms, per_scene=[results[k] for k in sorted(results)], queries=WORLDS[:2], candidates=WORLDS[2:],
                objects_sha256=meta['objects_sha256'], configuration_sha256=meta['configuration_sha256'],
                states_sha256=meta['states_sha256'], summary_sha256=digest(directory / SUMMARY),
                interpretation='Numeric fingerprints alone can support retrieval. This geometry cannot establish semantic understanding.')


@torch.inference_mode()
def encoder_reference(objects, tokenizer_dir, checkpoint):
    """Compare unordered slot means before Qwen with and without encoder context."""
    from scripts.qwen_expression_pack import checked_tokenizer
    from scripts.qwen_perception_interface import ObjectAdapter, financial_fields, object_layout

    tokenizer = checked_tokenizer(tokenizer_dir)
    adapter = load_adapter(checkpoint, 'cpu')
    if not isinstance(adapter, ObjectAdapter):
        raise ValueError('expected a trained whole-object adapter')
    by_scene = []
    for scene, views in object_views(objects).items():
        states = {'scalar_only': {}, 'contextual': {}}
        for world, obj in views.items():
            totals = {name: torch.zeros_like(adapter.literal.missing, dtype=torch.float64) for name in states}
            count = 0

            def collect_scalar(_module, _args, pair):
                totals['scalar_only'] += pair.bfloat16().sum(dim=0, dtype=torch.float64)

            handle = adapter.literal.register_forward_hook(collect_scalar)
            try:
                fields = (field for _, field in financial_fields(obj)) if 'fields' in obj else (obj,)
                for field in fields:
                    layout = object_layout(field, tokenizer, 'soft', '', adapter=adapter)
                    if not layout.slots:
                        continue
                    pair = adapter(torch.tensor(layout.raw, dtype=torch.float32), torch.tensor(layout.observed),
                                   torch.tensor(layout.cell_ids, dtype=torch.long), layout.shape)
                    totals['contextual'] += pair.bfloat16().sum(dim=0, dtype=torch.float64)
                    count += len(layout.raw)
            finally:
                handle.remove()
            if not count:
                raise ValueError(f'no numerical slots in {scene}/{world}')
            for name, total in totals.items():
                states[name][world] = (total / count).flatten().numpy()
        for name, vectors in states.items():
            by_scene.append(dict(scene=scene, encoder=name, equal_original_and_changed=np.array_equal(
                vectors['original'], vectors['changed']), **geometry(vectors)))
    return dict(checkpoint_sha256=digest(checkpoint), objects_sha256=digest(objects), by_scene=by_scene,
                readout='CPU arithmetic mean of actual BF16 numerical encoder outputs, separately per slot role, '
                        'with no Qwen layers, native label embeddings or classifier. A fixed alternative readout.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='command', required=True)
    gpu = modes.add_parser('run')
    gpu.add_argument('--base9', required=True)
    for name in ('objects', 'arms', 'out'):
        gpu.add_argument('--' + name, type=Path, required=True)
    cpu = modes.add_parser('score')
    for name in ('directory', 'out'):
        cpu.add_argument('--' + name, type=Path, required=True)
    enc = modes.add_parser('encoder')
    for name in ('objects', 'tokenizer-dir', 'adapter', 'out'):
        enc.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'run':
        run(args)
    elif args.command == 'encoder':
        write_json(args.out, encoder_reference(args.objects, args.tokenizer_dir, args.adapter))
    else:
        write_json(args.out, score(args.directory))


if __name__ == '__main__':
    main()
