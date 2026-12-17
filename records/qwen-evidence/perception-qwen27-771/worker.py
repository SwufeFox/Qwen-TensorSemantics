"""Pinned Qwen3.5-27B Q8_0. CUDA only. Feed the frozen token IDs, including <think>."""
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from tokenizers import Tokenizer

import run as native

ROOT = Path('records/qwen-evidence/perception-qwen27-771')
OUT = Path('output771')
VOCAB = 248320


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def save(name, obj):
    tmp = OUT / (name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(OUT / name)


def build(plan):
    receipt = read('build-receipt.json')
    assert receipt['commit'] == plan['engine']['revision']
    src = Path('llama.cpp-' + receipt['commit'])
    args = ['g++', '-shared', '-O2', '-fPIC', '-std=c++17', '-I' + str(src / 'include'),
            '-I' + str(src / 'ggml/include'), str(ROOT / 'decode.cpp'), '-Lbuild/bin', '-lllama',
            '-Wl,-rpath,$ORIGIN/build/bin', '-o', 'decode771.so']
    subprocess.run(args, check=True)
    lib = ct.CDLL('./decode771.so')
    lib.init_model.argtypes = [ct.c_char_p, ct.c_uint32]
    lib.init_model.restype = ct.c_int
    lib.forward_ids.argtypes = [ct.c_void_p, ct.c_int32]
    lib.forward_ids.restype = ct.POINTER(ct.c_float)
    lib.token_text.argtypes = [ct.c_int32]
    lib.token_text.restype = ct.c_char_p
    for fn in (lib.clear_context, lib.release_model):
        fn.argtypes = []
        fn.restype = None
    return lib


def forward(lib, tokens):
    assert tokens.dtype == np.int32 and tokens.flags.c_contiguous and len(tokens)
    for pos in range(0, len(tokens), 512):
        block = tokens[pos:pos+512]
        logits = lib.forward_ids(block.ctypes.data, len(block))
        if not logits:
            raise RuntimeError(f'decode failed at {pos} in {len(tokens)} input positions')
    return np.ctypeslib.as_array(logits, shape=(VOCAB,))


def memory_mib():
    return int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True))


def calibrate(lib, tok, prompts):
    # Direct token-ID input bypasses any chat-template or retokenization differences.
    assert set(prompts['eos']) == {248046, 248044} and tok.token_to_id('</think>') == prompts['close_id']
    used = {i for ids in prompts['ids'].values() for i in ids} | set(prompts['eos']) | {prompts['close_id']}
    for i in used:
        assert lib.token_text(i).decode('utf8') == tok.id_to_token(i), i
    sample = np.array(prompts['ids']['next20/original_first/AB'][:42], dtype=np.int32)
    lib.clear_context()
    same = forward(lib, sample).copy()
    lib.clear_context()
    forward(lib, sample[:-1])
    last = forward(lib, sample[-1:])
    checks = native.compare(last, same)
    assert checks['total_variation'] < 0.1 and checks['cosine'] > 0.98, checks
    return dict(prompt_token_ids_checked=len(used), split_prefill=checks, memory_mib=memory_mib())


def generate(lib, tok, plan, prompts, item):
    name = 'hidden' if item['mask'] else item['world']
    key = f"{item['scene']}/{name}/{item['titles']}"
    ids = np.array(prompts['ids'][key], dtype='<i4')
    assert list(ids[-len(prompts['suffix']):]) == prompts['suffix']
    assert tok.decode(prompts['suffix'], skip_special_tokens=False).rstrip().endswith('<think>')
    budget = plan['context'] - len(ids)
    rec = dict(**item, id=key, input_positions=len(ids), prompt_uint32_le_sha256=sha256(ids).hexdigest(),
               generation_budget=budget, seed=plan['seed'], thinking=True)
    save('current.json', rec)
    rng = np.random.default_rng(plan['seed'])
    seen = np.zeros(VOCAB, dtype=np.float32)
    token = np.zeros(1, dtype=np.int32)
    end = set(prompts['eos'])
    lib.clear_context()
    start = time.monotonic()
    logits = forward(lib, ids)
    prefill = time.monotonic() - start
    stop, boundary, visible, digest = 'context', None, [], sha256()
    for n in range(1, budget + 1):
        sampled = native.sample(logits, seen, rng, plan['sampling'])
        digest.update(sampled.to_bytes(4, 'little'))
        if sampled in end:
            stop = 'eos'
            break
        if boundary is not None:
            visible.append(sampled)
        elif sampled == prompts['close_id']:
            boundary = n
        if n % 1024 == 0:
            save('current.json', dict(**rec, generated=n, elapsed=time.monotonic()-start))
        if n < budget:
            token[0] = sampled
            logits = forward(lib, token)
    elapsed = time.monotonic() - start
    reasoning = n - int(stop == 'eos') if boundary is None else boundary - 1
    return dict(**rec, seconds=elapsed, prefill_seconds=prefill, output_tokens=n, stop=stop,
                eos_id=sampled if stop == 'eos' else None, reasoning_tokens=reasoning,
                thinking_final_start=boundary, visible_tokens=len(visible), final_ids=visible,
                response=tok.decode(visible, skip_special_tokens=False), memory_mib=memory_mib(),
                generated_uint32_le_sha256=digest.hexdigest())


def main():
    start = time.monotonic()
    OUT.mkdir(exist_ok=True)
    plan = read(ROOT / 'protocol.json')
    inputs = read('prompts.json')
    assert plan['context'] == plan['engine']['context'] == 262144
    assert plan['sampling']['temperature'] == 1.0 and plan['sampling']['repetition_penalty'] == 1.0
    assert sha('tokenizer.json') == plan['tokenizer_files']['tokenizer.json']
    tok = Tokenizer.from_file('tokenizer.json')
    weights, = Path('.').glob('*/' + plan['weights']['name'])
    proof = read(weights.parent / 'verified.json')
    assert proof['sha256'] == plan['weights']['sha256'] and proof['bytes'] == weights.stat().st_size
    lib = build(plan)
    path = OUT / 'predictions.jsonl'
    prev = list(map(json.loads, path.read_bytes().splitlines())) if path.exists() else []
    sequence = plan['questions']
    assert all(all(v[k] == x for k, x in q.items()) for v, q in zip(prev, sequence[:len(prev)], strict=True))
    try:
        code = lib.init_model(os.fsencode(weights), plan['context'])
        if code:
            raise RuntimeError(f'CUDA model preflight failed at step {code}')
        check = calibrate(lib, tok, inputs)
        save('calibration.json', check)
        with path.open('a', encoding='utf8') as stream:
            for item in sequence[len(prev):]:
                row = generate(lib, tok, plan, inputs, item)
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                stream.flush()
                prev.append(row)
                print(row['id'], row['stop'], row['output_tokens'], flush=True)
        save('summary.json', dict(protocol=sha(ROOT / 'protocol.json'), predictions=sha(path),
                                  prompts=sha('prompts.json'), seconds=time.monotonic()-start,
                                  completed=[v['id'] for v in prev], eos=inputs['eos'],
                                  context=plan['context'], engine=plan['engine'], weights=proof))
    finally:
        lib.release_model()


if __name__ == '__main__':
    main()
