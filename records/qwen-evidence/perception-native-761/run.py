"""Run the pinned 761 TPU experiment, retaining final responses and token counts only."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import jax
import numpy as np
from ml_dtypes import bfloat16
from tokenizers import Tokenizer

from decoder import Decoder


PLAN = Path('records/qwen-evidence/perception-native-761/evaluation/v5e-bf16/protocol.json')
PRE = Path('prepared761')
OUT = Path('output761')


def save(name, data):
    tmp = OUT / (name + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(OUT / name)


def distribution(x):
    exp = np.exp(x - x.max())
    return exp / exp.sum()


def compare(actual, reference):
    assert actual.shape == reference.shape == (248320,) and np.isfinite(actual).all()
    cosine = np.dot(actual, reference) / (np.linalg.norm(actual) * np.linalg.norm(reference))
    tv = np.abs(distribution(actual) - distribution(reference)).sum() / 2
    return dict(cosine=float(cosine), total_variation=float(tv), top_tpu=int(actual.argmax()),
                top_reference=int(reference.argmax()),
                top10_shared=len(set(actual.argsort()[-10:]) & set(reference.argsort()[-10:])))


def calibrate(model, info):
    ids = np.array(info['probe_ids'])
    checks = {}
    for trained in (False, True):
        label = 'trained' if trained else 'base'
        model.reset(trained)
        hf = np.load(PRE / (label + '.npy'))
        x = model.forward(model.embed[ids[:-1]])
        pre = model.project(x)
        nxt = model.decode(int(ids[-1]))
        checks[label] = [compare(pre, hf[0]), compare(nxt, hf[1])]
        print('HF', label, checks[label], model.stats(), flush=True)
        save('calibration.json', checks)
    # Prevent publishing inference from a numerically incompatible port.
    assert all(v['cosine'] >= 0.98 and v['total_variation'] <= 0.15
               for pair in checks.values() for v in pair), checks
    return checks


def sample(logits, seen, rng, policy):
    assert np.isfinite(logits).all()
    scores = logits - seen
    k = policy['top_k']
    top = np.argpartition(scores, -k)[-k:]
    top = top[np.argsort(scores[top])[::-1]]
    probs = distribution(scores[top].astype(np.float64))
    probs[probs.cumsum() - probs >= policy['top_p']] = 0
    token = int(rng.choice(top, p=probs / probs.sum()))
    seen[token] = policy['presence_penalty']
    return token


def run_one(model, tok, info, cfg, condition, world):
    name, arm, trained, thinking = condition
    scene, = cfg['scenes']
    key = f'{name}/{scene}/{world}/open'
    prefix = np.load(PRE / f'{world}-{arm}.npy').view(bfloat16)
    assert sha256(prefix.tobytes()).hexdigest() == info['checks'][world]['embedding_sha256'][arm]
    suffix = model.embed[info['suffix'][str(thinking)]]
    inputs = np.concatenate([prefix, suffix])
    limit = cfg['context'] - len(inputs)
    assert limit > 0
    seed = cfg['seed']
    rng = np.random.default_rng(seed)
    seen = np.zeros(len(model.embed), dtype=np.float32)
    initial = dict(id=key, arm=arm, label=name, scene=scene, world=world, language=trained, thinking=thinking,
                   seed=seed, generation_budget=limit, input_positions=len(inputs), object_positions=len(prefix))
    save('current.json', initial)
    model.reset(trained)
    start = time.monotonic()
    logits = model.prefill(inputs)
    prefill = time.monotonic() - start
    stop = 'context'
    boundary = None if thinking else 0
    visible = []
    digest = sha256()
    backends = set()
    for n in range(1, limit + 1):
        backends.add('tpu' if model.accel_head is not None else 'host')
        token = sample(logits, seen, rng, cfg['sampling'])
        digest.update(token.to_bytes(4, 'little'))
        if token in info['eos']:
            stop = 'eos'
            break
        if boundary is not None:
            visible.append(token)
        elif token == info['close_id']:
            boundary = n
        if n % 512 == 0:
            save('current.json', dict(**initial, generated=n, elapsed=time.monotonic() - start, stats=model.stats()))
        if n < limit:
            logits = model.decode(token)
    elapsed = time.monotonic() - start
    reasoning = (n - int(stop == 'eos') if boundary is None else boundary - 1) if thinking else 0
    return dict(**initial, seconds=elapsed, prefill_seconds=prefill, stats=model.stats(),
                projection=sorted(backends), output_tokens=n, stop=stop, eos_id=token if stop == 'eos' else None,
                thinking_final_start=boundary, reasoning_tokens=reasoning, visible_tokens=len(visible),
                final_ids=visible, response=tok.decode(visible, skip_special_tokens=False),
                generated_uint32_le_sha256=digest.hexdigest())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--calibrate-only', action='store_true')
    args = cli.parse_args()
    OUT.mkdir(exist_ok=True)
    start = time.monotonic()
    info = json.loads((PRE / 'reference.json').read_bytes())
    cfg = json.loads(PLAN.read_bytes())
    assert sha256(PLAN.read_bytes()).hexdigest() == info['plan']
    assert cfg['sampling'] == dict(temperature=1.0, top_k=20, top_p=0.95, min_p=0.0,
                                   presence_penalty=1.5, repetition_penalty=1.0)
    assert cfg['context'] == 262144 and cfg['precision'] == 'bf16'
    tok = Tokenizer.from_file('base/tokenizer.json')
    model = Decoder(info)
    print('decoder loaded', model.device.device_kind, time.monotonic() - start, model.stats(), flush=True)
    checks = calibrate(model, info)
    if args.calibrate_only:
        return
    preds = OUT / 'predictions.jsonl'
    runs = [(c, w) for c in cfg['conditions'] for w in ['original', 'changed']
            if w == 'original' or c[1] != 'place_blank']
    completed = [json.loads(line) for line in preds.read_bytes().splitlines()] if preds.exists() else []
    assert [(v['label'], v['world']) for v in completed] == [(c[0], w) for c, w in runs[:len(completed)]]
    with preds.open('a', encoding='utf8') as stream:
        for condition, world in runs[len(completed):]:
            row = run_one(model, tok, info, cfg, condition, world)
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush()
            completed.append(row)
            print(row['id'], row['stop'], row['output_tokens'], row['visible_tokens'], round(row['seconds'], 1), flush=True)
    save('summary.json', dict(completed=[v['id'] for v in completed], predictions=sha256(preds.read_bytes()).hexdigest(),
                              seconds=time.monotonic() - start, stats=model.stats(), device=model.device.device_kind,
                              jax=jax.__version__, plan=info['plan'], checks=checks))


if __name__ == '__main__':
    main()
