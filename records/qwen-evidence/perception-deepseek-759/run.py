"""Build the same financial conversations for a text-only chat endpoint."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import time
from urllib.request import Request, urlopen

from scripts.qwen_perception_interface import object_layout

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / 'perception-recheck-758'
MODEL = 'opencode-go/deepseek-v4.1-flash'


def encoded(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()


def literal(text, *, add_special_tokens):
    assert not add_special_tokens
    return {'input_ids': [text]}


def table(obj, masked):
    # Preserve nulls, set sizes, axis semantics and the original scalar spelling.
    def withheld(value, position):
        return ['null' if value is None else '?']

    layout = object_layout(obj, literal, 'text', '', number_tokens=withheld if masked else None)
    return ''.join(layout.ids)


# Only first-turn answers need the controls that distinguish effort from the length cap.
MODES = {
    'direct': ('open', 'blank', 'review', 'masked'),
    'max': ('open', 'blank', 'review', 'masked'),
    'max384': ('open',),
    'high': ('open',),
    'long_direct': ('open',),
}


def conversations(condition='direct'):
    plan = json.loads((STUDY / 'protocol.json').read_bytes())

    def read(path, digest):
        raw = Path(path).read_bytes()
        assert sha256(raw).hexdigest() == digest
        return list(map(json.loads, raw.splitlines()))

    objects = read(Path(plan['source']) / 'test.objects.jsonl', plan['hashes']['test.objects.jsonl'])
    tables = {(v['scene'], v['world']): v['obj'] for v in objects}
    bindings = read(plan['bindings'], plan['bindings_sha'])
    drafts = {v['uid']: v['draft'] for v in read(plan['drafts'], plan['drafts_sha'])}
    assert len(bindings) == len(drafts) * 2 == 48
    ceiling = json.loads((HERE / 'model.json').read_bytes())['max_output_tokens']
    for mode in MODES[condition]:
        seen = set()
        for b in bindings:
            scene, world = b['scene'], b['world']
            text = table(tables[scene, world], mode in ('blank', 'masked'))
            messages = [dict(role='user', content=text + '\n' + plan['first_prompt'])]
            uid = None
            if mode in ('review', 'masked'):
                uid = b['uid']
                messages.extend([dict(role='assistant', content=drafts[uid]),
                                 dict(role='user', content=plan['conditions']['text']['prompt'])])
            payload = dict(model=MODEL, messages=messages, temperature=0, stream=False,
                           max_tokens=plan['max_new_tokens'], thinking={'type': 'disabled'})
            if condition not in ('direct', 'max384'):
                payload['max_tokens'] = ceiling
            if condition in ('max', 'max384', 'high'):
                payload['thinking']['type'] = 'enabled'
                payload['reasoning_effort'] = 'high' if condition == 'high' else 'max'
            digest = sha256(encoded(payload)).hexdigest()
            if (scene, world, uid) in seen:
                continue
            seen.add((scene, world, uid))
            yield dict(id='/'.join((mode, scene, world, uid or 'open')), arm=mode, scene=scene,
                       world=world, draft=uid, same=b['same'] if uid else None, request=digest), payload


def query(payload):
    url = os.environ['OPENAI_BASE_URL'].rstrip('/') + '/chat/completions'
    req = Request(url, data=encoded(payload), headers={'Content-Type': 'application/json',
                  'Authorization': 'Bearer ' + os.environ['OPENAI_API_KEY']})
    start = time.monotonic()
    with urlopen(req, timeout=600) as response:
        header = response.headers.get('X-Magpie-Model')
        data = json.load(response)
    if data['model'] != MODEL or header not in (None, MODEL):
        raise ValueError('requested and returned models differ')
    choice, = data['choices']
    return dict(model=data['model'], version=data.get('version'), fingerprint=data.get('system_fingerprint'),
                created=data.get('created'), finish=choice['finish_reason'], response=choice['message']['content'],
                usage=data['usage'], seconds=time.monotonic() - start)


def run(root, workers=3, condition='direct'):
    # Only identical wire requests share a response, including repeated masked controls.
    jobs = {meta['request']: body for meta, body in conversations(condition)}
    root.mkdir(exist_ok=True, parents=True)

    def send(key):
        dest = root / (key + '.json')
        if not dest.exists():
            result = query(jobs[key])
            tmp = dest.with_suffix('.tmp')
            tmp.write_bytes(encoded(dict(request=key, **result)) + b'\n')
            tmp.replace(dest)
        return key

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(send, jobs))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--condition', choices=MODES, default='direct')
    args = parser.parse_args()
    print(len(run(args.out, condition=args.condition)), 'unique responses')
