"""Collect visible chat deltas and reported usage from the same local endpoint after a connection timeout."""
import json
import os
import time
from urllib.request import Request, urlopen


def query(body):
    payload = dict(body, stream=True, stream_options=dict(include_usage=True))
    req = Request(os.environ['OPENAI_BASE_URL'].rstrip('/') + '/chat/completions',
                  data=json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode(),
                  headers={'Authorization': 'Bearer ' + os.environ['OPENAI_API_KEY'],
                           'Content-Type': 'application/json'})
    started = time.monotonic()
    content, model, finish, usage, created = [], None, None, None, None
    with urlopen(req, timeout=900) as response:
        for raw in response:
            if not raw.startswith(b'data:'):
                continue
            data = raw[5:].strip()
            if data == b'[DONE]':
                break
            event = json.loads(data)
            if 'error' in event:
                raise RuntimeError('provider interrupted generation')
            if event.get('model'):
                model = event['model']
                assert model == body['model']
            if event.get('usage'):
                usage = event['usage']
            created = created or event.get('created')
            for choice in event.get('choices', []):
                assert choice['index'] == 0
                if choice.get('finish_reason'):
                    finish = choice['finish_reason']
                delta = choice.get('delta', {})
                if delta.get('content'):
                    content.append(delta['content'])
    if model is None or not finish or usage is None:
        raise RuntimeError('incomplete streaming receipt')
    return dict(model=model, created=created, finish=finish, response=''.join(content), usage=usage,
                seconds=time.monotonic() - started, transport='stream')
