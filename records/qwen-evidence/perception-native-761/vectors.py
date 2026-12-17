"""Post-inference audit of the exact binary prefixes sent to the TPU. No outputs enter decoding."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from prepare import OUT, ROOT
from scripts.qwen_perception_interface import load_adapter, object_layout
from tensor_semantics.qwen import chat_frame


def audit():
    cfg = json.loads((ROOT / 'protocol.json').read_bytes())
    meta = json.loads((OUT / 'reference.json').read_bytes())
    tokenizer = AutoTokenizer.from_pretrained('base', use_fast=True)
    before, _ = chat_frame(tokenizer, thinking=True)
    soft = load_adapter(cfg['weights']['soft']['path'], 'cpu')
    scene, = cfg['scenes']
    assets = Path(cfg['source']) / 'test.objects.jsonl'
    items = {v['world']: v['obj'] for v in map(json.loads, assets.read_bytes().splitlines()) if v['scene'] == scene}
    assert items['original']['axes'] == items['changed']['axes']
    identities = defaultdict(set)
    coordinates = {}
    detail = {}
    for world, obj in items.items():
        layout = object_layout(obj, tokenizer, 'soft', before, adapter=soft)
        arrays = {}
        for arm, h in meta['checks'][world]['embedding_sha256'].items():
            buf = np.load(OUT / f'{world}-{arm}.npy', mmap_mode='r')
            assert sha256(buf).hexdigest() == h
            arrays[arm] = buf
        raw = [v for row in obj['values'] for v in row]
        assert len(layout.slots) == len(raw) and all(layout.observed)
        vector_ids = [sha256(arrays['soft'][i:i+2]).digest() for i in layout.slots]
        for key, value in zip(vector_ids, raw, strict=True):
            identities[key].add(value)
        coordinates[world] = list(zip(raw, vector_ids, strict=True))
        delta = (arrays['text'] != arrays['place']).any(axis=1)
        x, y = [torch.from_numpy(arrays[arm][delta]).view(torch.bfloat16).float() for arm in ('text', 'place')]
        cos = torch.nn.functional.cosine_similarity(x.double(), y.double())
        distance = (x - y).norm(dim=1) / x.norm(dim=1)
        detail[world] = dict(total_positions=len(delta), changed_positions=int(delta.sum()),
                             median_changed_cosine=float(cos.median()), min_changed_cosine=float(cos.min()),
                             median_relative_displacement=float(distance.median()),
                             max_relative_displacement=float(distance.max()), scalar_values=len(set(raw)),
                             distinct_soft_pairs=len(set(vector_ids)))
    changed = [(x, y) for (a, x), (b, y) in zip(coordinates['original'], coordinates['changed'], strict=True) if a != b]
    return dict(views=detail, changed_values=len(changed), changed_soft_pairs=sum(x != y for x, y in changed),
                distinct_soft_pairs=len(identities), distinct_pairs_with_multiple_values=sum(len(s) > 1 for s in identities.values()))


if __name__ == '__main__':
    (OUT / 'vector-checks.json').write_text(json.dumps(audit(), indent=2) + '\n')
