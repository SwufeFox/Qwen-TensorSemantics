"""Compare only two historical continuous adapters, reusing the frozen 761 and 763 generation contracts."""
from hashlib import sha256
import json
from pathlib import Path
import time

import torch
from transformers import AutoTokenizer

import run
from prepare import store
from scripts.qwen_perception_eval import load_split
from scripts.qwen_perception_interface import load_adapter, render_object
from tensor_semantics.qwen import chat_frame
from worker762 import read, sha

ROOT = Path('records/qwen-evidence/perception-transfer-764')


@torch.inference_mode()
def main():
    start = time.monotonic()
    protocol = read(ROOT / 'protocol.json')
    files = {k: Path(x['path']) for k, x in protocol['inputs'].items()}
    for k, path in files.items():
        assert sha(path) == protocol['inputs'][k]['sha256']
    compare, repeat, training = (read(files[k]) for k in ('comparison', 'recovery', 'training'))
    parent = read(repeat['main_protocol'])
    assert sha(repeat['main_protocol']) == repeat['sha256']
    assert compare['numeric']['sha256'] == parent['weights']['soft']['sha256'] == training['initial_sha256']
    cases, inputs, hashes = load_split(Path(parent['source']), 'test')
    assert hashes == parent['hashes']
    source = Path(compare['parent']).parent / 'data/objects.jsonl'
    assert sha(source) == compare['input_sha']
    panel = {x['world']: x['obj'] for x in map(json.loads, source.read_bytes().splitlines()) if x['scene'] == compare['scene']}
    tok = AutoTokenizer.from_pretrained('base', use_fast=True)
    before, tail = chat_frame(tok, thinking=True)
    assert tail.rstrip().endswith('<think>')
    info = read(run.PRE / 'reference.json')
    cache = run.PRE
    run.OUT = Path('output764')
    run.OUT.mkdir(exist_ok=True)
    model = run.Decoder(info)
    run.calibrate(model, info)
    embedding = torch.nn.Embedding.from_pretrained(torch.from_numpy(model.embed.view('uint16')).view(torch.bfloat16))
    tasks = [(compare['scene'], compare, protocol['comparisons'])]
    for scene in protocol['replication_scenes']:
        assert scene in repeat['scenes']
        assert all(c['question'] == repeat['question'] for c in cases if c['scene'] == scene and c['family'] == 'open')
        tasks.append((scene, dict(parent, seed=repeat['seed'], question=repeat['question']), protocol['replication_worlds']))
    order = [(scene, arm, w) for scene, _, worlds in tasks for arm in protocol['arms'] for w in worlds]
    path = run.OUT / 'predictions.jsonl'
    outputs = list(map(json.loads, path.read_bytes().splitlines())) if path.exists() else []
    assert [(r['scene'], r['label'], r['world']) for r in outputs] == order[:len(outputs)]
    meta = dict(protocol=sha(ROOT / 'protocol.json'), inputs={}, suffixes={}, eos=info['eos'])
    with path.open('a', encoding='utf8') as stream:
        for scene, cfg, worlds in tasks:
            info['suffix'] = {'True': tok.encode('\n' + cfg['question'] + tail, add_special_tokens=False)}
            meta['suffixes'][scene] = info['suffix']['True']
            for arm in protocol['arms']:
                saved = torch.load(files[arm], map_location='cpu', weights_only=True)
                assert saved['initial_sha256'] == training['initial_sha256']
                assert saved['train_sha256'] == training['train']['pairs_sha256'] and saved['steps'] == training['train']['steps']
                assert saved['base'] == cfg['base'] and saved['revision'] == cfg['revision']
                adapter = load_adapter(files[arm], 'cpu')
                run.PRE = cache / scene / arm
                run.PRE.mkdir(exist_ok=True, parents=True)
                info['checks'] = {}
                for world in worlds:
                    if scene == compare['scene']:
                        names = ['original', 'interior'] if world == 'original_first' else ['interior', 'original']
                        sequence = [(panel[names[0]], before + cfg['opening']), (panel[names[1]], cfg['separator'])]
                    else:
                        sequence = [(inputs[scene, world]['obj'], before)]
                    x = torch.cat([render_object(obj, tok, 'soft', adapter=adapter, embedding=embedding, before=header)
                                   for obj, header in sequence])
                    assert torch.isfinite(x).all()
                    fingerprint = sha256(x.view(torch.uint16).numpy()).hexdigest()
                    info['checks'][world] = dict(embedding_sha256=dict(soft=fingerprint))
                    key = f'{arm}/{scene}/{world}/open'
                    meta['inputs'][key] = dict(positions=len(x), sha256=fingerprint)
                    store(f'{scene}/{arm}/{world}-soft.npy', x)
                assert len({q['embedding_sha256']['soft'] for q in info['checks'].values()}) == 2
                run.save('inputs.json', meta)
                for world in worlds:
                    if len(outputs) == len(order) or order[len(outputs)] != (scene, arm, world):
                        continue
                    row = run.run_one(model, tok.backend_tokenizer, info, dict(cfg, scenes=[scene]),
                                      [arm, 'soft', False, True], world)
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                    stream.flush()
                    outputs.append(row)
                    print(row['id'], row['stop'], row['output_tokens'], row['visible_tokens'], flush=True)
    assert len(order) == len(outputs)
    meta.update(predictions=sha(path), completed=[v['id'] for v in outputs], seconds=time.monotonic() - start,
                stats=model.stats(), device=model.device.device_kind)
    run.save('summary.json', meta)


if __name__ == '__main__':
    main()
