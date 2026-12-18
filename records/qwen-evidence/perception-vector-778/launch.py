"""Run from the same staged Colab tree as 775. Give the frozen workers isolated output paths."""
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import sys

ROOT = Path('records/qwen-evidence/perception-vector-778')
SOURCE = ROOT.parent / 'perception-open-775'


def main(device):
    cfg = json.loads((ROOT / 'protocol.json').read_bytes())
    script = SOURCE / (device + '.py')
    expected = cfg['inputs'][str(script)]
    if device == 'gpu':
        recovery = json.loads((ROOT / 'evaluation/gpu-recovery.json').read_bytes())
        assert recovery['original'] == expected
        expected = recovery['corrected']
    assert sha256(script.read_bytes()).hexdigest() == expected
    old = Path.cwd()
    if device == 'tpu':
        deps = ['base', 'prepared761']
        previous, number = '775', '778'
    elif device == 'gpu':
        deps = ['tokenizer.json', 'prompts.json', 'build', 'build-receipt.json']
        deps += [f.name for f in old.glob('llama.cpp-*') if f.is_dir()]
        deps += [f.parent.name for f in old.glob('*/verified.json') if list(f.parent.glob('*.gguf'))]
        previous, number = '776', '779'
    else:
        raise ValueError('expected tpu or gpu')
    assert (old / ('output' + previous) / 'summary.json').is_file()
    work = old / ('vector' + number)
    work.mkdir(exist_ok=True)
    for name in ['records','scripts','tensor_semantics',*deps]:
        source, link = old / name, work / name
        assert source.exists()
        if not link.exists():
            link.symlink_to(source)
        assert source.samefile(link)
    dest, local = old / ('output' + number), work / ('output' + previous)
    dest.mkdir(exist_ok=True)
    if not local.exists():
        local.symlink_to(dest)
    assert dest.samefile(local)
    sys.path.insert(0, str(old))
    os.chdir(work)
    spec = spec_from_file_location('single_panel', script)
    worker = module_from_spec(spec)
    spec.loader.exec_module(worker)
    worker.ROOT = ROOT
    worker.main()


if __name__ == '__main__':
    main(sys.argv[1])
