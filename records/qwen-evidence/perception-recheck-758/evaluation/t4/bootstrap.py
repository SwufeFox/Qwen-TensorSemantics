"""Prepare the pinned Qwen release without managing the Colab session lifetime."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib.metadata import version
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
ENV_PY = ROOT / 'env/bin/python'
BASE = ROOT / 'base'
MANIFEST = json.loads((ROOT / 'base-manifest.json').read_text())
START = time.time()


def put(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(path)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def libraries():
    if not ENV_PY.exists():
        subprocess.run([sys.executable, '-m', 'venv', '--without-pip', '--system-site-packages', str(ENV_PY.parent.parent)], check=True)
    install = [sys.executable, '-m', 'pip', '--python', str(ENV_PY), 'install', '--disable-pip-version-check']
    subprocess.run(install + ['transformers==5.3.0','peft==0.18.1','accelerate==1.13.0'], check=True)
    subprocess.run(install + ['--no-deps','bitsandbytes==0.49.2'], check=True)
    probe = '''import json,torch,transformers,peft,accelerate
from importlib.metadata import version
from transformers.models.qwen3_5 import modeling_qwen3_5 as q
import bitsandbytes as bnb
assert torch.cuda.is_available() and torch.cuda.get_device_capability(0)==(7, 5)
assert bnb.functional.quantize_4bit(torch.ones(64,device='cuda'),quant_type='nf4')[0].is_cuda
print(json.dumps(dict(torch=str(torch.__version__),transformers=transformers.__version__,peft=peft.__version__,accelerate=accelerate.__version__,bitsandbytes=version('bitsandbytes'),fla_available=bool(q.chunk_gated_delta_rule),gpu=torch.cuda.get_device_name(0),bytes=torch.cuda.get_device_properties(0).total_memory)))'''
    out = subprocess.check_output([str(ENV_PY), '-c', probe], text=True)
    return json.loads(out.strip().splitlines()[-1])


def weights():
    from huggingface_hub import hf_hub_download
    BASE.mkdir(exist_ok=True)
    def one(item):
        name, expected = item
        path = BASE / name
        if path.is_file() and path.stat().st_size == expected['bytes'] and sha(path) == expected['sha256']:
            return name
        for attempt in range(3):
            try:
                got = Path(hf_hub_download(MANIFEST['base'], name, revision=MANIFEST['revision'], local_dir=str(BASE), force_download=(attempt > 0 and path.is_file())))
                if got.stat().st_size != expected['bytes'] or sha(got) != expected['sha256']:
                    raise ValueError(f'{name} does not match the frozen 9B artifact')
                return name
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(3*(attempt+1))
    done = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        jobs = [ex.submit(one, i) for i in MANIFEST['artifacts'].items()]
        for future in as_completed(jobs):
            done.append(future.result()); print('VERIFIED',done[-1],flush=True)
            put(ROOT/'fetch.json',dict(verified=done,total=len(jobs)))
    return done


try:
    hardware = subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],text=True).strip()
    if 'T4' not in hardware:
        raise RuntimeError('assigned hardware is not a T4')
    put(ROOT/'bootstrap.json',dict(status='running',hardware=hardware,started=START,release='manual'))
    print('HARDWARE',hardware,'DISK',shutil.disk_usage(ROOT).free,flush=True)
    with ThreadPoolExecutor(max_workers=2) as ex:
        packages, artifacts = ex.submit(libraries), ex.submit(weights)
        environment, verified = packages.result(), artifacts.result()
    put(ROOT/'bootstrap.json',dict(status='ready',hardware=hardware,packages=environment,verified=verified,
        base=MANIFEST['base'],revision=MANIFEST['revision'],started=START,seconds=time.time()-START,release='manual'))
    print('BOOTSTRAP_READY',flush=True)
except BaseException as error:
    put(ROOT/'bootstrap.json',dict(status='failed',error=type(error).__name__,started=START,seconds=time.time()-START,release='manual'))
    traceback.print_exc()
    raise
