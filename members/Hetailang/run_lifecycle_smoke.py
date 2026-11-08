#!/usr/bin/env python3
"""Run the H100 AWQ lifecycle smoke in a new, self-contained result directory.

Usage: .venv/bin/python members/Hetailang/run_lifecycle_smoke.py
Model weights remain in the shared Hugging Face cache; compilation caches use
local /tmp storage. All inputs, code snapshots, and results are recorded per run.
"""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / 'members/Hetailang/plans/lifecycle_qwen3-8b-awq.json'
sys.path.insert(0, str(ROOT / 'bench'))
import lifecycle


def environment(cache):
    os.environ.update(PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      VLLM_NO_USAGE_STATS='1', DO_NOT_TRACK='1', TOKENIZERS_PARALLELISM='false',
                      NO_PROXY='127.0.0.1,localhost', no_proxy='127.0.0.1,localhost', TZ='Asia/Shanghai')
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
    for key, subdir in {'XDG_CACHE_HOME': 'xdg', 'VLLM_CACHE_ROOT': 'vllm',
                        'TRITON_CACHE_DIR': 'triton', 'TORCHINDUCTOR_CACHE_DIR': 'inductor',
                        'FLASHINFER_WORKSPACE_BASE': 'flashinfer', 'CUDA_CACHE_PATH': 'cuda'}.items():
        path = cache / subdir
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)


def preflight(out):
    with lifecycle.gpu_lock():
        idle = lifecycle.wait_gpu_idle(1024, timeout=5, progress=print)
        import torch
        if torch.cuda.get_device_capability(0) != (9, 0):
            raise RuntimeError('This plan expects a Hopper GPU with compute capability 9.0')
        for dtype in (torch.float16, torch.bfloat16):
            x = torch.ones((32, 32), device='cuda', dtype=dtype)
            torch.testing.assert_close(x @ x, torch.full_like(x, 32))
            torch.cuda.synchronize()
            del x
        git = ['git', '-c', f'safe.directory={ROOT}', '-C', str(ROOT)]
        report = dict(time_utc=datetime.now(timezone.utc).isoformat(), python=sys.version,
                      executable=sys.executable, torch_cuda=torch.version.cuda, idle_memory_mib=idle,
                      gpu=lifecycle.gpu_query('name,uuid,driver_version,memory.total,power.limit,compute_cap'),
                      packages={n: version(n) for n in ['torch', 'vllm', 'transformers', 'flashinfer-python',
                                                       'arctic-inference', 'numpy', 'aiohttp']},
                      code_commit=subprocess.check_output(git + ['rev-parse', 'HEAD'], text=True).strip(),
                      worktree_status=subprocess.check_output(git + ['status', '--short'], text=True),
                      reference_commit=json.loads(TEMPLATE.read_text())['reference_commit'],
                      code_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in [*sorted((ROOT / 'bench').glob('*.py')), Path(__file__), TEMPLATE]},
                      runtime_environment={k: v for k, v in os.environ.items()
                                           if k in ('CUDA_VISIBLE_DEVICES', 'HF_HOME', 'HF_HUB_OFFLINE',
                                                    'VLLM_CACHE_ROOT', 'FLASHINFER_WORKSPACE_BASE', 'CUDA_CACHE_PATH')},
                      fp16_bf16_cuda_checks=True)
        (out / 'environment.json').write_text(json.dumps(report, indent=2) + '\n')
        print('H100 preflight passed; FP16/BF16 CUDA operations succeeded.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--models', type=Path, default=ROOT / 'work/h100/models')
    parser.add_argument('--data', type=Path, default=ROOT / 'work/h100/data/instructcoder/valid.json')
    parser.add_argument('--port', type=int, default=8010)
    parser.add_argument('--cache-root', type=Path,
                        default=Path(tempfile.gettempdir()) / f'csci5540-h100-runtime-{os.getuid()}')
    parser.add_argument('--preflight-only', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    environment(args.cache_root.resolve())
    if args.preflight_only:
        preflight(args.out)
        return 0
    out = (args.out or ROOT / 'results/h100' / ('lifecycle_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
                                             + '_' + uuid.uuid4().hex[:6])).resolve()
    if out.exists():
        parser.error(f'{out} already exists; use a new --out to preserve prior results')
    models, data = args.models.resolve(), args.data.resolve()
    for path in [data, models / 'Qwen--Qwen3-8B-AWQ/config.json', models / 'z-lab--Qwen3-8B-DFlash-b16/config.json']:
        if not path.is_file():
            parser.error(f'Missing input: {path}')
    out.mkdir(parents=True)
    print(f'Results: {out}', flush=True)
    for path in sorted((ROOT / 'bench').glob('*.py')):
        dest = out / 'source/bench' / path.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
    shutil.copy2(__file__, out / 'source/run_lifecycle_smoke.py')
    shutil.copy2(models / 'REVISIONS.txt', out / 'model_revisions.txt')
    shutil.copy2(ROOT / 'members/Hetailang/requirements-lock.txt', out / 'requirements-lock.txt')
    probe = [sys.executable, str(Path(__file__).resolve()), '--preflight-only', '--out', str(out),
             '--cache-root', str(args.cache_root.resolve())]
    if lifecycle.run_foreground(probe, cwd=ROOT, log_path=out / 'preflight.log'):
        return 1
    trace = out / 'trace'
    build = [sys.executable, str(ROOT / 'bench/workload.py'), '--dataset', 'instructcoder', '--data', str(data),
             '--tokenizer', str(models / 'Qwen--Qwen3-8B-AWQ'), '--seed', '5540', '--n', '64', '--out', str(trace)]
    if lifecycle.run_foreground(build, cwd=ROOT, log_path=out / 'trace_build.log'):
        return 1
    plan = json.loads(TEMPLATE.read_text())
    plan['trace'] = str(trace)
    (out / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    command = [sys.executable, str(ROOT / 'bench/run_cells.py'), '--plan', str(out / 'plan.json'),
               '--models', str(models), '--out', str(out / 'lifecycle'), '--port', str(args.port),
               '--strict', '--fail-fast', '--max-idle-mib', '1024', '--heartbeat', '20']
    (out / 'command.json').write_text(json.dumps(command, indent=2) + '\n')
    return lifecycle.run_foreground(command, cwd=ROOT, log_path=out / 'progress.log')


if __name__ == '__main__':
    with lifecycle.shutdown_signals():
        raise SystemExit(main())
