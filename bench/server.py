"""Launch a vLLM OpenAI server for one method and memory setting; record the KV capacity actually allocated.

Targets are Qwen3 models staged under --models as <org>--<name> (TARGETS below); every target shares one tokenizer.
SD methods: ar | ngram | ngram_gpu | suffix | eagle3 | draft | dflash. KV options: KV dtype (auto/fp8), prefix caching
(off by default), CPU offload of KV blocks. Memory is set as a total GPU memory ceiling, either a fraction
(--gpu-memory-utilization) or absolute GiB converted with the card's total memory (emulating a smaller card), or as a
fixed KV block count (--num-gpu-blocks-override, capacity-controlled diagnostic).

The weight dtype defaults to `auto`, which keeps each checkpoint's own dtype (BF16 for Qwen3, FP16 for the AWQ build);
a plan sets `dtype` explicitly to make the cards comparable (the proposal runs Qwen3-8B in FP16, as Turing has no BF16).

Usage (blocks until the server is healthy, leaves it running, writes server.json; run_cells.py uses launch/stop):
  python bench/server.py --method eagle3 --k 3 --models /path/models --gpu-util 0.85 --out runs/<cell> &
"""
import argparse
import json
import math
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from lifecycle import stop_group, shutdown_signals

DRAFT = 'Qwen--Qwen3-0.6B'
# Per-target drafters. EAGLE-3 and DFlash heads are trained per target; these are public checkpoints still to be loaded
# in vLLM (plans/b300/smoke.json). A plan can override with "draft_model".
TARGETS = {
    'qwen3-4b': dict(path='Qwen--Qwen3-4B', eagle3='AngelSlim--Qwen3-4B_eagle3', dflash=None),  # EnderMio's RTX 3090 study (members/EnderMio/)
    'qwen3-8b': dict(path='Qwen--Qwen3-8B', eagle3='AngelSlim--Qwen3-8B_eagle3', dflash='z-lab--Qwen3-8B-DFlash-b16'),
    'qwen3-8b-awq': dict(path='Qwen--Qwen3-8B-AWQ', eagle3='AngelSlim--Qwen3-8B_eagle3', dflash='z-lab--Qwen3-8B-DFlash-b16'),
    'qwen3-32b': dict(path='Qwen--Qwen3-32B', eagle3='AngelSlim--Qwen3-32B_eagle3', dflash=None),
}
METHODS = ['ar', 'ngram', 'ngram_gpu', 'suffix', 'eagle3', 'draft', 'dflash']
CAPACITY_PATTERNS = {
    'kv_cache_tokens': r'GPU KV cache size: ([\d,]+) tokens',
    'max_concurrency': r'Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x',
    'available_kv_gib': r'Available KV cache memory: (-?[\d.]+) GiB',
    'num_gpu_blocks': r'# GPU blocks: (\d+)',
    'model_weights_gib': r'Model loading took ([\d.]+) GiB',
}


def spec_config(method, models, k, target='qwen3-8b', draft_model=None, spec_extra=None):
    """speculative_config for vLLM; spec_extra is merged last (e.g. lookup window, or a load-based disable threshold)."""
    if method == 'ar':
        return None
    t = TARGETS[target]
    if method in ('ngram', 'ngram_gpu'):  # same lookup window; ngram runs the proposer on CPU, ngram_gpu on the GPU
        sc = dict(method=method, num_speculative_tokens=k, prompt_lookup_max=4, prompt_lookup_min=2)
    elif method == 'suffix':  # SuffixDecoding; needs arctic-inference in the runtime. k is the maximum draft length.
        sc = dict(method='suffix', num_speculative_tokens=k)
    elif method in ('eagle3', 'dflash', 'draft'):
        name = draft_model or (DRAFT if method == 'draft' else t[method])
        if not name:
            raise ValueError(f'no {method} drafter registered for {target}; set "draft_model" in the plan')
        sc = dict(method='draft_model' if method == 'draft' else method, model=str(Path(models) / name), num_speculative_tokens=k)
    else:
        raise ValueError(method)
    return {**sc, **(spec_extra or {})}


def no_proxy_opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def gpu_total_gib():
    """Total memory of the first visible GPU (nvidia-smi ignores CUDA_VISIBLE_DEVICES, so pass its first entry)."""
    dev = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0]
    r = subprocess.run(['nvidia-smi', '-i', dev, '--query-gpu=memory.total', '--format=csv,noheader,nounits'],
                       capture_output=True, text=True, check=True)
    return int(r.stdout.split()[0]) / 1024


def build_args(python, models, method, k, gpu_util, num_gpu_blocks, max_model_len, max_num_seqs, port, target='qwen3-8b',
               dtype='auto', kv_cache_dtype='auto', prefix_caching=False, kv_offload_gib=None, block_size=None,
               draft_model=None, spec_extra=None, extra_args=None):
    args = [python, '-m', 'vllm.entrypoints.openai.api_server', '--model', str(Path(models) / TARGETS[target]['path']),
            '--served-model-name', target, '--port', str(port), '--dtype', dtype, '--seed', '0',
            '--gpu-memory-utilization', f'{gpu_util:.4f}', '--max-model-len', str(max_model_len),
            '--max-num-seqs', str(max_num_seqs), '--kv-cache-dtype', kv_cache_dtype,
            '--enable-prefix-caching' if prefix_caching else '--no-enable-prefix-caching']
    if block_size:
        args += ['--block-size', str(block_size)]
    if num_gpu_blocks:
        args += ['--num-gpu-blocks-override', str(num_gpu_blocks)]
    if kv_offload_gib:  # vLLM's native CPU offloading connector; it keeps evicted blocks for reuse, so it needs prefix caching
        args += ['--kv-offloading-backend', 'native', '--kv-offloading-size', str(kv_offload_gib)]
    sc = spec_config(method, models, k, target, draft_model, spec_extra)
    if sc:
        args += ['--speculative-config', json.dumps(sc)]
    return args + list(extra_args or []), sc


def memory_args(gpu_util=0.85, gpu_mem_gib=None, kv_tokens=None, num_gpu_blocks=None, block_size=None):
    """Resolve the memory setting: an absolute ceiling in GiB overrides the fraction; a KV token cap becomes a block count."""
    total = None
    if gpu_mem_gib:
        total = gpu_total_gib()
        gpu_util = gpu_mem_gib / total
    if kv_tokens:
        num_gpu_blocks = math.ceil(kv_tokens / (block_size or 16))
    return dict(gpu_util=gpu_util, num_gpu_blocks=num_gpu_blocks), total


def launch(out, startup_timeout=900, env=None, progress=None, **kw):
    """Start vLLM, wait for /health; return (process, info). The caller stops the process. `env` adds server environment
    variables (e.g. VLLM_USE_FLASHINFER_SAMPLER) on top of the job's. `progress`, if given, is called with the seconds
    waited so far about once a minute while the server is still starting."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    args, sc = build_args(**kw)
    # Never accept an old server's /health as the new server's readiness.
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(('127.0.0.1', kw['port']))
    # Popen duplicates the handle into the child, so the parent closes its own copy here rather than holding one open
    # per server for the whole job.
    with open(out / 'server.log', 'w') as log:
        proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                env={**os.environ, **(env or {})})
    try:
        return wait_for_server(proc, out, args, sc, startup_timeout, env, progress, kw)
    except BaseException:
        stop(proc)
        raise


def wait_for_server(proc, out, args, sc, startup_timeout, env, progress, kw):
    t0 = time.time()
    healthy = False
    beat = t0
    while time.time() - t0 < startup_timeout and proc.poll() is None:
        if progress and time.time() - beat >= 60:
            beat = time.time()
            progress(beat - t0)
        try:
            healthy = no_proxy_opener().open(f"http://127.0.0.1:{kw['port']}/health", timeout=2).status == 200
        except Exception:
            pass
        if healthy:
            break
        time.sleep(2)
    text = (out / 'server.log').read_text(errors='replace')
    cap = {}
    for key, pat in CAPACITY_PATTERNS.items():
        m = re.findall(pat, text)
        if m:
            cap[key] = m[-1]
    info = dict(method=kw['method'], k=kw['k'], target=kw.get('target', 'qwen3-8b'), spec_config=sc, args=args, env=env or {},
                pid=proc.pid, healthy=healthy, startup_s=time.time() - t0, returncode=proc.poll(), capacity=cap,
                failure=classify_failure(text) if not healthy else None)
    (out / 'server.json').write_text(json.dumps(info, indent=1))
    return proc, info


def classify_failure(text):
    if 'Free memory on device' in text and 'less than desired GPU memory utilization' in text:
        kind = 'gpu_busy'
    elif 'No available memory for the cache blocks' in text:
        kind = 'kv_budget_exhausted'
    else:
        kind = 'startup_failed'
    lines = [l.strip() for l in text.splitlines() if re.search(r'(?:Error|Exception):', l)]
    root = next((l for l in lines if 'Engine core initialization failed' not in l), None)
    return dict(kind=kind, detail=(root or 'No exception recorded; inspect server.log and startup timeout')[-1000:])


def stop(proc, timeout=20):
    return stop_group(proc, timeout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', choices=METHODS, required=True)
    ap.add_argument('--k', type=int, default=3, help='draft length (num_speculative_tokens)')
    ap.add_argument('--target', choices=sorted(TARGETS), default='qwen3-8b')
    ap.add_argument('--models', required=True)
    ap.add_argument('--dtype', default='auto',
                    help="auto keeps each checkpoint's own dtype: BF16 for Qwen3, FP16 for the AWQ build")
    ap.add_argument('--kv-cache-dtype', default='auto', help='auto | fp8 | fp8_e4m3 | fp8_e5m2')
    ap.add_argument('--prefix-caching', action='store_true')
    ap.add_argument('--kv-offload-gib', type=float, default=None, help='CPU memory for offloaded KV blocks')
    ap.add_argument('--gpu-util', type=float, default=0.85)
    ap.add_argument('--gpu-mem-gib', type=float, default=None, help='absolute memory ceiling; overrides --gpu-util')
    ap.add_argument('--num-gpu-blocks', type=int, default=None, help='fixed KV block cap (diagnostic)')
    ap.add_argument('--kv-tokens', type=int, default=None, help='fixed KV token cap, converted to blocks')
    ap.add_argument('--block-size', type=int, default=None)
    ap.add_argument('--max-model-len', type=int, default=8192)
    ap.add_argument('--max-num-seqs', type=int, default=256)
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--python', default=sys.executable)
    ap.add_argument('--startup-timeout', type=float, default=900)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    mem, _ = memory_args(a.gpu_util, a.gpu_mem_gib, a.kv_tokens, a.num_gpu_blocks, a.block_size)
    proc, info = launch(a.out, a.startup_timeout, python=a.python, models=a.models, method=a.method, k=a.k, target=a.target,
                        dtype=a.dtype, kv_cache_dtype=a.kv_cache_dtype, prefix_caching=a.prefix_caching,
                        kv_offload_gib=a.kv_offload_gib, block_size=a.block_size, max_model_len=a.max_model_len,
                        max_num_seqs=a.max_num_seqs, port=a.port, **mem)
    print(json.dumps(info, indent=1))
    sys.exit(0 if info['healthy'] else 1)


if __name__ == '__main__':
    with shutdown_signals():
        main()
