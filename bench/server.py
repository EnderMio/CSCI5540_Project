"""Launch a vLLM OpenAI server for one method and memory setting; record the KV capacity actually allocated.

Methods: ar | ngram | eagle3 | draft. Memory is set either as a total GPU memory ceiling
(--gpu-memory-utilization, deployment comparison) or as a fixed KV block count (--num-gpu-blocks-override,
capacity-controlled diagnostic). Prefix caching is disabled to keep the interpretation bounded (proposal section 4).

Usage (blocks until the server is healthy, leaves it running, writes server.json; run_cells.py uses launch/stop):
  python bench/server.py --method eagle3 --k 3 --models /path/models --gpu-util 0.85 --out runs/<cell> &
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

TARGET = 'Qwen--Qwen3-4B'
DRAFT = 'Qwen--Qwen3-0.6B'
EAGLE3 = 'AngelSlim--Qwen3-4B_eagle3'
CAPACITY_PATTERNS = {
    'kv_cache_tokens': r'GPU KV cache size: ([\d,]+) tokens',
    'max_concurrency': r'Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x',
    'available_kv_gib': r'Available KV cache memory: ([\d.]+) GiB',
    'num_gpu_blocks': r'# GPU blocks: (\d+)',
    'model_weights_gib': r'Model loading took ([\d.]+) GiB',
}


def spec_config(method, models, k):
    if method == 'ar':
        return None
    if method in ('ngram', 'ngram_gpu'):  # same lookup window; ngram runs the proposer on CPU, ngram_gpu on the GPU
        return dict(method=method, num_speculative_tokens=k, prompt_lookup_max=4, prompt_lookup_min=2)
    if method == 'eagle3':
        return dict(method='eagle3', model=str(Path(models) / EAGLE3), num_speculative_tokens=k)
    if method == 'draft':
        return dict(method='draft_model', model=str(Path(models) / DRAFT), num_speculative_tokens=k)
    raise ValueError(method)


def no_proxy_opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def build_args(python, models, method, k, gpu_util, num_gpu_blocks, max_model_len, max_num_seqs, port):
    args = [python, '-m', 'vllm.entrypoints.openai.api_server', '--model', str(Path(models) / TARGET),
            '--served-model-name', 'qwen3-4b', '--port', str(port), '--dtype', 'bfloat16', '--seed', '0',
            '--gpu-memory-utilization', str(gpu_util), '--max-model-len', str(max_model_len),
            '--max-num-seqs', str(max_num_seqs), '--no-enable-prefix-caching']
    if num_gpu_blocks:
        args += ['--num-gpu-blocks-override', str(num_gpu_blocks)]
    sc = spec_config(method, models, k)
    if sc:
        args += ['--speculative-config', json.dumps(sc)]
    return args, sc


def launch(out, startup_timeout=900, env=None, **kw):
    """Start vLLM, wait for /health; return (process, info). The caller stops the process. `env` adds server environment
    variables (e.g. VLLM_USE_FLASHINFER_SAMPLER) on top of the job's."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    args, sc = build_args(**kw)
    log = open(out / 'server.log', 'w')
    proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env={**os.environ, **(env or {})})
    t0 = time.time()
    healthy = False
    while time.time() - t0 < startup_timeout and proc.poll() is None:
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
    info = dict(method=kw['method'], k=kw['k'], spec_config=sc, args=args, env=env or {}, pid=proc.pid, healthy=healthy,
                startup_s=time.time() - t0, returncode=proc.poll(), capacity=cap)
    (out / 'server.json').write_text(json.dumps(info, indent=1))
    return proc, info


def stop(proc, timeout=60):
    """SIGINT the server's process group, then SIGKILL if it does not exit."""
    import os
    import signal
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGINT)
        try:
            proc.wait(timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(30)
    return proc.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', choices=['ar', 'ngram', 'ngram_gpu', 'eagle3', 'draft'], required=True)
    ap.add_argument('--k', type=int, default=3, help='draft length (num_speculative_tokens)')
    ap.add_argument('--models', required=True)
    ap.add_argument('--gpu-util', type=float, default=0.85)
    ap.add_argument('--num-gpu-blocks', type=int, default=None, help='fixed KV block cap (diagnostic)')
    ap.add_argument('--max-model-len', type=int, default=8192)
    ap.add_argument('--max-num-seqs', type=int, default=256)
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--python', default=sys.executable)
    ap.add_argument('--startup-timeout', type=float, default=900)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    proc, info = launch(a.out, a.startup_timeout, python=a.python, models=a.models, method=a.method, k=a.k,
                        gpu_util=a.gpu_util, num_gpu_blocks=a.num_gpu_blocks, max_model_len=a.max_model_len,
                        max_num_seqs=a.max_num_seqs, port=a.port)
    print(json.dumps(info, indent=1))
    sys.exit(0 if info['healthy'] else 1)


if __name__ == '__main__':
    main()
