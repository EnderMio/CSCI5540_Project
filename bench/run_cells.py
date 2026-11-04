"""Run a plan of (server configuration x arrival rates) cells inside one GPU job.

For each server configuration the vLLM server is started once, every listed arrival rate is replayed against it
(same trace), and the server is stopped before the next configuration. A failed start is recorded as an outcome.

Plan file (JSON):
  {"trace": "traces/ic_main_n800", "max_tokens": 512, "limit": 0,
   "server_defaults": {"target": "qwen3-8b", "gpu_mem_gib": 22},
   "servers": [{"name": "ar", "method": "ar", "gpu_util": 0.85, "rates": [1, 2, 4]},
               {"name": "eagle3_k3", "method": "eagle3", "k": 3, "kv_cache_dtype": "fp8", "concurrency": [1, 16, 64]}]}
Server keys (see bench/server.py): method, k, target, dtype, kv_cache_dtype, prefix_caching, kv_offload_gib, gpu_util |
gpu_mem_gib | num_gpu_blocks | kv_tokens, block_size, draft_model, spec_extra, extra_args, env, sampling, max_model_len,
max_num_seqs, trace, rates (open loop), concurrency (closed loop). server_defaults apply to every server unless overridden.

Usage:
  python bench/run_cells.py --plan plans/b300/smoke.json --models /path/models --out runs/smoke
  python bench/run_cells.py ... --resume     # same --out: skip the servers an interrupted run already finished

stdout has one JSON line per server and a summary JSON line last (scripts read it with tail -1). Progress goes to stderr
(server starts, cells, failures), all of it before the summary line.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server  # noqa: E402


def say(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def last_line(path, n=4096):
    """The last non-empty line of a log (vLLM's progress bars end lines with carriage returns)."""
    try:
        with open(path, 'rb') as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - n))
            text = f.read().decode(errors='replace')
    except OSError:
        return ''
    lines = [x.strip() for x in text.replace('\r', '\n').split('\n') if x.strip()]
    return lines[-1][-160:] if lines else ''


def last_err(stderr):
    lines = [x for x in stderr.strip().splitlines() if x.strip()]
    return lines[-1][-200:] if lines else ''


def gpu_memory_used():
    r = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                       capture_output=True, text=True)
    return [int(x) for x in r.stdout.split()] if r.returncode == 0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', required=True)
    ap.add_argument('--models', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--deadline', type=float, default=0, help='unix time after which no new server is started')
    ap.add_argument('--resume', action='store_true',
                    help='keep the servers of an earlier run_log.json in --out that started and whose cells all exited 0; '
                         'run the rest (for a plan split over several sessions)')
    a = ap.parse_args()
    with open(a.plan) as f:
        plan = json.load(f)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    done = {}
    if a.resume and (out / 'run_log.json').exists():
        with open(out / 'run_log.json') as f:
            done = {e['name']: e for e in json.load(f)
                    if e.get('healthy') and all(c['returncode'] == 0 for c in e['cells'])}
    (out / 'plan.json').write_text(json.dumps(plan, indent=1))
    here = Path(__file__).resolve().parent
    # sampling, e.g. {"temperature": 0.7, "top_p": 0.9}, per server or for the whole plan; default greedy.
    # No per-request seed: it makes vLLM fall back from FlashInfer to the PyTorch sampler.
    flags = lambda d: [x for k, v in d.items() for x in (f"--{k.replace('_', '-')}", str(v))]
    log = []
    n_servers = len(plan['servers'])
    say(f"{a.plan}: {n_servers} servers" + (f", {len(done)} kept from an earlier run" if done else ''))
    for i, cfg in enumerate(plan['servers'], 1):
        tag = f"[{i}/{n_servers}] {cfg['name']}"
        if cfg['name'] in done:
            log.append(dict(done[cfg['name']], resumed=True))
            say(f'{tag}: kept from an earlier run')
            continue
        if a.deadline and time.time() > a.deadline:
            log.append(dict(name=cfg['name'], skipped='deadline'))
            say(f'{tag}: skipped, past the deadline')
            continue
        cfg = {**plan.get('server_defaults', {}), **cfg}
        sdir = out / cfg['name']
        cells = [f'rate {r:g}' for r in cfg.get('rates', [])] + [f'B={c}' for c in cfg.get('concurrency', [])]
        mem_desc = f"{cfg['gpu_mem_gib']} GiB" if cfg.get('gpu_mem_gib') else f"util {cfg.get('gpu_util', 0.85)}"
        say(f"{tag}: starting {cfg.get('target', 'qwen3-8b')} {cfg['method']}" + (f" k={cfg['k']}" if 'k' in cfg else '')
            + f", {mem_desc}, KV {cfg.get('kv_cache_dtype', 'auto')}; "
            + (f"cells {', '.join(cells)}" if cells else 'start only (warm-up)'))
        sampling = flags(cfg.get('sampling', plan.get('sampling', {})))
        before = gpu_memory_used()
        mem, total = server.memory_args(cfg.get('gpu_util', 0.85), cfg.get('gpu_mem_gib'), cfg.get('kv_tokens'),
                                        cfg.get('num_gpu_blocks'), cfg.get('block_size'))
        proc, info = server.launch(sdir, cfg.get('startup_timeout', 900), env=cfg.get('env'), python=sys.executable, models=a.models,
                                   method=cfg['method'], k=cfg.get('k', 3), target=cfg.get('target', 'qwen3-8b'),
                                   dtype=cfg.get('dtype', 'auto'), kv_cache_dtype=cfg.get('kv_cache_dtype', 'auto'),
                                   prefix_caching=cfg.get('prefix_caching', False), kv_offload_gib=cfg.get('kv_offload_gib'),
                                   block_size=cfg.get('block_size'), draft_model=cfg.get('draft_model'),
                                   spec_extra=cfg.get('spec_extra'), extra_args=cfg.get('extra_args'),
                                   max_model_len=cfg.get('max_model_len', 8192),
                                   max_num_seqs=cfg.get('max_num_seqs', 256), port=a.port,
                                   progress=lambda s: say(f'{tag}: still starting ({s:.0f} s): {last_line(sdir / "server.log")}'),
                                   **mem)
        cap = info['capacity']
        if info['healthy']:
            say(f"{tag}: up after {info['startup_s']:.0f} s, KV {cap.get('kv_cache_tokens', '?')} tokens"
                + (f" ({cap['available_kv_gib']} GiB)" if 'available_kv_gib' in cap else ''))
        else:
            say(f"{tag}: DID NOT START after {info['startup_s']:.0f} s (see {sdir / 'server.log'}): "
                f"{last_line(sdir / 'server.log')}")
        entry = dict(name=cfg['name'], healthy=info['healthy'], capacity=info['capacity'], gpu_mem_before=before,
                     gpu_mem_serving=gpu_memory_used(), gpu_total_gib=total, memory=mem, cells=[])
        if info['healthy']:
            for rate in cfg.get('rates', []):
                cdir = sdir / f'rate{rate:g}'
                # either a fixed request count, or enough requests to cover duration_s of arrivals at this rate
                limit = plan.get('limit', 0)
                if plan.get('duration_s'):
                    limit = max(plan.get('min_requests', 30), int(rate * plan['duration_s'] + 0.999))
                cmd = [sys.executable, str(here / 'client.py'), '--trace', cfg.get('trace', plan['trace']), '--rate', str(rate),
                       '--url', f'http://127.0.0.1:{a.port}', '--max-tokens', str(plan.get('max_tokens', 512)),
                       '--limit', str(limit), '--out', str(cdir)] + sampling
                t = time.time()
                say(f'{tag}: rate {rate:g}, {limit} requests')
                r = subprocess.run(cmd, capture_output=True, text=True)
                entry['cells'].append(dict(rate=rate, n_requests=limit, returncode=r.returncode, seconds=round(time.time() - t, 1),
                                           stdout=r.stdout[-500:], stderr=r.stderr[-1500:]))
                say(f'{tag}: rate {rate:g} done in {time.time() - t:.0f} s'
                    + ('' if r.returncode == 0 else f', EXIT {r.returncode}: {last_err(r.stderr)}'))
            for conc in cfg.get('concurrency', []):  # closed-loop execution-cost cells (bench/microbench.py)
                cdir = sdir / f'conc{conc}'
                cmd = [sys.executable, str(here / 'microbench.py'), '--trace', cfg.get('trace', plan['trace']), '--concurrency', str(conc),
                       '--duration', str(plan.get('bench_s', 60)), '--warmup', str(plan.get('bench_warmup_s', 10)),
                       '--url', f'http://127.0.0.1:{a.port}', '--max-tokens', str(plan.get('max_tokens', 512)), '--out', str(cdir)] + sampling
                t = time.time()
                say(f"{tag}: B={conc}, {plan.get('bench_warmup_s', 10)} s warm-up + {plan.get('bench_s', 60)} s")
                r = subprocess.run(cmd, capture_output=True, text=True)
                entry['cells'].append(dict(concurrency=conc, returncode=r.returncode, seconds=round(time.time() - t, 1),
                                           stdout=r.stdout[-500:], stderr=r.stderr[-1500:]))
                say(f'{tag}: B={conc} done in {time.time() - t:.0f} s'
                    + ('' if r.returncode == 0 else f', EXIT {r.returncode}: {last_err(r.stderr)}'))
        entry['server_returncode'] = server.stop(proc)
        log.append(entry)
        (out / 'run_log.json').write_text(json.dumps(log, indent=1))
        print(json.dumps({k: entry[k] for k in ('name', 'healthy', 'capacity')}), flush=True)
        say(f'{tag}: stopped')
    (out / 'run_log.json').write_text(json.dumps(log, indent=1))
    # a plan longer than the job's deadline leaves servers unrun; say so here instead of only in run_log.json
    skipped = [e['name'] for e in log if e.get('skipped')]
    unhealthy = [e['name'] for e in log if not e.get('skipped') and not e.get('healthy')]
    say(f"{a.plan}: finished, {len(log) - len(skipped) - len(unhealthy)} ran, {len(unhealthy)} did not start"
        + (f": {', '.join(unhealthy)}" if unhealthy else '') + (f', {len(skipped)} past the deadline' if skipped else ''))
    # the summary is the last line of stdout and of a log that merges stderr into it: nothing is printed after it
    print(json.dumps(dict(servers=len(plan['servers']), ran=len(log) - len(skipped) - len(unhealthy),
                          resumed=sum(1 for e in log if e.get('resumed')), unhealthy=unhealthy,
                          skipped_at_deadline=skipped)), flush=True)


if __name__ == '__main__':
    main()
