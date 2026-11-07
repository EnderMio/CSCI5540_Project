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
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server  # noqa: E402


def gpu_memory_used():
    r = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                       capture_output=True, text=True)
    return [int(x) for x in r.stdout.split()] if r.returncode == 0 else None


def save_log(path, entries):
    path.write_text(json.dumps(entries, indent=1))


def completed_cell(entry, key, value, sdir):
    """A successful return code is only resumable when its result artifacts are present."""
    cell = next((c for c in reversed(entry.get('cells', [])) if c.get(key) == value), None)
    if not cell or cell.get('returncode') != 0:
        return False
    if key == 'rate':
        cdir = sdir / f'rate{value:g}'
        return (cdir / 'client.json').is_file() and (cdir / 'requests.jsonl').is_file()
    cdir = sdir / f'conc{value}'
    return (cdir / 'summary.json').is_file()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', required=True)
    ap.add_argument('--models', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--deadline', type=float, default=0, help='unix time after which no new server is started')
    ap.add_argument('--resume', action='store_true', help='reuse completed servers/cells from this output directory')
    a = ap.parse_args()
    with open(a.plan) as f:
        plan = json.load(f)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plan_path = out / 'plan.json'
    run_log_path = out / 'run_log.json'
    if a.resume and plan_path.exists():
        existing_plan = json.loads(plan_path.read_text())
        if existing_plan != plan:
            raise SystemExit('--resume requires the same plan.json; use a new --out directory for changed settings')
    else:
        plan_path.write_text(json.dumps(plan, indent=1))
    if a.resume and run_log_path.exists():
        log = json.loads(run_log_path.read_text())
    else:
        log = []
        save_log(run_log_path, log)
    here = Path(__file__).resolve().parent
    # sampling, e.g. {"temperature": 0.7, "top_p": 0.9}, per server or for the whole plan; default greedy.
    # No per-request seed: it makes vLLM fall back from FlashInfer to the PyTorch sampler.
    flags = lambda d: [x for k, v in d.items() for x in (f"--{k.replace('_', '-')}", str(v))]
    for raw_cfg in plan['servers']:
        cfg = {**plan.get('server_defaults', {}), **raw_cfg}
        sdir = out / cfg['name']
        prior_index = next((i for i, e in enumerate(log) if e.get('name') == cfg['name']), None)
        prior = log[prior_index] if prior_index is not None else None
        expected_cells = [('rate', x) for x in cfg.get('rates', [])] + [('concurrency', x) for x in cfg.get('concurrency', [])]
        if (a.resume and prior and prior.get('complete') and
                all(completed_cell(prior, key, value, sdir) for key, value in expected_cells) and
                (not expected_cells or prior.get('healthy'))):
            print(json.dumps({'name': cfg['name'], 'skipped': 'complete'}), flush=True)
            continue
        if a.deadline and time.time() > a.deadline:
            entry = dict(name=cfg['name'], skipped='deadline')
            if prior_index is None:
                log.append(entry)
            else:
                log[prior_index] = entry
            save_log(run_log_path, log)
            continue
        prior_cells = prior.get('cells', []) if prior and prior.get('healthy') else []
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
                                   max_num_seqs=cfg.get('max_num_seqs', 256), port=a.port, **mem)
        entry = dict(name=cfg['name'], healthy=info['healthy'], capacity=info['capacity'], gpu_mem_before=before,
                     gpu_mem_serving=gpu_memory_used(), gpu_total_gib=total, memory=mem,
                     cells=list(prior_cells), complete=False)
        if prior_index is None:
            log.append(entry)
            prior_index = len(log) - 1
        else:
            log[prior_index] = entry
        save_log(run_log_path, log)
        if info['healthy']:
            for rate in cfg.get('rates', []):
                if a.resume and completed_cell(entry, 'rate', rate, sdir):
                    continue
                cdir = sdir / f'rate{rate:g}'
                # either a fixed request count, or enough requests to cover duration_s of arrivals at this rate
                limit = plan.get('limit', 0)
                if plan.get('duration_s'):
                    limit = max(plan.get('min_requests', 30), int(rate * plan['duration_s'] + 0.999))
                cmd = [sys.executable, str(here / 'client.py'), '--trace', cfg.get('trace', plan['trace']), '--rate', str(rate),
                       '--url', f'http://127.0.0.1:{a.port}', '--max-tokens', str(plan.get('max_tokens', 512)),
                       '--limit', str(limit), '--out', str(cdir)] + sampling
                t = time.time()
                r = subprocess.run(cmd, capture_output=True, text=True)
                entry['cells'].append(dict(rate=rate, n_requests=limit, returncode=r.returncode, seconds=round(time.time() - t, 1),
                                           stdout=r.stdout[-500:], stderr=r.stderr[-1500:]))
                save_log(run_log_path, log)
            for conc in cfg.get('concurrency', []):  # closed-loop execution-cost cells (bench/microbench.py)
                if a.resume and completed_cell(entry, 'concurrency', conc, sdir):
                    continue
                cdir = sdir / f'conc{conc}'
                cmd = [sys.executable, str(here / 'microbench.py'), '--trace', cfg.get('trace', plan['trace']), '--concurrency', str(conc),
                       '--duration', str(plan.get('bench_s', 60)), '--warmup', str(plan.get('bench_warmup_s', 10)),
                       '--url', f'http://127.0.0.1:{a.port}', '--max-tokens', str(plan.get('max_tokens', 512)), '--out', str(cdir)] + sampling
                t = time.time()
                r = subprocess.run(cmd, capture_output=True, text=True)
                entry['cells'].append(dict(concurrency=conc, returncode=r.returncode, seconds=round(time.time() - t, 1),
                                           stdout=r.stdout[-500:], stderr=r.stderr[-1500:]))
                save_log(run_log_path, log)
        entry['server_returncode'] = server.stop(proc)
        entry['complete'] = True
        log[prior_index] = entry
        save_log(run_log_path, log)
        print(json.dumps({k: entry[k] for k in ('name', 'healthy', 'capacity')}), flush=True)
    save_log(run_log_path, log)
    # a plan longer than the job's deadline leaves servers unrun; say so here instead of only in run_log.json
    skipped = [e['name'] for e in log if e.get('skipped')]
    unhealthy = [e['name'] for e in log if not e.get('skipped') and not e.get('healthy')]
    print(json.dumps(dict(servers=len(plan['servers']), ran=len(log) - len(skipped) - len(unhealthy),
                          unhealthy=unhealthy, skipped_at_deadline=skipped)), flush=True)


if __name__ == '__main__':
    main()
