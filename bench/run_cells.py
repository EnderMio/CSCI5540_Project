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
import contextlib
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server  # noqa: E402
import lifecycle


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
    return lifecycle.gpu_memory_used()


def fingerprint(plan, cfg, models):
    """Only reuse results made with the same plan, harness, model location and runtime packages."""
    from importlib.metadata import version, PackageNotFoundError
    packages = {}
    for name in ('torch', 'vllm', 'flashinfer-python', 'arctic-inference'):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(__file__).parent.glob('*.py')}
    data = dict(plan={k: v for k, v in plan.items() if k != 'servers'}, cfg=cfg,
                models=str(Path(models).resolve()), python=sys.executable, packages=packages, code=code,
                env={k: v for k, v in os.environ.items() if k.startswith(('VLLM_', 'CUDA_', 'NVIDIA_'))})
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def validate_requests(cdir, expected=None):
    """Check actual outputs, including legacy clients which returned zero on HTTP errors."""
    try:
        rows = [json.loads(l) for l in (Path(cdir) / 'requests.jsonl').read_text().splitlines()]
        invalid = sum(bool(r.get('error')) or not r.get('text', '').strip()
                      or r.get('finish_reason') not in ('stop', 'length') for r in rows)
        ok = bool(rows) and not invalid and (expected is None or len(rows) == expected)
        return dict(ok=ok, n=len(rows), invalid=invalid, expected=expected)
    except (OSError, ValueError, TypeError) as exc:
        return dict(ok=False, detail=str(exc))


def passed(entry):
    return (entry.get('healthy', False) and entry.get('cleanup_ok', False)
            and not entry.get('interrupted') and not entry.get('error')
            and all(c['returncode'] == 0 and c.get('validation', {}).get('ok', False)
                    for c in entry.get('cells', [])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', required=True)
    ap.add_argument('--models', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--deadline', type=float, default=0, help='unix time after which no new server is started')
    ap.add_argument('--strict', action='store_true', help='exit nonzero unless every server and request passed')
    ap.add_argument('--fail-fast', action='store_true', help='stop the plan on any failed server or cell')
    ap.add_argument('--max-idle-mib', type=int, default=1024, help='maximum GPU memory occupied before the first server')
    ap.add_argument('--release-timeout', type=float, default=60)
    ap.add_argument('--resume', action='store_true',
                    help='keep the servers of an earlier run_log.json in --out that started and whose cells all exited 0; '
                         'run the rest (for a plan split over several sessions)')
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    with lifecycle.file_lock(Path(a.out) / '.run.lock'):
        run_plan(a)


def run_plan(a):
    with open(a.plan) as f:
        plan = json.load(f)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.json').unlink(missing_ok=True)
    done = {}
    if a.resume and (out / 'run_log.json').exists():
        with open(out / 'run_log.json') as f:
            done = {e['name']: e for e in json.load(f) if passed(e)}
        done = {s['name']: done[s['name']] for s in plan['servers'] if s['name'] in done
                and done[s['name']].get('fingerprint') == fingerprint(plan, s, a.models)}
    (out / 'plan.json').write_text(json.dumps(plan, indent=1))
    here = Path(__file__).resolve().parent
    # sampling, e.g. {"temperature": 0.7, "top_p": 0.9}, per server or for the whole plan; default greedy.
    # No per-request seed: it makes vLLM fall back from FlashInfer to the PyTorch sampler.
    flags = lambda d: [x for k, v in d.items() for x in (f"--{k.replace('_', '-')}", str(v))]
    log = []
    n_servers = len(plan['servers'])
    blocked = None
    say(f"{a.plan}: {n_servers} servers" + (f", {len(done)} kept from an earlier run" if done else ''))
    with contextlib.ExitStack() as stack:
        locked = False
        for i, cfg in enumerate(plan['servers'], 1):
            tag = f"[{i}/{n_servers}] {cfg['name']}"
            if blocked:
                log.append(dict(name=cfg['name'], skipped=blocked))
                continue
            if cfg['name'] in done:
                log.append(dict(done[cfg['name']], resumed=True))
                say(f'{tag}: kept from an earlier run')
                continue
            if a.deadline and time.time() > a.deadline:
                log.append(dict(name=cfg['name'], skipped='deadline'))
                say(f'{tag}: skipped, past the deadline')
                continue
            digest = fingerprint(plan, cfg, a.models)
            cfg = {**plan.get('server_defaults', {}), **cfg}
            sdir = out / cfg['name']
            cells = [f'rate {r:g}' for r in cfg.get('rates', [])] + [f'B={c}' for c in cfg.get('concurrency', [])]
            mem_desc = f"{cfg['gpu_mem_gib']} GiB" if cfg.get('gpu_mem_gib') else f"util {cfg.get('gpu_util', 0.85)}"
            say(f"{tag}: starting {cfg.get('target', 'qwen3-8b')} {cfg['method']}" + (f" k={cfg['k']}" if 'k' in cfg else '')
                + f", {mem_desc}, KV {cfg.get('kv_cache_dtype', 'auto')}; "
                + (f"cells {', '.join(cells)}" if cells else 'start only (warm-up)'))
            sampling = flags(cfg.get('sampling', plan.get('sampling', {})))
            if not locked:
                stack.enter_context(lifecycle.gpu_lock())
                locked = True
            before = lifecycle.wait_gpu_idle(a.max_idle_mib, timeout=a.release_timeout, progress=say)
            if sdir.exists():
                # A new inode prevents a surviving old writer from corrupting this attempt's log.
                import uuid
                archive = out / 'attempts' / (cfg['name'] + '-' + uuid.uuid4().hex[:12])
                archive.parent.mkdir(exist_ok=True)
                sdir.rename(archive)
            entry = dict(name=cfg['name'], fingerprint=digest, healthy=False, capacity={}, cells=[],
                         gpu_mem_before=before, cleanup_ok=False)
            proc = None
            try:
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
                        f"{info['failure']['detail']}")
                entry.update(healthy=info['healthy'], capacity=info['capacity'], failure=info.get('failure'),
                             gpu_mem_serving=gpu_memory_used(), gpu_total_gib=total, memory=mem)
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
                        r = lifecycle.run_client(cmd)
                        entry['cells'].append(dict(rate=rate, n_requests=limit, returncode=r.returncode, seconds=round(time.time() - t, 1),
                                                   stdout=r.stdout[-500:], stderr=r.stderr[-1500:]))
                        with open(Path(cfg.get('trace', plan['trace'])) / 'requests.jsonl') as trace_file:
                            trace_count = sum(1 for line in trace_file if line.strip())
                        expected = min(limit, trace_count) if limit else trace_count
                        entry['cells'][-1]['validation'] = validate_requests(cdir, expected)
                        say(f'{tag}: rate {rate:g} done in {time.time() - t:.0f} s'
                            + ('' if r.returncode == 0 else f', EXIT {r.returncode}: {last_err(r.stderr)}'))
                    for conc in cfg.get('concurrency', []):  # closed-loop execution-cost cells (bench/microbench.py)
                        cdir = sdir / f'conc{conc}'
                        cmd = [sys.executable, str(here / 'microbench.py'), '--trace', cfg.get('trace', plan['trace']), '--concurrency', str(conc),
                               '--duration', str(plan.get('bench_s', 60)), '--warmup', str(plan.get('bench_warmup_s', 10)),
                               '--url', f'http://127.0.0.1:{a.port}', '--max-tokens', str(plan.get('max_tokens', 512)), '--out', str(cdir)] + sampling
                        t = time.time()
                        say(f"{tag}: B={conc}, {plan.get('bench_warmup_s', 10)} s warm-up + {plan.get('bench_s', 60)} s")
                        r = lifecycle.run_client(cmd)
                        entry['cells'].append(dict(concurrency=conc, returncode=r.returncode, seconds=round(time.time() - t, 1),
                                                   stdout=r.stdout[-500:], stderr=r.stderr[-1500:]))
                        entry['cells'][-1]['validation'] = validate_requests(cdir)
                        say(f'{tag}: B={conc} done in {time.time() - t:.0f} s'
                            + ('' if r.returncode == 0 else f', EXIT {r.returncode}: {last_err(r.stderr)}'))
            except (KeyboardInterrupt, SystemExit):
                entry['interrupted'] = True
                raise
            except Exception as exc:
                entry['error'] = str(exc)
                say(f'{tag}: ERROR: {exc}')
                blocked = 'runner_error'
            finally:
                try:
                    if proc is not None:
                        entry['server_returncode'] = server.stop(proc)
                    entry['gpu_mem_after'] = lifecycle.wait_gpu_idle(
                        min(a.max_idle_mib, before[0] + 256), timeout=a.release_timeout, progress=say)
                    entry['cleanup_ok'] = True
                except Exception as exc:
                    entry['cleanup_error'] = str(exc)
                    blocked = 'cleanup_failed'
                    say(f'{tag}: cleanup failed: {exc}')
                # Persist even on Ctrl-C, before propagating the signal to the shell.
                (out / 'run_log.json').write_text(json.dumps(log + [entry], indent=1))
            if not passed(entry):
                if (entry.get('failure') or {}).get('kind') == 'gpu_busy':
                    blocked = 'gpu_busy'
                elif a.fail_fast or (plan.get('stop_on_baseline_failure') and cfg['method'] == 'ar'):
                    blocked = blocked or 'baseline_or_cell_failed'
            log.append(entry)
            (out / 'run_log.json').write_text(json.dumps(log, indent=1))
            print(json.dumps({k: entry[k] for k in ('name', 'healthy', 'capacity')}), flush=True)
            say(f'{tag}: stopped')
    (out / 'run_log.json').write_text(json.dumps(log, indent=1))
    # a plan longer than the job's deadline leaves servers unrun; say so here instead of only in run_log.json
    skipped = [e['name'] for e in log if e.get('skipped')]
    unhealthy = [e['name'] for e in log if not e.get('skipped') and not e.get('healthy')]
    say(f"{a.plan}: finished, {len(log) - len(skipped) - len(unhealthy)} ran, {len(unhealthy)} did not start"
        + (f": {', '.join(unhealthy)}" if unhealthy else '') + (f', {len(skipped)} skipped' if skipped else ''))
    # the summary is the last line of stdout and of a log that merges stderr into it: nothing is printed after it
    failed_cells = [e['name'] for e in log if e.get('healthy') and not passed(e)]
    complete = len(log) == n_servers and all(passed(e) for e in log)
    summary = dict(servers=n_servers, ran=len(log) - len(skipped) - len(unhealthy),
                   passed=sum(passed(e) for e in log), complete=complete,
                   resumed=sum(1 for e in log if e.get('resumed')), unhealthy=unhealthy,
                   failed_cells=failed_cells, skipped_at_deadline=[e['name'] for e in log if e.get('skipped') == 'deadline'],
                   skipped=skipped, blocked=blocked)
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)
    if blocked or (a.strict and not complete):
        raise SystemExit(1)


if __name__ == '__main__':
    with lifecycle.shutdown_signals():
        main()
