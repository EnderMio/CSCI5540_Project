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
trace_cycle (plan level, or per server) defaults to true; false enables microbench --no-repeat for closed-loop cells and fails on exhaustion.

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
import re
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


# Progress is printed as whole lines (stderr goes through tee into progress.log, where a redrawn bar would be garbage).
METRIC_RE = re.compile(r'^(vllm:[A-Za-z0-9_]+)(?:\{[^}]*\})? ([0-9.eE+-]+)$')


def scrape_metrics(port, timeout=3):
    """vLLM's /metrics, each name summed over its labels (engines, finish reasons); {} if the server does not answer."""
    try:
        text = server.no_proxy_opener().open(f'http://127.0.0.1:{port}/metrics', timeout=timeout).read().decode()
    except Exception:
        return {}
    out = {}
    for line in text.splitlines():
        m = METRIC_RE.match(line)
        if m:
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(2))
    return out


def bar(frac, width=20):
    n = round(max(0.0, min(1.0, frac)) * width)
    return '[' + '#' * n + '.' * (width - n) + ']'


def hms(seconds):
    s = int(max(0, seconds))
    return f'{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}'


def clock(t):
    same_day = time.localtime(t)[:3] == time.localtime()[:3]
    return time.strftime('%H:%M' if same_day else '%m-%d %H:%M', time.localtime(t))


def cell_result(stdout):
    """The client's last stdout line (a JSON summary), shortened for the progress line."""
    try:
        r = json.loads(stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return ''
    parts = [f"{r['tokens_per_s']:.0f} tok/s" if r.get('tokens_per_s') is not None else '',
             f"{r['n']} requests" if 'n' in r else '',
             f"{r['errors']} errors" if r.get('errors') else '', f"{r['invalid']} invalid" if r.get('invalid') else '']
    return ', '.join(p for p in parts if p)


def cell_outcome(r, validation):
    """', 1832 tok/s, 412 requests', plus the exit code or the failed validation, for a cell's 'done' line."""
    summary = cell_result(r.stdout)
    out = f', {summary}' if summary else ''
    if r.returncode != 0:
        out += f', EXIT {r.returncode}: {last_err(r.stderr)}'
    elif not validation.get('ok'):
        out += f", INVALID ({validation.get('invalid', '?')} bad of {validation.get('n', '?')} requests)"
    return out


class PlanProgress:
    """Servers and cells finished in this invocation, elapsed time, and the time left estimated from the start/stop
    overhead and cell durations seen so far (rough defaults until the first server has finished)."""

    def __init__(self, plan, todo, now=time.time):
        self.now = now
        self.t0 = now()
        self.servers_total = len(todo)
        self.cells_total = sum(len(c.get('rates', [])) + len(c.get('concurrency', [])) for c in todo)
        self.servers_started = self.servers_done = self.cells_done = 0
        self.cell_s, self.overhead_s = [], []
        self.cell_guess = (plan.get('bench_s') or plan.get('duration_s') or 60) + 20
        self.overhead_guess = 180  # start (weights, compile, CUDA graphs) + stop + memory release

    def left(self):
        mean = lambda xs, d: sum(xs) / len(xs) if xs else d
        return ((self.cells_total - self.cells_done) * mean(self.cell_s, self.cell_guess)
                + (self.servers_total - self.servers_started) * mean(self.overhead_s, self.overhead_guess))

    def line(self):
        elapsed, left = self.now() - self.t0, self.left()
        pct = 100 * elapsed / (elapsed + left) if elapsed + left > 0 else 100
        return (f'plan {pct:.0f}%: {self.servers_done}/{self.servers_total} servers, '
                f'{self.cells_done}/{self.cells_total} cells, {hms(elapsed)} elapsed, '
                + ('done' if self.servers_done >= self.servers_total else f'~{hms(left)} left (ETA {clock(self.now() + left)})'))


class CellMonitor:
    """Called by lifecycle.run_client every --heartbeat seconds during a cell: the cell's phase and a bar, plus the
    server's running/waiting requests, KV usage, generation rate and SD acceptance since the previous heartbeat."""

    def __init__(self, tag, label, port, duration=None, warmup=0, n_requests=None, now=time.time, scrape=scrape_metrics):
        self.tag, self.label, self.port = tag, label, port
        self.duration, self.warmup, self.n_requests = duration, warmup, n_requests
        self.now, self.scrape = now, scrape
        self.t0 = self.t_prev = now()
        self.first = self.prev = scrape(port)

    def status(self):
        t, m = self.now() - self.t0, self.scrape(self.port)
        g = lambda d, k: d.get(k, 0.0)
        if self.duration:
            phase = 'warm-up' if t < self.warmup else 'measuring' if t < self.duration else 'draining'
            parts = [f'{phase} {bar(t / self.duration)} {t:.0f}/{self.duration:.0f} s']
        else:
            done = g(m, 'vllm:request_success_total') - g(self.first, 'vllm:request_success_total') if m else 0
            n = self.n_requests or 0
            parts = [f'{bar(done / n if n else 0)} {done:.0f}/{n} requests, {t:.0f} s']
        if m:
            dt = max(1e-9, self.now() - self.t_prev)
            delta = lambda k: g(m, k) - g(self.prev, k)
            parts.append(f"running {g(m, 'vllm:num_requests_running'):.0f}, waiting {g(m, 'vllm:num_requests_waiting'):.0f}, "
                         f"KV {100 * g(m, 'vllm:kv_cache_usage_perc'):.0f}%")
            if 'vllm:generation_tokens_total' in m:
                parts.append(f"{delta('vllm:generation_tokens_total') / dt:.0f} tok/s")
            drafts = delta('vllm:spec_decode_num_drafts_total')
            if drafts > 0:
                parts.append(f"accept {1 + delta('vllm:spec_decode_num_accepted_tokens_total') / drafts:.2f}")
            preempt = g(m, 'vllm:num_preemptions_total') - g(self.first, 'vllm:num_preemptions_total')
            if preempt > 0:
                parts.append(f'{preempt:.0f} preemptions')
            self.prev, self.t_prev = m, self.now()
        else:
            parts.append('server /metrics not answering')
        return f'{self.tag}: {self.label} ' + ', '.join(parts)

    def __call__(self):
        try:
            say(self.status())
        except Exception as exc:  # a progress line must never fail a cell
            say(f'{self.tag}: {self.label} heartbeat failed: {exc}')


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
    ap.add_argument('--heartbeat', type=float, default=20,
                    help='seconds between progress lines while a cell runs (phase, KV usage, tok/s); 0 turns them off')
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
    heartbeat = getattr(a, 'heartbeat', 20)
    progress = PlanProgress(plan, [{**plan.get('server_defaults', {}), **s} for s in plan['servers'] if s['name'] not in done])
    say(f"{a.plan}: {n_servers} servers" + (f", {len(done)} kept from an earlier run" if done else '')
        + f"; {progress.servers_total} to run with {progress.cells_total} cells, "
        f"roughly {hms(progress.left())} (ETA {clock(time.time() + progress.left())}; refined as servers finish)")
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
            progress.servers_started += 1
            t_server, cells_time = time.time(), 0.0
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
                        with open(Path(cfg.get('trace', plan['trace'])) / 'requests.jsonl') as trace_file:
                            trace_count = sum(1 for line in trace_file if line.strip())
                        expected = min(limit, trace_count) if limit else trace_count
                        t = time.time()
                        say(f'{tag}: rate {rate:g}, {expected} requests')
                        monitor = CellMonitor(tag, f'rate {rate:g}', a.port, n_requests=expected) if heartbeat > 0 else None
                        r = lifecycle.run_client(cmd, heartbeat=monitor, interval=heartbeat)
                        entry['cells'].append(dict(rate=rate, n_requests=limit, returncode=r.returncode, seconds=round(time.time() - t, 1),
                                                   stdout=r.stdout[-500:], stderr=r.stderr[-1500:]))
                        entry['cells'][-1]['validation'] = validate_requests(cdir, expected)
                        cells_time += time.time() - t
                        progress.cells_done += 1
                        progress.cell_s.append(time.time() - t)
                        say(f'{tag}: rate {rate:g} done in {time.time() - t:.0f} s'
                            + cell_outcome(r, entry['cells'][-1]['validation']) + f' | {progress.line()}')
                    for conc in cfg.get('concurrency', []):  # closed-loop execution-cost cells (bench/microbench.py)
                        cdir = sdir / f'conc{conc}'
                        cmd = [sys.executable, str(here / 'microbench.py'), '--trace', cfg.get('trace', plan['trace']), '--concurrency', str(conc),
                               '--duration', str(plan.get('bench_s', 60)), '--warmup', str(plan.get('bench_warmup_s', 10)),
                               '--url', f'http://127.0.0.1:{a.port}', '--max-tokens', str(plan.get('max_tokens', 512)), '--out', str(cdir)] + sampling
                        if not cfg.get('trace_cycle', plan.get('trace_cycle', True)):
                            cmd.append('--no-repeat')
                        t = time.time()
                        bench_s, warmup_s = plan.get('bench_s', 60), plan.get('bench_warmup_s', 10)
                        # microbench measures [warmup, duration], then lets the requests in flight finish
                        say(f'{tag}: B={conc}, {bench_s} s (first {warmup_s} s not measured) + drain')
                        monitor = (CellMonitor(tag, f'B={conc}', a.port, duration=bench_s, warmup=warmup_s)
                                   if heartbeat > 0 else None)
                        r = lifecycle.run_client(cmd, heartbeat=monitor, interval=heartbeat)
                        entry['cells'].append(dict(concurrency=conc, returncode=r.returncode, seconds=round(time.time() - t, 1),
                                                   stdout=r.stdout[-500:], stderr=r.stderr[-1500:]))
                        entry['cells'][-1]['validation'] = validate_requests(cdir)
                        cells_time += time.time() - t
                        progress.cells_done += 1
                        progress.cell_s.append(time.time() - t)
                        say(f'{tag}: B={conc} done in {time.time() - t:.0f} s'
                            + cell_outcome(r, entry['cells'][-1]['validation']) + f' | {progress.line()}')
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
            progress.servers_done += 1
            # a server that did not start still has cells counted in the estimate; drop them
            progress.cells_total -= len(cfg.get('rates', [])) + len(cfg.get('concurrency', [])) - len(entry['cells'])
            progress.overhead_s.append(time.time() - t_server - cells_time)
            say(f"{tag}: stopped, {'passed' if passed(entry) else 'FAILED'} | {progress.line()}")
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
