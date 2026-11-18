"""Closed-loop fixed-concurrency benchmark: execution cost per decode step at a held batch size.

B workers each send one request at a time, back to back, taking trace requests i, i + B, ... so about B requests are
always running. --no-repeat shares a noncycling iterator; exhaustion fails the cell.
Measured over [warmup, duration]: output tokens per second (from the cumulative token counts streamed
with every chunk), per-request TPOT, committed tokens per engine step (`tau_obs`, counted from the streamed chunks) and
SD acceptance from /metrics. Sweeping B at each method separates execution cost
(drafting, verification of k + 1 tokens per request, runtime overhead) from the capacity and queueing effects of the
open-loop runs. B must stay below the KV limit; the run records KV usage and preemptions to show whether it did.

Usage:
  python bench/microbench.py --trace traces/ic_main_n800 --concurrency 16 --duration 60 --warmup 10 \
      --url http://127.0.0.1:8000 --max-tokens 1024 --out runs/<cell>
"""
import argparse
import asyncio
import json
import time
from pathlib import Path

import aiohttp
import numpy as np

import client
import metrics


async def worker(session, a, reqs, i, t0, t_end, served, out, unique_requests=None):
    j = i
    while time.monotonic() < t_end:
        if getattr(a, 'no_repeat', False):
            # next() has no await, so workers share a unique sequential stream.
            # Static worker slices could exhaust while other slices still hold unused requests.
            try:
                request = next(unique_requests)
            except StopIteration:
                return True  # Dropping a worker changes B; retain outputs but fail the cell.
        else:
            request = reqs[j % len(reqs)]
        r = dict(request, t_unit=time.monotonic() - t0)  # client.one_request sends at t0 + t_unit / rate
        out.append(await client.one_request(session, a, r, t0, served))
        j += a.concurrency
    return False


async def main_async(a):
    a.rate = 1.0
    with open(Path(a.trace) / 'requests.jsonl') as f:
        reqs = [json.loads(l) for l in f]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    timeout = aiohttp.ClientTimeout(total=a.request_timeout)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0)) as session:
        async with session.get(f'{a.url}/v1/models') as resp:
            served = (await resp.json())['data'][0]['id']
        stop = asyncio.Event()
        t0 = time.monotonic()
        scraper = asyncio.create_task(client.scrape(session, a, t0, stop, out / 'metrics.jsonl'))
        recs = []
        unique_requests = iter(reqs) if a.no_repeat else None
        exhausted = await asyncio.gather(*(worker(session, a, reqs, i, t0, t0 + a.duration,
                                                  served, recs, unique_requests)
                                           for i in range(a.concurrency)))
        stop.set()
        await scraper
    with open(out / 'requests.jsonl', 'w') as f:
        for rec in recs:
            f.write(json.dumps(rec) + '\n')
    s = summarize(out, a.warmup, a.duration)
    s.update(trace_cycle=not a.no_repeat, trace_requests=len(reqs),
             trace_assignment='shared_sequential' if a.no_repeat else 'worker_stride',
             unique_request_ids=len({r['id'] for r in recs}), trace_exhausted_workers=sum(exhausted))
    (out / 'summary.json').write_text(json.dumps(dict(s, concurrency=a.concurrency), indent=1))
    print(json.dumps(dict(concurrency=a.concurrency, n=len(recs), errors=sum(1 for r in recs if r['error']),
                          tokens_per_s=round(s['tokens_per_s'], 1))))
    if any(exhausted):
        raise SystemExit('Trace exhausted before the measurement ended; increase the unique trace size.')


def summarize(run, w0, w1):
    with open(Path(run) / 'requests.jsonl') as f:
        recs = [json.loads(l) for l in f]
    tokens = steps = 0
    for r in recs:  # committed tokens inside the window, from consecutive cumulative counts
        prev = 0
        for t, n, _ in r['chunks']:
            if n is None:
                continue
            if w0 <= t <= w1 and n > prev:
                tokens += n - prev
                steps += 1  # one streamed chunk per engine step per request
            prev = n
    per = [metrics.per_request(r) for r in recs]
    inside = [p for p, r in zip(per, recs) if p['ok'] and r['sent'] >= w0 and r['finished'] <= w1 and p['tpot']]
    # At very high offered concurrency the measurement window can close before any request drains. Preserve the
    # strict in-window TPOT above, and separately expose full-response latency for successful requests that emitted
    # at least one token during the window. These response-latency stats include queueing and drain beyond the window.
    active_in_window = [p for p, r in zip(per, recs) if p['ok'] and p.get('tpot') is not None and
                        any(w0 <= c[0] <= w1 for c in r['chunks'])]
    q_active = lambda key, pct: float(np.percentile([p[key] for p in active_in_window if p.get(key) is not None], pct)) \
        if any(p.get(key) is not None for p in active_in_window) else None
    s = dict(window=[w0, w1], tokens_per_s=tokens / (w1 - w0), n_requests_inside=len(inside),
             errors=sum(1 for r in recs if r['error']), request_steps=steps,
             tau_obs=tokens / steps if steps else None,
             tpot_p50=float(np.median([p['tpot'] for p in inside])) if inside else None,
             tokens_per_chunk=float(np.median([p['tokens_per_chunk'] for p in inside if p['tokens_per_chunk']])) if inside else None)
    s.update(n_responses_active_in_window=len(active_in_window),
             ttft_p50_responses_active_in_window=q_active('ttft', 50),
             ttft_p95_responses_active_in_window=q_active('ttft', 95),
             tpot_p50_responses_active_in_window=q_active('tpot', 50),
             tpot_p95_responses_active_in_window=q_active('tpot', 95),
             e2e_p50_responses_active_in_window=q_active('e2e', 50),
             e2e_p95_responses_active_in_window=q_active('e2e', 95))
    mpath = Path(run) / 'metrics.jsonl'
    if mpath.exists():
        m = metrics.scalar_series(mpath)
        get = lambda k: m.get(k, [])
        running = [v for t, v in get('vllm:num_requests_running') if w0 <= t <= w1]
        kv = [v for t, v in get('vllm:kv_cache_usage_perc') if w0 <= t <= w1]
        drafts = metrics.window_delta(get('vllm:spec_decode_num_drafts_total'), w0, w1)
        accepted = metrics.window_delta(get('vllm:spec_decode_num_accepted_tokens_total'), w0, w1)
        s.update(running_mean=float(np.mean(running)) if running else None, kv_usage_max=max(kv) if kv else None,
                 preemptions=metrics.window_delta(get('vllm:num_preemptions_total'), w0, w1),
                 sd_mean_accept_len=1 + accepted / drafts if drafts else None)
        # Engine step time, from the observed steps alone: each streamed chunk is one engine step for one request, so the
        # window holds about request_steps / running_mean engine steps. This needs no acceptance-length estimate.
        if s['running_mean'] and steps:
            s['step_ms'] = 1000 * s['running_mean'] * (w1 - w0) / steps
        # The same quantity from /metrics acceptance, kept for comparison with runs summarized before tau_obs existed.
        # It uses sd_mean_accept_len, which averages only over steps that proposed a draft: n-gram and SuffixDecoding
        # propose nothing when the lookup misses, so their tau (and hence this step time) is overstated.
        if s['running_mean'] and s['tokens_per_s']:
            s['step_ms_from_tau'] = 1000 * s['running_mean'] * (s.get('sd_mean_accept_len') or 1.0) / s['tokens_per_s']
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trace', required=True)
    ap.add_argument('--concurrency', type=int, required=True)
    ap.add_argument('--duration', type=float, default=60.0, help='seconds; no new request starts after this')
    ap.add_argument('--warmup', type=float, default=10.0)
    ap.add_argument('--url', default='http://127.0.0.1:8000')
    ap.add_argument('--max-tokens', type=int, default=1024)
    ap.add_argument('--temperature', type=float, default=0.0)
    ap.add_argument('--top-p', type=float, default=None)
    ap.add_argument('--top-k', type=int, default=None)
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--request-timeout', type=float, default=900.0)
    ap.add_argument('--no-repeat', action='store_true',
                    help='share one unique request stream; fail if exhausted before duration')
    ap.add_argument('--scrape-interval', type=float, default=0.5)
    ap.add_argument('--out', required=True)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == '__main__':
    main()
