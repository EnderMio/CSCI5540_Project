"""Summarize one run directory written by client.py: goodput, SLO attainment, latency, queueing, KV, SD acceptance.

Requests count toward the measurement window by their scheduled arrival time in [warmup, last_arrival - cooldown].
Instability is flagged (unfinished requests, errors, growing wait queue), never silently folded into throughput.

Usage:
  python bench/metrics.py runs/<cell> --slo-ttft 2.0 --slo-tpot 0.08 --warmup 30 --cooldown 10
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def per_request(r):
    toks = [c for c in r['chunks'] if c[1] is not None]
    out = dict(id=r['id'], stratum=r['stratum'], scheduled=r['scheduled'], error=r['error'],
               finish_reason=r['finish_reason'], completion_tokens=r.get('completion_tokens'))
    content = [c for c in r['chunks'] if c[2] > 0]
    if r['error'] or not content:
        return dict(out, ok=False)
    first, last = content[0][0], r['chunks'][-1][0]
    n = r.get('completion_tokens') or 0
    steps = np.diff([0] + [c[1] for c in toks]) if toks else np.array([])
    return dict(out, ok=r['finish_reason'] in ('stop', 'length'), ttft=first - r['scheduled'],
                send_lag=r['sent'] - r['scheduled'], e2e=last - r['scheduled'],
                tpot=(last - first) / (n - 1) if n > 1 else None,
                tokens_per_chunk=float(steps[steps > 0].mean()) if (steps > 0).any() else None)


def scalar_series(path):
    """metrics.jsonl -> {metric name (labels summed): [(t, value)]}"""
    series = defaultdict(list)
    with open(path) as fh:
        records = [json.loads(line) for line in fh]
    for rec in records:
        if 'm' not in rec:
            continue
        acc = defaultdict(float)
        for k, v in rec['m'].items():
            acc[k.split('{')[0]] += v
        for k, v in acc.items():
            series[k].append((rec['t'], v))
    return series


def window_delta(s, t0, t1):
    pts = [(t, v) for t, v in s if t0 <= t <= t1]
    return pts[-1][1] - pts[0][1] if len(pts) >= 2 else None


def summarize(run, slo_ttft, slo_tpot, warmup, cooldown):
    with open(Path(run) / 'requests.jsonl') as f:
        reqs = [per_request(json.loads(l)) for l in f]
    last_arrival = max(r['scheduled'] for r in reqs)
    w0, w1 = warmup, last_arrival - cooldown
    win = [r for r in reqs if w0 <= r['scheduled'] <= w1]
    assert win and w1 > w0, 'empty measurement window'
    good = [r for r in win if r['ok'] and r['ttft'] <= slo_ttft and (r['tpot'] is None or r['tpot'] <= slo_tpot)]
    ok = [r for r in win if r['ok']]
    q = lambda xs, p: float(np.percentile(xs, p)) if xs else None
    ttft = [r['ttft'] for r in ok]
    tpot = [r['tpot'] for r in ok if r['tpot'] is not None]
    e2e = [r['e2e'] for r in ok]
    s = dict(window=[w0, w1], n_window=len(win), n_ok=len(ok), n_good=len(good),
             goodput_rps=len(good) / (w1 - w0), slo_attainment=len(good) / len(win),
             errors=sum(1 for r in win if r['error']), unfinished=sum(1 for r in win if not r['ok']),
             ttft_p50=q(ttft, 50), ttft_p95=q(ttft, 95), tpot_p50=q(tpot, 50), tpot_p95=q(tpot, 95),
             e2e_p50=q(e2e, 50), e2e_p95=q(e2e, 95), send_lag_p99=q([r['send_lag'] for r in win if 'send_lag' in r], 99),
             tokens_per_chunk=q([r['tokens_per_chunk'] for r in ok if r['tokens_per_chunk']], 50),
             output_tokens=sum(r['completion_tokens'] or 0 for r in ok))
    mpath = Path(run) / 'metrics.jsonl'
    if mpath.exists():
        m = scalar_series(mpath)
        get = lambda k: m.get(k, [])
        kv = [v for t, v in get('vllm:kv_cache_usage_perc') if w0 <= t <= w1]
        waiting = [(t, v) for t, v in get('vllm:num_requests_waiting') if w0 <= t <= w1]
        slope = float(np.polyfit(*zip(*waiting), 1)[0]) if len(waiting) > 3 else None
        drafts = window_delta(get('vllm:spec_decode_num_drafts_total'), w0, w1)
        accepted = window_delta(get('vllm:spec_decode_num_accepted_tokens_total'), w0, w1)
        drafted = window_delta(get('vllm:spec_decode_num_draft_tokens_total'), w0, w1)
        qsum = window_delta(get('vllm:request_queue_time_seconds_sum'), w0, w1)
        qcnt = window_delta(get('vllm:request_queue_time_seconds_count'), w0, w1)
        s.update(kv_usage_mean=float(np.mean(kv)) if kv else None, kv_usage_max=max(kv) if kv else None,
                 preemptions=window_delta(get('vllm:num_preemptions_total'), w0, w1),
                 waiting_slope_per_s=slope, queue_time_mean=qsum / qcnt if qcnt else None,
                 sd_acceptance_rate=accepted / drafted if drafted else None,
                 sd_mean_accept_len=1 + accepted / drafts if drafts else None)
    s['unstable'] = bool(s['unfinished'] or (s.get('waiting_slope_per_s') or 0) > 0.05)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--slo-ttft', type=float, required=True, help='seconds')
    ap.add_argument('--slo-tpot', type=float, required=True, help='seconds per output token (mean per request)')
    ap.add_argument('--warmup', type=float, default=30.0)
    ap.add_argument('--cooldown', type=float, default=10.0)
    a = ap.parse_args()
    s = summarize(a.run, a.slo_ttft, a.slo_tpot, a.warmup, a.cooldown)
    (Path(a.run) / 'summary.json').write_text(json.dumps(dict(s, slo_ttft=a.slo_ttft, slo_tpot=a.slo_tpot), indent=1))
    print(json.dumps(s, indent=1))


if __name__ == '__main__':
    main()
