"""KV-capacity criterion for speculative decoding, from the per-cell summary CSVs (no new runs).

Little's law in the KV-bound regime: requests in flight = rate x time in system, and the KV in use is that number times
the mean context per request. With KV capacity K and time in system W, the highest sustainable rate is about
K / (W x context), so for the same requests

    rate_spec / rate_AR = (K_spec / K_AR) x (W_AR / W_spec) = s / kappa_mem,
    s = W_AR / W_spec (per-request speedup at light load), kappa_mem = K_AR / K_spec (KV-capacity cost).

Speculation wins under a memory setting exactly when s > kappa_mem. This script measures both sides per memory setting
and arrival schedule and compares the prediction with a "bridge" measurement of the rate ratio: the rate at which
SLO attainment crosses the threshold (linear interpolation between neighbouring rates), which does not depend on which
discrete rate happens to sit just above or below the threshold.

The per-request speedup shrinks with concurrency (microbenchmark: EAGLE-3 crosses AR near 32 requests), so the light-load
s overstates it at saturation. With --microbench, the prediction uses each method's throughput at the concurrency its KV
allows: B = K / context, rate ~ tokens_per_s(B) / output length, so

    rate_spec / rate_AR = tokens_per_s_spec(K_spec / ctx) / tokens_per_s_AR(K_AR / ctx),

with ctx the KV tokens held per in-flight request (the microbenchmark's kv_usage x capacity / running gives about 500-545).

Usage: python bench/criterion.py summaries/main-rep4-r_cells.csv [--attain 0.9] [--exclude SERVER ...]
                                 [--microbench summaries/main-rep3b_microbench.csv --ctx 450 520 600]
"""
import argparse
import csv
import re
from collections import defaultdict


def throughput(curve, b):
    """Linear interpolation of tokens/s over concurrency (clamped to the measured range)."""
    pts = sorted(curve)
    if b <= pts[0][0]:
        return pts[0][1]
    for (b0, t0), (b1, t1) in zip(pts, pts[1:]):
        if b0 <= b <= b1:
            return t0 + (b - b0) / (b1 - b0) * (t1 - t0)
    return pts[-1][1]


def crossing(points, level):
    """Rate where attainment falls through `level`, by linear interpolation; None if it never falls in range."""
    points = sorted(points)
    if points[0][1] < level:
        return ('<', points[0][0])
    for (r0, a0), (r1, a1) in zip(points, points[1:]):
        if a0 >= level > a1:
            return ('=', r0 + (a0 - level) / (a0 - a1) * (r1 - r0))
    return ('>', points[-1][0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv')
    ap.add_argument('--attain', type=float, default=0.9)
    ap.add_argument('--exclude', nargs='*', default=[])
    ap.add_argument('--microbench', default=None)
    ap.add_argument('--ctx', nargs='*', type=float, default=[450, 520, 600])
    a = ap.parse_args()
    curves = defaultdict(list)
    if a.microbench:
        for r in csv.DictReader(open(a.microbench)):
            name = 'ar' if r['method'] == 'ar' else f'{r["method"]}_k{r["k"]}'
            curves[name].append((float(r['concurrency']), float(r['tokens_per_s'])))
    cells = defaultdict(list)
    for r in csv.DictReader(open(a.csv)):
        if r['server'] in a.exclude:
            continue
        m = re.match(r'(ar|eagle3_k\d+|draft_k\d+|ngram_k\d+)_(\w+?)_a(\d+)$', r['server'])
        method, setting, sched = m.groups()
        cells[(setting, sched, method)].append(r)
    print(f'{"setting":8s} {"sched":6s} {"method":10s} {"K":>7s} {"kappa":>6s} {"W(s)":>6s} {"s":>5s} {"pred":>5s}'
          f' {"rate@" + str(a.attain):>10s} {"ratio":>6s}' + ('  pred(microbench, ctx ' + '/'.join(f'{c:.0f}' for c in a.ctx) + ')' if curves else ''))
    for (setting, sched, method), rs in sorted(cells.items()):
        if method == 'ar':
            continue
        ar = cells.get((setting, sched, 'ar'))
        if not ar:
            continue
        low = lambda xs: min(xs, key=lambda r: float(r['rate_nominal']))
        K, K_ar = float(rs[0]['kv_cache_tokens']), float(ar[0]['kv_cache_tokens'])
        W, W_ar = float(low(rs)['e2e_p50']), float(low(ar)['e2e_p50'])
        kappa, s = K_ar / K, W_ar / W
        c = crossing([(float(r['rate_realized']), float(r['attainment_primary'])) for r in rs], a.attain)
        c_ar = crossing([(float(r['rate_realized']), float(r['attainment_primary'])) for r in ar], a.attain)
        ratio = f'{c[1] / c_ar[1]:.2f}' if c[0] == '=' and c_ar[0] == '=' else '—'
        fmt = lambda x: ('' if x[0] == '=' else x[0]) + f'{x[1]:.2f}'
        mb = ''
        if method in curves and 'ar' in curves:
            mb = '  ' + ' / '.join(f'{throughput(curves[method], K / x) / throughput(curves["ar"], K_ar / x):.2f}' for x in a.ctx)
        print(f'{setting:8s} {sched:6s} {method:10s} {K:7.0f} {kappa:6.2f} {W:6.2f} {s:5.2f} {s / kappa:5.2f}'
              f' {fmt(c) + " / " + fmt(c_ar):>10s} {ratio:>6s}' + mb)


if __name__ == '__main__':
    main()
