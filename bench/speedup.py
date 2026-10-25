"""Speedup decomposition S = tau / c from closed-loop cells (bench/microbench.py), and the crossover concurrency B*.

Per server and concurrency B, against an AR server at the same B (same memory setting and KV options):
  tau  committed tokens per SD step (from /metrics: 1 + accepted / drafts), draft quality;
  c    SD step time / AR step time, both implied by throughput (microbench step_ms), system overhead;
  S    tau / c, the per-request decode speedup; checked against the plain tokens/s ratio, which also absorbs any
       difference in the number of running requests.
B* is where S falls below 1, interpolated linearly between the measured B (log scale); '>max' if it never does.
The oracle-dynamic row takes, per B, the best of AR and every SD server listed: the upper bound for a policy that
switches SD (or its k) by load.

Usage: python bench/speedup.py RUN_DIR [RUN_DIR ...] --ref ar_full [--servers eagle3_k2_full ...] [--out FILE]
"""
import argparse
import json
import math
from pathlib import Path


def load(runs):
    """{server name: {B: summary}} from <run>/<server>/conc<B>/summary.json."""
    out = {}
    for run in map(Path, runs):
        for f in run.glob('*/conc*/summary.json'):
            out.setdefault(f.parent.parent.name, {})[int(f.parent.name[4:])] = json.load(open(f))
    return out


def crossover(points):
    """points: [(B, S)] sorted by B. First B where S crosses 1 from above, interpolated in log B."""
    for (b0, s0), (b1, s1) in zip(points, points[1:]):
        if s0 >= 1 > s1:
            x0, x1 = math.log(b0), math.log(b1)
            return math.exp(x0 + (s0 - 1) / (s0 - s1) * (x1 - x0))
    if points and points[0][1] < 1:
        return f'<{points[0][0]}'
    return f'>{points[-1][0]}' if points else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--ref', required=True, help='AR server name')
    ap.add_argument('--servers', nargs='*', default=None, help='SD servers to compare (default: all others)')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    data = load(a.runs)
    assert a.ref in data, f'no closed-loop cells for {a.ref}; found {sorted(data)}'
    ref = data[a.ref]
    names = a.servers or sorted(n for n in data if n != a.ref)
    bs = sorted(ref)
    f = lambda v, d=2: '—' if v is None else f'{v:.{d}f}'
    lines = [f'Reference {a.ref}. Cells: tau / c / S (S = tau / c); tokens/s ratio in parentheses.', '',
             '| Server | ' + ' | '.join(f'B={b}' for b in bs) + ' | B* |', '| --- | ' + ' | '.join('---:' for _ in bs) + ' | ---: |']
    best = {b: (1.0, a.ref) for b in bs}
    for name in names:
        row, pts = [], []
        for b in bs:
            s, r = data[name].get(b), ref[b]
            if not s or not s.get('step_ms') or not r.get('step_ms'):
                row.append('—'); continue
            tau = s.get('sd_mean_accept_len') or 1.0
            c = s['step_ms'] / r['step_ms']
            ratio = s['tokens_per_s'] / r['tokens_per_s']
            pts.append((b, tau / c))
            if ratio > best[b][0]:
                best[b] = (ratio, name)
            row.append(f'{tau:.2f} / {c:.2f} / {tau / c:.2f} ({ratio:.2f})')
        x = crossover(pts)
        lines.append(f'| {name} | ' + ' | '.join(row) + f" | {f(x, 1) if isinstance(x, float) else (x or '—')} |")
    lines += ['', 'Oracle dynamic SD (best tokens/s per B among AR and the servers above):', '',
              '| B | Best | Tokens/s vs AR |', '| ---: | --- | ---: |']
    lines += [f'| {b} | {best[b][1]} | {best[b][0]:.2f} |' for b in bs]
    lines += ['', 'Per-cell checks: KV peak and preemptions (B must stay below the KV limit).', '',
              '| Server | ' + ' | '.join(f'B={b}' for b in bs) + ' |', '| --- | ' + ' | '.join('---:' for _ in bs) + ' |']
    for name in [a.ref] + names:
        lines.append(f'| {name} | ' + ' | '.join(
            '—' if b not in data[name] else f"{f(data[name][b].get('kv_usage_max'))} / {f(data[name][b].get('preemptions'), 0)}"
            for b in bs) + ' |')
    text = '\n'.join(lines) + '\n'
    print(text)
    if a.out:
        Path(a.out).write_text(text)


if __name__ == '__main__':
    main()
