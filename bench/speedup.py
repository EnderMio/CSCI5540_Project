"""Speedup decomposition S = tau / c from closed-loop cells (bench/microbench.py), and the crossover concurrency B*.

Per server and concurrency B, against an AR server at the same B (same memory setting and KV options):
  tau  committed tokens per engine step (microbench `tau_obs`, counted from the streamed chunks), draft quality.
       `--tau metrics` uses 1 + accepted / drafts from /metrics instead, which averages only over steps that proposed
       a draft and so overstates tau for n-gram and SuffixDecoding (they propose nothing when the lookup misses);
  c    SD step time / AR step time, both implied by throughput (microbench step_ms), system overhead;
  S    tau / c, the per-request decode speedup; checked against the plain tokens/s ratio, which also absorbs any
       difference in the number of running requests.
B* is where S falls below 1, interpolated linearly between the measured B (log scale); '>max' if it never does.
The oracle-dynamic row takes, per B, the best of AR and every SD server listed: the upper bound for a policy that
switches SD (or its k) by load. The draft-length table gives, per method, the best k at each B and the single fixed k
that is best on average (proposal, analysis iv).

Without --servers, only servers whose name ends with the reference's suffix are compared, so an `ar_full` reference is
not held against the `_full_fp8` servers of the same plan.

Usage: python bench/speedup.py RUN_DIR [RUN_DIR ...] --ref ar_full [--servers eagle3_k2_full ...] [--out FILE]
"""
import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path


def load(runs):
    """{server name: {B: summary}} from <run>/<server>/conc<B>/summary.json."""
    out = {}
    for run in map(Path, runs):
        for f in run.glob('*/conc*/summary.json'):
            with open(f) as fh:
                out.setdefault(f.parent.parent.name, {})[int(f.parent.name[4:])] = json.load(fh)
    return out


def select_servers(data, ref, servers=None):
    """Servers to compare with `ref`. Without an explicit list, only those sharing the reference's name suffix:
    'ar_full' -> '_full', 'ar_m22_fp8' -> '_m22_fp8', 'ar' -> '' (every server, as in the single-setting plans)."""
    if servers is not None:
        return list(servers)
    sfx = ref[2:] if ref.startswith('ar') else ''
    return sorted(n for n in data if n != ref and n.endswith(sfx))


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
    ap.add_argument('--servers', nargs='*', default=None,
                    help="SD servers to compare (default: those sharing the reference's name suffix)")
    ap.add_argument('--tau', choices=['obs', 'metrics'], default='obs', help='source of tau; see the module docstring')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    data = load(a.runs)
    assert a.ref in data, f'no closed-loop cells for {a.ref}; found {sorted(data)}'
    ref = data[a.ref]
    names = select_servers(data, a.ref, a.servers)
    bs = sorted(ref)
    f = lambda v, d=2: '—' if v is None else f'{v:.{d}f}'
    tau_of = lambda s: (s.get('tau_obs') if a.tau == 'obs' else s.get('sd_mean_accept_len')) or 1.0
    lines = [f'Reference {a.ref}. Cells: tau / c / S (S = tau / c); tokens/s ratio in parentheses. tau from {a.tau}.',
             f"Servers compared: {', '.join(names) if names else 'none'}.", '',
             '| Server | ' + ' | '.join(f'B={b}' for b in bs) + ' | B* |', '| --- | ' + ' | '.join('---:' for _ in bs) + ' | ---: |']
    best = {b: (1.0, a.ref) for b in bs}
    ratios = {}
    for name in names:
        row, pts = [], []
        for b in bs:
            s, r = data[name].get(b), ref[b]
            if not s or not s.get('step_ms') or not r.get('step_ms'):
                row.append('—'); continue
            tau = tau_of(s)
            c = s['step_ms'] / r['step_ms']
            ratio = s['tokens_per_s'] / r['tokens_per_s']
            pts.append((b, tau / c))
            ratios[(name, b)] = ratio
            if ratio > best[b][0]:
                best[b] = (ratio, name)
            row.append(f'{tau:.2f} / {c:.2f} / {tau / c:.2f} ({ratio:.2f})')
        x = crossover(pts)
        lines.append(f'| {name} | ' + ' | '.join(row) + f" | {f(x, 1) if isinstance(x, float) else (x or '—')} |")
    # Draft length per method (analysis iv): the best k at each B, against the one fixed k with the highest mean ratio.
    per_method = defaultdict(dict)
    for name in names:
        m = re.match(r'(.+?)_k(\d+)', name)
        if m:
            per_method[m.group(1)][int(m.group(2))] = {b: ratios[(name, b)] for b in bs if (name, b) in ratios}
    if per_method:
        mean = lambda d: sum(d.values()) / len(d) if d else 0.0
        lines += ['', 'Draft length (analysis iv): best k per B, against the single fixed k with the highest mean tokens/s '
                  'ratio. Cells and means are tokens/s against the reference.', '',
                  '| Method | ' + ' | '.join(f'B={b}' for b in bs) + ' | Fixed k | Mean ratio, fixed / best |',
                  '| --- | ' + ' | '.join('---:' for _ in bs) + ' | ---: | ---: |']
        for method, ks in sorted(per_method.items()):
            fixed = max(ks, key=lambda k: mean(ks[k]))
            row, best_vals = [], []
            for b in bs:
                cand = [(ks[k][b], k) for k in sorted(ks) if b in ks[k]]
                if not cand:
                    row.append('—'); continue
                v, k = max(cand)
                best_vals.append(v)
                row.append(f'k={k} ({v:.2f})')
            lines.append(f'| {method} | ' + ' | '.join(row) +
                         f' | {fixed} | {mean(ks[fixed]):.2f} / {sum(best_vals) / len(best_vals) if best_vals else 0:.2f} |')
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
