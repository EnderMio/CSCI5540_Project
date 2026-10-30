"""The proposal's step-time model, fitted to the closed-loop cells, and the crossover B* it predicts for other cards.

The model (proposal, analysis ii) is

    T_step ~ max( (W + B L s_kv) / BW , F B (k+1) / P ) + T_draft,

a memory term that grows with the KV streamed per step and a compute term that grows with the tokens verified per step.
Fitting a max() to five points per server is not worth the trouble, so what is fitted is its sum form

    T_step(B, k) = a + b B + c B (k+1) + d_s [k > 0],

over every cell of one memory setting at once (AR gives k = 0, so it pins a and b + c):
    a    weights streamed per step, W / BW
    b    KV streamed per running request, L s_kv / BW
    c    verification compute per verified token, F / P (AR verifies one token per request, so it pays c B too)
    d_s  the fixed drafting cost T_draft of SD server s
a, b and c belong to the target and the card, so all servers share them. The drafting cost does not: n-gram lookup is
nearly free, a 0.6B draft model runs k forward passes, DFlash one wide one. So d is fitted per server (method and k),
which leaves each server's own intercept free while its slope b + c (k+1) is still tied to the others.
Both forms agree wherever one term dominates, which is where B* lies; the table reports which term the roofline form
puts in charge at each B, so a fit made far from the crossover is visible rather than silent.

With tau (committed tokens per step, measured) the per-request speedup is S = tau T_ar(B) / T_sd(B, k), and S = 1 gives

    B* = (a (1 - tau) + d_s) / (b (tau - 1) + c (tau - k - 1)),

positive only when drafting pays for itself at small B. S moves monotonically from S(1) towards
tau (b + c) / (b + c (k+1)), so SD never pays off when S(1) <= 1 and always does when that limit is at least 1. Scaling
a and b by a bandwidth ratio and c and d by a compute ratio predicts B* for a card that was never run (proposal: "the
fitted model predicts B* for untested GPUs").

Usage:
  python bench/steptime.py RUN_DIR [RUN_DIR ...] --ref ar_full
  python bench/steptime.py RUN_DIR --ref ar_full --card "RTX 4060:0.034:0.06" --card "H100:0.25:4.4"
"""
import argparse
import json
from pathlib import Path

import numpy as np

import speedup


def rows(data, ref, names):
    """[(B, k, step_ms, tau, server)] for the reference (k = 0) and each compared server, from the summaries."""
    out = []
    for name in [ref] + list(names):
        k = 0 if name == ref else draft_length(name)
        if k is None:
            continue
        for b, s in sorted(data[name].items()):
            if s.get('step_ms'):
                out.append((b, k, s['step_ms'], s.get('tau_obs') or s.get('sd_mean_accept_len') or 1.0, name))
    return out


def draft_length(name):
    """The k in a server name such as eagle3_k2_full; None when the name carries none."""
    for part in name.split('_'):
        if part.startswith('k') and part[1:].isdigit():
            return int(part[1:])
    return None


def fit(cells):
    """Least squares for (a, b, c) and each SD server's d over every cell at once.
    Returns (a, b, c), {server: d} and the fit residual."""
    sd = sorted({name for _, k, _, _, name in cells if k})
    A = np.array([[1.0, b, b * (k + 1)] + [1.0 if name == s else 0.0 for s in sd] for b, k, _, _, name in cells])
    y = np.array([ms for _, _, ms, *_ in cells])
    assert len(cells) > A.shape[1], f'{A.shape[1]} parameters need more than {len(cells)} cells'
    assert np.linalg.matrix_rank(A) == A.shape[1], ('a, b and c are not identifiable: the cells need at least two '
                                                    'concurrencies and at least one SD draft length besides AR')
    p, *_ = np.linalg.lstsq(A, y, rcond=None)
    return p[:3], dict(zip(sd, p[3:])), float(np.sqrt(np.mean((A @ p - y) ** 2)))


def predict(p, b, k, d=0.0):
    a, kv, comp = p
    return a + kv * b + comp * b * (k + 1) + (d if k else 0.0)


def roofline(p, b, k, d=0.0):
    """Which term the max() form puts in charge at this cell: the memory term and the compute term themselves."""
    a, kv, comp = p
    return a + kv * b, comp * b * (k + 1) + (d if k else 0.0)


def crossover(p, k, tau, d):
    """The B where S = tau T_ar / T_sd falls to 1. None when SD never pays off, 'inf' when it always does."""
    a, kv, comp = p
    if predict(p, 1, 0) * tau <= predict(p, 1, k, d):  # already behind at B = 1
        return None
    den = kv * (tau - 1) + comp * (tau - k - 1)
    if den >= 0:  # S approaches tau (b + c) / (b + c (k+1)) >= 1 from above and never reaches 1
        return float('inf')
    return (a * (1 - tau) + d) / den  # ahead at B = 1 with den < 0 puts this above 1


def scaled(p, d, bw=1.0, compute=1.0):
    """The same card with `bw` times the bandwidth and `compute` times the peak compute."""
    a, kv, comp = p
    return np.array([a / bw, kv / bw, comp / compute]), d / compute


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--ref', required=True, help='the AR server of this memory setting')
    ap.add_argument('--servers', nargs='*', default=None)
    ap.add_argument('--card', action='append', default=[],
                    help='NAME:BW_RATIO:COMPUTE_RATIO, e.g. "RTX 4060:0.034:0.06" relative to the measured card')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    data = speedup.load(a.runs)
    assert a.ref in data, f'no closed-loop cells for {a.ref}; found {sorted(data)}'
    names = speedup.select_servers(data, a.ref, a.servers)
    cells = rows(data, a.ref, names)
    p, draft, rmse = fit(cells)
    a_, kv, comp = p
    lines = [f'Step-time model fitted on {len(cells)} cells of {a.ref} and {len(draft)} SD servers. '
             f'T_step(B, k) = a + b B + c B (k+1) + d_s, RMSE {rmse:.2f} ms.', '',
             '| Term | Fitted | Stands for |', '| --- | ---: | --- |',
             f'| a | {a_:.3f} ms | weights streamed per step, W / BW |',
             f'| b | {kv:.4f} ms | KV streamed per running request, L s_kv / BW |',
             f'| c | {comp:.4f} ms | verification compute per verified token, F / P |']
    lines += [f'| d ({name}) | {d:.3f} ms | fixed drafting cost of this server, T_draft |' for name, d in draft.items()]
    lines += ['', 'Measured against fitted step time, and which term the roofline form puts in charge.', '',
              '| Server | B | k | tau | Measured | Fitted | Memory | Compute | Bound by |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |']
    for b, k, ms, tau, name in cells:
        d = draft.get(name, 0.0)
        mem, cmp_ = roofline(p, b, k, d)
        lines.append(f'| {name} | {b} | {k} | {tau:.2f} | {ms:.1f} | {predict(p, b, k, d):.1f} | {mem:.1f} | {cmp_:.1f} | '
                     f'{"memory" if mem >= cmp_ else "compute"} |')
    taus = {}
    for b, k, ms, tau, name in cells:
        if name != a.ref:
            taus.setdefault(name, (k, []))[1].append(tau)
    cards = [('measured card', 1.0, 1.0)]
    for spec in a.card:
        name, bw, compute = spec.rsplit(':', 2)
        cards.append((name, float(bw), float(compute)))
    lines += ['', 'Crossover B* from the fit, at each server\'s mean tau. A card is given as NAME:BW_RATIO:COMPUTE_RATIO '
              'relative to the measured one; "never" means SD is already behind at B = 1 and "always" that it stays '
              'ahead over the whole range.', '',
              '| Server | k | tau | ' + ' | '.join(n for n, _, _ in cards) + ' |',
              '| --- | ---: | ---: | ' + ' | '.join('---:' for _ in cards) + ' |']
    out = {}
    for name, (k, ts) in sorted(taus.items()):
        tau = float(np.mean(ts))
        cols = []
        for cname, bw, compute in cards:
            card_p, card_d = scaled(p, draft[name], bw, compute)
            b = crossover(card_p, k, tau, card_d)
            label = 'never' if b is None else ('always' if b == float('inf') else None)
            cols.append(label or f'{b:.1f}')
            out[f'{name}@{cname}'] = label or b
        lines.append(f'| {name} | {k} | {tau:.2f} | ' + ' | '.join(cols) + ' |')
    text = '\n'.join(lines) + '\n'
    print(text)
    if a.out:
        Path(a.out).write_text(text)
        Path(a.out).with_suffix('.json').write_text(json.dumps(
            dict(terms=dict(a=a_, b=kv, c=comp, d=draft), rmse=rmse, crossover=out), indent=1))


if __name__ == '__main__':
    main()
