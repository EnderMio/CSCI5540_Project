"""Summarize a load-calibration run (calib half) and propose SLOs for the main study.

SLOs are multiples of AR's light-load medians (lowest rate): TTFT_slo = a * AR TTFT p50, TPOT_slo = b * AR TPOT p50.
The primary choice is (a, b) = (5, 1.5); (3, 1.25) and (10, 2) are the sensitivity settings. The table also reports, per
method and rate, achieved request throughput, latency percentiles and whether the queue was unstable, so the main
study's rate grid can bracket every method's transition.

Usage: python bench/calibrate.py runs/<calib job>/results/run [--out FILE]
"""
import argparse
import json
from pathlib import Path

import numpy as np

import metrics

SETTINGS = {'tight': (3, 1.25), 'primary': (5, 1.5), 'loose': (10, 2.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--warmup', type=float, default=10.0)
    ap.add_argument('--cooldown', type=float, default=5.0)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    run = Path(a.run)
    cells = {}
    for sdir in sorted(p for p in run.iterdir() if p.is_dir()):
        for cdir in sorted(sdir.glob('rate*'), key=lambda p: float(p.name[4:])):
            if (cdir / 'requests.jsonl').exists():
                cells[(sdir.name, float(cdir.name[4:]))] = cdir
    ar = sorted(r for m, r in cells if m == 'ar')
    assert ar, 'no AR cells'
    base = metrics.summarize(cells[('ar', ar[0])], 1e9, 1e9, a.warmup, a.cooldown)
    slos = {k: (x * base['ttft_p50'], y * base['tpot_p50']) for k, (x, y) in SETTINGS.items()}
    lines = [f'# Calibration summary ({run})', '',
             f"AR light-load medians at {ar[0]:g} req/s: TTFT {base['ttft_p50']:.3f} s, TPOT {1000 * base['tpot_p50']:.1f} ms.", '',
             '| SLO setting | TTFT (s) | TPOT (ms) |', '| --- | ---: | ---: |']
    lines += [f'| {k} ({SETTINGS[k][0]}x, {SETTINGS[k][1]}x) | {t:.3f} | {1000 * p:.1f} |' for k, (t, p) in slos.items()]
    lines += ['', '| Method | Rate | Requests | Done/s | TTFT p50/p95 (s) | TPOT p50/p95 (ms) | Tokens/step | KV max | Preempt | '
              + ' | '.join(f'Goodput {k}' for k in SETTINGS) + ' | Unstable |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ' + ' | '.join('---:' for _ in SETTINGS) + ' | --- |']
    out = {}
    for (m, r), cdir in cells.items():
        row = {k: metrics.summarize(cdir, t, p, a.warmup, a.cooldown) for k, (t, p) in slos.items()}
        s = row['primary']
        with open(cdir / 'requests.jsonl') as fh:
            reqs = [json.loads(l) for l in fh]
        span = max(x['finished'] for x in reqs) - min(x['scheduled'] for x in reqs)
        f = lambda v, sc=1, d=2: '—' if v is None else f'{sc * v:.{d}f}'
        lines.append(f"| {m} | {r:g} | {len(reqs)} | {sum(1 for x in reqs if not x['error']) / span:.2f} | "
                     f"{f(s['ttft_p50'])}/{f(s['ttft_p95'])} | {f(s['tpot_p50'], 1000, 1)}/{f(s['tpot_p95'], 1000, 1)} | "
                     f"{f(s['tokens_per_chunk'])} | {f(s.get('kv_usage_max'))} | {f(s.get('preemptions'), 1, 0)} | "
                     + ' | '.join(f(row[k]['goodput_rps']) for k in SETTINGS) + f" | {'yes' if s['unstable'] else ''} |")
        out[f'{m}@{r:g}'] = {k: v for k, v in row.items()}
    text = '\n'.join(lines) + '\n'
    print(text)
    (run / 'calibration.json').write_text(json.dumps(dict(slos=slos, base=base, cells=out), indent=1, default=float))
    if a.out:
        Path(a.out).write_text(text)


if __name__ == '__main__':
    main()
