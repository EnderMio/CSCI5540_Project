"""Compare methods across memory settings: goodput per rate, KV capacity, and the highest sustainable rate.

A rate is sustainable when SLO attainment is at least --attain (default 0.9) and the queue is stable. SLOs come from the
calib-half calibration (calibration.json written by calibrate.py), so they are fixed before the main runs are read.

Usage: python bench/compare.py --calib runs/<calib job>/results/run/calibration.json RUN_DIR [RUN_DIR ...] [--out FILE]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--calib', required=True)
    ap.add_argument('--setting', default='primary', choices=['tight', 'primary', 'loose'])
    ap.add_argument('--attain', type=float, default=0.9)
    ap.add_argument('--warmup', type=float, default=10.0)
    ap.add_argument('--cooldown', type=float, default=5.0)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    with open(a.calib) as f:
        slo = json.load(f)['slos'][a.setting]
    table, cap, rates = defaultdict(dict), {}, set()
    for run in map(Path, a.runs):
        with open(run / 'run_log.json') as f:
            log = {e['name']: e for e in json.load(f)}
        for name, e in log.items():
            cap[name] = (e.get('capacity') or {}).get('kv_cache_tokens', '—')
            for cdir in (run / name).glob('rate*'):
                if (cdir / 'requests.jsonl').exists():
                    r = float(cdir.name[4:]); rates.add(r)
                    table[name][r] = metrics.summarize(cdir, slo[0], slo[1], a.warmup, a.cooldown)
    rates = sorted(rates)
    lines = [f'SLO setting {a.setting}: TTFT {slo[0]:.3f} s, mean TPOT {1000 * slo[1]:.1f} ms; sustainable = attainment >= {a.attain} '
             'and stable queue.', '',
             '| Server | KV tokens | ' + ' | '.join(f'{r:g}' for r in rates) + ' | Max sustainable rate |',
             '| --- | ---: | ' + ' | '.join('---:' for _ in rates) + ' | ---: |']
    for name in sorted(table):
        row, best = [], None
        for r in rates:
            s = table[name].get(r)
            if s is None:
                row.append('—'); continue
            ok = s['slo_attainment'] >= a.attain and not s['unstable']
            best = r if ok else best
            row.append(f"{s['goodput_rps']:.2f}{'' if ok else '*'}")
        lines.append(f'| {name} | {cap[name]} | ' + ' | '.join(row) + f" | {'—' if best is None else f'{best:g}'} |")
    lines += ['', 'Cells show goodput (requests meeting both SLOs per second); * marks attainment below the threshold or an '
              'unstable queue.', '',
              'SLO attainment per cell. The maximum sustainable rate flips on small differences near the threshold; compare '
              'methods on the same arrival schedule by these curves.', '',
              '| Server | ' + ' | '.join(f'{r:g}' for r in rates) + ' |', '| --- | ' + ' | '.join('---:' for _ in rates) + ' |']
    for name in sorted(table):
        lines.append(f'| {name} | ' + ' | '.join('—' if table[name].get(r) is None else f"{table[name][r]['slo_attainment']:.2f}"
                                                for r in rates) + ' |')
    # the realized arrival rate in the measurement window depends only on the trace's schedule, not on the server
    real = {}
    for name in table:
        for r, s in table[name].items():
            w = s['window']
            real.setdefault(r, s['n_window'] / (w[1] - w[0]) if w[1] > w[0] else float('nan'))
    lines += ['', 'Realized arrival rate in the measurement window (req/s): ' +
              ', '.join(f'{r:g} -> {real[r]:.2f}' for r in rates if r in real) + '.']
    text = '\n'.join(lines) + '\n'
    print(text)
    if a.out:
        Path(a.out).write_text(text)


if __name__ == '__main__':
    main()
