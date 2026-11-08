"""Flatten existing open-loop serving summaries without hiding workload differences."""
import argparse
import csv
import json
from pathlib import Path


FIELDS = ['hardware', 'model', 'precision', 'experiment', 'run', 'method', 'k',
          'rate_nominal', 'rate_realized', 'n_window', 'attainment_primary',
          'goodput_rps_primary', 'ttft_p50_s', 'ttft_p95_s', 'tpot_p50_s',
          'tpot_p95_s', 'kv_usage_max', 'preemptions', 'errors', 'trace', 'source']


def n(v):
    try:
        return float(v) if v not in ('', None, 'None', '—') else ''
    except (TypeError, ValueError):
        return ''


def read_csv(p):
    with p.open(newline='', encoding='utf-8-sig') as f:
        yield from csv.DictReader(f)


def record(hardware, model, precision, experiment, run, method, k, source,
           rate='', realized='', count='', attainment='', goodput='', ttft50='', ttft95='',
           tpot50='', tpot95='', kv='', preempt='', errors='', trace=''):
    return dict(hardware=hardware, model=model, precision=precision, experiment=experiment,
                run=run, method=method, k=k, rate_nominal=n(rate), rate_realized=n(realized),
                n_window=n(count), attainment_primary=n(attainment), goodput_rps_primary=n(goodput),
                ttft_p50_s=n(ttft50), ttft_p95_s=n(ttft95), tpot_p50_s=n(tpot50),
                tpot_p95_s=n(tpot95), kv_usage_max=n(kv), preemptions=n(preempt),
                errors=n(errors), trace=trace, source=source)


def from_wide(row, hardware, model, precision, experiment, source):
    return record(hardware, model, precision, experiment, row.get('run'), row.get('method'), row.get('k'), source,
                  row.get('rate_nominal'), row.get('rate_realized'), row.get('n_window'),
                  row.get('attainment_primary'), row.get('goodput_rps_primary'), row.get('ttft_p50'),
                  row.get('ttft_p95'), row.get('tpot_p50'), row.get('tpot_p95'), row.get('kv_usage_max'),
                  row.get('preemptions'), row.get('errors'), row.get('trace'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument('--reports', type=Path, default=None,
                    help='4060 exported summaries, defaults to <root>/reports/rtx4060')
    ap.add_argument('--out', type=Path, default=None)
    a = ap.parse_args()
    root = a.root
    refs = root / 'docs/cross_hardware_reference'
    reports = a.reports or root / 'reports/rtx4060'
    out = a.out or root / 'reports/cross_hardware/awq_openloop.csv'
    rows = []

    # RTX 2080 Ti: retain the dedicated comparable low-load and long-context runs.
    for fname, experiment in [('fair_lowload_combined.csv', 'lowload'),
                              ('kvstress_1536_combined.csv', 'long_context_stress')]:
        p = refs / '2080ti' / fname
        for x in read_csv(p):
            rows.append(from_wide(x, 'RTX 2080 Ti', 'Qwen3-8B', 'AWQ', experiment,
                                  str(p.relative_to(root))))

    # RTX 3090: include every published main repetition, keeping the Qwen3-4B
    # fifth repetition distinct from the four Qwen3-8B-AWQ repetitions.
    for p in sorted((refs / '3090/summaries').glob('main-rep*_cells.csv')):
        rep5 = 'rep5' in p.name
        for x in read_csv(p):
            rows.append(from_wide(x, 'RTX 3090', 'Qwen3-4B' if rep5 else 'Qwen3-8B',
                                  'AWQ', 'main_rep5_qwen3_4b' if rep5 else 'main_repetition',
                                  str(p.relative_to(root))))

    # H100: preserve the three targets in the merged file, with AWQ, BF16 8B,
    # and BF16 32B clearly identified as separate model regimes.
    p = refs / 'h100/cells.csv'
    for x in read_csv(p):
        if x.get('kind') != 'rate' or x.get('measurement_valid', '').lower() != 'true':
            continue
        target = x.get('target')
        model = {'qwen3-8b-awq': 'Qwen3-8B', 'qwen3-8b': 'Qwen3-8B',
                 'qwen3-32b': 'Qwen3-32B'}.get(target, target)
        precision = 'AWQ' if target == 'qwen3-8b-awq' else 'BF16'
        rows.append(record('H100', model, precision, x.get('plan'), x.get('plan'), x.get('method'), x.get('k'),
                           str(p.relative_to(root)), x.get('value'), '', x.get('n_window'),
                           x.get('slo_attainment'), x.get('goodput_rps'), x.get('ttft_p50'),
                           x.get('ttft_p95'), x.get('tpot_p50'), x.get('tpot_p95'), x.get('kv_usage_max'),
                           x.get('preemptions'), x.get('errors'), 'traces/ic_main_n800'))

    # H200 calibration JSON has primary-SLO measurements keyed method@rate.
    for folder, model, precision in [('calib_qwen3-8b-awq', 'Qwen3-8B', 'AWQ'),
                                     ('calib_qwen3-8b', 'Qwen3-8B', 'BF16'),
                                     ('calib_qwen3-32b', 'Qwen3-32B', 'BF16')]:
        p = refs / 'h200' / folder / 'calibration.json'
        data = json.loads(p.read_text())
        for key, settings in data.get('cells', {}).items():
            method_rate, primary = key, settings.get('primary', {})
            method, rate = method_rate.rsplit('@', 1)
            k = ''
            if '_k' in method:
                method, k = method.rsplit('_k', 1)
            rows.append(record('H200', model, precision, folder, folder, method, k,
                               str(p.relative_to(root)), rate, '', primary.get('n_window'),
                               primary.get('slo_attainment'), primary.get('goodput_rps'),
                               primary.get('ttft_p50'), primary.get('ttft_p95'),
                               primary.get('tpot_p50'), primary.get('tpot_p95'),
                               primary.get('kv_usage_max'), primary.get('preemptions'),
                               primary.get('errors'), 'traces/ic_main_n800'))

    # RTX 4060: main, comparable low-load, and long-context summaries are
    # exported by report_rtx4060.sh using the dedicated 0.05 req/s SLO baseline.
    for fname, experiment, model, precision in [
        ('main_auto_cells.csv', 'main', 'Qwen3-8B', 'AWQ'),
        ('lowload_2080_comparable_cells.csv', 'lowload', 'Qwen3-8B', 'AWQ'),
        ('kvstress_1536_cells.csv', 'long_context_stress', 'Qwen3-8B', 'AWQ'),
    ]:
        p = reports / fname
        if not p.exists():
            continue
        for x in read_csv(p):
            rows.append(from_wide(x, 'RTX 4060', model, precision, experiment,
                                  str(p.relative_to(root))))

    rows.sort(key=lambda x: (x['hardware'], x['model'], x['experiment'], x['run'],
                             n(x['rate_nominal']) if n(x['rate_nominal']) != '' else -1,
                             x['method']))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f'Wrote {len(rows)} open-loop rows to {out}')
    for hardware in ('RTX 2080 Ti', 'RTX 3090', 'H100', 'H200', 'RTX 4060'):
        print(f'{hardware}: {sum(r["hardware"] == hardware for r in rows)} rows')


if __name__ == '__main__':
    main()
