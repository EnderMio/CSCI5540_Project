"""Export one small CSV per run so the group can analyse and plot without the raw per-request logs.

For every server and rate cell: the plan settings, KV capacity, nominal and realized arrival rate, SLO attainment and
goodput under the three calibrated SLO settings, latency percentiles, KV use, preemptions and spec-decode acceptance.
Microbenchmark cells (closed loop, fixed concurrency) go to a second CSV. Measurement windows match compare.py.

Usage: python bench/export_summaries.py --calib CALIBRATION_JSON --out summaries RUN_RESULTS_DIR [RUN_RESULTS_DIR ...]
  RUN_RESULTS_DIR is a returned job's results/ directory (holding run_*/ with plan.json and run_log.json); the CSVs are
  named after its parent directory, e.g. runs/main-rep2/results -> summaries/main-rep2_cells.csv.
"""
import argparse
import csv
import json
from pathlib import Path

import metrics

SETTINGS = ('tight', 'primary', 'loose')
CELL_COLS = ['run', 'part', 'server', 'method', 'k', 'server_config', 'target', 'gpu_util', 'dtype', 'kv_cache_dtype',
             'max_model_len', 'max_num_seqs', 'num_gpu_blocks', 'trace', 'kv_cache_tokens',
             'rate_nominal', 'rate_realized', 'n_window'] + \
            [f'{m}_{s}' for s in SETTINGS for m in ('attainment', 'goodput_rps')] + \
            ['unstable', 'ttft_p50', 'ttft_p95', 'tpot_p50', 'tpot_p95', 'e2e_p50', 'e2e_p95', 'kv_usage_mean', 'kv_usage_max',
             'preemptions', 'queue_time_mean', 'sd_acceptance_rate', 'sd_mean_accept_len', 'output_tokens', 'errors', 'unfinished']
MB_COLS = ['run', 'part', 'server', 'method', 'k', 'server_config', 'target', 'gpu_util', 'dtype', 'kv_cache_dtype',
           'max_model_len', 'max_num_seqs', 'trace', 'concurrency', 'kv_cache_tokens', 'tokens_per_s', 'tpot_p50', 'step_ms',
           'tau_obs', 'running_mean', 'kv_usage_max', 'preemptions', 'sd_mean_accept_len', 'n_requests_inside', 'errors',
           'n_responses_active_in_window', 'ttft_p50_responses_active_in_window', 'ttft_p95_responses_active_in_window',
           'tpot_p50_responses_active_in_window', 'tpot_p95_responses_active_in_window',
           'e2e_p50_responses_active_in_window', 'e2e_p95_responses_active_in_window']


def export(results, slos, out, warmup, cooldown):
    direct = (results / 'run_log.json').exists()
    name, cells, mb = (results.name if direct else results.parent.name), [], []
    # Accept both the current direct plan output (plan.json/run_log.json at the
    # directory root) and the older job layout containing nested run folders.
    parts = [results] if direct else sorted(
        p for p in results.iterdir() if (p / 'run_log.json').exists())
    for part in parts:
        plan = json.load(open(part / 'plan.json'))
        log = {e['name']: e for e in json.load(open(part / 'run_log.json'))}
        for srv in plan['servers']:
            sdir = part / srv['name']
            if not sdir.is_dir():
                continue  # skipped past the job deadline
            cfg = {**plan.get('server_defaults', {}), **srv}
            log_entry = log.get(srv['name']) or {}
            capacity = (log_entry.get('capacity') or {}).get('kv_cache_tokens')
            base = dict(run=name, part=part.name, server=srv['name'], method=cfg['method'], k=cfg.get('k'),
                        server_config=json.dumps(cfg, sort_keys=True),
                        target=cfg.get('target'), gpu_util=cfg.get('gpu_util'), dtype=cfg.get('dtype'),
                        kv_cache_dtype=cfg.get('kv_cache_dtype'), max_model_len=cfg.get('max_model_len'),
                        max_num_seqs=cfg.get('max_num_seqs'), trace=cfg.get('trace', plan.get('trace')),
                        kv_cache_tokens=capacity.replace(',', '') if isinstance(capacity, str) else capacity)
            for c in sorted(sdir.glob('conc*'), key=lambda p: int(p.name[4:])):
                if (c / 'summary.json').exists():
                    s = json.load(open(c / 'summary.json'))
                    mb.append(dict(base, **{k: s.get(k) for k in MB_COLS if k not in base}))
            for c in sorted(sdir.glob('rate*'), key=lambda p: float(p.name[4:])):
                if not (c / 'requests.jsonl').exists():
                    continue
                per = {st: metrics.summarize(c, *slos[st], warmup, cooldown) for st in SETTINGS}
                s, w = per['primary'], per['primary']['window']
                row = dict(base, num_gpu_blocks=cfg.get('num_gpu_blocks'), rate_nominal=float(c.name[4:]),
                           rate_realized=s['n_window'] / (w[1] - w[0]), n_window=s['n_window'])
                for st in SETTINGS:
                    row[f'attainment_{st}'], row[f'goodput_rps_{st}'] = per[st]['slo_attainment'], per[st]['goodput_rps']
                row.update({k: s.get(k) for k in CELL_COLS if k not in row})
                cells.append(row)
    for rows, cols, suffix in ((cells, CELL_COLS, 'cells'), (mb, MB_COLS, 'microbench')):
        if rows:
            path = out / f'{name}_{suffix}.csv'
            with open(path, 'w', newline='') as f:
                wr = csv.DictWriter(f, fieldnames=cols)
                wr.writeheader()
                for r in rows:
                    wr.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
            print(f'{path}: {len(rows)} rows')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('results', nargs='+')
    ap.add_argument('--calib', required=True)
    ap.add_argument('--out', default='summaries')
    ap.add_argument('--warmup', type=float, default=10.0)
    ap.add_argument('--cooldown', type=float, default=5.0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    slos = json.load(open(a.calib))['slos']
    (out / 'slos.json').write_text(json.dumps({k: dict(ttft_s=v[0], mean_tpot_s=v[1]) for k, v in slos.items()}, indent=1) + '\n')
    for r in a.results:
        export(Path(r), slos, out, a.warmup, a.cooldown)


if __name__ == '__main__':
    main()
