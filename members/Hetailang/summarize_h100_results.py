#!/usr/bin/env python3
"""Join the H100 anchor, comparison run and m8 retest against the pinned H200 reports.

Writes derived CSV/JSON tables and an optional plot outside raw result folders.
Checks the complete reference matrix, source plans, retained request counts and
per-cell summaries. Raw-request audits from the prior analysis remain separate.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics

import run_comparison_experiments as comparison

ROOT = comparison.ROOT
ANCHOR = ROOT / 'results/h100/tierA_20261105T140729Z_dd021b'
EXTRA = ROOT / 'results/h100/comparison_extra_ready_20261106'
RETEST = ROOT / 'results/h100/awq_m8_retest_ready_20261107'
H200 = ROOT / 'work/h100/upstream/feat_zxl-4e0a4f7/reports/h200'
M8 = 'tierA_qwen3-8b-awq_m8_auto'
LABELS = {'ar': 'AR', 'ngram_gpu': 'N-gram GPU', 'suffix': 'Suffix',
          'eagle3': 'EAGLE3', 'draft': 'Draft', 'dflash': 'DFlash'}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def key(row):
    return row['plan'], row['server'], row['kind'], row['value']


def label(row):
    return LABELS[row['method']] + (f" k={row['k']}" if row.get('k') else '')


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def load_rows(plans):
    extra, retest = read(EXTRA / 'reports/summary.json'), read(RETEST / 'reports/summary.json')
    require(retest['complete'] and retest['valid_cells'] == 12, 'm8 retest is not complete')
    require(extra['reference_commit'] == retest['reference_commit'], 'Reference commits differ')
    rows = [dict(r, source_run=str(EXTRA)) for r in extra['cells'] if r['plan'] != M8]
    rows += [dict(r, source_run=str(RETEST)) for r in retest['cells']]
    require(read(ANCHOR / 'status.json')['complete'], 'Original AWQ anchor is incomplete')
    anchor_plan = read(ANCHOR / 'plans/tierA.json')
    anchor_log = {r['name']: r for r in read(ANCHOR / 'tierA/run_log.json')}
    for spec in anchor_plan['servers']:
        cfg = {**anchor_plan['server_defaults'], **spec}
        entry = anchor_log[spec['name']]
        require(comparison.valid_entry(entry, spec), f'Invalid anchor service: {spec["name"]}')
        for value in spec.get('concurrency', []):
            raw = read(ANCHOR / 'tierA' / spec['name'] / f'conc{value}' / 'summary.json')
            cell = next(c for c in entry['cells'] if c['concurrency'] == value)
            rows.append(dict(plan=comparison.ANCHOR, server=spec['name'], kind='conc', value=value,
                             target=cfg['target'], method=cfg['method'], k=cfg.get('k'),
                             kv_cache_dtype=cfg.get('kv_cache_dtype', 'auto'), gpu_util=cfg.get('gpu_util'),
                             gpu_mem_gib=cfg.get('gpu_mem_gib'), group_state='passed', transport_valid=True,
                             measurement_valid=True, request_count=cell['validation']['n'], note='',
                             source_run=str(ANCHOR), kv_cache_tokens=entry['capacity']['kv_cache_tokens'], **raw))
    expected = {(name, s, kind, value) for name, plan in plans.items()
                for s, kind, value in comparison.expected_cells(plan)}
    require(len(rows) == len(expected) == 445 and {key(r) for r in rows} == expected,
            'Missing, duplicated or unexpected reference cells')
    # These defaults match both frozen runners, including H200 commit 4e0a4f7.
    defaults = dict(max_num_seqs=256, dtype='auto', kv_cache_dtype='auto', prefix_caching=False)
    anchor_specs = lambda p: [{**defaults, **p['server_defaults'], **s} for s in p['servers']]
    for field in ('max_tokens', 'bench_s', 'bench_warmup_s'):
        require(anchor_plan[field] == plans[comparison.ANCHOR][field], f'Anchor protocol differs: {field}')
    actual = anchor_specs(anchor_plan)
    for s in actual:
        s.pop('startup_timeout', None)
    require(actual == anchor_specs(plans[comparison.ANCHOR]), 'Anchor service settings differ from H200')
    # The single-plan retest must change only the trace location relative to the original run.
    for name, ref in plans.items():
        if name == comparison.ANCHOR:
            continue
        run = RETEST if name == M8 else EXTRA
        p = read(run / 'plans' / f'{name}.json')
        effective = comparison.effective_plan(ref, Path(p['trace']))
        require(p == effective, f'Measurement plan changed: {name}')
    hashes = [sha(ANCHOR / 'trace/requests.jsonl'), sha(EXTRA / 'traces/ic_main_n800/requests.jsonl'),
              sha(RETEST / 'traces/ic_main_n800/requests.jsonl')]
    require(len(set(hashes)) == 1, 'Main workload traces differ')
    return rows, hashes[0]


def enrich(rows, plans):
    h200 = {name: read(H200 / name / ('calibration.json' if name.startswith('calib_') else 'cells.json'))
            for name in plans}
    logs = {}
    baselines = {(r['plan'], r['value']): r for r in rows if r['method'] == 'ar' and r['measurement_valid']}
    for r in rows:
        r['method_label'] = label(r)
        if r['measurement_valid']:
            run = Path(r['source_run'])
            folder = run / ('tierA' if r['plan'] == comparison.ANCHOR else f"runs/{r['plan']}")
            if folder not in logs:
                logs[folder] = {e['name']: e for e in read(folder / 'run_log.json')}
            entry = logs[folder][r['server']]
            spec = next(s for s in plans[r['plan']]['servers'] if s['name'] == r['server'])
            require(comparison.valid_entry(entry, spec), f'Invalid service: {folder}/{r["server"]}')
            field = 'concurrency' if r['kind'] == 'conc' else 'rate'
            c = next(c for c in entry['cells'] if c[field] == r['value'])
            require(c['validation']['ok'] and c['validation']['n'] == r['request_count'], 'Request count mismatch')
            require(c['validation'].get('invalid', 0) == 0 and r['errors'] == 0, 'Recorded request failure')
            raw_path = (folder / r['server'] / f"conc{r['value']}" / 'summary.json' if r['kind'] == 'conc'
                        else folder / 'calibration.json')
            raw = read(raw_path)
            if r['kind'] == 'rate':
                raw = raw['cells'][f"{r['server']}@{r['value']:g}"]['primary']
            require(all(r.get(k) == v for k, v in raw.items()), f'Summary mismatch: {raw_path}')
        if r['kind'] == 'conc':
            h = h200[r['plan']][r['server']]
            require(h['passed'] and h['cells'][str(r['value'])]['errors'] == 0, 'H200 reference failure')
            hs = h['cells'][str(r['value'])]
            ar_name = next(s['name'] for s in plans[r['plan']]['servers'] if s['method'] == 'ar' and s.get('concurrency'))
            htps = hs['tokens_per_s']
            r.update(h200_tokens_per_s=htps,
                     h200_speedup_vs_ar=htps / h200[r['plan']][ar_name]['cells'][str(r['value'])]['tokens_per_s'],
                     h200_kv_usage_max=hs['kv_usage_max'], h200_preemptions=hs['preemptions'])
            if r['measurement_valid']:
                r.update(tokens_per_s_vs_ar=r['tokens_per_s'] / baselines[r['plan'], r['value']]['tokens_per_s'],
                         h100_over_h200_tps=r['tokens_per_s'] / htps,
                         latency_window_empty=r['n_requests_inside'] == 0)
    return h200


def summarize(rows, plans, h200):
    groups, best, fp8, calibration = [], [], [], []
    for name in plans:
        rs = [r for r in rows if r['plan'] == name]
        good = [r for r in rs if r['measurement_valid']]
        ratios = [r['h100_over_h200_tps'] for r in good if r['kind'] == 'conc']
        groups.append(dict(plan=name, reference_cells=len(rs), valid_cells=len(good),
                           state='passed' if len(good) == len(rs) else 'infeasible_memory_budget',
                           request_records=sum(r['request_count'] for r in good),
                           preemption_cells=sum((r.get('preemptions') or 0) > 0 for r in good),
                           empty_latency_window_cells=sum(r.get('latency_window_empty', False) for r in good),
                           unstable_cells=sum(r.get('unstable', False) for r in good),
                           median_h100_over_h200_tps=statistics.median(ratios) if ratios else None))
        if name.startswith('tierA_'):
            for b in sorted({r['value'] for r in good}):
                subset = [r for r in good if r['value'] == b]
                winner = max(subset, key=lambda r: r['tokens_per_s'])
                hwinner = max(subset, key=lambda r: r['h200_tokens_per_s'])
                ar = next(r for r in subset if r['method'] == 'ar')
                best.append(dict(plan=name, concurrency=b, method=winner['method_label'],
                                 ar_tokens_per_s=ar['tokens_per_s'], tokens_per_s=winner['tokens_per_s'],
                                 speedup_vs_ar=winner['tokens_per_s_vs_ar'], kv_usage_max=winner['kv_usage_max'],
                                 preemptions=winner['preemptions'], h200_method=hwinner['method_label'],
                                 h200_tokens_per_s=hwinner['h200_tokens_per_s'],
                                 h200_speedup_vs_ar=hwinner['h200_speedup_vs_ar']))
        else:
            hc = read(EXTRA / 'runs' / name / 'calibration.json')
            for gpu, c in (('H100', hc), ('H200', h200[name])):
                for method in dict.fromkeys(k.split('@')[0] for k in c['cells']):
                    cells = [(float(k.split('@')[1]), v['primary']) for k, v in c['cells'].items() if k.split('@')[0] == method]
                    qualified = [rate for rate, v in cells if not v['unstable'] and v['slo_attainment'] >= .95]
                    peak_rate, peak = max(cells, key=lambda item: item[1]['goodput_rps'])
                    calibration.append(dict(plan=name, gpu=gpu, method=method,
                                            primary_ttft_ms=c['slos']['primary'][0] * 1000,
                                            primary_tpot_ms=c['slos']['primary'][1] * 1000,
                                            max_tested_stable_rate_with_95pct_attainment=max(qualified, default=None),
                                            peak_goodput_rps=peak['goodput_rps'], peak_goodput_offered_rate=peak_rate,
                                            peak_goodput_unstable=peak['unstable']))
    for r in rows:
        if r['kv_cache_dtype'] != 'fp8' or not r['measurement_valid']:
            continue
        auto_name = r['plan'].replace('_full_fp8', '_full_auto')
        auto = next(a for a in rows if a['plan'] == auto_name and a['method'] == r['method']
                    and a.get('k') == r.get('k') and a['value'] == r['value'])
        fp8.append(dict(target=r['target'], method=r['method_label'], concurrency=r['value'],
                        auto_tokens_per_s=auto['tokens_per_s'], fp8_tokens_per_s=r['tokens_per_s'],
                        fp8_over_auto=r['tokens_per_s'] / auto['tokens_per_s'],
                        auto_kv_cache_tokens=auto['kv_cache_tokens'], fp8_kv_cache_tokens=r['kv_cache_tokens'],
                        auto_preemptions=auto['preemptions'], fp8_preemptions=r['preemptions'],
                        attention_backend_changed=r['target'] == 'qwen3-8b-awq'))
    return groups, best, fp8, calibration


def plot(best, out):
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/csci5540-h100-summary-mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True)
    for ax, target, title in zip(axes, ('qwen3-8b-awq', 'qwen3-8b', 'qwen3-32b'),
                                  ('Qwen3-8B-AWQ', 'Qwen3-8B BF16', 'Qwen3-32B BF16')):
        rs = sorted((r for r in best if r['plan'] == f'tierA_{target}_full_auto'), key=lambda r: r['concurrency'])
        for field, gpu, style, color in (('speedup_vs_ar', 'H100', '-o', '#0072B2'),
                                        ('h200_speedup_vs_ar', 'H200', '--s', '#D55E00')):
            ax.plot(range(len(rs)), [r[field] for r in rs], style, color=color, label=gpu)
        ax.axhline(1, color='#777777', linewidth=.8)
        ax.set_xticks(range(len(rs)), [r['concurrency'] for r in rs])
        ax.set_xlabel('Concurrency B')
        ax.set_title(title)
        ax.grid(alpha=.2)
        ax.set_ylim(.8, 3.7)
        if target == 'qwen3-32b':
            ax.axvspan(2.5, 4.25, color='#999999', alpha=.12)
            ax.text(3.35, 3.4, 'H100 KV pressure', ha='center', fontsize=9)
    axes[0].set_ylabel('Best observed throughput / same-GPU AR')
    axes[-1].legend()
    fig.suptitle('Full GPU, ordinary KV: best measured method at each concurrency', fontsize=13)
    fig.tight_layout(rect=(0, .11, 1, .94))
    fig.text(.05, .035, 'One retained run per cell; winners may differ between GPUs. Speedup is not absolute throughput.\n'
             'Each full-card plan uses 90% of its GPU memory; software environments and physical capacities differ.', fontsize=9)
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'full_card_speedup.{ext}', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'members/Hetailang/summaries/h100_overall_20261107')
    parser.add_argument('--plot', action='store_true')
    args = parser.parse_args()
    out = args.out.resolve()
    for raw in (ANCHOR, EXTRA, RETEST, H200):
        require(out != raw and raw not in out.parents, 'Keep derived outputs outside raw inputs')
    manifest, plans = comparison.catalog()
    for name, info in manifest['plans'].items():
        require(sha(H200 / name / 'plan.json') == info['sha256'], f'H200 reference changed: {name}')
    rows, trace_hash = load_rows(plans)
    h200 = enrich(rows, plans)
    groups, best, fp8, calibration = summarize(rows, plans, h200)
    valid = [r for r in rows if r['measurement_valid']]
    excluded = [r for r in rows if not r['measurement_valid']]
    require(len(valid) == 425 and len(excluded) == 20, 'Unexpected coverage')
    require(all(r['group_state'] == 'infeasible_memory_budget' for r in excluded), 'Unresolved failures remain')
    require(sum(r['request_count'] for r in valid) == 228258, 'Unexpected retained request total')
    sources = [ANCHOR / 'status.json', ANCHOR / 'plans/tierA.json', ANCHOR / 'tierA/run_log.json',
               EXTRA / 'reports/summary.json', RETEST / 'reports/summary.json', RETEST / 'retest.json',
               comparison.CATALOG / 'manifest.json', Path(__file__)]
    sources += [H200 / name / ('calibration.json' if name.startswith('calib_') else 'cells.json') for name in plans]
    summary = dict(created_utc=datetime.now(timezone.utc).isoformat(), reference_commit=manifest['commit'],
                   expected_cells=len(rows), valid_cells=len(valid), capacity_excluded_cells=len(excluded),
                   passed_groups=sum(g['state'] == 'passed' for g in groups), reference_groups=len(groups),
                   request_records=sum(r['request_count'] for r in valid), request_errors=sum(r['errors'] for r in valid),
                   trace_sha256=trace_hash, input_sha256={str(p): sha(p) for p in sources},
                   verification='Exact 445-cell matrix; pinned plans; same main trace; retained run-log validations and summaries agree. Prior raw-request audits are separate.',
                   primary_rate_criterion='Largest tested rate with unstable=false and primary SLO attainment >=95%; not an interpolated capacity estimate.',
                   caveats=['Each cell is one retained measurement; no confidence interval.',
                            'Zero request errors measures completion, not generated-answer accuracy.',
                            'At full GPU settings, physical memory budgets differ between H100 and H200.',
                            'AWQ FP8 changes the attention backend as well as KV precision.',
                            'Goodput uses independently calibrated per-GPU SLO thresholds.',
                            'Throughput winners do not imply latency or quality winners.'],
                   groups=groups, best_per_plan=best, fp8_pairs=fp8, calibration=calibration)
    out.mkdir(parents=True, exist_ok=True)
    for name, records in (('cells', rows), ('groups', groups), ('best_per_plan', best), ('fp8_pairs', fp8),
                          ('calibration_capacity', calibration)):
        write_csv(out / f'{name}.csv', records)
    (out / 'statistics.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    if args.plot:
        plot(best, out)
    print(json.dumps({k: v for k, v in summary.items() if k not in ('input_sha256', 'groups', 'best_per_plan', 'fp8_pairs', 'calibration')}, ensure_ascii=False, indent=2))
    print(f'Artifacts: {out}')


if __name__ == '__main__':
    main()
