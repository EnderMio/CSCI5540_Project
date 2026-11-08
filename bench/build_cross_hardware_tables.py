"""Normalize comparable Qwen3-8B-AWQ closed-loop results across available GPUs.

The output deliberately keeps source/run and resource mode on every row. It is
not a claim that full-card and emulated-memory runs are interchangeable.
"""
import argparse
import csv
import json
from pathlib import Path


FIELDS = [
    'hardware', 'model', 'precision', 'kv_cache', 'resource_mode', 'run',
    'method', 'k', 'concurrency', 'tokens_per_s', 'speedup_vs_ar', 'tpot_p50_ms', 'step_ms',
    'tokens_per_step', 'kv_usage_max', 'preemptions', 'errors', 'trace', 'source',
]


def number(value):
    if value in (None, '', 'None', '—'):
        return ''
    try:
        return float(value)
    except (ValueError, TypeError):
        return ''


def row(hardware, source, *, model='Qwen3-8B-AWQ', precision='AWQ', kv='auto',
        resource='full-card', run='', method='', k='', concurrency='',
        tps='', tpot='', step='', tau='', kvmax='', preempt='', errors='', trace=''):
    tau_n = number(tau)
    return dict(
        hardware=hardware, model=model, precision=precision, kv_cache=kv,
        resource_mode=resource, run=run, method=method,
        k='' if k in (None, '') else k,
        concurrency='' if concurrency in (None, '') else concurrency,
        tokens_per_s=number(tps), speedup_vs_ar='',
        tpot_p50_ms=number(tpot) * 1000 if number(tpot) != '' else '',
        step_ms=number(step), tokens_per_step=tau_n,
        kv_usage_max=number(kvmax), preemptions=number(preempt),
        errors=number(errors), trace=trace, source=source,
    )


def load_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument('--results', type=Path, default=None,
                    help='4060 results root; defaults to <root>/docker/4060/results')
    ap.add_argument('--out', type=Path, default=None,
                    help='output CSV; defaults to <root>/reports/cross_hardware/awq8b_microbench.csv')
    a = ap.parse_args()
    root = a.root
    refs = root / 'docs/cross_hardware_reference'
    results = a.results or root / 'docker/4060/results'
    out = a.out or root / 'reports/cross_hardware/awq8b_microbench.csv'
    rows = []

    # RTX 2080 Ti: full-card auto-KV run, including all measured methods/k values.
    p = refs / '2080ti/full_auto_success/full_auto_success_microbench_combined.csv'
    for x in load_csv(p):
        rows.append(row('RTX 2080 Ti', str(p.relative_to(root)), run=x.get('run'),
                        method=x.get('method'), k=x.get('k'), concurrency=x.get('concurrency'),
                        tps=x.get('tokens_per_s'), tpot=x.get('tpot_p50'), step=x.get('step_ms'),
                        tau=x.get('running_mean'), kvmax=x.get('kv_usage_max'),
                        preempt=x.get('preemptions'), errors=x.get('errors'), trace=x.get('trace')))

    # RTX 3090: the available common closed-loop anchor is repetition 3b.
    p = refs / '3090/summaries/main-rep3b_microbench.csv'
    for x in load_csv(p):
        rows.append(row('RTX 3090', str(p.relative_to(root)), run=x.get('run'),
                        method=x.get('method'), k=x.get('k'), concurrency=x.get('concurrency'),
                        tps=x.get('tokens_per_s'), tpot=x.get('tpot_p50'), step=x.get('step_ms'),
                        tau=x.get('running_mean'), kvmax=x.get('kv_usage_max'),
                        preempt=x.get('preemptions'), errors=x.get('errors'), trace=x.get('trace')))

    # H100: retain only the measured AWQ full-card group (not the BF16/model-size rows).
    p = refs / 'h100/cells.csv'
    for x in load_csv(p):
        if x.get('plan') != 'tierA_qwen3-8b-awq_full_auto' or x.get('kind') != 'conc':
            continue
        if x.get('measurement_valid', '').lower() != 'true':
            continue
        rows.append(row('H100', str(p.relative_to(root)), kv=x.get('kv_cache_dtype'),
                        resource='full-card', run=x.get('plan'), method=x.get('method'), k=x.get('k'),
                        concurrency=x.get('concurrency'), tps=x.get('tokens_per_s'),
                        tpot=x.get('tpot_p50'), step=x.get('step_ms'), tau=x.get('tokens_per_chunk'),
                        kvmax=x.get('kv_usage_max'), preempt=x.get('preemptions'), errors=x.get('errors'),
                        trace='traces/ic_main_n800'))

    # H200: exact same AWQ full-card plan family, sourced from its per-cell JSON.
    p = refs / 'h200/tierA_qwen3-8b-awq_full_auto/cells.json'
    data = json.loads(p.read_text())
    for server, entry in data.items():
        if server.endswith('_warmup'):
            continue
        method = server.split('_')[0]
        if method == 'ar':
            k = ''
        else:
            k = ''.join(c for c in server.split('_')[1] if c.isdigit())
        for concurrency, x in entry.get('cells', {}).items():
            rows.append(row('H200', str(p.relative_to(root)), kv='auto', resource='full-card',
                            run='tierA_qwen3-8b-awq_full_auto', method=method, k=k,
                            concurrency=concurrency, tps=x.get('tokens_per_s'),
                            tpot=x.get('tpot_p50'), step=x.get('step_ms'), tau=x.get('tokens_per_chunk'),
                            kvmax=x.get('kv_usage_max'), preempt=x.get('preemptions'), errors=x.get('errors'),
                            trace='traces/ic_main_n800'))

    # RTX 4060: merge auto-KV anchor and k extension result JSONs.
    for run_name in ('microbench_auto', 'microbench_auto_ksweep', 'microbench_fp8'):
        run_root = results / run_name
        if not (run_root / 'plan.json').exists():
            continue
        plan = json.loads((run_root / 'plan.json').read_text())
        defaults = plan.get('server_defaults', {})
        for server in plan.get('servers', []):
            cfg = {**defaults, **server}
            for concurrency in cfg.get('concurrency', []):
                p = run_root / cfg['name'] / f'conc{concurrency}' / 'summary.json'
                if not p.exists():
                    continue
                x = json.loads(p.read_text())
                rows.append(row('RTX 4060', str(p.relative_to(root)), kv=cfg.get('kv_cache_dtype', 'auto'),
                                resource='physical 8-GiB card (runtime/display reservation)', run=run_name,
                                method=cfg.get('method'), k=cfg.get('k'), concurrency=concurrency,
                                tps=x.get('tokens_per_s'), tpot=x.get('tpot_p50'), step=x.get('step_ms'),
                                tau=x.get('tokens_per_chunk'), kvmax=x.get('kv_usage_max'),
                                preempt=x.get('preemptions'), errors=x.get('errors'), trace='traces/ic_main_n800'))

    # Same-card, same-resource, same-KV and same-concurrency speedup isolates
    # method effect from the card's absolute throughput.
    ar = {}
    for x in rows:
        if x['method'] == 'ar' and x['tokens_per_s'] != '':
            key = (x['hardware'], x['resource_mode'], x['kv_cache'], x['concurrency'])
            ar[key] = x['tokens_per_s']
    for x in rows:
        key = (x['hardware'], x['resource_mode'], x['kv_cache'], x['concurrency'])
        base = ar.get(key)
        if base and x['tokens_per_s'] != '':
            x['speedup_vs_ar'] = x['tokens_per_s'] / base

    # Stable ordering makes diffs and downstream plots reproducible.
    rows.sort(key=lambda x: (x['hardware'], str(x['run']), x['method'], str(x['k']), str(x['concurrency'])))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    summary_fields = ['hardware', 'resource_mode', 'kv_cache', 'concurrency',
                      'ar_tokens_per_s', 'best_sd_method', 'best_sd_k',
                      'best_sd_tokens_per_s', 'best_sd_speedup_vs_ar',
                      'best_sd_tpot_p50_ms', 'best_sd_kv_usage_max',
                      'best_sd_preemptions', 'best_sd_errors']
    groups = {}
    for x in rows:
        key = (x['hardware'], x['resource_mode'], x['kv_cache'], x['concurrency'])
        groups.setdefault(key, []).append(x)
    summary = []
    for (hardware, resource, kv, concurrency), group in sorted(groups.items()):
        baseline = next((x for x in group if x['method'] == 'ar'), None)
        sd = [x for x in group if x['method'] != 'ar' and x['tokens_per_s'] != '' and x['errors'] in (0, 0.0)]
        best = max(sd, key=lambda x: x['tokens_per_s']) if sd else None
        summary.append(dict(
            hardware=hardware, resource_mode=resource, kv_cache=kv, concurrency=concurrency,
            ar_tokens_per_s='' if not baseline else baseline['tokens_per_s'],
            best_sd_method='' if not best else best['method'], best_sd_k='' if not best else best['k'],
            best_sd_tokens_per_s='' if not best else best['tokens_per_s'],
            best_sd_speedup_vs_ar='' if not best else best['speedup_vs_ar'],
            best_sd_tpot_p50_ms='' if not best else best['tpot_p50_ms'],
            best_sd_kv_usage_max='' if not best else best['kv_usage_max'],
            best_sd_preemptions='' if not best else best['preemptions'],
            best_sd_errors='' if not best else best['errors'],
        ))
    summary_path = out.with_name('awq8b_best_by_concurrency.csv')
    with summary_path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=summary_fields, lineterminator='\n')
        w.writeheader()
        w.writerows(summary)
    print(f'Wrote {len(rows)} normalized rows to {out}')
    print(f'Wrote {len(summary)} per-card concurrency summaries to {summary_path}')
    for hardware in ('RTX 2080 Ti', 'RTX 3090', 'H100', 'H200', 'RTX 4060'):
        print(f'{hardware}: {sum(r["hardware"] == hardware for r in rows)} rows')


if __name__ == '__main__':
    main()
