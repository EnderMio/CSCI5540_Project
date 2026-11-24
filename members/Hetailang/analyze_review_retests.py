#!/usr/bin/env python3
"""Publish compact measurements and output-agreement checks from controlled H100 retests.

Only completed, cleaned-up servers with unique successful requests are valid.
Throughput ratios pair the same target, batch, repetition, execution mode and trace.
Output agreement is a numerical consistency diagnostic, not task accuracy.
"""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'bench'))
import agreement
import run_cells


def read(path):
    return json.loads(Path(path).read_text())


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def collect(root):
    plan = read(root / 'plan.json')
    specs = {s['name']: {**plan['server_defaults'], **s} for s in plan['servers']}
    entries = read(root / 'runs/run_log.json') if (root / 'runs/run_log.json').exists() else []
    trace_hash = hashlib.sha256((root / 'trace/requests.jsonl').read_bytes()).hexdigest()
    cells, texts, per_request = [], {}, {}
    for entry in entries:
        name = entry['name']
        cfg = specs[name]
        log_path = root / 'runs' / name / 'server.log'
        server_log = log_path.read_text(errors='replace') if log_path.exists() else ''
        model_runner = ('V1' if 'using the V1 model runner' in server_log or '[gpu_model_runner.py:' in server_log
                        else 'V2' if '[model_runner.py:' in server_log else 'unknown')
        for c in entry.get('cells', []):
            batch = c['concurrency']
            folder = root / 'runs' / name / f'conc{batch}'
            if not (folder / 'summary.json').exists() or not (folder / 'requests.jsonl').exists():
                continue
            summary = read(folder / 'summary.json')
            records = [json.loads(l) for l in (folder / 'requests.jsonl').read_text().splitlines()]
            unique = len({r['id'] for r in records})
            errors = sum(bool(r.get('error')) or not r.get('text', '').strip()
                         or r.get('finish_reason') not in ('stop', 'length') for r in records)
            row = dict(run=root.name, server=name, target=cfg['target'], method=cfg['method'], k=cfg.get('k', 0),
                       dtype=cfg.get('dtype', 'auto'),
                       model_runner=model_runner,
                       B=batch, repeat=int(name.rsplit('_r', 1)[1]),
                       execution='eager' if '--enforce-eager' in cfg.get('extra_args', []) else 'compiled',
                       suffix_cache=cfg.get('spec_extra', {}).get('suffix_decoding_max_cached_requests'),
                       requests=len(records), unique_ids=unique, duplicate_ids=len(records)-unique, errors=errors,
                       output_cap_hits=sum(r.get('completion_tokens') == plan['max_tokens'] for r in records),
                       finish_length=sum(r.get('finish_reason') == 'length' for r in records),
                       trace_assignment=summary.get('trace_assignment', 'worker_stride'),
                       valid=bool(run_cells.passed(entry) and not errors and len(records) == unique
                                  and summary.get('trace_cycle') is False and not summary.get('trace_exhausted_workers')),
                       trace_sha256=trace_hash,
                       kv_cache_tokens=entry.get('capacity', {}).get('kv_cache_tokens'),
                       model_weights_gib=entry.get('capacity', {}).get('model_weights_gib'),
                       available_kv_gib=entry.get('capacity', {}).get('available_kv_gib'),
                       gpu_mem_after_mib=(entry.get('gpu_mem_after') or [None])[0],
                       baseline='', speedup=None)
            row.update({key: summary.get(key) for key in ('tokens_per_s', 'tau_obs', 'sd_mean_accept_len',
                                                        'running_mean', 'preemptions', 'kv_usage_max', 'trace_exhausted_workers')})
            cells.append(row)
            texts[(root.name, name, batch)] = {r['id']: r['text'] for r in records if not r.get('error')}
            stats = {}
            for record in records:
                previous = steps = 0
                for _, count, _ in record['chunks']:
                    if count is not None:
                        steps += count > previous
                        previous = count
                stats[record['id']] = dict(tokens=record['completion_tokens'], steps=steps,
                                           cap_hit=record['completion_tokens'] == plan['max_tokens'])
            per_request[(root.name, name, batch)] = stats
    return cells, texts, per_request


def matched_dtype_prompts(cells, per_request):
    """Same-prompt diagnostic across a complete quantization x dtype matrix.

    Count positive streamed token increments over whole requests, including
    warmup/drain. This is not the engine acceptance metric or timed throughput.
    """
    groups = defaultdict(list)
    expected = {(target, dtype) for target in ('qwen3-8b', 'qwen3-8b-awq')
                for dtype in ('float16', 'bfloat16')}
    for row in cells:
        if row['valid'] and row['method'] == 'dflash' and (row['target'], row['dtype']) in expected:
            key = tuple(row[k] for k in ('trace_sha256', 'trace_assignment', 'k', 'B', 'repeat', 'execution'))
            groups[key].append(row)
    result = []
    for rows in groups.values():
        if len(rows) != 4 or {(r['target'], r['dtype']) for r in rows} != expected:
            continue
        stats = [per_request[(r['run'], r['server'], r['B'])] for r in rows]
        common = set.intersection(*(set(s) for s in stats))
        if not common:
            continue
        for row, requests in zip(rows, stats):
            tokens = sum(requests[i]['tokens'] for i in common)
            steps = sum(requests[i]['steps'] for i in common)
            result.append(dict(run=row['run'], server=row['server'], target=row['target'], dtype=row['dtype'],
                               B=row['B'], k=row['k'], repeat=row['repeat'], shared_prompts=len(common),
                               shared_ids_sha256=hashlib.sha256(json.dumps(sorted(common)).encode()).hexdigest(),
                               output_tokens=tokens, positive_stream_chunks=steps,
                               tokens_per_positive_chunk=tokens / steps if steps else None,
                               median_output_tokens=statistics.median(requests[i]['tokens'] for i in common),
                               output_cap_hits=sum(requests[i]['cap_hit'] for i in common)))
    return result


def group_key(row):
    return tuple(row[k] for k in ('run', 'target', 'dtype', 'B', 'repeat', 'execution', 'trace_sha256', 'trace_assignment'))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('runs', nargs='+', type=Path)
    ap.add_argument('--out', required=True, type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cells, outputs, request_stats = [], {}, {}
    for root in a.runs:
        rows, texts, stats = collect(root.resolve())
        cells.extend(rows)
        outputs.update(texts)
        request_stats.update(stats)
    baselines = {group_key(r): r for r in cells if r['method'] == 'ar' and r['valid']}
    consistency = []
    for r in cells:
        ref = baselines.get(group_key(r))
        if ref and r['valid']:
            r['baseline'] = ref['server']
            r['speedup'] = r['tokens_per_s'] / ref['tokens_per_s']
        if ref and r['method'] != 'ar' and r['valid']:
            check = agreement.compare(outputs[(r['run'], r['server'], r['B'])],
                                      outputs[(ref['run'], ref['server'], ref['B'])])
            if check:
                consistency.append(dict(run=r['run'], target=r['target'], B=r['B'], server=r['server'],
                                        reference=ref['server'], comparison='method_vs_paired_ar', **check))
    ars = [r for r in cells if r['method'] == 'ar' and r['valid']]
    for left, right in combinations(ars, 2):
        if all(left[k] == right[k] for k in ('run', 'target', 'dtype', 'B', 'execution', 'trace_sha256', 'trace_assignment')):
            check = agreement.compare(outputs[(left['run'], left['server'], left['B'])],
                                      outputs[(right['run'], right['server'], right['B'])])
            if check:
                consistency.append(dict(run=left['run'], target=left['target'], B=left['B'], server=left['server'],
                                        reference=right['server'], comparison='ar_vs_ar_repetition', **check))
    groups = defaultdict(list)
    keys = ('run', 'target', 'dtype', 'method', 'k', 'B', 'execution', 'suffix_cache')
    for r in cells:
        if r['valid']:
            groups[tuple(r[k] for k in keys)].append(r)
    aggregates = []
    for key, rows in groups.items():
        result = dict(zip(keys, key), repeats=len(rows))
        for metric in ('tokens_per_s', 'speedup', 'tau_obs', 'sd_mean_accept_len'):
            values = [r[metric] for r in rows if r[metric] is not None]
            if values:
                result.update({metric + '_mean': statistics.mean(values), metric + '_min': min(values),
                               metric + '_max': max(values),
                               metric + '_sd': statistics.stdev(values) if len(values) > 1 else None})
        aggregates.append(result)
    write_csv(a.out / 'cells.csv', cells)
    write_csv(a.out / 'aggregates.csv', aggregates)
    write_csv(a.out / 'agreement.csv', consistency)
    dtype_prompts = matched_dtype_prompts(cells, request_stats)
    if dtype_prompts:
        write_csv(a.out / 'dtype_common_prompts.csv', dtype_prompts)
    else:
        (a.out / 'dtype_common_prompts.csv').unlink(missing_ok=True)
    phases = [dict(run=r.name, **read(r / 'runs/summary.json'))
              for r in a.runs if (r / 'runs/summary.json').exists()]
    expected = sum(len(s.get('concurrency', [])) for root in a.runs for s in read(root / 'plan.json')['servers'])
    result = dict(generated_at_utc=datetime.now(timezone.utc).isoformat(),
                  runs=[str(r.resolve()) for r in a.runs], planned_cells=expected,
                  all_phases_complete=len(phases) == len(a.runs) and all(p['complete'] for p in phases),
                  cells=len(cells), valid=sum(r['valid'] for r in cells),
                  requests=sum(r['requests'] for r in cells), errors=sum(r['errors'] for r in cells),
                  duplicate_ids=sum(r['duplicate_ids'] for r in cells),
                  exhausted_cells=sum(bool(r['trace_exhausted_workers']) for r in cells),
                  phases=phases,
                  caveats=['Agreement measures identical text, not task accuracy.',
                           'Different request scheduling across methods can alter floating-point greedy outputs.',
                           'Default vLLM uses V1 for Suffix and V2 for AR/DFlash; AR ratios include this implementation difference.',
                           'Eager diagnostics have no compiled-AR speedup comparison.',
                           'Only named targets, k, batches and memory settings are covered.'])
    (a.out / 'validation.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
