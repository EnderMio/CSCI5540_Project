#!/usr/bin/env python3
"""Retest the pinned H200 AWQ / 8 GiB plan on H100, in a separate output folder.

AR, N-gram GPU k=2 and Suffix k=8, each at B=1,4,16,64. The memory budget,
context length, CUDA graphs, scheduler and measurement windows stay unchanged.
Each start-only warm-up may get one automatic retry for the specific KV budget
startup error, after successful cleanup. All starts share the compilation cache.
Other startup errors, measured-cell failures and interruptions are not retried.
--prepare-only and --list do not use a GPU. Submit the printed command to ACP.
"""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import tempfile
import uuid

import run_comparison_experiments as comparison

PLAN = 'tierA_qwen3-8b-awq_m8_auto'
ROOT = comparison.ROOT
read, save = comparison.read, comparison.save


def now():
    return datetime.now(timezone.utc).isoformat()


def retry_candidates(out, plan):
    """Retry only known KV failures in warm-ups; any other failure vetoes retry."""
    status_path = out / 'status.json'
    log_path = out / 'runs' / PLAN / 'run_log.json'
    if not status_path.exists() or not log_path.exists():
        return []
    status = read(status_path)
    state = status.get('groups', {}).get(PLAN, {})
    summary = state.get('summary', {})
    if (status.get('state') != 'incomplete' or not status.get('finished')
            or state.get('state') != 'incomplete' or state.get('cold_servers')
            or state.get('returncode') != 1 or summary.get('failed_cells')
            or summary.get('blocked') not in (None, 'baseline_or_cell_failed')):
        return []
    entries = read(log_path)
    specs = {s['name']: s for s in plan['servers']}
    if len(entries) != len(specs) or {e['name'] for e in entries} != set(specs):
        return []
    candidates = []
    for entry in entries:
        if entry.get('skipped') == 'baseline_or_cell_failed':
            continue
        if comparison.valid_entry(entry, specs[entry['name']]):
            continue
        failure = entry.get('failure') or {}
        detail = failure.get('detail', '')
        if (not entry['name'].endswith('_warmup') or entry.get('healthy')
                or not entry.get('cleanup_ok') or entry.get('cells')
                or entry.get('error') or entry.get('interrupted')
                or failure.get('kind') != 'startup_failed'
                or 'KV cache is needed' not in detail
                or 'larger than the available KV cache memory' not in detail):
            return []
        candidates.append(entry['name'])
    return candidates


def execute(args, manifest, plan, record):
    """Use the existing runner's fingerprints, archiving, JIT checks and cleanup."""
    record_path = args.out / 'retest.json'
    try:
        while True:
            record.update(state='running', updated_utc=now())
            save(record_path, record)
            code = comparison.execute(args, manifest, {PLAN: plan})
            status = read(args.out / 'status.json')
            record['rounds'].append(dict(attempt=status['attempt'], returncode=code,
                                         state=status['state'], finished_utc=now()))
            if args.prepare_only:
                record['state'] = 'prepared'
                return code
            if code == 0:
                record['state'] = status['state']
                return code
            candidates = retry_candidates(args.out, plan)
            used = {name for retry in record['retries'] for name in retry['services']}
            if not candidates or used.intersection(candidates):
                record.update(state=status['state'], retry_decision=(
                    'retry_limit_reached' if candidates else 'failure_not_eligible'))
                return code
            record['retries'].append(dict(services=candidates, from_attempt=status['attempt'],
                                          reason='warmup_kv_budget_startup_failure', time_utc=now()))
            save(record_path, record)
            print('Keeping the same cache and 8 GiB settings; retrying warm-up once: '
                  + ', '.join(candidates), flush=True)
            # prepare_resume archives failed starts, and keeps completed measured services.
            # The automatic retry budget persists across explicit --resume invocations.
            args.resume = True
    except BaseException as exc:
        record.update(state='interrupted' if isinstance(exc, (KeyboardInterrupt, SystemExit)) else 'failed',
                      error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        record['updated_utc'] = now()
        save(record_path, record)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, help='new dedicated result directory (never the full comparison directory)')
    parser.add_argument('--models', type=Path, default=ROOT / 'work/h100/models')
    parser.add_argument('--data', type=Path, default=ROOT / 'work/h100/data/instructcoder/valid.json')
    parser.add_argument('--cache-root', type=Path,
                        default=Path(tempfile.gettempdir()) / f'csci5540-h100-runtime-{os.getuid()}',
                        help='reuse the comparison cache on this ACP worker; never cleared by this script')
    parser.add_argument('--port', type=int, default=8010)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--list', action='store_true')
    args = parser.parse_args(argv)
    manifest, plans = comparison.catalog()
    plan = plans[PLAN]
    if args.list:
        print(f'{PLAN}: {len(comparison.expected_cells(plan))} cells; {plan["server_defaults"]}')
        for server in plan['servers']:
            if server.get('concurrency'):
                print(f'  {server["name"]}: B={server["concurrency"]}')
        return 0
    if args.resume and args.out is None:
        parser.error('--resume requires --out')
    if not 1 <= args.port <= 65535:
        parser.error('--port must be between 1 and 65535')
    args.out = (args.out or ROOT / 'results/h100' / (
        'awq_m8_retest_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:6])).resolve()
    args.models, args.data, args.cache_root = args.models.resolve(), args.data.resolve(), args.cache_root.resolve()
    args.rerun_server = []
    record_path = args.out / 'retest.json'
    sources = [Path(__file__).resolve(), Path(__file__).with_name('run_h100_awq_m8.sh').resolve()]
    source_hashes = {p.name: comparison.sha256(p) for p in sources}
    if args.resume:
        if not record_path.is_file() or not (args.out / 'inputs.json').is_file():
            parser.error('--resume requires a directory initialized by this AWQ m8 script')
        # Reject a full comparison directory before modifying any of its artifacts.
        if read(args.out / 'inputs.json').get('plans') != [PLAN]:
            parser.error('This script resumes only its dedicated single-plan results')
    elif args.out.exists():
        parser.error('Existing results are preserved; use a new --out or --resume')
    args.out.mkdir(parents=True, exist_ok=True)
    with comparison.lifecycle.file_lock(args.out / '.experiment.lock'):
        if args.resume:
            record = read(record_path)
            comparison.common.check_resume(record['source_sha256'], source_hashes)
            for name, digest in source_hashes.items():
                if comparison.sha256(args.out / 'retest_source' / name) != digest:
                    raise RuntimeError(f'Frozen retest source changed: {name}')
            cached = record.get('runtime_cache_root')
            if cached is not None and cached != str(args.cache_root):
                parser.error('Resume must use the same --cache-root as the first GPU attempt')
        else:
            record = dict(plan=PLAN, created_utc=now(), source_sha256=source_hashes,
                          runtime_cache_root=None, rounds=[], retries=[])
            (args.out / 'retest_source').mkdir()
            for source in sources:
                shutil.copy2(source, args.out / 'retest_source' / source.name)
        if not args.prepare_only:
            record['runtime_cache_root'] = str(args.cache_root)
        save(record_path, record)
        comparison.runtime.environment(args.cache_root)
        print(f'Results: {args.out}\nCompilation cache: {args.cache_root}', flush=True)
        return execute(args, manifest, plan, record)


if __name__ == '__main__':
    with comparison.lifecycle.shutdown_signals():
        raise SystemExit(main())
