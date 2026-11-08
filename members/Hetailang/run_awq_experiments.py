#!/usr/bin/env python3
"""Run a standalone H100 AWQ experiment inside an ACP GPU job.

Default: Tier A, 14 configurations x 5 concurrency levels, 60 seconds per cell
(first 10 seconds excluded), max output 1024 tokens. Each measured service has
a separate start-only warm-up. Use --stage smoke for SIX short checks only.
Neither mode automatically starts another stage. Models/data must be staged.

--prepare-only builds traces/plans without checking or using a GPU. Then run
the same command with --resume and without --prepare-only on the GPU worker.
--resume validates inputs, source and runtime; completed services are reused.
All logs, source snapshots and reports are written beneath --out.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import tempfile
import uuid

import run_lifecycle_smoke as runtime

ROOT = runtime.ROOT
lifecycle = runtime.lifecycle
PLANS = ROOT / 'members/Hetailang/plans'
TEMPLATES = {'smoke': PLANS / 'smoke_qwen3-8b-awq.json',
             'tierA': PLANS / 'tierA_qwen3-8b-awq_full_auto.json'}
MODEL_NAMES = ('Qwen--Qwen3-8B-AWQ', 'Qwen--Qwen3-0.6B', 'AngelSlim--Qwen3-8B_eagle3',
               'z-lab--Qwen3-8B-DFlash-b16')


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def require_complete(summary, expected):
    if not summary.get('complete') or summary.get('passed') != expected or summary.get('servers') != expected:
        raise RuntimeError(f'Incomplete stage: {summary}')


def validate_plans(smoke, tier):
    assert {(s['method'], s.get('k')) for s in smoke['servers']} == {
        ('ar', None), ('eagle3', 2), ('ngram_gpu', 2), ('draft', 2), ('dflash', 8), ('suffix', 8)}
    assert len(smoke['servers']) == 6
    assert smoke['limit'] == 16 and smoke['max_tokens'] == 256
    assert len(tier['servers']) == 28
    pairs = []
    for warm, measured in zip(tier['servers'][::2], tier['servers'][1::2]):
        assert warm['name'] == measured['name'] + '_warmup'
        assert {k: v for k, v in warm.items() if k != 'name'} == {
            k: v for k, v in measured.items() if k not in ('name', 'concurrency')}
        assert measured['concurrency'] == [1, 4, 16, 64, 256]
        pairs.append((measured['method'], measured.get('k')))
    expected = {('ar', None)} | {(m, k) for m in ('eagle3', 'ngram_gpu', 'draft') for k in (2, 4, 8)}
    expected |= {(m, k) for m in ('dflash', 'suffix') for k in (8, 16)}
    assert len(pairs) == len(set(pairs)) == 14 and set(pairs) == expected
    assert tier['max_tokens'] == 1024 and tier['bench_s'] == 60 and tier['bench_warmup_s'] == 10
    assert tier['server_defaults']['gpu_util'] == 0.9


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def inputs(stage, models, data):
    paths = [*sorted((ROOT / 'bench').glob('*.py')), Path(__file__), Path(runtime.__file__), *TEMPLATES.values()]
    return dict(stage=stage, models=str(models), data=str(data), data_sha256=sha256(data),
                model_revisions_sha256=sha256(models / 'REVISIONS.txt'),
                model_config_sha256={name: sha256(models / name / 'config.json') for name in MODEL_NAMES},
                source_sha256={str(p.relative_to(ROOT)): sha256(p) for p in paths})


def check_resume(recorded, current):
    differences = sorted(k for k in set(recorded) | set(current) if recorded.get(k) != current.get(k))
    if differences:
        raise RuntimeError(f'Resume inputs changed ({", ".join(differences)}); use a new --out.')


def repeat_incomplete_warmups(folder, attempt):
    """An interrupted measured service must get a fresh warm-up, even after cache loss."""
    path = folder / 'run_log.json'
    if not path.exists():
        return
    entries = read(path)
    completed = {e['name'] for e in entries if e.get('healthy') and e.get('cleanup_ok')
                 and not e.get('interrupted') and not e.get('error')
                 and all(c['returncode'] == 0 and c.get('validation', {}).get('ok') for c in e.get('cells', []))}
    save(attempt / 'prior_run_log.json', entries)
    save(path, [e for e in entries if not e['name'].endswith('_warmup')
                or e['name'].removesuffix('_warmup') in completed])


def export_cells(out):
    """Small export with explicit validity; incomplete jobs never masquerade as passes."""
    records = []
    folder = out / 'tierA'
    if not (folder / 'run_log.json').exists():
        return records
    plan = read(out / 'plans/tierA.json')
    configs = {s['name']: {**plan['server_defaults'], **s} for s in plan['servers']}
    for entry in read(folder / 'run_log.json'):
        cfg = configs[entry['name']]
        for cell in entry.get('cells', []):
            if 'concurrency' not in cell:
                continue
            path = folder / entry['name'] / f"conc{cell['concurrency']}" / 'summary.json'
            if not path.exists():
                continue
            s = read(path)
            records.append({**s, 'server': entry['name'], 'method': cfg['method'], 'k': cfg.get('k'),
                            'concurrency': cell['concurrency'], 'gpu_util': cfg['gpu_util'],
                            'kv_cache_dtype': cfg['kv_cache_dtype'],
                            'kv_cache_tokens': entry.get('capacity', {}).get('kv_cache_tokens'),
                            'valid': cell.get('validation', {}).get('ok', False) and cell['returncode'] == 0,
                            'request_count': cell.get('validation', {}).get('n'),
                            'cleanup_ok': entry.get('cleanup_ok', False)})
    baseline = {r['concurrency']: r for r in records if r['method'] == 'ar' and r['valid']}
    for r in records:
        ar = baseline.get(r['concurrency'])
        r['tokens_per_s_vs_ar'] = r['tokens_per_s'] / ar['tokens_per_s'] if ar and ar['tokens_per_s'] else None
        r['measurement_caveat'] = ('KV pressure/preemptions; not pure execution cost'
                                   if (r.get('preemptions') or 0) > 0 else '')
    return records


def gpu_preflight(out):
    runtime.preflight(out)
    import torch
    if torch.cuda.device_count() != 1 or 'H100' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Allocate exactly one H100 GPU for this plan.')
    if torch.cuda.get_device_properties(0).total_memory < 75 * 1024 ** 3:
        raise RuntimeError('This plan requires a full H100 with at least 75 GiB of visible memory.')


def execute(args):
    out, models, data = args.out, args.models, args.data
    templates = {name: read(path) for name, path in TEMPLATES.items()}
    validate_plans(templates['smoke'], templates['tierA'])
    identity = inputs(args.stage, models, data)
    attempt = out / 'attempts' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:6])
    attempt.mkdir(parents=True)
    if args.resume:
        check_resume(read(out / 'inputs.json'), identity)
        for rel, expected in read(out / 'source_sha256.json').items():
            if sha256(out / 'source' / rel) != expected:
                raise RuntimeError(f'Frozen source was modified: {rel}')
        if (out / 'status.json').exists():
            shutil.copy2(out / 'status.json', attempt / 'prior_status.json')
    else:
        (out / 'plans').mkdir()
        (out / 'source').mkdir()
        shutil.copytree(ROOT / 'bench', out / 'source/bench', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        for path in [Path(__file__), Path(runtime.__file__), *TEMPLATES.values()]:
            shutil.copy2(path, out / 'source' / path.name)
        shutil.copy2(models / 'REVISIONS.txt', out / 'model_revisions.txt')
        shutil.copy2(ROOT / 'members/Hetailang/requirements-lock.txt', out / 'requirements-lock.txt')
        save(out / 'source_sha256.json', {str(p.relative_to(out / 'source')): sha256(p)
                                         for p in sorted((out / 'source').rglob('*')) if p.is_file()})
        save(out / 'inputs.json', identity)
    bench, trace = out / 'source/bench', out / 'trace'
    stage = args.stage
    status = dict(run_id=out.name, attempt=attempt.name, started_utc=datetime.now(timezone.utc).isoformat(),
                  pid=os.getpid(), state='running', stage='prepare', requested_stage=stage, complete=False,
                  expected_cells=70 if stage == 'tierA' else 6, stages={},
                  raw_result_directory=str(out), commands=[])

    def run(command, log):
        status['commands'].append(command)
        save(out / 'status.json', status)
        code = lifecycle.run_foreground(command, cwd=ROOT, log_path=attempt / log)
        if code:
            raise RuntimeError(f'{attempt / log}: command exited {code}')

    try:
        save(out / 'status.json', status)
        trace_identity = out / 'trace_sha256.json'
        if args.resume and trace_identity.exists():
            check_resume(read(trace_identity), {p.name: sha256(p) for p in trace.iterdir() if p.is_file()})
        else:
            run([sys.executable, str(bench / 'workload.py'), '--dataset', 'instructcoder', '--data', str(data),
                 '--tokenizer', str(models / 'Qwen--Qwen3-8B-AWQ'), '--seed', '5540',
                 '--part', 'main' if stage == 'tierA' else 'all', '--n', '800' if stage == 'tierA' else '64',
                 '--out', str(trace)], 'trace_build.log')
            save(trace_identity, {p.name: sha256(p) for p in trace.iterdir() if p.is_file()})
        assert read(trace / 'meta.json')['n'] == (800 if stage == 'tierA' else 64)
        plan = templates[stage]
        plan['trace'] = str(trace)
        plan_path = out / 'plans' / f'{stage}.json'
        if args.resume and plan_path.exists():
            check_resume(read(plan_path), plan)
        save(plan_path, plan)
        if args.prepare_only:
            status.update(state='prepared', stage='prepared')
            return 0
        status['stage'] = 'preflight'
        run([sys.executable, str(Path(__file__).resolve()), '--preflight-only', '--out', str(attempt),
             '--cache-root', str(args.cache_root)], 'preflight.log')
        environment = read(attempt / 'environment.json')
        if (out / 'environment.json').exists():
            previous = read(out / 'environment.json')
            keys = ('gpu', 'packages', 'torch_cuda', 'executable')
            check_resume({k: previous[k] for k in keys}, {k: environment[k] for k in keys})
        else:
            shutil.copy2(attempt / 'environment.json', out / 'environment.json')
        status['stage'] = stage
        if args.resume and stage == 'tierA':
            repeat_incomplete_warmups(out / stage, attempt)
        command = [sys.executable, str(bench / 'run_cells.py'), '--plan', str(plan_path),
                   '--models', str(models), '--out', str(out / stage), '--port', str(args.port),
                   '--strict', '--fail-fast', '--max-idle-mib', '1024', '--heartbeat', '20']
        if args.resume:
            command.append('--resume')
        run(command, f'{stage}.log')
        summary = read(out / stage / 'summary.json')
        status['stages'][stage] = summary
        require_complete(summary, 28 if stage == 'tierA' else 6)
        status['stage'] = 'report'
        if stage == 'tierA':
            records = export_cells(out)
            if len(records) != 70 or not all(r['valid'] and r['cleanup_ok'] for r in records):
                raise RuntimeError('Expected 70 valid cells with successful cleanup.')
            run([sys.executable, str(bench / 'speedup.py'), str(out / 'tierA'), '--ref', 'ar_full',
                 '--out', str(out / 'speedup.txt')], 'speedup.log')
            run([sys.executable, str(bench / 'agreement.py'), str(out / 'tierA'), '--ref', 'ar_full',
                 '--out', str(out / 'agreement.txt')], 'agreement.log')
        with lifecycle.gpu_lock():
            status['gpu_memory_after_mib'] = lifecycle.wait_gpu_idle(256, timeout=30)
            with socket.socket() as sock:
                sock.settimeout(2)
                status['port_closed'] = sock.connect_ex(('127.0.0.1', args.port)) != 0
                if not status['port_closed']:
                    raise RuntimeError('Benchmark port remains open.')
        status.update(state='complete', complete=True, stage='done')
    except BaseException as exc:
        status.update(state='interrupted' if isinstance(exc, (SystemExit, KeyboardInterrupt)) else 'failed',
                      error=f'{type(exc).__name__}: {exc}', complete=False)
        raise
    finally:
        status['finished_utc'] = datetime.now(timezone.utc).isoformat()
        path = out / stage / 'summary.json'
        if path.exists():
            status['stages'][stage] = read(path)
        save(out / 'status.json', status)
        save(attempt / 'status.json', status)
        records = export_cells(out)
        report = dict(status, completed_cells=len(records), cells=records, inputs=identity,
                      notes=['One repetition; no confidence intervals.',
                             'Tier A throughput uses seconds 10 through 60; in-flight requests finish afterward.',
                             'Check preemptions and KV usage before interpreting step-time decomposition.',
                             'Exact text agreement is diagnostic, not a correctness score.'])
        for name in ('environment.json', 'source_sha256.json'):
            if (out / name).exists():
                report[name.removesuffix('.json')] = read(out / name)
        if (trace / 'meta.json').exists():
            report['trace'] = read(trace / 'meta.json')
        if (out / 'plans' / f'{stage}.json').exists():
            report['plan'] = read(out / 'plans' / f'{stage}.json')
        report['model_revisions'] = (out / 'model_revisions.txt').read_text()
        destination = out / 'reports'
        destination.mkdir(exist_ok=True)
        save(destination / 'summary.json', report)
        save(attempt / 'summary.json', report)
        if records:
            columns = list(dict.fromkeys(k for row in records for k in row))
            with (destination / 'cells.csv').open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                writer.writerows(records)
        for name in ('speedup', 'agreement'):
            if (out / f'{name}.txt').exists():
                shutil.copy2(out / f'{name}.txt', destination / f'{name}.txt')
        print(json.dumps({k: v for k, v in status.items() if k != 'commands'}), flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, help='persistent result directory (default: unique results/h100 path)')
    parser.add_argument('--stage', choices=('tierA', 'smoke'), default='tierA')
    parser.add_argument('--models', type=Path, default=ROOT / 'work/h100/models')
    parser.add_argument('--data', type=Path, default=ROOT / 'work/h100/data/instructcoder/valid.json')
    parser.add_argument('--port', type=int, default=8010)
    parser.add_argument('--cache-root', type=Path,
                        default=Path(tempfile.gettempdir()) / f'csci5540-h100-runtime-{os.getuid()}')
    parser.add_argument('--resume', action='store_true', help='reuse matching completed services in --out')
    parser.add_argument('--prepare-only', action='store_true', help='build and validate inputs without GPU execution')
    parser.add_argument('--preflight-only', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.resume and args.out is None:
        parser.error('--resume requires an explicit --out')
    args.out = (args.out or ROOT / 'results/h100' / (args.stage + '_' +
                datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:6])).resolve()
    args.models, args.data, args.cache_root = args.models.resolve(), args.data.resolve(), args.cache_root.resolve()
    runtime.environment(args.cache_root)
    if args.preflight_only:
        gpu_preflight(args.out)
        return 0
    for path in [args.data, args.models / 'REVISIONS.txt', *(args.models / n / 'config.json' for n in MODEL_NAMES)]:
        if not path.is_file():
            parser.error(f'Missing staged input: {path}')
    if args.out.exists() and not args.resume:
        parser.error('Use a new --out or explicitly --resume; existing results are preserved.')
    if args.resume and not (args.out / 'inputs.json').is_file():
        parser.error('--resume requires an initialized result directory containing inputs.json')
    args.out.mkdir(parents=True, exist_ok=True)
    print(f'Results: {args.out}', flush=True)
    with lifecycle.file_lock(args.out / '.experiment.lock'):
        return execute(args)


if __name__ == '__main__':
    with lifecycle.shutdown_signals():
        raise SystemExit(main())
