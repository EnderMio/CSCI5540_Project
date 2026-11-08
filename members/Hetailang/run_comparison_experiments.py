#!/usr/bin/env python3
"""Run H100 counterparts of the pinned, committed H200 experiment groups.

Default --group extra excludes the already measured AWQ full/auto anchor.
--list prints the matrix; --prepare-only checks assets and builds traces without
GPU execution. Use --resume with the same --out and selection to continue.
No downloads or ACP submission. Raw results are never deleted or overwritten.
"""
import argparse
import copy
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import tempfile
import uuid

import download_assets as assets
import run_awq_experiments as common

ROOT = common.ROOT
runtime, lifecycle = common.runtime, common.lifecycle
read, save, sha256 = common.read, common.save, common.sha256
CATALOG = ROOT / 'members/Hetailang/plans/h200_comparison'
ANCHOR = 'tierA_qwen3-8b-awq_full_auto'
TRACE_SPECS = {'ic_main_n800': ('main', 800), 'ic_calib_n2400': ('calib', 2400)}
DATA_SHA256 = '22e82c0fd4188083f287412d0f7f9f9f8f50919d04f9af9f4f3c439f6c55447b'
JIT_MARKERS = ('flashinfer.jit', 'Compiling', 'Starting torch.compile', 'Autotuning')


def catalog():
    manifest = read(CATALOG / 'manifest.json')
    plans = {}
    for name, record in manifest['plans'].items():
        path = CATALOG / f'{name}.json'
        if sha256(path) != record['sha256']:
            raise RuntimeError(f'Pinned H200 plan changed: {path}')
        plan = read(path)
        if len(expected_cells(plan)) != record['cells']:
            raise RuntimeError(f'Unexpected reference cell count: {name}')
        plans[name] = plan
    return manifest, plans


def expected_cells(plan):
    return [(s['name'], kind, value) for s in plan['servers']
            for kind, field in [('conc', 'concurrency'), ('rate', 'rates')] for value in s.get(field, [])]


def select(plans, group, names=None):
    if names:
        unknown = set(names) - plans.keys()
        if unknown:
            raise ValueError(f'Unknown plans: {sorted(unknown)}')
        chosen = set(names)
    else:
        chosen = {n for n in plans if group == 'all' or
                  (group == 'extra' and n != ANCHOR) or
                  (group == 'full' and n.endswith('_full_auto') and n != ANCHOR) or
                  (group == 'fp8' and n.endswith('_full_fp8')) or
                  (group == 'memory' and any(x in n for x in ('_m8_', '_m22_', '_m80_'))) or
                  (group == 'calib' and n.startswith('calib_'))}
    # Complete 8B plans first; calibration and capacity-constrained 32B follow.
    order = lambda n: (n.startswith('calib_'), 'qwen3-32b' in n, '_full_' not in n, n)
    return {n: plans[n] for n in sorted(chosen, key=order)}


def required_repos(plans):
    import server
    repos = {'Qwen/Qwen3-8B-AWQ'}  # The common trace tokenizer, including 32B runs.
    for plan in plans.values():
        for s in plan['servers']:
            cfg = {**plan['server_defaults'], **s}
            target = server.TARGETS[cfg['target']]
            repos.add(target['path'].replace('--', '/', 1))
            if cfg['method'] in ('eagle3', 'dflash'):
                repos.add(target[cfg['method']].replace('--', '/', 1))
            elif cfg['method'] == 'draft':
                repos.add('Qwen/Qwen3-0.6B')
    return sorted(repos)


def input_identity(plans, models, data):
    """Validate revisions and shard presence before spending a GPU allocation."""
    if sha256(data) != DATA_SHA256:
        raise RuntimeError('InstructCoder data does not match the pinned H200 dataset')
    listed = dict(line.split() for line in (models / 'REVISIONS.txt').read_text().splitlines() if line.strip())
    pins = assets.AWQ_MODELS | assets.EXTRA_MODELS
    fingerprints = {}
    for repo in required_repos(plans):
        if listed.get(repo) != pins[repo]:
            raise RuntimeError(f'Missing/wrong model revision: {repo}; run download_assets.py --scope all')
        folder = models / repo.replace('/', '--')
        config = folder / 'config.json'
        index = folder / 'model.safetensors.index.json'
        if not index.exists():
            index = folder / 'pytorch_model.bin.index.json'
        shards = (sorted(set(read(index)['weight_map'].values())) if index.exists() else
                  sorted(p.name for pattern in ('*.safetensors', 'pytorch_model*.bin') for p in folder.glob(pattern)))
        if not config.is_file() or not shards or any(not (folder / n).is_file() or (folder / n).stat().st_size == 0 for n in shards):
            raise RuntimeError(f'Missing config or weight shards: {folder}')
        fingerprints[repo] = dict(revision=pins[repo], config_sha256=sha256(config),
                                 shards={n: (folder / n).stat().st_size for n in shards})
        if index.exists():
            fingerprints[repo]['index_sha256'] = sha256(index)
    sources = [*sorted((ROOT / 'bench').glob('*.py')), Path(__file__), Path(common.__file__),
               Path(runtime.__file__), Path(assets.__file__), CATALOG / 'manifest.json',
               *(CATALOG / f'{name}.json' for name in plans)]
    return dict(plans=list(plans), models=str(models), data=str(data), data_sha256=sha256(data),
                model_files=fingerprints,
                source_sha256={str(p.relative_to(ROOT)): sha256(p) for p in sources})


def effective_plan(reference, trace):
    plan = copy.deepcopy(reference)
    plan['trace'] = str(trace)
    plan['server_defaults']['startup_timeout'] = 1800
    plan['stop_on_baseline_failure'] = True
    return plan


def memory_exclusion(plan, total_gib):
    budgets = [(s['name'], {**plan['server_defaults'], **s}.get('gpu_mem_gib')) for s in plan['servers']]
    over = [(name, budget) for name, budget in budgets if budget is not None and budget > total_gib]
    if over:
        return f'Reference requires {max(b for _, b in over):g} GiB; visible GPU has {total_gib:.3f} GiB. Budget unchanged.'
    return None


def valid_entry(entry, spec):
    wanted = {(kind, value) for _, kind, value in expected_cells({'servers': [spec]})}
    actual = {(('conc', c['concurrency']) if 'concurrency' in c else ('rate', c['rate'])) for c in entry.get('cells', [])}
    return (entry.get('healthy') and entry.get('cleanup_ok') and not entry.get('interrupted')
            and not entry.get('error') and not entry.get('failure') and wanted == actual
            and all(c.get('returncode') == 0 and c.get('validation', {}).get('ok') for c in entry.get('cells', [])))


def output_files_exist(folder, spec):
    for name, kind, value in expected_cells({'servers': [spec]}):
        cell = folder / name / f'{kind}{value:g}'
        required = ['requests.jsonl', 'metrics.jsonl'] + (['summary.json'] if kind == 'conc' else [])
        if not all((cell / f).is_file() for f in required):
            return False
    return True


def prepare_resume(folder, plan, archive, force=()):
    """Drop only resume markers, keeping every prior raw output and run log."""
    path = folder / 'run_log.json'
    if not path.exists():
        return
    entries = read(path)
    specs = {s['name']: s for s in plan['servers']}
    good = {e['name'] for e in entries if e['name'] in specs and valid_entry(e, specs[e['name']])
            and output_files_exist(folder, specs[e['name']])} - set(force)
    keep = [e for e in entries if e['name'] in good and
            (not e['name'].endswith('_warmup') or e['name'].removesuffix('_warmup') in good)]
    archive.parent.mkdir(parents=True, exist_ok=True)
    save(archive, entries)
    save(path, keep)


def cold_servers(folder, plan):
    result = {}
    for spec in plan['servers']:
        if not (spec.get('concurrency') or spec.get('rates')):
            continue
        path = folder / spec['name'] / 'server.log'
        if not path.exists():
            continue
        ready, evidence = False, []
        for line in path.read_text(errors='replace').splitlines():
            if '[shutdown]' in line:
                ready = False
            if ready and any(x in line for x in JIT_MARKERS):
                evidence.append(line[-600:])
            if 'Application startup complete' in line:
                ready = True
        if evidence:
            result[spec['name']] = evidence
    return result


def ensure_idle(port):
    with lifecycle.gpu_lock():
        used = lifecycle.wait_gpu_idle(256, timeout=30)
        with socket.socket() as sock:
            sock.settimeout(2)
            if sock.connect_ex(('127.0.0.1', port)) == 0:
                raise RuntimeError(f'Benchmark port {port} remains open; refusing to start another group')
    return used


def summarize_cells(out, plans, states):
    """Emit every expected cell, including failed, excluded and unrun cells."""
    rows = []
    for name, plan in plans.items():
        folder = out / 'runs' / name
        entries = {e['name']: e for e in read(folder / 'run_log.json')} if (folder / 'run_log.json').exists() else {}
        specs = {s['name']: {**plan['server_defaults'], **s} for s in plan['servers']}
        state = states.get(name, {})
        calibration = (read(folder / 'calibration.json').get('cells', {})
                       if state.get('calibration_generated') and (folder / 'calibration.json').exists() else {})
        for server, kind, value in expected_cells(plan):
            cfg, entry = specs[server], entries.get(server, {})
            field = 'concurrency' if kind == 'conc' else 'rate'
            cell = next((c for c in entry.get('cells', []) if c.get(field) == value), {})
            path = folder / server / f'{kind}{value:g}' / 'summary.json'
            metrics = read(path) if kind == 'conc' and path.exists() else calibration.get(f'{server}@{value:g}', {}).get('primary', {})
            transport = bool(entry.get('healthy') and entry.get('cleanup_ok') and not entry.get('failure')
                             and not entry.get('interrupted') and not entry.get('error')
                             and cell.get('returncode') == 0 and cell.get('validation', {}).get('ok'))
            cold = server in state.get('cold_servers', {})
            valid = transport and bool(metrics) and not cold
            rows.append(dict(plan=name, server=server, kind=kind, value=value, target=cfg['target'], method=cfg['method'],
                             k=cfg.get('k'), kv_cache_dtype=cfg.get('kv_cache_dtype', 'auto'),
                             gpu_util=cfg.get('gpu_util'), gpu_mem_gib=cfg.get('gpu_mem_gib'),
                             group_state=state.get('state', 'not_run'), transport_valid=transport, measurement_valid=valid,
                             request_count=cell.get('validation', {}).get('n'),
                             note='JIT after readiness; rerun required' if cold else state.get('reason', ''),
                             kv_cache_tokens=entry.get('capacity', {}).get('kv_cache_tokens'), **metrics))
    baseline = {(r['plan'], r['value']): r for r in rows if r['kind'] == 'conc' and r['method'] == 'ar' and r['measurement_valid']}
    for r in rows:
        ar = baseline.get((r['plan'], r['value']))
        r['tokens_per_s_vs_ar'] = (r['tokens_per_s'] / ar['tokens_per_s'] if r['measurement_valid']
                                   and r['kind'] == 'conc' and ar and ar.get('tokens_per_s') else None)
    return rows


def export(out, plans, status):
    rows = summarize_cells(out, plans, status['groups'])
    report = out / 'reports'
    report.mkdir(exist_ok=True)
    save(report / 'summary.json', dict(status, expected_cells=len(rows),
                                     valid_cells=sum(r['measurement_valid'] for r in rows), cells=rows))
    if rows:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with (report / 'cells.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def execute(args, manifest, references):
    out = args.out
    identity = input_identity(references, args.models, args.data)
    attempt = out / 'attempts' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:6])
    attempt.mkdir(parents=True)
    if args.resume:
        common.check_resume(read(out / 'inputs.json'), identity)
        for rel, digest in read(out / 'source_sha256.json').items():
            if sha256(out / 'source' / rel) != digest:
                raise RuntimeError(f'Frozen source changed: {rel}')
        if (out / 'status.json').exists():
            shutil.copy2(out / 'status.json', attempt / 'prior_status.json')
    else:
        for relative in identity['source_sha256']:
            dest = out / 'source' / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, dest)
        save(out / 'source_sha256.json', identity['source_sha256'])
        save(out / 'inputs.json', identity)
        save(out / 'reference.json', manifest)
        shutil.copy2(args.models / 'REVISIONS.txt', out / 'model_revisions.txt')
        shutil.copy2(ROOT / 'members/Hetailang/requirements-lock.txt', out / 'requirements-lock.txt')
    plans = {}
    status = dict(run_id=out.name, started_utc=datetime.now(timezone.utc).isoformat(),
                  attempt=attempt.name, state='preparing', complete=False, finished=False,
                  reference_commit=manifest['commit'], groups={}, commands=[])
    if args.resume and (out / 'status.json').exists():
        status['groups'] = read(out / 'status.json').get('groups', {})
    bench = out / 'source/bench'

    def run(command, logfile):
        status['commands'].append(list(command))
        save(out / 'status.json', status)
        return lifecycle.run_foreground(command, cwd=ROOT, log_path=attempt / logfile)

    try:
        traces = sorted({Path(p['trace']).name for p in references.values()})
        for name in traces:
            trace = out / 'traces' / name
            hashes = trace / 'sha256.json'
            if args.resume and hashes.exists():
                common.check_resume(read(hashes), {f: sha256(trace / f) for f in ('meta.json', 'requests.jsonl')})
            else:
                part, count = TRACE_SPECS[name]
                cmd = [sys.executable, str(bench / 'workload.py'), '--dataset', 'instructcoder', '--data', str(args.data),
                       '--tokenizer', str(args.models / 'Qwen--Qwen3-8B-AWQ'), '--seed', '5540',
                       '--part', part, '--n', str(count), '--out', str(trace)]
                if run(cmd, f'{name}.log'):
                    raise RuntimeError(f'Trace build failed: {name}')
                save(hashes, {f: sha256(trace / f) for f in ('meta.json', 'requests.jsonl')})
            if read(trace / 'meta.json')['n'] != TRACE_SPECS[name][1]:
                raise RuntimeError(f'Trace count mismatch: {name}')
        (out / 'plans').mkdir(exist_ok=True)
        for name, reference in references.items():
            plan = effective_plan(reference, out / 'traces' / Path(reference['trace']).name)
            path = out / 'plans' / f'{name}.json'
            if args.resume and path.exists():
                common.check_resume(read(path), plan)
            save(path, plan)
            plans[name] = plan
        if args.prepare_only:
            status['state'] = 'prepared'
            return 0
        status['state'] = 'preflight'
        cmd = [sys.executable, str(Path(__file__).resolve()), '--preflight-only', '--out', str(attempt),
               '--cache-root', str(args.cache_root)]
        if run(cmd, 'preflight.log'):
            raise RuntimeError('H100 preflight failed')
        environment = read(attempt / 'environment.json')
        if (out / 'environment.json').exists():
            old = read(out / 'environment.json')
            keys = ('python', 'packages', 'torch_cuda', 'gpu_configuration')
            common.check_resume({k: old[k] for k in keys}, {k: environment[k] for k in keys})
        else:
            shutil.copy2(attempt / 'environment.json', out / 'environment.json')
        status['state'] = 'running'
        for name, plan in plans.items():
            status['active_group'] = name
            reason = memory_exclusion(plan, environment['visible_total_gib'])
            if reason:
                status['groups'][name] = dict(state='infeasible_memory_budget', reason=reason)
                save(out / 'status.json', status)
                continue
            folder = out / 'runs' / name
            forced = [s.split('/', 1)[1] for s in args.rerun_server if s.split('/', 1)[0] == name]
            if args.resume:
                prepare_resume(folder, plan, attempt / f'{name}_prior_run_log.json', forced)
            command = [sys.executable, str(bench / 'run_cells.py'), '--plan', str(out / 'plans' / f'{name}.json'),
                       '--models', str(args.models), '--out', str(folder), '--port', str(args.port),
                       '--strict', '--max-idle-mib', '1024', '--heartbeat', '20']
            if args.resume:
                command.append('--resume')
            status['groups'][name] = dict(state='running')
            for trial in range(2):
                code = run(command, f'{name}_trial{trial}.log')
                status['gpu_memory_after_mib'] = ensure_idle(args.port)
                if code in (130, 143, -2, -15):
                    raise SystemExit(128 + abs(code) if code < 0 else code)
                if not (folder / 'summary.json').exists():
                    raise RuntimeError(f'{name}: runner exited {code} without summary')
                summary = read(folder / 'summary.json')
                if summary.get('blocked') in ('cleanup_failed', 'gpu_busy', 'runner_error'):
                    raise RuntimeError(f'{name}: unsafe to continue: {summary["blocked"]}')
                cold = cold_servers(folder, plan)
                if cold and trial == 0:
                    save(attempt / f'{name}_cold_evidence.json', cold)
                    prepare_resume(folder, plan, attempt / f'{name}_cold_run_log.json', cold)
                    if '--resume' not in command:
                        command.append('--resume')
                    continue
                break
            entries = {e['name']: e for e in read(folder / 'run_log.json')}
            complete = (code == 0 and summary.get('complete') and not cold and
                        all(valid_entry(entries.get(s['name'], {}), s) and output_files_exist(folder, s)
                            for s in plan['servers']))
            state = dict(state='passed' if complete else 'incomplete', summary=summary,
                         cold_servers=cold, returncode=code, measured_attempts=trial + 1)
            status['groups'][name] = state
            if name.startswith('calib_') and complete:
                code = run([sys.executable, str(bench / 'calibrate.py'), str(folder),
                            '--out', str(folder / 'calibration.md')], f'{name}_calibration.log')
                if code:
                    state.update(state='report_failed', reason='calibrate.py failed')
                else:
                    state['calibration_generated'] = True
            elif name.startswith('tierA_'):
                # Raw results and CSV remain available even when capacity excludes some methods.
                base = next(s['name'] for s in plan['servers'] if s['method'] == 'ar' and s.get('concurrency'))
                if complete:
                    code = run([sys.executable, str(bench / 'speedup.py'), str(folder), '--ref', base,
                                '--out', str(folder / 'speedup.md')], f'{name}_speedup.log')
                    if code:
                        state.update(state='report_failed', reason='speedup.py failed')
            save(out / 'status.json', status)
            export(out, plans, status)
        passed = all(s['state'] == 'passed' for s in status['groups'].values())
        acceptable = all(s['state'] in ('passed', 'infeasible_memory_budget') for s in status['groups'].values())
        status.update(state='complete' if passed else 'finished_with_exclusions' if acceptable else 'incomplete',
                      complete=passed, finished=True)
        return 0 if acceptable else 1
    except BaseException as exc:
        status.update(state='interrupted' if isinstance(exc, (SystemExit, KeyboardInterrupt)) else 'failed',
                      error=f'{type(exc).__name__}: {exc}', complete=False)
        active = status['groups'].get(status.get('active_group'))
        if active and active.get('state') == 'running':
            active.update(state=status['state'], reason=status['error'])
        raise
    finally:
        status['updated_utc'] = datetime.now(timezone.utc).isoformat()
        save(out / 'status.json', status)
        save(attempt / 'status.json', status)
        export(out, {**references, **plans}, status)
        print(json.dumps({k: v for k, v in status.items() if k != 'commands'}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--group', choices=('extra', 'all', 'full', 'fp8', 'memory', 'calib'), default='extra')
    parser.add_argument('--plan', action='append', help='exact plan name; repeat to select multiple, overrides --group')
    parser.add_argument('--list', action='store_true', help='show selected plans and exit without checking assets/GPU')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--models', type=Path, default=ROOT / 'work/h100/models')
    parser.add_argument('--data', type=Path, default=ROOT / 'work/h100/data/instructcoder/valid.json')
    parser.add_argument('--cache-root', type=Path, default=Path(tempfile.gettempdir()) / f'csci5540-h100-runtime-{os.getuid()}')
    parser.add_argument('--port', type=int, default=8010)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--rerun-server', action='append', default=[], metavar='PLAN/SERVER',
                        help='with --resume, archive and rerun a measured service plus its start-only warmup')
    parser.add_argument('--preflight-only', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    manifest, plans = catalog()
    try:
        plans = select(plans, args.group, args.plan)
    except ValueError as exc:
        parser.error(str(exc))
    if args.list:
        for name, plan in plans.items():
            print(f'{name}: {len(expected_cells(plan))} cells; {plan["server_defaults"]}')
        print(f'{len(plans)} groups, {sum(len(expected_cells(p)) for p in plans.values())} reference cells')
        return 0
    if args.resume and args.out is None:
        parser.error('--resume requires --out')
    if args.rerun_server and (not args.resume or args.prepare_only):
        parser.error('--rerun-server requires --resume without --prepare-only')
    for value in args.rerun_server:
        parts = value.split('/')
        if len(parts) != 2 or parts[0] not in plans or parts[1] not in {
                s['name'] for s in plans[parts[0]]['servers'] if s.get('concurrency') or s.get('rates')}:
            parser.error(f'Unknown measured service: {value}')
    args.out = (args.out or ROOT / 'results/h100' / ('comparison_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
                                                 + '_' + uuid.uuid4().hex[:6])).resolve()
    args.models, args.data, args.cache_root = args.models.resolve(), args.data.resolve(), args.cache_root.resolve()
    runtime.environment(args.cache_root)
    if args.preflight_only:
        common.gpu_preflight(args.out)
        env = read(args.out / 'environment.json')
        gpu = [x.strip() for x in env['gpu'].split(',')]
        env.update(reference_commit=manifest['commit'], visible_total_gib=float(gpu[3]) / 1024,
                   gpu_configuration=[gpu[0], *gpu[2:]])  # Same GPU model/settings; allow a new ACP GPU UUID.
        save(args.out / 'environment.json', env)
        return 0
    if args.out.exists() and not args.resume:
        parser.error('Existing results are preserved; use a new --out or --resume')
    if args.resume and not (args.out / 'inputs.json').exists():
        parser.error('--resume requires initialized inputs.json')
    args.out.mkdir(parents=True, exist_ok=True)
    print(f'Results: {args.out}', flush=True)
    with lifecycle.file_lock(args.out / '.experiment.lock'):
        return execute(args, manifest, plans)


if __name__ == '__main__':
    with lifecycle.shutdown_signals():
        raise SystemExit(main())
