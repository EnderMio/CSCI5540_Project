"""Staged H200 recovery: lifecycle, full-card smoke, ceilings, then tuned m8 feasibility.

Run via scripts/retest_h200.sh so WORK, PY, offline models and caches match run_h200.sh.
No old results are changed. --out PATH --resume resumes only matching, verified cells.
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'bench'))
import lifecycle
import server
import make_h200_plans as plans


def build_plans(stage, targets, eager=False):
    result = {}
    if stage in ('all', 'lifecycle'):
        p = plans.smoke('qwen3-8b-awq', list(plans.K))
        ar = p['servers'][0]
        dflash = next(s for s in p['servers'] if s['method'] == 'dflash' and 'gpu_mem_gib' not in s)
        p['servers'] = [dict(ar, name='ar_before'), dict(dflash, name='dflash'), dict(ar, name='ar_after')]
        result['lifecycle'] = p
    for phase in ('full', 'ceilings', 'm8'):
        if stage not in ('all', phase):
            continue
        for target in targets:
            if (phase == 'm8') != (target == 'qwen3-8b-awq') and phase != 'full':
                continue
            p = plans.smoke(target, list(plans.K))
            p['servers'] = [s for s in p['servers'] if ('gpu_mem_gib' in s) == (phase != 'full')]
            # Feasibility sweep: a tight AR failure must not hide a smaller suffix configuration.
            p['stop_on_baseline_failure'] = phase == 'full'
            if phase == 'm8' and eager:
                for s in p['servers']:
                    s['extra_args'] = [*s.get('extra_args', []), '--enforce-eager']
            result[f'{phase}_{target}' + ('_eager' if phase == 'm8' and eager else '')] = p
    return result


def cleanup_pid(pid):
    """Only explicitly selected, same-user vLLM sessions; never pkill by name."""
    path = Path('/proc') / str(pid)
    fields = (path / 'stat').read_text().rsplit(')', 1)[1].split()
    pgid, sid = int(fields[2]), int(fields[3])
    command = (path / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
    if path.stat().st_uid != os.getuid() or not any(s in command.lower() for s in ('vllm', 'enginecore')):
        raise RuntimeError(f'PID {pid} is not a same-user vLLM/EngineCore process')
    if pgid != sid or pgid in (os.getpgrp(), os.getsid(0)):
        raise RuntimeError(f'PID {pid} is not in a separate server session; inspect it manually')
    for stat in Path('/proc').glob('[0-9]*/stat'):
        try:
            member = stat.read_text().rsplit(')', 1)[1].split()
        except (OSError, IndexError):
            continue
        if int(member[2]) == pgid and stat.parent.stat().st_uid != os.getuid():
            raise RuntimeError(f'process group {pgid} contains another user; refusing cleanup')
    print(f'Cleaning explicitly selected PID {pid}, process group {pgid}: {command}', flush=True)
    lifecycle.stop_process_group(pgid)


def preflight(models, selected, out, max_idle_mib, cleanup_pids):
    with lifecycle.gpu_lock():
        for pid in cleanup_pids:
            cleanup_pid(pid)
        lifecycle.wait_gpu_idle(max_idle_mib, timeout=5, progress=print)
        import torch
        import vllm
        if torch.cuda.get_device_capability(0) != (9, 0):
            raise RuntimeError('this retest expects a Hopper GPU (compute capability 9.0)')
        # Test the installed CUDA libraries, including forward-compat deployments, rather than
        # inferring usability solely from the kernel driver version advertised by nvidia-smi.
        for dtype in (torch.float16, torch.bfloat16):
            x = torch.ones((32, 32), device='cuda', dtype=dtype)
            y = x @ x
            torch.cuda.synchronize()
            if not bool((y == 32).all()):
                raise RuntimeError(f'CUDA matmul check failed for {dtype}')
            del x, y
        torch.cuda.empty_cache()
        env = dict(time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                   python=sys.version, torch=torch.__version__, cuda=torch.version.cuda, vllm=vllm.__version__,
                   gpu=lifecycle.gpu_query('name,uuid,driver_version,memory.total,memory.used'),
                   models=str(models), code=subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                                          capture_output=True, text=True).stdout.strip())
        (out / 'environment.json').write_text(json.dumps(env, indent=1))
    # Run this in a separate process: its CUDA context must be gone before the benchmark starts.


def validate_inputs(models, selected):
    for p in selected.values():
        if not (ROOT / p['trace'] / 'requests.jsonl').is_file():
            raise RuntimeError(f'missing trace {p["trace"]}; run scripts/run_h200.sh traces')
        for s in p['servers']:
            t = server.TARGETS[s['target']]
            for name in {t['path'], server.DRAFT if s['method'] == 'draft' else t.get(s['method'])} - {None}:
                if not (models / name / 'config.json').is_file():
                    raise RuntimeError(f'missing model {models / name}; run scripts/run_h200.sh models all')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', nargs='?', default='all', choices=['all', 'lifecycle', 'full', 'ceilings', 'm8'])
    ap.add_argument('--targets', nargs='+', choices=plans.TARGETS, default=plans.TARGETS)
    ap.add_argument('--out', type=Path, help='new result directory (required with --resume)')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--models', type=Path, default=Path(os.environ.get('WORK', ROOT / 'work')) / 'models')
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--max-idle-mib', type=int, default=1024)
    ap.add_argument('--cleanup-pid', type=int, action='append', default=[],
                    help='explicitly clean this same-user vLLM process group before running; inspect current PIDs first')
    ap.add_argument('--m8-eager', action='store_true', help='separate eager diagnostic; not comparable to graph measurements')
    ap.add_argument('--dry-run', action='store_true', help='write plans and print commands without CUDA, cleanup or model checks')
    ap.add_argument('--preflight-only', action='store_true', help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.resume and not a.out:
        ap.error('--resume requires --out')
    selected = build_plans(a.stage, a.targets, a.m8_eager)
    if not selected:
        ap.error('no plans match this stage and target selection')
    if a.preflight_only:
        preflight(a.models.resolve(), selected, a.out, a.max_idle_mib, a.cleanup_pid)
        return
    out = (a.out or ROOT / 'results' / ('h200_retest_' + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
                                     + '_' + uuid.uuid4().hex[:6])).resolve()
    if out.exists() and not a.resume:
        ap.error(f'{out} already exists; choose a new directory or use --resume')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'plans').mkdir(exist_ok=True)
    print(f'Retest results: {out}', flush=True)
    commands = []
    for name, p in selected.items():
        path = out / 'plans' / f'{name}.json'
        path.write_text(json.dumps(p, indent=1) + '\n')
        cmd = [sys.executable, str(ROOT / 'bench/run_cells.py'), '--plan', str(path), '--models', str(a.models.resolve()),
               '--out', str(out / name), '--strict', '--max-idle-mib', str(a.max_idle_mib), '--port', str(a.port)]
        if a.resume:
            cmd.append('--resume')
        if name == 'lifecycle':
            cmd.append('--fail-fast')
        commands.append((name, cmd))
    if a.dry_run:
        import shlex
        for _, cmd in commands:
            print(shlex.join(cmd))
        return
    validate_inputs(a.models.resolve(), selected)
    probe = [sys.executable, str(Path(__file__).resolve()), '--preflight-only', '--out', str(out),
             '--models', str(a.models.resolve()), '--max-idle-mib', str(a.max_idle_mib)]
    for pid in a.cleanup_pid:
        probe += ['--cleanup-pid', str(pid)]
    if lifecycle.run_foreground(probe, cwd=ROOT):
        raise SystemExit('Preflight failed; no benchmark started.')
    results = {}
    for name, cmd in commands:
        print(f'== {name}', flush=True)
        returncode = lifecycle.run_foreground(cmd, cwd=ROOT, log_path=out / f'{name}.log')
        summary = out / name / 'summary.json'
        results[name] = dict(returncode=returncode,
                             summary=json.loads(summary.read_text()) if summary.exists() else None)
        (out / 'retest_summary.json').write_text(json.dumps(results, indent=1))
        if returncode:
            print(f'{name} did not fully pass; inspect {out / name}. Remaining stages were not started.', flush=True)
            raise SystemExit(returncode if returncode > 0 else 1)
    print(f'All selected stages passed: {out / "retest_summary.json"}', flush=True)


if __name__ == '__main__':
    with lifecycle.shutdown_signals():
        main()
