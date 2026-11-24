"""Run verified inputs -> smoke -> feasible offline plans -> calibration, with durable state.

Online rates require analysis of the resulting calibration and are intentionally not guessed.
Use a detached Docker container so the sequence survives the terminal closing.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'bench'))
import lifecycle
from run_cells import passed
from run_rtx5060 import validate_traces


def key(cfg, defaults=None):
    cfg = {**(defaults or {}), **cfg}
    return (cfg['method'], cfg.get('kv_cache_dtype', 'auto'),
            json.dumps(cfg.get('spec_extra', {}), sort_keys=True))


def select_eligible(plan, entries):
    """Preserve independent KV/cache variants and require the matching AR baseline."""
    by_name = {entry['name']: entry for entry in entries}
    allowed, exclusions = set(), []
    defaults = plan.get('server_defaults', {})
    def succeeded(cfg):
        entry = by_name.get(cfg['name'], {})
        return passed(entry) and len(entry.get('cells', [])) == len(cfg.get('rates', [])) and bool(entry.get('cells'))
    baselines = {key(c, defaults)[1] for c in plan['servers']
                 if c['method'] == 'ar' and succeeded(c)}
    for cfg in plan['servers']:
        entry = by_name.get(cfg['name'], {})
        if key(cfg, defaults)[1] not in baselines:
            reason = 'matching AR baseline did not pass'
        elif not succeeded(cfg):
            reason = 'smoke failed or incomplete; see original run_log.json and server.log'
        elif cfg['method'] == 'dflash':
            reason = 'DFlash-on-AWQ is diagnostic only: unresolved correctness issue in docs/RERUNS_20261108.md'
        else:
            allowed.add(key(cfg, defaults))
            continue
        exclusions.append(dict(name=cfg['name'], reason=reason, failure=entry.get('failure')))
    return allowed, exclusions


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def snapshot(out):
    files = sorted({p for directory in ['bench', 'scripts', 'plans/rtx5060', 'docker/5060']
                    for p in (ROOT / directory).rglob('*')
                    if p.is_file() and '__pycache__' not in p.parts and p.name != '.env'})
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    previous = out / 'provenance.json'
    if previous.exists():
        old = json.loads(previous.read_text())
        if old['file_sha256'] != hashes or old.get('image_id') != os.environ.get('RTX5060_IMAGE_ID'):
            raise RuntimeError('Code or image changed. Preserve this campaign and use a new --out directory.')
        return
    with zipfile.ZipFile(out / 'source-snapshot.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, str(path.relative_to(ROOT)))
    def git(*args):
        result = subprocess.run(['git', '-c', f'safe.directory={ROOT}', *args], cwd=ROOT,
                                capture_output=True, text=True)
        return dict(returncode=result.returncode, output=result.stdout.strip(), error=result.stderr.strip())
    write_json(out / 'provenance.json', dict(recorded_at=datetime.now(timezone.utc).isoformat(),
               git_head=git('rev-parse', 'HEAD'), git_status=git('status', '--short'), file_sha256=hashes,
               image_id=os.environ.get('RTX5060_IMAGE_ID'),
               note='Uncommitted local changes are captured in source-snapshot.zip.'))


def campaign(a):
    out = (ROOT / a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    state = dict(started_at=datetime.now(timezone.utc).isoformat(), status='running', stages=[],
                 output=str(out), online='pending calibration review and explicit rate selection')

    def stage(name, args, require_success=True):
        state.update(current_stage=name, updated_at=datetime.now(timezone.utc).isoformat())
        write_json(out / 'campaign-status.json', state)
        rc = lifecycle.run_foreground([sys.executable, *map(str, args)], cwd=ROOT,
                                      log_path=out / f'{name}.log')
        state['stages'].append(dict(name=name, returncode=rc, finished_at=datetime.now(timezone.utc).isoformat()))
        write_json(out / 'campaign-status.json', state)
        if rc and require_success:
            raise RuntimeError(f'{name} failed with exit code {rc}; see {out / (name + ".log")}')
        return rc

    with lifecycle.file_lock(out / '.campaign.lock'):
        try:
            snapshot(out)
            stage('inputs', ['scripts/verify_rtx5060_inputs.py', '--out', out / 'input-verification.json'])
            stage('preflight', ['scripts/preflight_rtx5060.py', '--runtime', '--out', out / 'preflight.json'])
            stage('traces', ['scripts/run_rtx5060.py', 'traces'])
            source = ROOT / 'plans/rtx5060'
            smoke = json.loads((source / 'smoke.json').read_text())
            validate_traces(smoke)
            stage('smoke', ['bench/run_cells.py', '--plan', source / 'smoke.json', '--models', '/models',
                            '--out', out / 'smoke', '--strict', '--resume'], require_success=False)
            summary = json.loads((out / 'smoke/summary.json').read_text())
            if summary.get('blocked') or summary.get('skipped'):
                raise RuntimeError('Smoke was interrupted or blocked; resolve it before formal experiments.')
            allowed, excluded = select_eligible(smoke, json.loads((out / 'smoke/run_log.json').read_text()))
            write_json(out / 'selection.json', dict(eligible=[list(x) for x in sorted(allowed)], excluded=excluded,
                       note='Smoke checks the smallest k only. Larger-k failures remain recorded as outcomes.'))
            if not any(k[0] == 'ar' for k in allowed):
                raise RuntimeError('No AR baseline passed; formal experiments were not started.')
            plans = out / 'selected-plans'
            for name in ['offline_auto', 'offline_fp8', 'calibration']:
                plan = json.loads((source / f'{name}.json').read_text())
                plan['servers'] = [c for c in plan['servers'] if key(c, plan['server_defaults']) in allowed]
                if not plan['servers']:
                    state['stages'].append(dict(name=name, skipped='No matching baseline/variant passed smoke'))
                    continue
                plan['stop_on_baseline_failure'] = True
                plan['selection_record'] = str(out / 'selection.json')
                write_json(plans / f'{name}.json', plan)
                validate_traces(plan)
                stage(name, ['bench/run_cells.py', '--plan', plans / f'{name}.json', '--models', '/models',
                             '--out', out / name, '--strict', '--resume'], require_success=False)
                summary = json.loads((out / name / 'summary.json').read_text())
                if summary.get('blocked') or summary.get('skipped'):
                    raise RuntimeError(f'{name} was blocked; refusing to proceed on an unhealthy runtime.')
            state.update(status='awaiting_calibration_review', current_stage=None,
                         finished_at=datetime.now(timezone.utc).isoformat())
            write_json(out / 'campaign-status.json', state)
        except BaseException as exc:
            state.update(status='needs_attention', error=str(exc), updated_at=datetime.now(timezone.utc).isoformat())
            write_json(out / 'campaign-status.json', state)
            raise


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', default='results/rtx5060/campaign_20261116')
    a = ap.parse_args()
    with lifecycle.shutdown_signals():
        campaign(a)


if __name__ == '__main__':
    main()
