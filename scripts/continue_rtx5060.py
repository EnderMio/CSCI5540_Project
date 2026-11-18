"""Continue the calibrated RTX 5060 study in separately fingerprinted runs.

auto: existing feasible variants, then online metrics and greedy agreement.
fp8: recheck repaired runtime, run feasible offline/calibration/online cells.
All GPU work is serial. Failed smoke variants remain explicit exclusions.
"""
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'bench'))
import lifecycle
from make_rtx5060_plans import make_plans
from run_rtx5060 import validate_traces
from run_rtx5060_campaign import key, select_eligible, snapshot, write_json

RATES = [0.05, 0.2, 0.3, 0.4, 0.6, 0.8]


def selected(plan, allowed, kv):
    plan = json.loads(json.dumps(plan))
    plan['server_defaults']['kv_cache_dtype'] = kv
    plan['servers'] = [c for c in plan['servers'] if key(c, plan['server_defaults']) in allowed]
    plan['stop_on_baseline_failure'] = True
    return plan


def continue_run(args):
    out = (ROOT / args.out).resolve()
    source = (ROOT / args.source).resolve()
    review = json.loads((source / 'calibration-review.json').read_text())
    out.mkdir(parents=True, exist_ok=True)
    state = dict(status='running', phase=args.phase, started_at=datetime.now(timezone.utc).isoformat(),
                 stages=[], rates=RATES, source=str(source), current_stage='preflight')

    def record():
        state['updated_at'] = datetime.now(timezone.utc).isoformat()
        write_json(out / 'campaign-status.json', state)

    def stage(name, command, allow_failure=False):
        state['current_stage'] = name
        record()
        rc = lifecycle.run_foreground([sys.executable, *map(str, command)], cwd=ROOT,
                                      log_path=out / f'{name}.log')
        state['stages'].append(dict(name=name, returncode=rc, finished_at=datetime.now(timezone.utc).isoformat()))
        record()
        if rc and not allow_failure:
            raise RuntimeError(f'{name} failed ({rc}); see stage log')
        return rc

    def run_plan(name, plan):
        if not plan['servers']:
            raise RuntimeError(f'{name}: no eligible servers')
        validate_traces(plan)
        path = out / 'plans' / f'{name}.json'
        write_json(path, plan)
        stage(name, ['bench/run_cells.py', '--plan', path, '--models', '/models',
                     '--out', out / name, '--strict', '--resume'], allow_failure=True)
        summary = json.loads((out / name / 'summary.json').read_text())
        state.setdefault('plan_summaries', {})[name] = summary
        record()
        if summary.get('blocked') or summary.get('skipped'):
            raise RuntimeError(f'{name}: runtime interrupted/blocked; refusing dependent stages')
        return summary

    with lifecycle.file_lock(out / '.campaign.lock'), lifecycle.file_lock(ROOT / 'results/rtx5060/.continuation-gpu.lock'):
        telemetry = None
        try:
            snapshot(out)
            write_json(out / 'calibration-review.json', review)
            record()
            telemetry = subprocess.Popen(['nvidia-smi', '--query-gpu=timestamp,name,memory.used,utilization.gpu,temperature.gpu,power.draw,power.limit',
                                          '--format=csv', '-l', '10', '-f', str(out / 'gpu-telemetry.csv')])
            stage('inputs', ['scripts/verify_rtx5060_inputs.py', '--out', out / 'input-verification.json'])
            stage('preflight', ['scripts/preflight_rtx5060.py', '--runtime', '--out', out / 'preflight.json'])
            plans = make_plans(rates=RATES)
            if args.phase == 'auto':
                previous = json.loads((ROOT / 'results/rtx5060/campaign_20261116/selection.json').read_text())
                allowed = {tuple(x) for x in previous['eligible'] if x[1] == 'auto'}
                write_json(out / 'selection.json', previous)
            else:
                smoke = plans['smoke']
                smoke['servers'] = [c for c in smoke['servers'] if c['kv_cache_dtype'] == 'fp8']
                for cfg in smoke['servers']:
                    cfg['startup_timeout'] = 1800
                run_plan('smoke_fp8', smoke)
                allowed, excluded = select_eligible(smoke, json.loads((out / 'smoke_fp8/run_log.json').read_text()))
                write_json(out / 'selection.json', dict(eligible=[list(x) for x in sorted(allowed)], excluded=excluded))
                if not any(x[0] == 'ar' for x in allowed):
                    raise RuntimeError('Repaired runtime has no passing FP8 AR baseline')
                if not any(x[0] != 'ar' for x in allowed):
                    raise RuntimeError('No speculative FP8 variant recovered; preserving failure evidence')
                run_plan('offline_fp8', selected(plans['offline_fp8'], allowed, 'fp8'))
                run_plan('calibration_fp8', selected(plans['calibration'], allowed, 'fp8'))
            online = selected(plans['online'], allowed, args.phase)
            online['purpose'] = ('Reviewed 5060 rates bracket measured SLO transitions: AR degrades at 0.4, '
                                 'all variants degrade by 0.8 req/s. Added 0.3/0.6 to resolve the transition. '
                                 'Same rates for FP8 allow paired KV comparison; SLOs fixed from original AR light load.')
            online['calibration_review'] = str(out / 'calibration-review.json')
            summary = run_plan('online', online)
            stage('analysis', ['scripts/summarize_rtx5060_online.py', '--run', out / 'online',
                               '--review', out / 'calibration-review.json', '--out', out / 'analysis.json'])
            formal_complete = all(s['complete'] for name, s in state['plan_summaries'].items() if name != 'smoke_fp8')
            state.update(status='complete' if formal_complete else 'completed_with_failures', current_stage=None,
                         finished_at=datetime.now(timezone.utc).isoformat())
            record()
        except BaseException as exc:
            state.update(status='needs_attention', error=str(exc))
            record()
            raise
        finally:
            if telemetry is not None:
                telemetry.terminate()
                try:
                    telemetry.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    telemetry.kill()
                    telemetry.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['auto', 'fp8'], required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--source', default='results/rtx5060/continuation_20261117')
    with lifecycle.shutdown_signals():
        continue_run(parser.parse_args())


if __name__ == '__main__':
    main()
