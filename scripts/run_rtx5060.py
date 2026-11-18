"""Explicit RTX 5060 steps: traces, or one plan. Runs inside the Linux container from the repository root."""
import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)


def validate_traces(plan):
    for trace in {s.get('trace', plan['trace']) for s in plan['servers']}:
        rows = [json.loads(x) for x in (ROOT / trace / 'requests.jsonl').read_text().splitlines() if x.strip()]
        if not rows or len({r['source_id'] for r in rows}) != len(rows):
            raise ValueError(f'{trace}: source prompts must be nonempty and unique')
        if any(r['input_tokens'] + plan['max_tokens'] > plan['server_defaults']['max_model_len'] for r in rows):
            raise ValueError(f'{trace}: prompt plus output exceeds context limit')
        required = max([plan.get('limit', 0), plan.get('min_requests', 0),
                        *[int(rate * plan.get('duration_s', 0) + 0.999)
                          for s in plan['servers'] for rate in s.get('rates', [])]])
        if len(rows) < required:
            raise ValueError(f'{trace}: needs at least {required} unique requests')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('step', choices=['traces', 'run'])
    ap.add_argument('--models', default='/models')
    ap.add_argument('--data', default='/data/instructcoder/valid.json')
    ap.add_argument('--plan', choices=['smoke', 'offline_auto', 'offline_fp8', 'calibration', 'online'])
    ap.add_argument('--plans', default='plans/rtx5060')
    ap.add_argument('--out', default='results/rtx5060')
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args()
    if platform.system() != 'Linux':
        ap.error('Use the Linux/WSL2 container; this runtime does not run natively on Windows.')
    if a.step == 'traces':
        for name, part, n, seed in [('pilot', 'calib', 64, 5540), ('calib', 'calib', 1000, 5540),
                                  *[(f'main_r{i}', 'main', 2000, 5539 + i) for i in range(1, 4)]]:
            run('bench/workload.py', '--dataset', 'instructcoder', '--data', a.data,
                '--tokenizer', Path(a.models) / 'Qwen--Qwen3-8B-AWQ', '--part', part, '--n', n,
                '--seed', seed, '--max-input-tokens', 3072, '--out', f'traces/rtx5060/{name}')
        return
    if not a.plan:
        ap.error('run requires --plan; long experiments never start implicitly')
    plan_path = ROOT / a.plans / (a.plan + '.json')
    plan = json.loads(plan_path.read_text())
    validate_traces(plan)
    out = ROOT / a.out / a.plan
    run('scripts/preflight_rtx5060.py', '--runtime', '--out', out / 'preflight.json')
    run('bench/run_cells.py', '--plan', plan_path, '--models', a.models, '--out', out,
        '--strict', *(['--resume'] if a.resume else []))


if __name__ == '__main__':
    main()
