"""Fail unless every planned cell has durable output or a recorded smoke failure."""
import argparse
import json
from pathlib import Path


def check_run(root: Path, allow_unhealthy: bool):
    plan_path, log_path = root / 'plan.json', root / 'run_log.json'
    if not plan_path.is_file() or not log_path.is_file():
        return [f'{root}: missing plan.json or run_log.json'], {'complete': 0, 'unhealthy': 0, 'cells': 0}
    plan = json.loads(plan_path.read_text())
    entries = {e['name']: e for e in json.loads(log_path.read_text())}
    errors, counts = [], {'complete': 0, 'unhealthy': 0, 'cells': 0}
    for cfg0 in plan['servers']:
        cfg = {**plan.get('server_defaults', {}), **cfg0}
        name = cfg['name']
        entry = entries.get(name)
        sdir = root / name
        if entry is None:
            errors.append(f'{root}/{name}: missing run-log entry')
            continue
        # Older smoke runs predate the explicit ``complete`` flag; their
        # terminal server return code plus per-cell artifacts is equivalent evidence.
        if entry.get('complete') is False or (entry.get('complete') is None and 'server_returncode' not in entry):
            errors.append(f'{root}/{name}: server plan entry is not complete')
            continue
        if not entry.get('healthy'):
            counts['unhealthy'] += 1
            if not allow_unhealthy:
                errors.append(f'{root}/{name}: server failed to start (unexpected outside smoke)')
            elif not (sdir / 'server.log').is_file():
                errors.append(f'{root}/{name}: unhealthy smoke result has no server.log evidence')
            continue
        cell_log = entry.get('cells', [])
        for key, values in (('rate', cfg.get('rates', [])), ('concurrency', cfg.get('concurrency', []))):
            for value in values:
                value = float(value)
                found = next((c for c in reversed(cell_log) if c.get(key) is not None and float(c[key]) == value), None)
                if not found or found.get('returncode') != 0:
                    errors.append(f'{root}/{name}: missing successful {key}={value:g} record')
                    continue
                cell = sdir / (f'rate{value:g}' if key == 'rate' else f'conc{value:g}')
                required = (['client.json', 'requests.jsonl', 'metrics.jsonl'] if key == 'rate'
                            else ['summary.json', 'requests.jsonl', 'metrics.jsonl'])
                missing = [f for f in required if not (cell / f).is_file()]
                if missing:
                    errors.append(f'{cell}: missing output files {", ".join(missing)}')
                else:
                    counts['cells'] += 1
        counts['complete'] += 1
    return errors, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--allow-unhealthy', action='store_true', help='allow explicit startup failures in feasibility smoke plans')
    ap.add_argument('runs', nargs='+')
    args = ap.parse_args()
    failed = False
    for path in args.runs:
        result = check_run(Path(path), args.allow_unhealthy)
        errors, counts = result
        print(f'{path}: {counts["complete"]} complete servers, {counts["cells"]} complete cells, '
              f'{counts["unhealthy"]} recorded startup failures')
        for error in errors:
            print(f'ERROR: {error}')
        failed |= bool(errors)
    raise SystemExit(1 if failed else 0)


if __name__ == '__main__':
    main()
