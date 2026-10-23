"""Copy a trace with a new Poisson arrival schedule: same prompts in the same order, new unit-rate gaps.
Lets the same requests be replayed under several arrival schedules, so schedule noise can be separated from method effects.
usage: python bench/reschedule.py --trace traces/ic_main_n800 --arrival-seed 5560 --out traces/ic_main_n800_a5560"""
import argparse, json
from pathlib import Path
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trace', required=True)
    ap.add_argument('--arrival-seed', type=int, required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    src, out = Path(a.trace), Path(a.out)
    rows = [json.loads(l) for l in open(src / 'requests.jsonl')]
    # same draw as bench/workload.py, from its own generator
    gaps = np.random.default_rng(a.arrival_seed).exponential(1.0, size=len(rows))
    t_unit = np.cumsum(gaps) - gaps[0]  # first request at t = 0
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'requests.jsonl', 'w') as f:
        for r, t in zip(rows, t_unit):
            f.write(json.dumps(dict(r, t_unit=float(t))) + '\n')
    meta = json.load(open(src / 'meta.json'))
    meta.update(prompts_from=str(src), arrival_seed=a.arrival_seed,
                arrival='poisson, unit rate, redrawn by bench/reschedule.py; replay scales t_unit by 1/rate')
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    print(json.dumps(dict(out=str(out), n=len(rows), arrival_seed=a.arrival_seed, t_unit_at_315=float(t_unit[min(314, len(rows) - 1)]))))


if __name__ == '__main__':
    main()
