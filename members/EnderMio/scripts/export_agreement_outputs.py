"""Export the greedy outputs behind the output-agreement numbers of the final report (Section 3).

The raw per-request logs of the RTX 3090 runs (about 2 GB) are not in git. The agreement check only needs, for each
server, one output per request: the one from the least-loaded cell that served it, as `bench/agreement.py` pools them.
This script writes exactly those outputs, for every server that replayed the shared prompt set `traces/ic_main_n800`
(repetitions 1 and 2, and the repetition-3 microbenchmark servers), to one gzipped JSON-lines file.

Usage (run once, where the raw results are):
  python members/EnderMio/scripts/export_agreement_outputs.py RUNS_ROOT \
      --out members/EnderMio/agreement/outputs_ic_main_n800.jsonl.gz
RUNS_ROOT holds main-rep1/, main-rep2/ and main-rep3b/, each with results/run_*/ as the jobs returned them.
"""
import argparse
import gzip
import json
from pathlib import Path

JOBS = ('main-rep1', 'main-rep2', 'main-rep3b')
TRACE = 'traces/ic_main_n800'
CELLS = ('rate*', 'conc*')


def cell_key(name):
    return float(name[4:])


def pooled(sdir):
    """{id: (cell, completion_tokens, text)}: per request, the least-loaded cell with a successful output."""
    out = {}
    cdirs = sorted((p for pat in CELLS for p in sdir.glob(pat)), key=lambda p: cell_key(p.name))
    for cdir in cdirs:
        f = cdir / 'requests.jsonl'
        if not f.exists():
            continue
        seen = set()
        with open(f) as fh:
            for line in fh:
                r = json.loads(line)
                if r['error'] or r['finish_reason'] not in ('stop', 'length') or r['id'] in seen:
                    continue
                seen.add(r['id'])
                out.setdefault(r['id'], (cdir.name, r['completion_tokens'], r['text']))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    root = Path(a.root)
    n = 0
    with gzip.open(a.out, 'wt', encoding='utf-8') as fh:
        for job in JOBS:
            for run in sorted(p for p in (root / job / 'results').glob('run_*') if p.is_dir()):
                plan = json.loads((run / 'plan.json').read_text())
                for s in plan['servers']:
                    if s.get('trace', plan['trace']) != TRACE or not (run / s['name']).is_dir():
                        continue
                    for rid, (cell, ntok, text) in sorted(pooled(run / s['name']).items()):
                        fh.write(json.dumps(dict(job=job, run=run.name, server=s['name'], id=rid, cell=cell,
                                                 completion_tokens=ntok, text=text), ensure_ascii=False) + '\n')
                        n += 1
    print(f'{n} outputs written to {a.out}')


if __name__ == '__main__':
    main()
