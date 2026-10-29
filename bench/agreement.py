"""Greedy-output agreement: does SD reproduce AR's outputs, measured against how often AR disagrees with itself?

Greedy SD is lossless only in exact arithmetic. In practice the target model's logits depend on the batch (kernel choice,
reduction order in BF16) and SD verifies k + 1 tokens per step, so outputs can diverge where two tokens are nearly tied.
The baseline is AR against AR: the same prompt served at different loads (cells of one server) or by different servers.

For two sets of outputs keyed by request id (same trace), report over the shared ids: exact-match rate, and for mismatches
the relative position of the first differing character (0 = differs at once, 1 = differs only at the end).

Usage: python bench/agreement.py RUN_DIR [RUN_DIR ...] --ref ar_full [--out FILE]
  RUN_DIR holds one directory per server (run_log.json), each with rate*/ (open loop) or conc*/ (closed loop)
  requests.jsonl cells. Servers are named <method>_<setting>; a server name may appear in several RUN_DIRs
  (e.g. repetitions), which are then kept apart.
"""
import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np


CELLS = ('rate*', 'conc*')  # open-loop and closed-loop cell directories; both prefixes are four characters


def outputs(sdir):
    """{cell: {id: text}} for successful requests of one server, keyed by the cell's rate or concurrency."""
    out = {}
    for cdir in sorted(p for pat in CELLS for p in Path(sdir).glob(pat)):
        f = cdir / 'requests.jsonl'
        if not f.exists():
            continue
        # the closed loop replays the trace cyclically, so a request id can appear several times: keep its first output
        texts = {}
        with open(f) as fh:
            for line in fh:
                r = json.loads(line)
                if not r['error'] and r['finish_reason'] in ('stop', 'length'):
                    texts.setdefault(r['id'], r['text'])
        out[cdir.name[4:]] = texts
    return out


def compare(a, b):
    ids = sorted(set(a) & set(b))
    if not ids:
        return None
    pos = []
    for i in ids:
        x, y = a[i], b[i]
        if x != y:
            n = min(len(x), len(y)); k = next((j for j in range(n) if x[j] != y[j]), n)
            pos.append(k / max(len(x), len(y), 1))
    return dict(n=len(ids), exact=1 - len(pos) / len(ids), first_diff_median=float(np.median(pos)) if pos else None)


def pooled(a_cells, b_cells):
    """One output per id per side: the least-loaded cell that has it (lowest rate or concurrency, so least batching)."""
    def pick(cells):
        d = {}
        for rate in sorted(cells, key=float):
            for i, t in cells[rate].items():
                d.setdefault(i, t)
        return d
    return compare(pick(a_cells), pick(b_cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--ref', required=True, help='AR server every other server is compared with')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    servers = {}
    for k, run in enumerate(a.runs):
        for sdir in sorted({p.parent.parent for pat in CELLS for p in Path(run).glob(f'*/{pat}/requests.jsonl')}):
            servers.setdefault(f'{sdir.name}@{k}', outputs(sdir))
    lines = ['## Within one server: the same prompt at different loads', '',
             '| Server | Cell pairs | Shared requests | Exact match | First difference (median position) |', '| --- | ---: | ---: | ---: | ---: |']
    for name, cells in sorted(servers.items()):
        rs = [compare(cells[x], cells[y]) for x, y in combinations(sorted(cells, key=float), 2)]
        rs = [r for r in rs if r]
        if rs:
            n = sum(r['n'] for r in rs); ex = sum(r['exact'] * r['n'] for r in rs) / n
            fd = [r['first_diff_median'] for r in rs if r['first_diff_median'] is not None]
            lines.append(f'| {name} | {len(rs)} | {n} | {ex:.3f} | {np.median(fd):.2f} |' if fd else f'| {name} | {len(rs)} | {n} | {ex:.3f} | — |')
    refs = [s for s in servers if s.split('@')[0] == a.ref]
    lines += ['', f'## Against {a.ref} (each side: the least-loaded cell that served the request)', '',
              '| Server | Reference | Shared requests | Exact match | First difference (median position) |', '| --- | --- | ---: | ---: | ---: |']
    for ref in refs:
        for name in sorted(servers):
            if name == ref:
                continue
            r = pooled(servers[name], servers[ref])
            if r:
                fd = '—' if r['first_diff_median'] is None else f"{r['first_diff_median']:.2f}"
                lines.append(f"| {name} | {ref} | {r['n']} | {r['exact']:.3f} | {fd} |")
    text = '\n'.join(lines) + '\n'
    print(text)
    if a.out:
        Path(a.out).write_text(text)


if __name__ == '__main__':
    main()
