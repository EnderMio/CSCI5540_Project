#!/usr/bin/env python3
"""Reproduce every number, table and figure of the final report from the results committed in this repository.

    python report/reproduce.py              # numbers, tables and figures -> report/output/
    python report/reproduce.py --no-figures

No GPU and no network. Python 3.9 or later with numpy; matplotlib for the figures.

Each number printed in the report is recomputed from the committed per-cell results and compared with the printed value
at the printed precision (a value matches when it rounds to the printed digits). report/output/numbers.md lists every
number with its section, the reproduced value and the file it comes from. Numbers whose underlying data are not in the
repository are listed as NO DATA rather than skipped. The exit status is 1 if a number differs from the report for a
reason not yet listed in report/README.md.

Where the results come from (see report/README.md for how each was produced on the GPUs):
  H200     reports/h200/<plan>/cells.json (closed loop, one summary per server and concurrency) and
           reports/h200/calib_<target>/calibration.json (open loop); written by scripts/run_h200.sh report
  RTX 3090 members/EnderMio/summaries/*.csv (one row per server and rate or concurrency; bench/export_summaries.py)
           and members/EnderMio/agreement/outputs_ic_main_n800.jsonl.gz (greedy outputs for the agreement check)
  RTX 4060 members/KleinBlueC/rtx4060_profiling/ (Qihang Chen's profiling repository, imported at commit 1b5eeba) and
           members/KleinBlueC/cudagraph_followup/ (the CUDA-graph cohort, from the 4060 paper's data package)
"""
import argparse
import csv
import gzip
import json
import math
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'bench'))
import criterion  # noqa: E402  (the repository's own analysis code, reused rather than re-implemented)
import speedup  # noqa: E402
import steptime  # noqa: E402

OUT = ROOT / 'report' / 'output'
H200 = ROOT / 'reports' / 'h200'
S3090 = ROOT / 'members' / 'EnderMio' / 'summaries'
AGREE = ROOT / 'members' / 'EnderMio' / 'agreement' / 'outputs_ic_main_n800.jsonl.gz'
P4060 = ROOT / 'members' / 'KleinBlueC' / 'rtx4060_profiling' / 'experiments' / 'hierarchical_profile' / 'results'
L0_EAGLE3 = P4060 / 'L0_end_to_end' / 'benchmark' / 'eagle3' / 'cell_summary.csv'
WARM3 = P4060 / 'repeatability' / 'instructcoder_b8k8_warm3_20261209' / 'B2_B8_comparison'
# The RTX 4060 CUDA-graph follow-up cohort (graph vs. eager no-graph control on the same prompts), and the per-position
# acceptance shown in Figure 4b, which survives only as values transcribed from the 4060 presentation (slide 31).
CUDAGRAPH = ROOT / 'members' / 'KleinBlueC' / 'cudagraph_followup'
ACC_POS = CUDAGRAPH / 'transcribed' / 'acceptance_by_draft_position_transcribed.csv'

# KV bytes per token, from the models' config.json (layers x KV heads x head dim x 2 tensors x 2 bytes).
KV_BYTES = {'Qwen3-4B': 36 * 8 * 128 * 2 * 2, 'Qwen3-0.6B': 28 * 8 * 128 * 2 * 2}
GIB = 2 ** 30


# ----------------------------------------------------------------------------------------------------------- checks

class Ledger:
    """Every number of the report: the printed value, the reproduced value and whether they agree."""

    def __init__(self):
        self.rows, self.section = [], ''

    def sec(self, name):
        self.section = name

    @staticmethod
    def parse(text):
        core = text.replace(',', '').replace('%', '').replace('×', '').replace('−', '-').strip()
        decimals = len(core.split('.')[1]) if '.' in core else 0
        return float(core), decimals

    def _add(self, what, reported, ours, status, src, note=''):
        self.rows.append(dict(section=self.section, what=what, reported=reported, ours=ours, status=status, src=src,
                              note=note))

    def num(self, what, reported, value, src, tol=None, note='', known=None):
        """`reported` as printed (string); `value` in the same unit. Matches when it rounds to the printed digits,
        or lies within `tol` for numbers the report gives as approximate. `known` explains a difference that is
        listed in report/README.md; it is still shown, as 'DIFF (known)', but does not fail the run."""
        if value is None:
            return self._add(what, reported, '—', 'NO DATA', src, note)
        r, d = self.parse(reported)
        tol = 0.5 * 10 ** -d + 1e-9 if tol is None else tol
        shown = f'{value:,.{d}f}' if ',' in reported else f'{value:.{d}f}'
        ok = abs(value - r) <= tol
        if not ok and known:
            note = '; '.join(x for x in (note, known) if x)
        self._add(what, reported, shown, 'ok' if ok else 'DIFF (known)' if known else 'DIFF', src, note)

    def rng(self, what, lo, hi, values, src, note=''):
        """A printed range 'lo–hi' against the smallest and largest of `values`."""
        values = [v for v in values if v is not None]
        if not values:
            return self._add(what, f'{lo}–{hi}', '—', 'NO DATA', src, note)
        (l, d0), (h, d1) = self.parse(lo), self.parse(hi)
        a, b = min(values), max(values)
        ok = abs(a - l) <= 0.5 * 10 ** -d0 + 1e-9 and abs(b - h) <= 0.5 * 10 ** -d1 + 1e-9
        self._add(what, f'{lo}–{hi}', f'{a:.{d0}f}–{b:.{d1}f}', 'ok' if ok else 'DIFF', src, note)

    def fact(self, what, reported, ok, shown, src, note=''):
        """A qualitative statement checked against the data."""
        self._add(what, reported, shown, 'ok' if ok else 'DIFF', src, note)

    def missing(self, what, reported, src, note=''):
        self._add(what, reported, '—', 'NO DATA', src, note)

    def transcribed(self, what, reported, value, src, ok, note=''):
        """A value that exists only as transcribed from a presentation slide, not as a computed result."""
        self._add(what, reported, value, 'ok (transcribed)' if ok else 'DIFF', src, note)

    def write(self, path):
        counts = defaultdict(int)
        for r in self.rows:
            counts[r['status']] += 1
        lines = ['# Every number in the final report, recomputed', '',
                 'Generated by `python report/reproduce.py`; do not edit by hand. "Report" is the value as printed, '
                 '"Reproduced" the value computed from the committed results at the same precision. '
                 '`ok`: they agree; `DIFF (known)`: they do not, for the reason given (report/README.md, '
                 '"Known differences and gaps"); `DIFF`: they do not and nobody has explained why yet; '
                 '`ok (transcribed)`: the value matches a number transcribed from a presentation slide, the only '
                 'record that was kept; `NO DATA`: the data behind the number are not in the repository.', '',
                 'Totals: ' + ', '.join(f'{k} {v}' for k, v in sorted(counts.items())), '']
        section = None
        for r in self.rows:
            if r['section'] != section:
                section = r['section']
                lines += ['', f'## {section}', '', '| Quantity | Report | Reproduced | Status | Source |',
                          '| --- | ---: | ---: | --- | --- |']
            what = r['what'] + (f' ({r["note"]})' if r['note'] else '')
            lines.append(f"| {what} | {r['reported']} | {r['ours']} | {r['status']} | {r['src']} |")
        path.write_text('\n'.join(lines) + '\n')
        return counts


def rel(p):
    return str(Path(p).relative_to(ROOT))


def read_csv(path):
    with open(path, newline='', encoding='utf-8-sig') as fh:
        return list(csv.DictReader(fh))


# ------------------------------------------------------------------------------------------------------------ H200

def h200_plan(name):
    return json.loads((H200 / name / 'cells.json').read_text())


def h200_cells(name):
    """{server: {B: summary}} of one Tier A plan, as bench/speedup.py loads them from a run directory."""
    return {s: {int(b): c for b, c in (v.get('cells') or {}).items()} for s, v in h200_plan(name).items()
            if v.get('cells')}


def kv_tokens(plan, server):
    return float(h200_plan(plan)[server]['capacity']['kv_cache_tokens'].replace(',', ''))


class Speedup:
    """tau / c / S and the tokens/s ratio per server and B, against the plan's AR server (bench/speedup.py)."""

    def __init__(self, plan, ref):
        self.plan, self.ref = plan, ref
        self.data = h200_cells(plan)

    def cell(self, server, b):
        s, r = self.data[server][b], self.data[self.ref][b]
        tau = s.get('tau_obs') or 1.0
        c = s['step_ms'] / r['step_ms']
        return dict(tau=tau, c=c, S=tau / c, ratio=s['tokens_per_s'] / r['tokens_per_s'], step_ms=s['step_ms'],
                    running=s['running_mean'], preemptions=s['preemptions'], tps=s['tokens_per_s'],
                    kv_max=s['kv_usage_max'])

    def ratio(self, server, b):
        return 1.0 if server == self.ref else self.cell(server, b)['ratio']

    def bstar(self, server):
        pts = [(b, self.cell(server, b)['S']) for b in sorted(self.data[self.ref]) if b in self.data[server]]
        return speedup.crossover(pts)

    def servers(self):
        return sorted(s for s in self.data if s != self.ref and s.endswith(self.ref[2:]))


def regenerate_h200_tables(ledger):
    """Write each Tier A plan's cells.json back into the run-directory layout and rerun bench/speedup.py and
    bench/steptime.py on it; the outputs must equal the committed speedup.md and steptime.md."""
    tmp = Path(tempfile.mkdtemp(prefix='h200-'))
    same = []
    try:
        for d in sorted(H200.glob('tierA_*')):
            for server, cells in h200_cells(d.name).items():
                for b, s in cells.items():
                    p = tmp / d.name / server / f'conc{b}'
                    p.mkdir(parents=True, exist_ok=True)
                    (p / 'summary.json').write_text(json.dumps(s))
            kv = d.name.rsplit('_', 1)[1]
            setting = d.name.rsplit('_', 2)[1]
            ref = f'ar_{setting}_fp8' if kv == 'fp8' else f'ar_{setting}'
            for tool in ('speedup', 'steptime'):
                out = tmp / f'{d.name}.{tool}.md'
                subprocess.run([sys.executable, str(ROOT / 'bench' / f'{tool}.py'), str(tmp / d.name), '--ref', ref,
                                '--out', str(out)], check=True, capture_output=True, cwd=ROOT / 'bench')
                same.append((d.name, tool, out.read_text() == (d / f'{tool}.md').read_text()))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    bad = [f'{n} {t}' for n, t, ok in same if not ok]
    ledger.fact('speedup.md and steptime.md of all 10 Tier A plans, regenerated from cells.json with bench/',
                'identical', not bad, 'identical' if not bad else 'differ: ' + ', '.join(bad), 'reports/h200/tierA_*/')


def h200_numbers(L):
    f8 = Speedup('tierA_qwen3-8b_full_auto', 'ar_full')
    awq = Speedup('tierA_qwen3-8b-awq_full_auto', 'ar_full')
    f32 = Speedup('tierA_qwen3-32b_full_auto', 'ar_full')
    m22 = Speedup('tierA_qwen3-8b_m22_auto', 'ar_m22')
    awq22 = Speedup('tierA_qwen3-8b-awq_m22_auto', 'ar_m22')
    m8 = Speedup('tierA_qwen3-8b-awq_m8_auto', 'ar_m8')
    m80 = Speedup('tierA_qwen3-32b_m80_auto', 'ar_m80')
    fp8_8 = Speedup('tierA_qwen3-8b_full_fp8', 'ar_full_fp8')
    fp8_32 = Speedup('tierA_qwen3-32b_full_fp8', 'ar_full_fp8')
    src8 = rel(H200 / 'tierA_qwen3-8b_full_auto' / 'cells.json')
    src32 = rel(H200 / 'tierA_qwen3-32b_full_auto' / 'cells.json')
    srcawq = rel(H200 / 'tierA_qwen3-8b-awq_full_auto' / 'cells.json')
    src22 = rel(H200 / 'tierA_qwen3-8b_m22_auto' / 'cells.json')
    bs = [1, 4, 16, 64, 256]

    L.sec('Abstract')
    L.num('H200, Qwen3-8B, B=1: DFlash throughput vs AR', '3.31', f8.ratio('dflash_k16_full', 1), src8)
    L.num('H200, B=64: EAGLE-3 (leader) throughput vs AR', '1.30', f8.ratio('eagle3_k2_full', 64), src8)
    best64 = max(f8.servers(), key=lambda s: f8.ratio(s, 64))
    L.fact('H200, B=64: EAGLE-3 leads', 'EAGLE-3', best64.startswith('eagle3'), best64, src8)
    L.num('22 GiB cap: EAGLE-3 KV capacity as a share of AR\'s (%)', '53',
          100 * kv_tokens('tierA_qwen3-8b_m22_auto', 'eagle3_k2_m22') / kv_tokens('tierA_qwen3-8b_m22_auto', 'ar_m22'),
          src22)
    L.num('22 GiB cap: EAGLE-3 throughput vs AR, B=64', '0.88', m22.ratio('eagle3_k2_m22', 64), src22)

    L.sec('Table 1 (testbed settings)')
    plan = json.loads((H200 / 'tierA_qwen3-8b_full_auto' / 'plan.json').read_text())
    conc = sorted({b for s in plan['servers'] for b in s.get('concurrency', [])})
    L.fact('H200 closed loop: concurrencies; seconds per cell', '{1, 4, 16, 64, 256}; 60 s',
           conc == bs and plan['bench_s'] == 60, f'{conc}; {plan["bench_s"]} s', rel(H200 / 'tierA_qwen3-8b_full_auto' / 'plan.json'))
    cal = json.loads((H200 / 'calib_qwen3-8b' / 'plan.json').read_text())
    rates = sorted({r for s in cal['servers'] for r in s['rates']})
    L.fact('H200 open loop: arrival rates (req/s)', '1–40', (rates[0], rates[-1]) == (1, 40),
           f'{rates[0]}–{rates[-1]}', rel(H200 / 'calib_qwen3-8b' / 'plan.json'))
    rep4 = json.loads((ROOT / 'members/EnderMio/plans/main_rep4_a.json').read_text())
    L.fact('RTX 3090 open loop: seconds per rate; max output tokens', '90 s; 1,024',
           rep4['duration_s'] == 90 and rep4['max_tokens'] == 1024, f'{rep4["duration_s"]} s; {rep4["max_tokens"]}',
           'members/EnderMio/plans/main_rep4_a.json')

    L.sec('4.1 How concurrency changes the ranking on the H200')
    for what, server, b, rep in [('DFlash k=8, B=1', 'dflash_k8_full', 1, '3.10'), ('DFlash k=16, B=1', 'dflash_k16_full', 1, '3.31'),
                                 ('EAGLE-3 k=4, B=1', 'eagle3_k4_full', 1, '1.74'), ('n-gram k=8, B=1', 'ngram_gpu_k8_full', 1, '1.34')]:
        L.num(f'Qwen3-8B {what}: throughput vs AR', rep, f8.ratio(server, b), src8)
    L.num('B* DFlash k=8', '105', f8.bstar('dflash_k8_full'), src8, tol=0.5)
    L.num('B* DFlash k=16', '48', f8.bstar('dflash_k16_full'), src8, tol=0.5)
    L.fact('DFlash trails EAGLE-3 at B=64', 'trails', f8.ratio('dflash_k8_full', 64) < f8.ratio('eagle3_k2_full', 64)
           and f8.ratio('dflash_k16_full', 64) < f8.ratio('eagle3_k2_full', 64),
           f"{f8.ratio('dflash_k8_full', 64):.2f}, {f8.ratio('dflash_k16_full', 64):.2f} vs {f8.ratio('eagle3_k2_full', 64):.2f}", src8)
    for what, sp, rep in [('Qwen3-8B', f8, '207'), ('Qwen3-8B-AWQ', awq, '191'), ('Qwen3-32B', f32, '180')]:
        L.num(f'B* EAGLE-3 k=2, {what}', rep, sp.bstar('eagle3_k2_full'), rel(H200 / sp.plan / 'cells.json'), tol=0.5)
    for k, rep in [(2, '207'), (4, '84'), (8, '36')]:
        L.num(f'B* EAGLE-3 k={k}, Qwen3-8B', rep, f8.bstar(f'eagle3_k{k}_full'), src8, tol=0.5)
    L.num('B* n-gram k=2 ("near 61")', '61', f8.bstar('ngram_gpu_k2_full'), src8, tol=0.5)
    L.num('SuffixDecoding k=16, B=256: throughput vs AR', '1.30', f8.ratio('suffix_k16_full', 256), src8)
    L.num('Tokens per step, 0.6B draft model k=2 (all B)', '2.4', statistics.mean(f8.cell('draft_k2_full', b)['tau'] for b in bs), src8)
    L.num('Tokens per step, EAGLE-3 k=2 (all B)', '1.9', statistics.mean(f8.cell('eagle3_k2_full', b)['tau'] for b in bs), src8)
    slow = [(sp.plan, b) for sp in (f8, awq) for b in bs if sp.ratio('draft_k2_full', b) >= 1]
    L.fact('0.6B draft model k=2 slower than AR at every B, both 8B targets', 'every B', not slow,
           'every B' if not slow else f'not at {slow}', f'{src8}, {srcawq}')
    L.num('Qwen3-32B, 0.6B draft model, B=16: throughput vs AR', '1.85', f32.ratio('draft_k2_full', 16), src32)
    L.num('Qwen3-32B, 0.6B draft model, B=64: throughput vs AR', '1.36', f32.ratio('draft_k2_full', 64), src32)
    top = [max(f32.servers(), key=lambda s: f32.ratio(s, b)) for b in (16, 64)]
    L.fact('Qwen3-32B: the draft model is the fastest configuration at B=16 and 64', 'draft_k2', top == ['draft_k2_full'] * 2,
           ', '.join(top), src32)
    ar1 = f8.data['ar_full'][1]['step_ms']
    extra = f8.cell('draft_k2_full', 1)['step_ms'] - ar1
    L.num('Qwen3-8B, B=1: extra step time of the 0.6B draft model (ms)', '12.3', extra, src8)
    L.num('... in AR steps', '2.4', extra / ar1, src8)
    ar32 = f32.data['ar_full'][1]['step_ms']
    extra32 = f32.cell('draft_k2_full', 1)['step_ms'] - ar32
    L.num('Qwen3-32B, B=1: extra step time of the 0.6B draft model ("about 4 ms")', '4', extra32, src32, tol=0.5)
    L.num('... as a share of an AR step ("one fifth")', '0.2', extra32 / ar32, src32, tol=0.025)
    L.num('k=2, B=1 tokens per step: EAGLE-3, AWQ', '1.91', awq.cell('eagle3_k2_full', 1)['tau'], srcawq)
    L.num('k=2, B=1 tokens per step: EAGLE-3, BF16', '1.90', f8.cell('eagle3_k2_full', 1)['tau'], src8)
    L.num('k=2, B=1 tokens per step: draft model, AWQ', '2.38', awq.cell('draft_k2_full', 1)['tau'], srcawq)
    L.num('k=2, B=1 tokens per step: draft model, BF16', '2.37', f8.cell('draft_k2_full', 1)['tau'], src8)

    def peak(target, method):
        d = json.loads((H200 / f'calib_{target}' / 'calibration.json').read_text())
        return max(v['primary']['goodput_rps'] for k, v in d['cells'].items() if k.split('@')[0] == method)

    for target, rep_ar, rep_e in [('qwen3-8b', '16.2', '23.5'), ('qwen3-8b-awq', '8.1', '16.2'), ('qwen3-32b', '4.6', '8.1')]:
        src = rel(H200 / f'calib_{target}' / 'calibration.json')
        L.num(f'{target}: peak goodput, AR (req/s)', rep_ar, peak(target, 'ar'), src,
              known='4.546 req/s, printed as 4.6 in the report' if target == 'qwen3-32b' else None)
        L.num(f'{target}: peak goodput, EAGLE-3 (req/s)', rep_e, peak(target, 'eagle3_k2'), src)
    L.num('qwen3-32b: peak goodput, 0.6B draft model (req/s)', '8.1', peak('qwen3-32b', 'draft_k2'),
          rel(H200 / 'calib_qwen3-32b' / 'calibration.json'))
    cal8 = json.loads((H200 / 'calib_qwen3-8b' / 'calibration.json').read_text())
    srccal = rel(H200 / 'calib_qwen3-8b' / 'calibration.json')
    L.num('DFlash TPOT at light load, 1 req/s (ms)', '1.5', 1000 * cal8['cells']['dflash_k8@1']['primary']['tpot_p50'], srccal)
    L.num('AR TPOT at light load, 1 req/s (ms)', '5.2', 1000 * cal8['cells']['ar@1']['primary']['tpot_p50'], srccal)
    tpot_slo = cal8['slos']['primary'][1]
    over = sorted(float(k.split('@')[1]) for k, v in cal8['cells'].items()
                  if k.startswith('dflash_k8@') and v['primary']['tpot_p50'] > tpot_slo)
    L.fact('DFlash exceeds the TPOT limit from 24 req/s up', '≥ 24 req/s', over == [24.0, 32.0, 40.0],
           f'at {over} req/s (limit {1000 * tpot_slo:.1f} ms)', srccal)
    L.fact('DFlash peak goodput matches AR\'s', 'matches', round(peak('qwen3-8b', 'dflash_k8'), 1) == round(peak('qwen3-8b', 'ar'), 1),
           f"{peak('qwen3-8b', 'dflash_k8'):.2f} vs {peak('qwen3-8b', 'ar'):.2f}", srccal)

    L.sec('Table 2 (tau / c / S, H200, Qwen3-8B BF16)')
    t2 = {'n-gram k=2': 'ngram_gpu_k2_full', 'EAGLE-3 k=2': 'eagle3_k2_full', 'EAGLE-3 k=8': 'eagle3_k8_full',
          'DFlash k=8': 'dflash_k8_full', 'Draft 0.6B k=2': 'draft_k2_full'}
    printed = {
        'n-gram k=2': ['1.27 / 1.01 / 1.25', '1.30 / 1.05 / 1.24', '1.30 / 1.31 / 0.99', '1.30 / 1.81 / 0.72'],
        'EAGLE-3 k=2': ['1.90 / 1.11 / 1.71', '1.91 / 1.16 / 1.65', '1.91 / 1.47 / 1.30', '1.91 / 2.03 / 0.95'],
        'EAGLE-3 k=8': ['2.13 / 1.40 / 1.53', '2.21 / 1.59 / 1.39', '2.21 / 3.06 / 0.72', '2.21 / 4.65 / 0.48'],
        'DFlash k=8': ['3.80 / 1.20 / 3.16', '3.87 / 1.51 / 2.56', '3.86 / 3.35 / 1.15', '3.87 / 5.32 / 0.73'],
        'Draft 0.6B k=2': ['2.37 / 3.37 / 0.70', '2.42 / 3.24 / 0.75', '2.41 / 2.88 / 0.84', '2.42 / 2.86 / 0.85']}
    table2 = ['| Method | B=1 | B=16 | B=64 | B=256 |', '| --- | ---: | ---: | ---: | ---: |']
    gap = 0.0
    for name, server in t2.items():
        row = []
        for b, rep in zip((1, 16, 64, 256), printed[name]):
            c = f8.cell(server, b)
            ours = f"{c['tau']:.2f} / {c['c']:.2f} / {c['S']:.2f}"
            row.append(ours)
            gap = max(gap, abs(round(c['S'], 2) - round(c['ratio'], 2)))
            L.fact(f'{name}, B={b}', rep, ours == rep, ours, src8)
        table2.append(f'| {name} | ' + ' | '.join(row) + ' |')
    L.num('Largest |S - tokens/s ratio| in Table 2', '0.06', gap, src8, tol=0.005)
    (OUT / 'table2.md').write_text('Table 2. tau / c / S on the full H200, Qwen3-8B (BF16).\n\n' + '\n'.join(table2) + '\n')

    L.sec('4.2 The cost of verification')
    data = f8.data
    names = speedup.select_servers(data, 'ar_full')
    cells = steptime.rows(data, 'ar_full', names)
    (a, b_, cv), d, rmse = steptime.fit(cells)
    L.num('Closed-loop cells in the fit', '70', len(cells), src8)
    L.num('Fit RMSE (ms)', '3.5', rmse, src8)
    L.num('a (ms)', '4.75', a, src8)
    L.num('b (ms)', '0.016', b_, src8)
    L.num('c_v (ms)', '0.029', cv, src8)
    L.num('d, EAGLE-3 k=2 (ms)', '0.38', d['eagle3_k2_full'], src8)
    L.num('d, DFlash k=8 (ms)', '2.3', d['dflash_k8_full'], src8)
    L.num('d, draft model k=2 (ms)', '12.1', d['draft_k2_full'], src8)
    # The text works with the printed (rounded) coefficients: a / c_v = 4.75 / 0.029.
    tok = 4.75 / 0.029
    L.num('Verified tokens per step where verification equals weight streaming, a / c_v ("≈ 160")', '160', tok, src8,
          tol=5, note='from the printed a and c_v; unrounded fit gives %.1f' % (a / cv))
    L.num('... reached by EAGLE-3 k=2 at about this many requests', '55', tok / 3, src8, tol=0.5,
          note='%.1f from the unrounded fit' % (a / cv / 3))
    L.num('... reached by DFlash k=8 at about this many requests', '18', tok / 9, src8, tol=0.5)
    L.rng('DFlash k=8 tokens per step, B=1 to 256 ("near 3.9")', '3.8', '3.9', [f8.cell('dflash_k8_full', b)['tau'] for b in bs], src8)
    L.num('DFlash k=8 relative step cost c, B=1', '1.20', f8.cell('dflash_k8_full', 1)['c'], src8)
    L.num('DFlash k=8 relative step cost c, B=256', '5.32', f8.cell('dflash_k8_full', 256)['c'], src8)
    L.num('Draft model c, B=1', '3.37', f8.cell('draft_k2_full', 1)['c'], src8)
    L.num('Draft model c, B=256', '2.86', f8.cell('draft_k2_full', 256)['c'], src8)
    L.num('Draft model tokens per step (B=256)', '2.42', f8.cell('draft_k2_full', 256)['tau'], src8)
    for b in (1, 64):
        L.num(f'DFlash k=8 -> 16: extra committed tokens per step, B={b} ("about 0.4")', '0.4',
              f8.cell('dflash_k16_full', b)['tau'] - f8.cell('dflash_k8_full', b)['tau'], src8)
    L.num('DFlash k=8 step at B=1 (ms)', '6.2', f8.cell('dflash_k8_full', 1)['step_ms'], src8)
    L.num('DFlash k=16 step at B=1 (ms)', '6.3', f8.cell('dflash_k16_full', 1)['step_ms'], src8)
    L.num('DFlash k=8 step at B=64 (ms)', '23.4', f8.cell('dflash_k8_full', 64)['step_ms'], src8)
    L.num('DFlash k=16 step at B=64 (ms)', '39.3', f8.cell('dflash_k16_full', 64)['step_ms'], src8)
    L.num('DFlash k=8, B=64: throughput vs AR', '1.14', f8.ratio('dflash_k8_full', 64), src8)
    L.num('DFlash k=16, B=64: throughput vs AR', '0.74', f8.ratio('dflash_k16_full', 64), src8)
    L.num('Extra step time of the 8 extra positions, B=64 ("almost 16 ms")', '16',
          f8.cell('dflash_k16_full', 64)['step_ms'] - f8.cell('dflash_k8_full', 64)['step_ms'], src8)
    L.num('AR step time, H200, Qwen3-8B, B=1 (ms)', '5.2', f8.data['ar_full'][1]['step_ms'], src8)
    L.num('AR step time, H200, Qwen3-8B, B=64 (ms)', '7.0', f8.data['ar_full'][64]['step_ms'], src8)
    L.num('DFlash k=8 at 22 GiB, B=64: tau / c per running request', '2.38', m22.cell('dflash_k8_m22', 64)['S'], src22)
    L.num('DFlash k=8 at 22 GiB, B=64: throughput vs AR', '0.75', m22.ratio('dflash_k8_m22', 64), src22)

    L.sec('Table 3 (memory pressure on the H200)')
    t3 = [('AR', 'ar', ['791,744', '35,008', '1.00', '1.00', '10']),
          ('n-gram k=2', 'ngram_gpu_k2', ['789,248', '32,512', '0.99', '0.98', '169']),
          ('EAGLE-3 k=2', 'eagle3_k2', ['754,960', '18,688', '1.30', '0.88', '1,914']),
          ('Draft 0.6B k=2', 'draft_k2', ['439,328', '13,664', '0.83', '0.39', '833']),
          ('DFlash k=8', 'dflash_k8', ['673,936', '9,472', '1.14', '0.75', '1,566'])]
    drops = {'n-gram k=2': '7', 'EAGLE-3 k=2': '47', 'Draft 0.6B k=2': '61', 'DFlash k=8': '73'}
    table3 = ['| Method | KV full GPU | KV 22 GiB | Speedup B=64 full | Speedup B=64 22 GiB | Preemptions 22 GiB |',
              '| --- | ---: | ---: | ---: | ---: | ---: |']
    kv_ar22 = kv_tokens('tierA_qwen3-8b_m22_auto', 'ar_m22')
    for name, m, rep in t3:
        kf, k22 = kv_tokens('tierA_qwen3-8b_full_auto', f'{m}_full'), kv_tokens('tierA_qwen3-8b_m22_auto', f'{m}_m22')
        sf, s22 = f8.ratio(f'{m}_full', 64), m22.ratio(f'{m}_m22', 64)
        pre = m22.data[f'{m}_m22'][64]['preemptions']
        for what, r, v, src in [('KV tokens, full GPU', rep[0], kf, src8), ('KV tokens, 22 GiB', rep[1], k22, src22),
                                ('speedup at B=64, full GPU', rep[2], sf, src8), ('speedup at B=64, 22 GiB', rep[3], s22, src22),
                                ('preemptions at 22 GiB, B=64', rep[4], pre, src22)]:
            L.num(f'{name}: {what}', r, v, src)
        if name in drops:
            L.num(f'{name}: KV at 22 GiB relative to AR (% lower)', drops[name], 100 * (1 - k22 / kv_ar22), src22)
        table3.append(f'| {name} | {kf:,.0f} | {k22:,.0f} | {sf:.2f} | {s22:.2f} | {pre:,.0f} |')
    srcm8 = rel(H200 / 'tierA_qwen3-8b-awq_m8_auto' / 'cells.json')
    for m, rep in [('ar', '10,336'), ('ngram_gpu_k2', '7,792'), ('suffix_k8', '6,672')]:
        L.num(f'Qwen3-8B-AWQ at 8 GiB: KV tokens, {m}', rep, kv_tokens('tierA_qwen3-8b-awq_m8_auto', f'{m}_m8'), srcm8)
    started = sorted(h200_plan('tierA_qwen3-8b-awq_m8_auto'))
    L.fact('8 GiB: only AR and the two model-free methods start', 'AR, n-gram, SuffixDecoding',
           {s.split('_m8')[0] for s in started} == {'ar', 'ngram_gpu_k2', 'suffix_k8'}, ', '.join(s for s in started if 'warmup' not in s), srcm8)
    retest = (ROOT / 'docs' / 'H200_RETEST.md').read_text()
    for what, name, rep in [('EAGLE-3', 'EAGLE3', '-1.25'), ('draft model', 'draft', '-1.08'), ('DFlash', 'DFlash', '-3.08')]:
        L.fact(f'8 GiB: KV budget left after loading, {what} (GiB)', rep, f'{name} {rep}' in retest, f'{rep} (as recorded)',
               'docs/H200_RETEST.md, "AWQ at 8 GiB fits no drafter"', note='from the H200 retest log, which is not in git')
    L.num('8 GiB, B=64: n-gram throughput vs AR', '0.85', m8.ratio('ngram_gpu_k2_m8', 64), srcm8)
    (OUT / 'table3.md').write_text('Table 3. Qwen3-8B (BF16) at B=64, full H200 vs a 22 GiB ceiling.\n\n' + '\n'.join(table3) + '\n')

    L.sec('4.3 How the KV budget changes throughput (H200)')
    L.num('EAGLE-3 preemptions at 22 GiB, B=64', '1,914', m22.data['eagle3_k2_m22'][64]['preemptions'], src22)
    L.num('AR preemptions at 22 GiB, B=64', '10', m22.data['ar_m22'][64]['preemptions'], src22)
    dev = max(abs(f8.ratio('eagle3_k2_full', b) - m22.ratio('eagle3_k2_m22', b)) for b in (1, 4, 16))
    L.num('B <= 16: largest change of EAGLE-3\'s relative throughput from the cap ("at most 0.02")', '0.02', dev, src22, tol=0.0049)
    src80 = rel(H200 / 'tierA_qwen3-32b_m80_auto' / 'cells.json')
    L.num('Qwen3-32B at 80 GiB: EAGLE-3 KV tokens (thousands)', '49', kv_tokens('tierA_qwen3-32b_m80_auto', 'eagle3_k2_m80') / 1e3, src80)
    L.num('Qwen3-32B at 80 GiB: draft model KV tokens (thousands)', '38', kv_tokens('tierA_qwen3-32b_m80_auto', 'draft_k2_m80') / 1e3, src80)
    above = [m80.ratio(s, 64) for s in ('eagle3_k2_m80', 'draft_k2_m80')]
    L.fact('Qwen3-32B at 80 GiB, B=64: EAGLE-3 and the draft model above AR', 'both above', min(above) > 1,
           ', '.join(f'{x:.2f}' for x in above), src80)
    for what, server, rep in [('AR', 'ar_m22', '63.5'), ('EAGLE-3', 'eagle3_k2_m22', '40.9'), ('DFlash', 'dflash_k8_m22', '20.1')]:
        L.num(f'22 GiB, B=64: mean running requests, {what}', rep, m22.data[server][64]['running_mean'], src22)
    run_ar = m22.data['ar_m22'][64]['running_mean']
    for what, server, rep_s, rep_x in [('DFlash', 'dflash_k8_m22', '2.38', '0.75'), ('EAGLE-3', 'eagle3_k2_m22', '1.37', '0.88')]:
        c = m22.cell(server, 64)
        L.num(f'{what}: per-request speedup tau/c at 22 GiB, B=64', rep_s, c['S'], src22)
        L.num(f'{what}: tau/c x running share', rep_x, c['S'] * c['running'] / run_ar, src22)
        L.num(f'{what}: observed throughput ratio', rep_x, c['ratio'], src22)
    L.num('SuffixDecoding k=8 at 22 GiB: KV tokens', '33,632', kv_tokens('tierA_qwen3-8b_m22_auto', 'suffix_k8_m22'), src22)
    L.num('SuffixDecoding k=8 at 22 GiB, B=64: mean running requests', '62.7', m22.data['suffix_k8_m22'][64]['running_mean'], src22)
    L.num('SuffixDecoding k=8 at 22 GiB, B=64: throughput above AR (%)', '21', 100 * (m22.ratio('suffix_k8_m22', 64) - 1), src22)
    srca22 = rel(H200 / 'tierA_qwen3-8b-awq_m22_auto' / 'cells.json')
    L.num('Qwen3-8B-AWQ at 22 GiB: EAGLE-3 KV tokens', '85,152', kv_tokens('tierA_qwen3-8b-awq_m22_auto', 'eagle3_k2_m22'), srca22)
    e = awq22.cell('eagle3_k2_m22', 64)
    L.num('Qwen3-8B-AWQ at 22 GiB, B=64: EAGLE-3 mean running requests', '63.4', e['running'], srca22)
    L.num('Qwen3-8B-AWQ at 22 GiB, B=64: EAGLE-3 preemptions ("no preemptions")', '0', e['preemptions'], srca22)
    L.num('Qwen3-8B-AWQ at 22 GiB, B=64: EAGLE-3 tokens/s', '10,656', e['tps'], srca22)
    L.num('Qwen3-8B-AWQ at 22 GiB, B=64: AR tokens/s', '8,622', awq22.data['ar_m22'][64]['tokens_per_s'], srca22)
    L.num('EAGLE-3 tokens per step at 22 GiB, B=64, AWQ ("about 1.9")', '1.9', e['tau'], srca22)
    L.num('EAGLE-3 tokens per step at 22 GiB, B=64, BF16 ("about 1.9")', '1.9', m22.cell('eagle3_k2_m22', 64)['tau'], src22)

    L.sec('4.3 FP8 KV (H200)')
    srcf8 = rel(H200 / 'tierA_qwen3-8b_full_fp8' / 'cells.json')
    srcf32 = rel(H200 / 'tierA_qwen3-32b_full_fp8' / 'cells.json')
    L.num('Qwen3-8B KV capacity, BF16 KV (million tokens)', '0.79', kv_tokens('tierA_qwen3-8b_full_auto', 'ar_full') / 1e6, src8)
    L.num('Qwen3-8B KV capacity, FP8 KV (million tokens)', '1.58', kv_tokens('tierA_qwen3-8b_full_fp8', 'ar_full_fp8') / 1e6, srcf8)
    L.num('EAGLE-3 tokens per step, B=1, BF16 KV', '1.90', f8.cell('eagle3_k2_full', 1)['tau'], src8)
    L.num('EAGLE-3 tokens per step, B=1, FP8 KV', '1.90', fp8_8.cell('eagle3_k2_full_fp8', 1)['tau'], srcf8)
    L.num('DFlash tokens per step, B=1, BF16 KV', '3.80', f8.cell('dflash_k8_full', 1)['tau'], src8)
    L.num('DFlash tokens per step, B=1, FP8 KV', '3.77', fp8_8.cell('dflash_k8_full_fp8', 1)['tau'], srcf8)
    peaks, pre = [], []
    for plan in ('tierA_qwen3-8b_full_auto', 'tierA_qwen3-8b_full_fp8', 'tierA_qwen3-32b_full_auto', 'tierA_qwen3-32b_full_fp8'):
        for cells_ in h200_cells(plan).values():
            peaks += [c['kv_usage_max'] for c in cells_.values()]
            pre += [c['preemptions'] for c in cells_.values()]
    L.fact('Full-GPU cells, both KV formats: peak KV usage at most 75%, no preemptions', '≤ 75%, 0',
           max(peaks) <= 0.755 and not any(pre), f'{100 * max(peaks):.0f}%, {sum(pre):.0f}', 'reports/h200/tierA_*_full_*/cells.json')
    L.num('B=256: AR throughput gain from FP8 KV, Qwen3-8B (%)', '6',
          100 * (fp8_8.data['ar_full_fp8'][256]['tokens_per_s'] / f8.data['ar_full'][256]['tokens_per_s'] - 1), srcf8)
    L.num('B=256: AR throughput gain from FP8 KV, Qwen3-32B (%)', '0.5',
          100 * (fp8_32.data['ar_full_fp8'][256]['tokens_per_s'] / f32.data['ar_full'][256]['tokens_per_s'] - 1), srcf32)

    L.sec('5 Deployment implications (H200)')
    best = {b: max(f8.servers() + ['ar_full'], key=lambda s: f8.ratio(s, b)) for b in bs}
    want = {1: 'dflash_k16_full', 4: 'dflash_k16_full', 16: 'dflash_k8_full', 64: 'eagle3_k2_full', 256: 'suffix_k16_full'}
    L.fact('Highest-throughput configuration per B, Qwen3-8B', 'DFlash k=16 (1, 4), DFlash k=8 (16), EAGLE-3 k=2 (64), '
           'SuffixDecoding k=16 (256)', best == want, ', '.join(f'{b}: {s}' for b, s in best.items()), src8)
    L.num('Mean speedup of the best configuration per load, Qwen3-8B', '2.33', statistics.mean(f8.ratio(best[b], b) for b in bs), src8)
    L.num('Mean speedup of fixed DFlash k=8, Qwen3-8B', '2.11', statistics.mean(f8.ratio('dflash_k8_full', b) for b in bs), src8)
    best32 = {b: max(f32.servers() + ['ar_full'], key=lambda s: f32.ratio(s, b)) for b in bs}
    L.num('Mean speedup of the best configuration per load, Qwen3-32B', '1.65', statistics.mean(f32.ratio(best32[b], b) for b in bs), src32)
    L.num('Mean speedup of the fixed 0.6B draft model, Qwen3-32B', '1.62', statistics.mean(f32.ratio('draft_k2_full', b) for b in bs), src32)
    return dict(f8=f8, f32=f32, awq=awq)


# -------------------------------------------------------------------------------------------------------- RTX 3090

def crossing_ratio(rows_sd, rows_ar, rate_key):
    """Rate at which primary-SLO attainment falls through 0.9 (linear interpolation), SD over AR."""
    c = criterion.crossing([(float(r[rate_key]), float(r['attainment_primary'])) for r in rows_sd], 0.9)
    ca = criterion.crossing([(float(r[rate_key]), float(r['attainment_primary'])) for r in rows_ar], 0.9)
    return c[1] / ca[1] if c[0] == '=' and ca[0] == '=' else None


def by_server(path, skip=()):
    out = defaultdict(list)
    for r in read_csv(path):
        if r['server'] not in skip:
            out[r['server']].append(r)
    return out


def at(rows, rate):
    return next(r for r in rows if float(r['rate_nominal']) == rate)


def agreement():
    """Exact-match rates between pooled greedy outputs (bench/agreement.py's least-loaded cell per request)."""
    outs, tokens = defaultdict(dict), []
    with gzip.open(AGREE, 'rt', encoding='utf-8') as fh:
        for line in fh:
            r = json.loads(line)
            outs[(r['job'], r['server'])][r['id']] = r['text']
            tokens.append(r['completion_tokens'])

    def exact(a, b):
        ids = set(a) & set(b)
        return sum(a[i] == b[i] for i in ids) / len(ids)

    is_ar = lambda server: server.removeprefix('mb_').startswith('ar_')
    ref = outs[('main-rep1', 'ar_u85')]  # AR at the 0.85 ceiling, repetition 1
    ar_ar = [exact(v, ref) for (job, s), v in outs.items() if is_ar(s) and job != 'main-rep1']  # other jobs' AR servers
    sd_ar = [exact(v, ref) for (job, s), v in outs.items() if not is_ar(s)]  # every speculative server
    return ar_ar, sd_ar, statistics.mean(tokens), statistics.median(tokens)


def rtx3090_numbers(L):
    rep2 = by_server(S3090 / 'main-rep2_cells.csv')
    rep4 = by_server(S3090 / 'main-rep4-r_cells.csv')
    rep5 = by_server(S3090 / 'main-rep5_cells.csv')
    mb = defaultdict(dict)
    for r in read_csv(S3090 / 'main-rep3b_microbench.csv'):
        mb[r['server']][int(r['concurrency'])] = r
    s2, s4, s5 = (rel(S3090 / f) for f in ('main-rep2_cells.csv', 'main-rep4-r_cells.csv', 'main-rep5_cells.csv'))
    smb = rel(S3090 / 'main-rep3b_microbench.csv')
    kv = lambda rows: float(rows[0]['kv_cache_tokens'])

    L.sec('Abstract')
    eq_kv = [crossing_ratio(rep4[f'eagle3_k2_cap600_a{s}'], rep4[f'ar_cap600_a{s}'], 'rate_realized') for s in (5560, 5561, 5562)]
    L.rng('RTX 3090, equal KV: EAGLE-3 request rate vs AR (31–41% more)', '1.31', '1.41', eq_kv, s4)

    L.sec('3 Study design (RTX 3090)')
    cold, warm = kv(rep5['eagle3_k2_u45_warmup_a5560']), kv(rep5['eagle3_k2_u45_a5560'])
    L.num('EAGLE-3 KV at the 0.45 ceiling, cold compile cache (tokens)', '4,688', cold, s5)
    L.num('EAGLE-3 KV at the 0.45 ceiling, warm (tokens)', '9,168', warm, s5)
    L.num('KV lost to the cold start (GiB, "about 0.6")', '0.6', (warm - cold) * KV_BYTES['Qwen3-4B'] / GIB, s5)
    if AGREE.exists():
        ar_ar, sd_ar, mean_tok, med_tok = agreement()
        src = rel(AGREE)
        L.rng('Identical greedy outputs, AR vs AR across jobs (%)', '17', '19', [100 * x for x in ar_ar], src)
        L.rng('Identical greedy outputs, SD vs AR (%)', '17', '22', [100 * x for x in sd_ar], src)
        L.num('Typical output length (tokens; the report\'s "470-token outputs" is approximate)', '470', mean_tok, src,
              tol=25, note='mean %.0f, median %.0f over these outputs' % (mean_tok, med_tok))
    else:
        for what, rep in [('AR vs AR', '17–19%'), ('SD vs AR', '17–22%')]:
            L.missing(f'Identical greedy outputs, {what}', rep, rel(AGREE))

    L.sec('4.2 The cost of verification (RTX 3090 in Figure 2a)')
    ar_mb, e_mb = mb['mb_ar_u85'], mb['mb_eagle3_k2_u85']
    L.num('AR step time, RTX 3090, Qwen3-4B, B=1 (ms)', '12.0', float(ar_mb[1]['step_ms']), smb)
    L.num('AR step time, RTX 3090, Qwen3-4B, B=64 (ms)', '24.8', float(ar_mb[64]['step_ms']), smb)
    pts = [(b, float(e_mb[b]['tokens_per_s']) / float(ar_mb[b]['tokens_per_s'])) for b in sorted(e_mb)]
    L.num('EAGLE-3 k=2 parity concurrency on the RTX 3090 ("near 32")', '32', speedup.crossover(pts), smb, tol=4)

    L.sec('Table 4 (RTX 3090, Qwen3-4B, online serving)')
    curves = defaultdict(list)
    for r in read_csv(S3090 / 'main-rep3b_microbench.csv'):
        curves['ar' if r['method'] == 'ar' else f'{r["method"]}_k{r["k"]}'].append((float(r['concurrency']), float(r['tokens_per_s'])))

    def predicted(method, k_sd, k_ar, ctx):
        return criterion.throughput(curves[method], k_sd / ctx) / criterion.throughput(curves['ar'], k_ar / ctx)

    # Measured ratios. Repetition 4: bench/criterion.py (crossings on the realized arrival rate, the two cold-start
    # 0.45 cells on schedule 5560 excluded). Repetition 5: crossings on the nominal rate, as in MAIN_REP5_20261029.md.
    # Table 4 uses both as they were reported; the note gives what the realized rate alone gives.
    rows4 = []
    e45_4 = [crossing_ratio(rep4[f'eagle3_k2_u45_a{s}'], rep4[f'ar_u45_a{s}'], 'rate_realized') for s in (5561, 5562)]
    e45_5 = [crossing_ratio(rep5[f'eagle3_k2_u45_a{s}'], rep5[f'ar_u45_a{s}'], 'rate_nominal') for s in (5560, 5561)]
    e45_5r = [crossing_ratio(rep5[f'eagle3_k2_u45_a{s}'], rep5[f'ar_u45_a{s}'], 'rate_realized') for s in (5560, 5561)]
    e50 = [crossing_ratio(rep5[f'eagle3_k2_u50_a{s}'], rep5[f'ar_u50_a{s}'], 'rate_nominal') for s in (5560, 5561)]
    d50 = [crossing_ratio(rep5[f'draft_k2_u50_a{s}'], rep5[f'ar_u50_a{s}'], 'rate_nominal') for s in (5560, 5561)]
    d50r = [crossing_ratio(rep5[f'draft_k2_u50_a{s}'], rep5[f'ar_u50_a{s}'], 'rate_realized') for s in (5560, 5561)]
    dkv = [crossing_ratio(rep4[f'draft_k2_cap600_a{s}'], rep4[f'ar_cap600_a{s}'], 'rate_realized') for s in (5560, 5561, 5562)]
    settings = [
        ('Equal KV (9,600-token cap)', 'EAGLE-3 k=2', 'eagle3_k2', kv(rep4['eagle3_k2_cap600_a5561']), kv(rep4['ar_cap600_a5561']),
         ('1.28', '1.21', '1.36'), ('1.31', '1.41'), eq_kv, s4, ''),
        ('Equal KV (9,600-token cap)', 'Draft k=2', 'draft_k2', kv(rep4['draft_k2_cap600_a5561']), kv(rep4['ar_cap600_a5561']),
         ('1.08', '1.01', '1.14'), ('1.02', '1.10'), dkv, s4, ''),
        ('Equal memory (0.45 ceiling)', 'EAGLE-3 k=2', 'eagle3_k2', kv(rep4['eagle3_k2_u45_a5561']), kv(rep4['ar_u45_a5561']),
         ('0.85', '0.82', '0.90'), ('0.84', '0.95'), e45_4 + e45_5, f'{s4}, {s5}',
         'rep. 4 on the realized rate, rep. 5 on the nominal rate; the realized rate throughout gives %.2f–%.2f'
         % (min(e45_4 + e45_5r), max(e45_4 + e45_5r))),
        ('Equal memory (0.50 ceiling)', 'EAGLE-3 k=2', 'eagle3_k2', kv(rep5['eagle3_k2_u50_a5560']), kv(rep5['ar_u50_a5560']),
         ('0.86', '0.79', '0.88'), ('0.97', '0.99'), e50, s5, ''),
        ('Equal memory (0.50 ceiling)', 'Draft k=2', None, kv(rep5['draft_k2_u50_a5560']), kv(rep5['ar_u50_a5560']),
         None, ('0.57', '0.60'), d50, s5, 'nominal rate; the realized rate gives %.2f–%.2f' % (min(d50r), max(d50r)))]
    kv_printed = ['9,600 / 9,600', '9,600 / 9,600', '9,168 / 16,000', '17,520 / 24,576', '8,672 / 24,576']
    for (setting, name, method, k_sd, k_ar, pred, meas, values, src, note), kvp in zip(settings, kv_printed):
        ours_kv = f'{k_sd:,.0f} / {k_ar:,.0f}'
        L.fact(f'{setting}, {name}: KV tokens (SD / AR)', kvp, ours_kv == kvp, ours_kv, src)
        pr = '—'
        if pred:
            p = [predicted(method, k_sd, k_ar, c) for c in (520, 450, 600)]
            L.num(f'{setting}, {name}: predicted ratio, ctx 520', pred[0], p[0], smb)
            L.rng(f'{setting}, {name}: predicted ratio, ctx 450–600', pred[1], pred[2], p[1:], smb)
            pr = f'{p[0]:.2f} ({min(p[1:]):.2f}–{max(p[1:]):.2f})'
        L.rng(f'{setting}, {name}: measured ratio', meas[0], meas[1], values, src, note)
        rows4.append(f'| {setting} | {name} | {ours_kv} | {pr} | {min(values):.2f}–{max(values):.2f} |')
    (OUT / 'table4.md').write_text('Table 4. RTX 3090, Qwen3-4B, online serving (rate ratio SD / AR at 90% attainment).\n\n'
                                   '| Setting | Method | KV tokens (SD / AR) | Predicted ratio (ctx 520; 450–600) | Measured ratio |\n'
                                   '| --- | --- | ---: | ---: | ---: |\n' + '\n'.join(rows4) + '\n')

    L.sec('4.3 Online traffic on the RTX 3090')
    wins = []
    for s in (5560, 5561, 5562):
        for rate in (2.5, 2.75, 3.0):
            wins.append(float(at(rep4[f'eagle3_k2_cap600_a{s}'], rate)['attainment_primary']) >
                        float(at(rep4[f'ar_cap600_a{s}'], rate)['attainment_primary']))
    for rate in (2.5, 3.0):
        wins.append(float(at(rep2['eagle3_k2_cap600'], rate)['attainment_primary']) > float(at(rep2['ar_cap600'], rate)['attainment_primary']))
    L.fact('Equal KV, 2.5–3 req/s, four arrival schedules: EAGLE-3 attains more than AR', '11 of 11',
           len(wins) == 11 and all(wins), f'{sum(wins)} of {len(wins)}', f'{s2}, {s4}')
    L.num('Equal KV, 1.5 req/s: mean KV usage, EAGLE-3 (%)', '27', 100 * float(at(rep2['eagle3_k2_cap600'], 1.5)['kv_usage_mean']), s2)
    L.num('Equal KV, 1.5 req/s: mean KV usage, AR (%)', '44', 100 * float(at(rep2['ar_cap600'], 1.5)['kv_usage_mean']), s2)
    over = [(kv(rep5[f'ar_{u}_a5561']) - kv(rep5[f'eagle3_k2_{u}_a5561'])) * KV_BYTES['Qwen3-4B'] / GIB for u in ('u45', 'u50')]
    L.num('EAGLE-3 fixed overhead in KV terms (GiB, "about 0.95")', '0.95', statistics.mean(over), s5, tol=0.03,
          note='%.2f at 0.45, %.2f at 0.50' % tuple(over))
    share = [100 * (1 - kv(rep5[f'eagle3_k2_{u}_a5561']) / kv(rep5[f'ar_{u}_a5561'])) for u in ('u45', 'u50')]
    L.rng('... share of AR\'s KV it costs (%)', '29', '43', share, s5)
    L.num('Draft model KV per token, relative to the target\'s (%)', '78', 100 * KV_BYTES['Qwen3-0.6B'] / KV_BYTES['Qwen3-4B'],
          'Qwen3-0.6B and Qwen3-4B config.json', note='28 vs 36 layers, same KV heads and head size')
    L.rng('Draft model at the 0.50 ceiling: request rate vs AR', '0.57', '0.60', d50, s5, 'nominal rate')
    for s, rep in zip((5560, 5561, 5562), ('93', '94', '83')):
        L.num(f'Equal KV, 2.75 req/s, schedule a{s}: EAGLE-3 meets both targets (%)', rep,
              100 * float(at(rep4[f'eagle3_k2_cap600_a{s}'], 2.75)['attainment_primary']), s4)
    m275 = statistics.mean(float(at(rep4[f'eagle3_k2_cap600_a{s}'], 2.75)['attainment_primary']) for s in (5560, 5561, 5562))
    L.num('Equal KV, 2.75 req/s: mean over schedules ("reaches 90%")', '90', 100 * m275, s4,
          note='%.2f%% before rounding' % (100 * m275))
    for s, rep_e in zip((5560, 5561), ('97', '81')):
        L.num(f'0.45 ceiling, 2.75 req/s, schedule a{s}: AR meets both targets (%)', '100',
              100 * float(at(rep5[f'ar_u45_a{s}'], 2.75)['attainment_primary']), s5)
        L.num(f'0.45 ceiling, 2.75 req/s, schedule a{s}: EAGLE-3 (%)', rep_e,
              100 * float(at(rep5[f'eagle3_k2_u45_a{s}'], 2.75)['attainment_primary']), s5)
    means = {m: {rate: statistics.mean(float(at(rep4[f'{m}_cap600_a{s}'], rate)['attainment_primary']) for s in (5560, 5561, 5562))
                 for rate in (2.0, 2.5, 2.75, 3.0, 3.5)} for m in ('ar', 'eagle3_k2', 'draft_k2')}
    L.fact('Figure 3a: EAGLE-3 mean attainment 0.90 or more up to 2.75 req/s', '≥ 0.90',
           all(round(means['eagle3_k2'][r], 2) >= 0.90 for r in (2.0, 2.5, 2.75)),
           ', '.join(f'{means["eagle3_k2"][r]:.3f}' for r in (2.0, 2.5, 2.75)), s4, note='holds after rounding to 0.90')
    L.num('Figure 3a: AR mean attainment at 2.5 req/s', '0.45', means['ar'][2.5], s4)
    L.num('Figure 3a: draft model mean attainment at 2.5 req/s', '0.69', means['draft_k2'][2.5], s4)

    L.sec('4.3 Estimating sustainable load (RTX 3090)')
    for what, rep, k in [('equal 9,600-token cap', '18', 9600), ('0.45 ceiling, EAGLE-3', '18', 9168), ('0.45 ceiling, AR', '31', 16000)]:
        L.num(f'Active requests at 520 tokens each, {what}', rep, k / 520, s5, tol=0.6)
    p_cap = [predicted('eagle3_k2', 9600, 9600, c) for c in (450, 520, 600)] + [predicted('draft_k2', 9600, 9600, c) for c in (450, 520, 600)]
    p_mem = [predicted('eagle3_k2', 9168, 16000, c) for c in (450, 520, 600)] + [predicted('eagle3_k2', 17520, 24576, c) for c in (450, 520, 600)]
    L.fact('ctx 450–600: predicted ratio above 1 at equal cap and below 1 at equal memory', 'above / below',
           min(p_cap) > 1 and max(p_mem) < 1, f'{min(p_cap):.2f}–{max(p_cap):.2f} / {min(p_mem):.2f}–{max(p_mem):.2f}', smb)
    return dict(rep4=rep4, rep5=rep5, mb=mb)


# -------------------------------------------------------------------------------------------------------- RTX 4060

def rtx4060_numbers(L):
    l0 = read_csv(L0_EAGLE3)
    cell = {(r['dataset'], int(r['concurrency']), int(r['k'])): r for r in l0}
    sl0 = rel(L0_EAGLE3)
    sp = lambda ds, b, k: float(cell[(ds, b, k)]['throughput_speedup_vs_ar'])
    tps = lambda ds, b, k: float(cell[(ds, b, k)]['tokens_per_second_mean'])

    L.sec('4.4 Why longer drafts lose throughput on the RTX 4060')
    combos = {(b, k) for (ds, b, k), r in cell.items() if k and int(r['repeats_found']) == 5}
    L.num('Batch-size x draft-length combinations, five repeats each', '25', len(combos), sl0)
    L.rng('ShareGPT, B=1, K <= 2: EAGLE-3 vs AR', '1.54', '1.59', [sp('sharegpt', 1, k) for k in (1, 2)], sl0)
    L.rng('ShareGPT, B >= 4: EAGLE-3 vs AR (every K slower)', '0.40', '0.96',
          [sp('sharegpt', b, k) for b in (4, 6, 8) for k in (1, 2, 4, 6, 8)], sl0)
    L.num('InstructCoder, B=8, K=2: EAGLE-3 vs AR', '1.02', sp('instructcoder', 8, 2), sl0)
    L.num('InstructCoder, B=8, K=8: EAGLE-3 vs AR', '0.47', sp('instructcoder', 8, 8), sl0)
    for b, k, rep in [(2, 2, '83'), (2, 8, '71'), (8, 2, '258'), (8, 8, '118')]:
        L.num(f'InstructCoder, B={b}, K={k}: EAGLE-3 tokens/s', rep, tps('instructcoder', b, k), sl0)
    L.fact('ShareGPT, EAGLE-3 K=2 falls below AR between B=2 and B=4', 'between 2 and 4',
           sp('sharegpt', 2, 2) > 1 > sp('sharegpt', 4, 2), f"{sp('sharegpt', 2, 2):.2f} -> {sp('sharegpt', 4, 2):.2f}", sl0)
    kv_ar = [float(r['kv_capacity_tokens']) / 1e3 for r in l0 if r['method'] == 'AR']
    kv_e = [float(r['kv_capacity_tokens']) / 1e3 for r in l0 if r['method'] != 'AR']
    L.rng('KV capacity across the batch sweep, AR (thousand tokens)', '6.7', '7.6', kv_ar, sl0)
    L.rng('KV capacity across the batch sweep, EAGLE-3 (thousand tokens)', '0.7', '2.1', kv_e, sl0)

    l0p = read_csv(WARM3 / 'L0_paired_benchmark.csv')
    sw = rel(WARM3)
    m = lambda b, key: statistics.mean(float(r[key]) for r in l0p if int(r['B']) == b)
    for b, rep_e, rep_a, rep_r in [(2, '111', '69', '1.61'), (8, '121', '242', '0.50')]:
        L.num(f'Profile, B={b}: EAGLE-3 tokens/s', rep_e, m(b, 'EAGLE3_tokens_per_s'), f'{sw}/L0_paired_benchmark.csv')
        L.num(f'Profile, B={b}: AR tokens/s', rep_a, m(b, 'AR_tokens_per_s'), f'{sw}/L0_paired_benchmark.csv')
        L.num(f'Profile, B={b}: EAGLE-3 / AR', rep_r, m(b, 'EAGLE3_tokens_per_s') / m(b, 'AR_tokens_per_s'), f'{sw}/L0_paired_benchmark.csv')
    L.num('AR throughput gain from B=2 to B=8', '3.5', m(8, 'AR_tokens_per_s') / m(2, 'AR_tokens_per_s'), f'{sw}/L0_paired_benchmark.csv')
    L.num('EAGLE-3 gain from B=2,K=2 to B=8,K=8', '1.1', m(8, 'EAGLE3_tokens_per_s') / m(2, 'EAGLE3_tokens_per_s'), f'{sw}/L0_paired_benchmark.csv')
    acc = {int(r['B']): r for r in read_csv(WARM3 / 'L1_acceptance.csv')}
    for b, rep_p, a_, p_ in [(2, '48.7', '570', '1,170'), (8, '15.7', '648', '4,128')]:
        r = acc[b]
        L.num(f'L1 acceptance, B={b} (%)', rep_p, 100 * float(r['acceptance_rate']), f'{sw}/L1_acceptance.csv')
        L.fact(f'L1 accepted / proposed, B={b}', f'{a_} / {p_}', (int(r['accepted_tokens']), int(r['proposed_tokens'])) ==
               (int(a_), int(p_.replace(',', ''))), f"{r['accepted_tokens']} / {r['proposed_tokens']}", f'{sw}/L1_acceptance.csv')
    ph = {(int(r['B']), r['method']): r for r in read_csv(WARM3 / 'L1_phase_comparison.csv')}
    sph = f'{sw}/L1_phase_comparison.csv'
    g = lambda b, meth, key: float(ph[(b, meth)][key])
    L.num('Drafting time per run, B=2 K=2 (s)', '0.73', g(2, 'eagle3', 'mean_drafting_ms') / 1e3, sph)
    L.num('Drafting time per run, B=8 K=8 (s)', '1.39', g(8, 'eagle3', 'mean_drafting_ms') / 1e3, sph)
    L.num('B=8 K=8: EAGLE-3 time per output token (ms)', '10.3', 1e3 * g(8, 'eagle3', 'mean_measured_elapsed_s') / 384, sph)
    L.num('B=8: AR time per output token (ms)', '6.0', 1e3 * g(8, 'ar', 'mean_measured_elapsed_s') / 384, sph)
    L.num('B=2: AR target-pass time (s)', '5.52', g(2, 'ar', 'mean_target_verification_ms') / 1e3, sph)
    L.num('B=2: EAGLE-3 target-pass time (s)', '2.88', g(2, 'eagle3', 'mean_target_verification_ms') / 1e3, sph)
    L.num('B=2: target time saved (s)', '2.64', (g(2, 'ar', 'mean_target_verification_ms') - g(2, 'eagle3', 'mean_target_verification_ms')) / 1e3, sph)
    L.num('B=8: AR target time (s)', '1.83', g(8, 'ar', 'mean_target_verification_ms') / 1e3, sph)
    L.num('B=8: EAGLE-3 target verification (s)', '2.04', g(8, 'eagle3', 'mean_target_verification_ms') / 1e3, sph)
    for (b, meth), rep in [((2, 'ar'), '7.05'), ((2, 'eagle3'), '4.53'), ((8, 'ar'), '2.30'), ((8, 'eagle3'), '3.97')]:
        L.num(f'Figure 4a: elapsed time, B={b} {meth} (s)', rep, g(b, meth, 'mean_measured_elapsed_s'), sph)
    L.num('Figure 4a: profiled repeats per bar', '3', g(2, 'ar', 'repeats'), sph)
    l2 = read_csv(WARM3 / 'L2_layer_summary.csv')
    L.num('L2: target layers', '36', float(l2[0]['target_layers']), f'{sw}/L2_layer_summary.csv')
    L.rng('L2: share of layer activity per target layer (%)', '2.5', '4.1',
          [float(r['minimum_layer_share_pct']) for r in l2] + [float(r['maximum_layer_share_pct']) for r in l2], f'{sw}/L2_layer_summary.csv')
    l3 = {r['case_group']: float(r['kernel_sum_ms_per_output_token']) for r in read_csv(WARM3 / 'L3_kernel_summary.csv')}
    for grp, rep in [('B2_AR', '9.68'), ('B2_EAGLE3', '7.00'), ('B8_AR', '2.53'), ('B8_EAGLE3', '6.70')]:
        L.num(f'L3: decode-kernel time per output token, {grp} (ms)', rep, l3[grp], f'{sw}/L3_kernel_summary.csv')
    # The vocabulary projection is the 16x16_128x1 WMMA GEMM (one launch per AR decode step).
    vocab = {r['case_group']: r for r in read_csv(WARM3 / 'L3_exact_kernel_comparison.csv')
             if r['case_group'].startswith('B8') and 'f16_16x16_128x1_tn_align8' in r['demangled_kernel']}
    sl3 = f'{sw}/L3_exact_kernel_comparison.csv'
    L.num('L3: AR vocabulary-projection launches at B=8', '47', float(vocab['B8_AR']['launches']), sl3)
    L.num('L3: AR vocabulary-projection time at B=8 (ms)', '218', float(vocab['B8_AR']['kernel_sum_ms']), sl3)
    # For EAGLE-3 the same kernel symbol also serves the draft head at other grid sizes. The warm3 table above does not
    # split it by grid (842 launches, 1,252 ms in all); the CUDA-graph cohort's eager control, on the same prompts,
    # does. Its 8x250x1 grid is the launch the report counts.
    geo = [r for r in read_csv(CUDAGRAPH / 'L3_exact_kernel_name_geometry.csv')
           if r['case_id'] == 'instructcoder_b8_eagle3_k8_warm3' and r['mode'] == 'no_graph'
           and 'f16_16x16_128x1_tn_align8' in r['kernel'] and r['grid'] == '8x250x1']
    sgeo = rel(CUDAGRAPH / 'L3_exact_kernel_name_geometry.csv')
    both = vocab['B8_EAGLE3']
    L.num('L3: EAGLE-3 vocabulary-projection launches at B=8', '192', float(geo[0]['launches']), sgeo,
          note='eager control of the CUDA-graph cohort, grid 8x250x1')
    L.missing('L3: EAGLE-3 vocabulary-projection time at B=8 (ms)', '985', f'{sl3}; {sgeo}',
              note=(f"the warm3 table gives {float(both['kernel_sum_ms']):,.0f} ms for all grids of this kernel; the eager "
                    f"control gives {float(geo[0]['kernel_sum_ms']):,.0f} ms for grid 8x250x1"))
    l4 = {(int(r['B']), r['method']): r for r in read_csv(WARM3 / 'L4_ncu_matched_launch.csv')}
    sl4 = f'{sw}/L4_ncu_matched_launch.csv'
    L.num('L4: matched Marlin launch, B=8, EAGLE-3 (us)', '308', float(l4[(8, 'eagle3')]['gpu__time_duration.avg']), sl4)
    L.num('L4: matched Marlin launch, B=8, AR (us)', '156', float(l4[(8, 'ar')]['gpu__time_duration.avg']), sl4)
    L.num('L4: DRAM throughput, EAGLE-3 (% of peak)', '18', float(l4[(8, 'eagle3')]['gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed']), sl4)
    L.num('L4: DRAM throughput, AR (% of peak)', '33', float(l4[(8, 'ar')]['gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed']), sl4)

    L.sec('4.4 CUDA-graph follow-up (RTX 4060)')
    sg = rel(CUDAGRAPH / 'L0_paired_graph_vs_no_graph.csv')
    gr = defaultdict(list)
    for r in read_csv(CUDAGRAPH / 'L0_paired_graph_vs_no_graph.csv'):
        gr[(int(r['B']), r['method'])].append(float(r['graph_tokens_s']))
    g_tps = {k: statistics.mean(v) for k, v in gr.items()}
    L.num('CUDA graphs: EAGLE-3 vs AR, B=2 K=2 (five repeats)', '1.34', g_tps[(2, 'eagle3')] / g_tps[(2, 'ar')], sg)
    L.num('CUDA graphs: EAGLE-3 vs AR, B=8 K=8 (five repeats)', '0.41', g_tps[(8, 'eagle3')] / g_tps[(8, 'ar')], sg)
    acc = {(int(r['B']), int(r['K']), int(r['draft_position'])): float(r['conditional_acceptance_pct']) for r in read_csv(ACC_POS)}
    note = 'transcribed from slide 31 of the 4060 presentation; no computed table was kept'
    L.transcribed('Acceptance of the first draft position, B=8 K=8 (%)', '60', f'{acc[(8, 8, 1)]:.1f}', rel(ACC_POS),
                  round(acc[(8, 8, 1)]) == 60, note)
    last4 = [acc[(8, 8, p)] for p in (5, 6, 7, 8)]
    L.transcribed('Each of the last four positions accepted < 3% (also in the abstract)', '< 3%',
                  ', '.join(f'{a:.1f}' for a in last4), rel(ACC_POS), max(last4) < 3, note)
    return dict(cell=cell, ph=ph)


# --------------------------------------------------------------------------------------------------------- figures

def figures(h, r3, r4):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.size': 9, 'axes.grid': True, 'grid.alpha': 0.3, 'savefig.bbox': 'tight'})
    C = dict(dflash='#b8860b', eagle='#6a3d9a', eagle8='#6a3d9a', ngram='#00897b', draft='#d84343', ar='#444444')
    bs = [1, 4, 16, 64, 256]

    def save(fig, name):
        fig.savefig(OUT / f'{name}.png', dpi=200)
        fig.savefig(OUT / f'{name}.pdf', metadata={'CreationDate': None})  # no timestamp, so reruns give the same file
        plt.close(fig)

    def logx(ax, ticks):
        ax.set_xscale('log', base=2)
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])

    # Figure 1
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, sp, title, with_dflash in [(axes[0], h['f8'], '(a) Qwen3-8B (BF16)', True), (axes[1], h['f32'], '(b) Qwen3-32B (BF16)', False)]:
        lines = ([('dflash_k8_full', 'DFlash k = 8', C['dflash'], '-', 'D', True)] if with_dflash else []) + [
            ('eagle3_k2_full', 'EAGLE-3 k = 2', C['eagle'], '-', 'o', True),
            ('eagle3_k8_full', 'EAGLE-3 k = 8', C['eagle8'], '--', 'o', False),
            ('ngram_gpu_k2_full', 'n-gram k = 2', C['ngram'], '-', 's', True),
            ('draft_k2_full', 'Draft 0.6B k = 2', C['draft'], '-', '^', True)]
        for server, label, col, ls, mk, filled in lines:
            ax.plot(bs, [sp.ratio(server, b) for b in bs], ls=ls, marker=mk, color=col, label=label,
                    mfc=col if filled else 'white', ms=4)
        ax.axhline(1, color='gray', ls='--', lw=0.8)
        logx(ax, bs)
        ax.set_ylim(0, 3.5)
        ax.set_title(title)
        ax.set_xlabel('Concurrency B')
    axes[0].set_ylabel('Throughput relative to AR')
    h0, l0 = axes[0].get_legend_handles_labels()
    fig.legend(h0, l0, loc='lower center', ncol=5, bbox_to_anchor=(0.5, -0.08), frameon=False)
    save(fig, 'figure1')

    # Figure 2
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    ax = axes[0]
    for sp, label, col, mk, filled in [(h['f8'], 'H200, 8B', C['eagle'], 'o', True), (h['awq'], 'H200, 8B-AWQ', '#9e86c8', 'o', False)]:
        ax.plot(bs, [sp.ratio('eagle3_k2_full', b) for b in bs], marker=mk, color=col, label=label, mfc=col if filled else 'white', ms=4)
    ar_mb, e_mb = r3['mb']['mb_ar_u85'], r3['mb']['mb_eagle3_k2_u85']
    b3 = sorted(e_mb)
    ax.plot(b3, [float(e_mb[b]['tokens_per_s']) / float(ar_mb[b]['tokens_per_s']) for b in b3], marker='s', color='#2e7d32',
            label='3090, 4B', ms=4)
    for ds, label, col, filled in [('instructcoder', '4060, AWQ, code', '#1565c0', True), ('sharegpt', '4060, AWQ, chat', '#64b5f6', False)]:
        b4 = [1, 2, 4, 6, 8]
        ax.plot(b4, [float(r4['cell'][(ds, b, 2)]['throughput_speedup_vs_ar']) for b in b4], marker='^', color=col, label=label,
                mfc=col if filled else 'white', ms=4)
    ax.axhline(1, color='gray', ls='--', lw=0.8)
    logx(ax, bs)
    ax.set_title('(a) EAGLE-3 k = 2 across testbeds')
    ax.set_xlabel('Concurrency B')
    ax.set_ylabel('Throughput relative to AR')
    ax.legend(fontsize=7, ncol=2)
    ax = axes[1]
    for server, label, col, mk in [('ar_full', 'AR', C['ar'], 'x'), ('eagle3_k2_full', 'EAGLE-3 k = 2', C['eagle'], 'o'),
                                   ('dflash_k8_full', 'DFlash k = 8', C['dflash'], 'D'), ('draft_k2_full', 'Draft k = 2', C['draft'], '^')]:
        ax.plot(bs, [h['f8'].data[server][b]['step_ms'] for b in bs], marker=mk, color=col, label=label, ms=4)
    logx(ax, bs)
    ax.set_yscale('log')
    ax.set_yticks([5, 10, 20, 50, 100, 200])
    ax.set_yticklabels(['5', '10', '20', '50', '100', '200'])
    ax.set_title('(b) H200 step time, Qwen3-8B')
    ax.set_xlabel('Concurrency B')
    ax.set_ylabel('Engine step time (ms)')
    ax.legend(fontsize=7)
    save(fig, 'figure2')

    # Figure 3
    rates = [2.0, 2.5, 2.75, 3.0, 3.5]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, rep, scheds, servers, title, note in [
            (axes[0], r3['rep4'], (5560, 5561, 5562), [('ar_cap600', 'AR', C['ar'], 'x'), ('eagle3_k2_cap600', 'EAGLE-3 k = 2', C['eagle'], 'o'),
                                                       ('draft_k2_cap600', 'Draft 0.6B k = 2', C['draft'], '^')],
             '(a) Equal KV: 9,600-token cap', 'KV tokens: 9.6K for every method'),
            (axes[1], r3['rep5'], (5560, 5561), [('ar_u45', 'AR', C['ar'], 'x'), ('eagle3_k2_u45', 'EAGLE-3 k = 2', C['eagle'], 'o')],
             '(b) Equal memory: 0.45 ceiling', 'KV tokens: AR 16.0K, EAGLE-3 9.2K')]:
        for server, label, col, mk in servers:
            vals = [[float(at(rep[f'{server}_a{s}'], r)['attainment_primary']) for s in scheds] for r in rates]
            mean = [statistics.mean(v) for v in vals]
            err = [[mn - min(v) for mn, v in zip(mean, vals)], [max(v) - mn for mn, v in zip(mean, vals)]]
            ax.errorbar(rates, mean, yerr=err, marker=mk, color=col, label=label, capsize=2, ms=4)
        ax.axhline(0.9, color='gray', ls='--', lw=0.8)
        ax.set_xticks(rates)
        ax.set_xticklabels(['2', '2.5', '2.75', '3', '3.5'])
        ax.set_ylim(0, 1.05)
        ax.set_title(title)
        ax.set_xlabel('Arrival rate (req/s)')
        ax.set_ylabel('SLO attainment')
        ax.text(0.02, 0.04, note, transform=ax.transAxes, fontsize=7)
    h0, l0 = axes[0].get_legend_handles_labels()
    fig.legend(h0, l0, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.08), frameon=False)
    save(fig, 'figure3')

    # Figure 4
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    ax = axes[0]
    bars = [(2, 'ar', 'B2 AR'), (2, 'eagle3', 'B2 EAGLE-3'), (8, 'ar', 'B8 AR'), (8, 'eagle3', 'B8 EAGLE-3')]
    parts = [('mean_target_verification_ms', 'Target verification', '#1f5fb4'), ('mean_drafting_ms', 'Drafting', '#b8860b'),
             (('mean_sampling_ms', 'mean_rejection_sampling_ms'), 'Sampling/rejection', '#00897b'),
             ('mean_system_overhead_ms', 'Other', '#bdbdbd')]
    labelled = set()
    for i, (b, meth, label) in enumerate(bars):
        r = r4['ph'][(b, meth)]
        bottom = 0.0
        for key, name, col in parts:
            v = sum(float(r[k]) for k in key) / 1e3 if isinstance(key, tuple) else float(r[key]) / 1e3
            ax.bar(i, v, bottom=bottom, color=col, label=None if name in labelled else name)
            labelled.add(name)
            bottom += v
        ax.text(i, bottom + 0.15, f"{float(r['mean_measured_elapsed_s']):.2f} s", ha='center', fontsize=7)
    ax.set_ylim(0, 9)
    ax.set_xticks(range(4))
    ax.set_xticklabels([b[2] for b in bars])
    ax.set_ylabel('Seconds per 384-token run')
    ax.set_title('(a) L1 phase time')
    ax.legend(fontsize=7)
    ax = axes[1]
    rows = read_csv(ACC_POS)  # transcribed from the 4060 presentation (slide 31)
    for (b, k), col, mk in [((2, 2), C['eagle'], 'o'), ((8, 8), C['draft'], 's')]:
        pts = sorted((int(r['draft_position']), float(r['conditional_acceptance_pct'])) for r in rows
                     if int(r['B']) == b and int(r['K']) == k)
        ax.plot([p for p, _ in pts], [a for _, a in pts], marker=mk, color=col, label=f'B = {b}, K = {k}', ms=4)
    ax.legend(fontsize=7)
    ax.set_xticks(range(1, 9))
    ax.set_ylim(0, 80)
    ax.set_xlabel('Draft position')
    ax.set_ylabel('Acceptance (%)')
    ax.set_title('(b) Acceptance by draft position')
    save(fig, 'figure4')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--no-figures', action='store_true')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    L = Ledger()
    L.sec('Consistency of the committed H200 summaries')
    regenerate_h200_tables(L)
    h = h200_numbers(L)
    r3 = rtx3090_numbers(L)
    r4 = rtx4060_numbers(L)
    if not a.no_figures:
        figures(h, r3, r4)
    counts = L.write(OUT / 'numbers.md')
    print(f"{sum(counts.values())} numbers: " + ', '.join(f'{k} {v}' for k, v in sorted(counts.items())))
    for r in L.rows:
        if r['status'] != 'ok':
            print(f"  {r['status']:8s} [{r['section']}] {r['what']}: report {r['reported']}, reproduced {r['ours']}")
    print(f'written to {rel(OUT)}/')
    return 1 if counts.get('DIFF') else 0


if __name__ == '__main__':
    sys.exit(main())
