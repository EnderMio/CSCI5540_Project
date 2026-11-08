"""Task quality of a run's outputs: the accuracy the proposal asks for next to the speed numbers.

Lossy KV (FP8/INT8 here, the evictions in Tier B) may change what the model writes, so such a configuration is only
better if it is faster *and* still correct. Speed lives in metrics.py and speedup.py; this is the other half. Lossless
configurations (every SD method, prefix caching, offload) should score the same as AR up to sampling noise, which makes
this a check on them too.

An output is joined to its reference by request id: the run's requests.jsonl carries the id, the trace's carries the
source id, and the dataset file carries the reference for that source id. The source ids come from the workload loader
that built the trace, so the join cannot drift from what was served.

Scored datasets: gsm8k (the number after ####), aime (the last \boxed{}), longbench_v2 (the chosen letter), humaneval
(pass@1). MT-Bench, SPEED-Bench and InstructCoder have no reference answer and are speed-only.

HumanEval runs model-written code. It is therefore off unless --execute is given, and each candidate runs in its own
temporary directory, in an isolated interpreter, under a timeout.

Usage:
  python bench/score.py RUN_DIR [RUN_DIR ...] --trace traces/gsm8k_main --dataset gsm8k --data /path/test.jsonl
  python bench/score.py RUN_DIR --trace traces/he_main --dataset humaneval --data /path/HumanEval.jsonl --execute
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import workload

CELLS = ('rate*', 'conc*')  # open-loop and closed-loop cells, as in agreement.py
NUMBER = re.compile(r'-?\d[\d,]*\.?\d*')
BOXED = re.compile(r'\\boxed\{([^{}]*)\}')
CHOICE = re.compile(r'correct answer is\s*\(?\s*([ABCD])\s*\)?', re.I)
PARENS = re.compile(r'\(\s*([ABCD])\s*\)')
FENCE = re.compile(r'```(?:python)?\s*\n(.*?)```', re.S)


def numeric(s):
    """The value of an answer string, or None when it is not a number."""
    s = s.strip().replace(',', '').replace('$', '').rstrip('.%')
    try:
        return float(s)
    except ValueError:
        return None


def equal(pred, ref):
    a, b = numeric(pred), numeric(ref)
    if a is not None and b is not None:
        return abs(a - b) < 1e-6
    return pred.strip() == ref.strip()


def gsm8k(row, text):
    """GSM8K marks its reference after ####; the model was asked to do the same, so take the first number after its
    last ####, which a remark written after the answer cannot displace. Without a #### fall back to its last number."""
    if '####' in text:
        found = NUMBER.findall(text.rsplit('####', 1)[1])
        return (found[0] if found else None), row['answer'].split('####')[-1]
    found = NUMBER.findall(text)
    return (found[-1] if found else None), row['answer'].split('####')[-1]


def aime(row, text):
    found = BOXED.findall(text)
    return (found[-1] if found else None), str(row['answer'])


def longbench_v2(row, text):
    found = CHOICE.findall(text) or PARENS.findall(text)
    return (found[-1].upper() if found else None), str(row['answer']).strip().upper()[:1]


SCORERS = dict(gsm8k=gsm8k, aime=aime, longbench_v2=longbench_v2)
EXECUTED = ('humaneval',)


def humaneval_program(row, text):
    """The candidate program: the model's code (unfenced if it came in a fence), its own test, and the test call."""
    m = FENCE.search(text)
    code = m.group(1) if m else text
    if f"def {row['entry_point']}" not in code:  # a bare body continues the prompt's signature
        code = row['prompt'] + code
    return f"{code}\n\n{row['test']}\n\ncheck({row['entry_point']})\n"


def passes(program, timeout):
    """Run one candidate in its own directory, isolated from this one, and say whether its test passed."""
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / 'candidate.py'
        path.write_text(program)
        try:
            return subprocess.run([sys.executable, '-I', str(path)], cwd=d, capture_output=True,
                                  timeout=timeout).returncode == 0
        except (subprocess.TimeoutExpired, OSError):
            return False


def references(dataset, data):
    """{source_id: raw dataset row}. The ids are the loader's own, so they match the trace that was served."""
    prompts = list(workload.LOADERS[dataset](data))
    raw = workload.read_rows(data)
    assert len(prompts) == len(raw), f'{dataset} loader yielded {len(prompts)} rows, the reader {len(raw)}'
    return {p['source_id']: r for p, r in zip(prompts, raw) if not p.get('placeholder')}


def trace_ids(trace):
    """{request id: source id} for the trace the run replayed."""
    with open(Path(trace) / 'requests.jsonl') as f:
        return {r['id']: r['source_id'] for r in map(json.loads, f)}


def score_cell(cell, ids, refs, dataset, execute=False, timeout=10.0):
    """Accuracy over one cell's outputs. A multi-turn record is scored by the session it belongs to."""
    s = dict(n=0, scored=0, correct=0, unparsed=0, errors=0, unmatched=0)
    with open(Path(cell) / 'requests.jsonl') as f:
        for line in f:
            r = json.loads(line)
            s['n'] += 1
            if r['error'] or not r['text']:
                s['errors'] += 1
                continue
            row = refs.get(ids.get(r.get('session_id', r['id'])))
            if row is None:
                s['unmatched'] += 1
                continue
            if dataset in EXECUTED:
                if not execute:
                    continue
                s['scored'] += 1
                s['correct'] += passes(humaneval_program(row, r['text']), timeout)
                continue
            pred, ref = SCORERS[dataset](row, r['text'])
            if pred is None:
                s['unparsed'] += 1
                continue
            s['scored'] += 1
            s['correct'] += bool(equal(pred, ref))
    s['accuracy'] = s['correct'] / s['scored'] if s['scored'] else None
    return s


def cells(runs):
    """[(server, cell name, path)] over every run directory, open-loop and closed-loop alike."""
    out = []
    for run in map(Path, runs):
        for pat in CELLS:
            for cdir in sorted(run.glob(f'*/{pat}')):
                if (cdir / 'requests.jsonl').exists():
                    out.append((cdir.parent.name, cdir.name, cdir))
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--trace', required=True, help='the trace the run replayed (for the id to source-id map)')
    ap.add_argument('--dataset', required=True, choices=sorted(set(SCORERS) | set(EXECUTED)))
    ap.add_argument('--data', required=True, help='the dataset file the trace was built from')
    ap.add_argument('--execute', action='store_true', help='run model-written code (HumanEval pass@1)')
    ap.add_argument('--timeout', type=float, default=10.0, help='seconds per candidate program')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    refs, ids = references(a.dataset, a.data), trace_ids(a.trace)
    found = cells(a.runs)
    assert found, f'no cells with requests.jsonl under {a.runs}'
    metric = 'pass@1' if a.dataset in EXECUTED else 'accuracy'
    lines = [f'Task quality on {a.dataset} ({metric}), {len(refs)} references. Lossy KV is only better if it is both '
             'faster and as accurate; a lossless configuration should match AR up to sampling noise.', '',
             f'| Server | Cell | Requests | Scored | Correct | {metric.capitalize()} | Unparsed | Errors |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    rows = {}
    for server, cell, path in found:
        s = score_cell(path, ids, refs, a.dataset, a.execute, a.timeout)
        rows[f'{server}/{cell}'] = s
        acc = '—' if s['accuracy'] is None else f"{s['accuracy']:.3f}"
        lines.append(f"| {server} | {cell} | {s['n']} | {s['scored']} | {s['correct']} | {acc} | {s['unparsed']} | "
                     f"{s['errors']} |")
    if a.dataset in EXECUTED and not a.execute:
        lines += ['', f'Nothing was scored: {a.dataset} is scored by running the generated code, which needs --execute.']
    if any(s['unmatched'] for s in rows.values()):
        lines += ['', 'Some outputs matched no reference: check that --trace and --data are the ones the run used.']
    text = '\n'.join(lines) + '\n'
    print(text)
    if a.out:
        Path(a.out).write_text(text)
    return rows


if __name__ == '__main__':
    main()
