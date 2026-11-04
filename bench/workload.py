"""Build a request trace: sampled prompts, token lengths, and a seeded arrival schedule.

The schedule is generated once at unit rate (cumulative Exp(1) gaps) and scaled by 1/rate at replay time, so every
method and every arrival rate sees the same prompt order and the same relative arrival pattern (common random numbers).

Usage:
  python bench/workload.py --dataset instructcoder --data /path/valid.json --tokenizer /path/Qwen--Qwen3-8B \
      --n 800 --part main --seed 5540 --out traces/ic_main_n800
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def progress(msg, t0):
    """Progress on stderr, so stdout keeps only the meta JSON."""
    print(f'[{time.time() - t0:6.1f}s] {msg}', file=sys.stderr, flush=True)


def half(source_id):
    """Which half a prompt belongs to: 0 calib, 1 main. A stable hash of the source id, so the split never moves."""
    return int(hashlib.sha256(source_id.encode()).hexdigest(), 16) % 2


def load_instructcoder(path):
    """InstructCoder rows: instruction, input (code), output (reference). The prompt asks for the edited code."""
    with open(path) as f:
        rows = json.load(f)
    for i, r in enumerate(rows):
        text = f"{r['instruction'].strip()}\n\n```\n{r['input'].rstrip()}\n```"
        yield dict(source_id=f'instructcoder-valid-{i}', messages=[dict(role='user', content=text)],
                   reference_chars=len(r['output']))


def load_speedbench(path):
    """SPEED-Bench parquet; first turn only. Rows still holding the upstream placeholder (data that must be fetched
    with NVIDIA's specdec_bench script) are skipped and counted, never sent."""
    import pyarrow.parquet as pq
    for r in pq.read_table(path).to_pylist():
        turn = r['turns'][0]
        if turn.startswith('FULL BENCHMARK DATA SHOULD BE FETCHED'):
            yield dict(placeholder=True, source_id=r['question_id'])
            continue
        yield dict(source_id=r['question_id'], messages=[dict(role='user', content=turn)], category=r['category'])


def read_rows(path):
    """Rows of a local .json (list), .jsonl, .jsonl.gz or .parquet file."""
    path = str(path)
    if path.endswith('.parquet'):
        import pyarrow.parquet as pq
        return pq.read_table(path).to_pylist()
    if path.endswith('.json'):
        with open(path) as f:
            return json.load(f)
    import gzip
    with (gzip.open(path, 'rt') if path.endswith('.gz') else open(path)) as f:
        return [json.loads(l) for l in f if l.strip()]


def user(text):
    return [dict(role='user', content=text)]


def load_mtbench(path):
    """FastChat MT-Bench question.jsonl (question_id, category, turns); first turn only."""
    for r in read_rows(path):
        yield dict(source_id=f"mtbench-{r['question_id']}", messages=user(r['turns'][0]), category=r['category'])


def load_humaneval(path):
    """HumanEval.jsonl(.gz): complete the function from its signature and docstring."""
    for r in read_rows(path):
        yield dict(source_id=r['task_id'], messages=user(f"Complete the following Python function.\n\n```python\n{r['prompt']}```"))


def load_gsm8k(path):
    for i, r in enumerate(read_rows(path)):
        yield dict(source_id=f'gsm8k-{i}', messages=user(f"{r['question']}\n\nSolve step by step; put the final answer after ####."))


def load_aime(path):
    """AIME problems (e.g. HuggingFaceH4/aime_2024: id, problem)."""
    for i, r in enumerate(read_rows(path)):
        yield dict(source_id=f"aime-{r.get('id', i)}", messages=user(f"{r['problem']}\n\nPut the final answer in \\boxed{{}}."))


def load_longbench_v2(path):
    """LongBench v2 data.json: long context plus a four-choice question (zero-shot template of the benchmark)."""
    for r in read_rows(path):
        text = (f"Please read the following text and answer the question below.\n\n<text>\n{r['context'].strip()}\n</text>\n\n"
                f"What is the correct answer to this question: {r['question'].strip()}\nChoices:\n"
                + ''.join(f"({c}) {r['choice_' + c].strip()}\n" for c in 'ABCD')
                + '\nFormat your response as follows: "The correct answer is (insert answer here)".')
        yield dict(source_id=f"longbench-v2-{r['_id']}", messages=user(text), category=r['domain'], length_class=r['length'])


LOADERS = dict(instructcoder=load_instructcoder, speedbench=load_speedbench, mtbench=load_mtbench, humaneval=load_humaneval,
               gsm8k=load_gsm8k, aime=load_aime, longbench_v2=load_longbench_v2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=sorted(LOADERS), required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--tokenizer', required=True, help='target model directory (chat template + tokenizer)')
    ap.add_argument('--n', type=int, required=True)
    ap.add_argument('--seed', type=int, default=5540)
    ap.add_argument('--min-input-tokens', type=int, default=0, help='with --max-input-tokens, selects a length bin (e.g. 8K-32K)')
    ap.add_argument('--max-input-tokens', type=int, default=4096)
    ap.add_argument('--strata', default='256,1024', help='input-length stratum boundaries in tokens')
    ap.add_argument('--part', choices=['all', 'calib', 'main'], default='all',
                    help='disjoint halves by a hash of source_id: SLOs are fixed on calib, comparisons run on main')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    t0 = time.time()

    progress(f'loading the tokenizer from {a.tokenizer}', t0)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    progress(f'reading {a.data}', t0)
    rows = list(LOADERS[a.dataset](a.data))
    placeholders = sum(1 for r in rows if r.get('placeholder'))
    rows = [r for r in rows if not r.get('placeholder')]
    assert rows, f'no usable rows in {a.data}'
    if a.part != 'all':
        rows = [r for r in rows if half(r['source_id']) == (0 if a.part == 'calib' else 1)]

    progress(f'{len(rows)} rows in part {a.part}; tokenizing until {a.n} fit', t0)
    rng = np.random.default_rng(a.seed)
    order = rng.permutation(len(rows))
    step = max(1, a.n // 10)
    bounds = [int(x) for x in a.strata.split(',')]
    picked, too_long, too_short = [], 0, 0
    for idx in order:
        r = rows[idx]
        # render the exact prompt the server will build, then count its tokens (robust to the template API's return type)
        text = tok.apply_chat_template(r['messages'], add_generation_prompt=True, enable_thinking=False, tokenize=False)
        n_in = len(tok(text, add_special_tokens=False)['input_ids'])
        if n_in > a.max_input_tokens:
            too_long += 1
            continue
        if n_in < a.min_input_tokens:
            too_short += 1
            continue
        r = dict(r, input_tokens=n_in, stratum=int(np.searchsorted(bounds, n_in, side='right')))
        picked.append(r)
        if len(picked) % step == 0 or len(picked) == a.n:
            progress(f'picked {len(picked)}/{a.n} (scanned {len(picked) + too_long + too_short}, '
                     f'{too_long} too long, {too_short} too short)', t0)
        if len(picked) == a.n:
            break
    assert len(picked) == a.n, f'only {len(picked)} usable prompts'

    gaps = rng.exponential(1.0, size=a.n)
    t_unit = np.cumsum(gaps) - gaps[0]  # first request at t = 0
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'requests.jsonl', 'w') as f:
        for i, (r, t) in enumerate(zip(picked, t_unit)):
            f.write(json.dumps(dict(id=i, t_unit=float(t), **r)) + '\n')
    lens = np.array([r['input_tokens'] for r in picked])
    meta = dict(dataset=a.dataset, data=str(a.data), data_sha256=sha256(a.data), tokenizer=str(a.tokenizer),
                n=a.n, seed=a.seed, part=a.part, min_input_tokens=a.min_input_tokens, max_input_tokens=a.max_input_tokens,
                strata_bounds=bounds, skipped_placeholders=placeholders, skipped_too_long=too_long, skipped_too_short=too_short,
                input_tokens=dict(p10=float(np.percentile(lens, 10)), p50=float(np.median(lens)),
                                  p90=float(np.percentile(lens, 90)), max=int(lens.max())),
                strata_counts=np.bincount([r['stratum'] for r in picked], minlength=len(bounds) + 1).tolist(),
                arrival='poisson, unit rate; replay scales t_unit by 1/rate')
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    progress(f'wrote {out}/requests.jsonl and meta.json (input tokens p50 {meta["input_tokens"]["p50"]:.0f}, '
             f'max {meta["input_tokens"]["max"]})', t0)
    print(json.dumps(meta, indent=1))


if __name__ == '__main__':
    main()
