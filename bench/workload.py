"""Build a request trace: sampled prompts, token lengths, and a seeded arrival schedule.

The schedule is generated once at unit rate (cumulative Exp(1) gaps) and scaled by 1/rate at replay time, so every
method and every arrival rate sees the same prompt order and the same relative arrival pattern (common random numbers).

Usage:
  python bench/workload.py --dataset instructcoder --data /path/valid.json --tokenizer /path/Qwen3-4B \
      --n 600 --seed 5540 --out traces/instructcoder_v1
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load_instructcoder(path):
    """InstructCoder rows: instruction, input (code), output (reference). The prompt asks for the edited code."""
    for i, r in enumerate(json.load(open(path))):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=['instructcoder', 'speedbench'], required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--tokenizer', required=True, help='target model directory (chat template + tokenizer)')
    ap.add_argument('--n', type=int, required=True)
    ap.add_argument('--seed', type=int, default=5540)
    ap.add_argument('--max-input-tokens', type=int, default=4096)
    ap.add_argument('--strata', default='256,1024', help='input-length stratum boundaries in tokens')
    ap.add_argument('--part', choices=['all', 'calib', 'main'], default='all',
                    help='disjoint halves by a hash of source_id: SLOs are fixed on calib, comparisons run on main')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    rows = list((load_instructcoder if a.dataset == 'instructcoder' else load_speedbench)(a.data))
    placeholders = sum(1 for r in rows if r.get('placeholder'))
    rows = [r for r in rows if not r.get('placeholder')]
    if a.part != 'all':
        half = lambda sid: int(hashlib.sha256(sid.encode()).hexdigest(), 16) % 2
        rows = [r for r in rows if half(r['source_id']) == (0 if a.part == 'calib' else 1)]

    rng = np.random.default_rng(a.seed)
    order = rng.permutation(len(rows))
    bounds = [int(x) for x in a.strata.split(',')]
    picked, too_long = [], 0
    for idx in order:
        r = rows[idx]
        # render the exact prompt the server will build, then count its tokens (robust to the template API's return type)
        text = tok.apply_chat_template(r['messages'], add_generation_prompt=True, enable_thinking=False, tokenize=False)
        n_in = len(tok(text, add_special_tokens=False)['input_ids'])
        if n_in > a.max_input_tokens:
            too_long += 1
            continue
        r = dict(r, input_tokens=n_in, stratum=int(np.searchsorted(bounds, n_in, side='right')))
        picked.append(r)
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
                n=a.n, seed=a.seed, part=a.part, max_input_tokens=a.max_input_tokens, strata_bounds=bounds,
                skipped_placeholders=placeholders, skipped_too_long=too_long,
                input_tokens=dict(p10=float(np.percentile(lens, 10)), p50=float(np.median(lens)),
                                  p90=float(np.percentile(lens, 90)), max=int(lens.max())),
                strata_counts=np.bincount([r['stratum'] for r in picked], minlength=len(bounds) + 1).tolist(),
                arrival='poisson, unit rate; replay scales t_unit by 1/rate')
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == '__main__':
    main()
