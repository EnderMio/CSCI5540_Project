"""Create a reproducible long-prompt stress trace from an existing request trace.

The selected prompts are kept intact and receive a clearly labeled context-length
padding block. This is intended for serving-cost/KV stress measurements, not task
quality evaluation. Request IDs and arrival gaps are regenerated deterministically.

Example:
  python bench/pad_trace.py --trace traces/ic_main_n800 --tokenizer /models/Qwen--Qwen3-8B-AWQ \
      --n 32 --input-tokens 1542 --seed 5540 --out traces/ic_stress_1536_n32
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def render(tokenizer, messages):
    prompt = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, enable_thinking=False, tokenize=False
    )
    return len(tokenizer(prompt, add_special_tokens=False)["input_ids"])


def padded_messages(tokenizer, messages, target):
    out = json.loads(json.dumps(messages))
    if not out or out[-1].get("role") != "user":
        raise ValueError("trace must end with a user message")
    original = out[-1]["content"]
    base = render(tokenizer, out)
    if base >= target:
        raise ValueError(f"source prompt already has {base} tokens (target {target})")

    # The note makes the extra text explicit. Repeating it is a load-generation
    # technique; the generated outputs are not used to judge task quality.
    unit = "\n\n[Context padding for length-controlled serving measurement.]\nAdditional neutral context:"
    def candidate(repetitions):
        copy = json.loads(json.dumps(messages))
        copy[-1]["content"] = original + unit + (" sample" * repetitions)
        return render(tokenizer, copy), copy

    lo, hi = 0, max(1, target - base)
    while candidate(hi)[0] < target:
        hi *= 2
    while lo < hi:
        mid = (lo + hi) // 2
        if candidate(mid)[0] < target:
            lo = mid + 1
        else:
            hi = mid
    options = [candidate(max(0, lo - 1)), candidate(lo)]
    actual, result = min(options, key=lambda item: abs(item[0] - target))
    return result, actual


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True, help="source trace directory")
    ap.add_argument("--tokenizer", required=True, help="local target tokenizer directory")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--input-tokens", type=int, default=1542)
    ap.add_argument("--seed", type=int, default=5540)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    source = Path(a.trace)
    source_requests = source / "requests.jsonl"
    rows = [json.loads(line) for line in source_requests.read_text().splitlines() if line]
    if a.n > len(rows):
        raise SystemExit(f"requested {a.n} prompts from a trace with {len(rows)}")
    tokenizer = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    rng = np.random.default_rng(a.seed)
    indexes = rng.permutation(len(rows))[:a.n]
    gaps = rng.exponential(1.0, size=a.n)
    times = np.cumsum(gaps) - gaps[0]

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lengths = []
    padded = []
    for request_id, (idx, t_unit) in enumerate(zip(indexes, times)):
        row = dict(rows[int(idx)])
        row["messages"], row["input_tokens"] = padded_messages(tokenizer, row["messages"], a.input_tokens)
        row.update(id=request_id, t_unit=float(t_unit), padding_target=a.input_tokens)
        lengths.append(row["input_tokens"])
        padded.append(row)

    with (out / "requests.jsonl").open("w") as f:
        for row in padded:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    lens = np.asarray(lengths)
    meta = {
        "source_trace": str(source),
        "source_trace_sha256": sha256(source_requests),
        "tokenizer": str(a.tokenizer),
        "n": a.n,
        "seed": a.seed,
        "target_input_tokens": a.input_tokens,
        "input_tokens": {
            "p10": float(np.percentile(lens, 10)),
            "p50": float(np.median(lens)),
            "p90": float(np.percentile(lens, 90)),
            "min": int(lens.min()),
            "max": int(lens.max()),
        },
        "padding": "labeled neutral text appended to the user prompt; performance stress only, not quality evaluation",
        "arrival": "Poisson, unit rate; replay scales t_unit by 1/rate",
        "requests_sha256": sha256(out / "requests.jsonl"),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
