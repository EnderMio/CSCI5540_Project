#!/usr/bin/env python3
"""Audit a completed AWQ Tier A run and compare its cells with exported H200 results.

Reads raw results without changing them; no GPU or inference dependencies.
Requires numpy; --plot additionally requires matplotlib.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN = ROOT / "results/h100/tierA_20261105T140729Z_dd021b"
DEFAULT_H200 = ROOT / "work/h100/upstream/feat_zxl-4e0a4f7/reports/h200/tierA_qwen3-8b-awq_full_auto"
LABELS = {"ar": "AR", "dflash": "DFlash", "eagle3": "EAGLE3",
          "ngram_gpu": "N-gram GPU", "draft": "Draft 0.6B", "suffix": "Suffix"}


def read_json(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def equal(actual, expected, label):
    require((actual is None and expected is None) or
            (actual is not None and expected is not None and
             math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-10)),
            f"{label}: recomputed {actual}, recorded {expected}")


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def label(row):
    return LABELS[row["method"]] + (f" k={row['k']}" if row["k"] else "")


def audit_cell(path, summary):
    """Stream raw records; preserve the frozen microbench.py window semantics."""
    w0, w1 = summary["window"]
    counts, finish, ids = Counter(), Counter(), set()
    latency = {"ttft_ms": [], "tpot_ms": [], "e2e_s": []}
    hasher = hashlib.sha256()
    with (path / "requests.jsonl").open("rb") as f:
        for line in f:
            hasher.update(line)
            r = json.loads(line)
            counts["requests"] += 1
            ids.add(r["id"])
            finish[r["finish_reason"]] += 1
            counts["request_errors"] += bool(r["error"])
            valid = (not r["error"] and bool(r["text"].strip()) and
                     r["finish_reason"] in ("stop", "length"))
            counts["invalid_requests"] += not valid
            counts["output_tokens_all_requests"] += r.get("completion_tokens") or 0
            prev = 0
            for t, n, _ in r["chunks"]:
                if n is None:
                    continue
                if w0 <= t <= w1 and n > prev:
                    counts["window_tokens"] += n - prev
                    counts["window_stream_steps"] += 1
                prev = n
            content = [c for c in r["chunks"] if c[2] > 0]
            n = r.get("completion_tokens") or 0
            if valid and content and n > 1 and r["sent"] >= w0 and r["finished"] <= w1:
                first, last = content[0][0], r["chunks"][-1][0]
                tpot = (last - first) / (n - 1)
                if tpot:  # Match the original benchmark's nonzero-TPOT filter.
                    latency["ttft_ms"].append(1000 * (first - r["scheduled"]))
                    latency["tpot_ms"].append(1000 * tpot)
                    latency["e2e_s"].append(last - r["scheduled"])
    counts["n_requests_inside"] = len(latency["tpot_ms"])
    for key, original in [("request_errors", "errors"), ("window_stream_steps", "request_steps"),
                          ("n_requests_inside", "n_requests_inside")]:
        equal(counts[key], summary[original], f"{path.name}: {original}")
    equal(counts["window_tokens"] / (w1 - w0), summary["tokens_per_s"], str(path))
    equal(counts["window_tokens"] / counts["window_stream_steps"], summary["tau_obs"], f"{path}: tau_obs")
    equal(float(np.median(latency["tpot_ms"])) / 1000 if latency["tpot_ms"] else None,
          summary["tpot_p50"], f"{path}: TPOT")
    sampled = {"vllm:kv_cache_usage_perc": [], "vllm:num_preemptions_total": []}
    with (path / "metrics.jsonl").open() as f:
        for line in f:
            record = json.loads(line)
            if w0 <= record["t"] <= w1 and "m" in record:
                scalars = Counter()
                for key, value in record["m"].items():
                    scalars[key.split("{")[0]] += value
                for key in sampled:
                    if key in scalars:
                        sampled[key].append(scalars[key])
    kv, preempt = sampled.values()
    equal(max(kv) if kv else None, summary["kv_usage_max"], f"{path}: KV usage")
    equal(preempt[-1] - preempt[0] if len(preempt) >= 2 else None,
          summary["preemptions"], f"{path}: preemptions")
    out = dict(counts, unique_prompt_ids=len(ids), finish_stop=finish["stop"],
               finish_length=finish["length"], requests_sha256=hasher.hexdigest())
    for key, values in latency.items():
        for p in (50, 95):
            out[f"{key}_p{p}"] = float(np.percentile(values, p)) if values else None
    return out


def make_plot(rows, bs, out):
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/csci5540-h100-analysis-mpl")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    order = {m: i for i, m in enumerate(("ar", "dflash", "eagle3", "suffix", "ngram_gpu", "draft"))}
    configs = sorted({(r["method"], r["k"] or 0, r["server"]) for r in rows},
                     key=lambda x: (order[x[0]], x[1]))
    index = {(r["server"], r["concurrency"]): r for r in rows}
    names = [label(index[(s, bs[0])]) for _, _, s in configs]
    fig, axes = plt.subplots(1, 2, figsize=(12, 8), sharey=True)
    norm = TwoSlopeNorm(vmin=0, vcenter=1, vmax=2.5)
    for ax, key, title in zip(axes, ("speedup_vs_ar", "h200_speedup_vs_ar"),
                               ("H100 80GB HBM3", "H200")):
        values = np.array([[index[(s, b)][key] for b in bs] for _, _, s in configs])
        im = ax.imshow(values, cmap="RdBu", norm=norm, aspect="auto")
        for i in range(len(configs)):
            for j in range(len(bs)):
                v = values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=10,
                        color="white" if v < 0.38 or v > 2.05 else "black")
        ax.set_xticks(range(len(bs)), [str(b) for b in bs])
        ax.set_yticks(range(len(configs)), names)
        ax.tick_params(length=0)
        ax.set_title(title, fontsize=14, pad=12)
        ax.set_xlabel("Fixed concurrency B", labelpad=10)
    fig.suptitle("Qwen3-8B-AWQ: throughput / AR at the same concurrency", fontsize=16, y=.98)
    fig.subplots_adjust(left=.16, right=.91, top=.88, bottom=.20, wspace=.12)
    cax = fig.add_axes([.935, .22, .015, .56])
    fig.colorbar(im, cax=cax, label="Speedup (x); 1.0 = AR")
    fig.text(.16, .04, "Ordinary KV; full GPU at 0.90; 50 s measured after 10 s warmup; one run per cell.\n"
             "Source run and H200 reference paths are recorded in statistics.json.\n"
             "Each GPU uses its own AR baseline. Different memory capacity and software environments.",
             fontsize=9, color="#444444")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"h100_h200_speedup.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--h200", type=Path, default=DEFAULT_H200)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    run, h200 = args.run.resolve(), args.h200.resolve()
    out = (args.out or ROOT / "members/Hetailang/summaries" / (run.name + "_analysis")).resolve()
    require(out != run and run not in out.parents, "Keep derived artifacts outside raw results")
    status, plan = read_json(run / "status.json"), read_json(run / "plans/tierA.json")
    log = read_json(run / "tierA/run_log.json")
    hplan, hc = read_json(h200 / "plan.json"), read_json(h200 / "cells.json")
    require(status["complete"] and status["state"] == "complete", "Run is incomplete")
    require(read_json(h200 / "run_summary.json")["complete"], "H200 reference is incomplete")
    configs = {s["name"]: s for s in plan["servers"] if s.get("concurrency")}
    hconfigs = {s["name"]: s for s in hplan["servers"] if s.get("concurrency")}
    require(configs == hconfigs, "H100/H200 method/k/concurrency matrices differ")
    for key in ("max_tokens", "bench_s", "bench_warmup_s"):
        require(plan[key] == hplan[key], f"Protocol differs: {key}")
    for key in ("target", "gpu_util", "max_model_len"):
        require(plan["server_defaults"][key] == hplan["server_defaults"][key], f"Setting differs: {key}")
    hash_checks = {}
    for root, manifest in ((run / "source", "source_sha256.json"), (run / "trace", "trace_sha256.json")):
        hashes = read_json(run / manifest)
        for name, expected in hashes.items():
            require(hashlib.sha256((root / name).read_bytes()).hexdigest() == expected,
                    f"Frozen input hash mismatch: {root / name}")
        hash_checks[manifest] = len(hashes)
    expected_cells = {(s, b) for s, config in configs.items() for b in config["concurrency"]}
    actual_cells = {(p.parent.parent.name, int(p.parent.name[4:]))
                    for p in (run / "tierA").glob("*/conc*/summary.json")}
    require(actual_cells == expected_cells, "Missing or unexpected measured cells")
    require(len(expected_cells) == status["expected_cells"], "Expected count mismatch")
    entries = {e["name"]: e for e in log}
    require(len(entries) == len(log) == len(plan["servers"]), "Unexpected service count")
    require(all(e["healthy"] and e["cleanup_ok"] and not e["failure"] and
                e["server_returncode"] == 0 for e in log), "Unhealthy service or failed cleanup")
    rows, log_flags = [], []
    for entry in log:
        server_log = (run / "tierA" / entry["name"] / "server.log").read_text(errors="replace")
        active = False
        for line in server_log.splitlines():
            if "[shutdown]" in line:
                active = False
            if active and any(marker in line for marker in
                              ("Compiling", "Starting torch.compile", "flashinfer.jit", "Autotuning", " ERROR ")):
                log_flags.append({"server": entry["name"], "line": line})
            if "Application startup complete" in line:
                active = True
    for server, b in sorted(expected_cells):
        path = run / "tierA" / server / f"conc{b}"
        s = read_json(path / "summary.json")
        require(s["window"] == [plan["bench_warmup_s"], plan["bench_s"]], "Unexpected window")
        audited = audit_cell(path, s)
        entry = entries[server]
        cell = next(c for c in entry["cells"] if c["concurrency"] == b)
        require(cell["returncode"] == 0 and cell["validation"]["ok"], f"Invalid cell: {path}")
        equal(audited["requests"], cell["validation"]["n"], f"{path}: request count")
        equal(audited["invalid_requests"], cell["validation"]["invalid"], f"{path}: invalid requests")
        baseline = read_json(run / "tierA/ar_full" / f"conc{b}/summary.json")["tokens_per_s"]
        h = hc[server]["cells"][str(b)]
        require(hc[server]["passed"] and h["errors"] == 0, f"Invalid H200 reference: {server}/{b}")
        require(h["window"] == s["window"], "H200 window differs")
        rows.append(dict(server=server, method=configs[server]["method"], k=configs[server].get("k"),
                         concurrency=b, tokens_per_s=s["tokens_per_s"], speedup_vs_ar=s["tokens_per_s"] / baseline,
                         **audited, tau_obs=s["tau_obs"], step_ms=s["step_ms"], running_mean=s["running_mean"],
                         sd_mean_accept_len=s["sd_mean_accept_len"], kv_usage_max=s["kv_usage_max"],
                         preemptions=s["preemptions"], kv_cache_tokens=int(entry["capacity"]["kv_cache_tokens"].replace(",", "")),
                         cell_seconds=cell["seconds"], h200_tokens_per_s=h["tokens_per_s"],
                         h200_speedup_vs_ar=h["tokens_per_s"] / hc["ar_full"]["cells"][str(b)]["tokens_per_s"],
                         h100_over_h200_tps=s["tokens_per_s"] / h["tokens_per_s"],
                         latency_caveat="no completed request inside window" if not audited["n_requests_inside"] else ""))
    bs = sorted({r["concurrency"] for r in rows})
    best = []
    for b in bs:
        group = [r for r in rows if r["concurrency"] == b]
        winner = max(group, key=lambda r: r["tokens_per_s"])
        hwinner = max(group, key=lambda r: r["h200_tokens_per_s"])
        ar = next(r for r in group if r["method"] == "ar")
        best.append(dict(concurrency=b, method=label(winner), tokens_per_s=winner["tokens_per_s"],
                         ar_tokens_per_s=ar["tokens_per_s"], speedup_vs_ar=winner["speedup_vs_ar"],
                         tpot_ms_p50=winner["tpot_ms_p50"], ar_tpot_ms_p50=ar["tpot_ms_p50"],
                         h200_method=label(hwinner), h200_tokens_per_s=hwinner["h200_tokens_per_s"],
                         h200_speedup_vs_ar=hwinner["h200_speedup_vs_ar"],
                         h200_ar_tokens_per_s=ar["h200_tokens_per_s"],
                         h200_ar_advantage_pct=100 * (ar["h200_tokens_per_s"] / ar["tokens_per_s"] - 1)))
    totals = {key: sum(r[key] for r in rows) for key in
              ("requests", "request_errors", "invalid_requests", "finish_stop", "finish_length",
               "output_tokens_all_requests", "window_tokens", "n_requests_inside", "preemptions")}
    require(totals["invalid_requests"] == 0, "Invalid raw responses")
    maximum_kv = max(rows, key=lambda r: r["kv_usage_max"])
    stats = dict(run=str(run), h200_reference=str(h200), completed_cells=len(rows),
                 measured_services=len(configs), start_only_warmups=len(log) - len(configs),
                 elapsed_seconds=(datetime.fromisoformat(status["finished_utc"]) -
                                  datetime.fromisoformat(status["started_utc"])).total_seconds(),
                 started_utc=status["started_utc"], finished_utc=status["finished_utc"],
                 **totals, max_kv_usage=dict(server=maximum_kv["server"], concurrency=maximum_kv["concurrency"],
                                           fraction=maximum_kv["kv_usage_max"]),
                 hash_manifest_checks=hash_checks, recomputed_cell_metrics_match=True,
                 log_scan_after_ready_before_shutdown=log_flags,
                 latency_missing_cells=[f"{r['server']}/conc{r['concurrency']}" for r in rows if r["latency_caveat"]],
                 gpu_memory_after_mib=status["gpu_memory_after_mib"], port_closed=status["port_closed"],
                 best_per_concurrency=best)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "cells.csv", rows)
    write_csv(out / "best_per_concurrency.csv", best)
    (out / "statistics.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n")
    tables = ["| 并发 B | H100 最优配置（本次观测） | AR token/s | 最优 token/s | 加速比 | TPOT p50 (ms) | H200 最优加速比 |",
              "| ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    for r in best:
        tables.append(f"| {r['concurrency']} | {r['method']} | {r['ar_tokens_per_s']:,.2f} | {r['tokens_per_s']:,.2f} | "
                      f"{r['speedup_vs_ar']:.3f}× | {r['tpot_ms_p50']:.3f} | {r['h200_speedup_vs_ar']:.3f}× |")
    tables += ["", "所有配置相对于同一并发 AR 的吞吐加速比：", "",
               "| 配置 | " + " | ".join(f"B={b}" for b in bs) + " |",
               "| --- | " + " | ".join("---:" for _ in bs) + " |"]
    for server in sorted(configs):
        group = sorted([r for r in rows if r["server"] == server], key=lambda r: r["concurrency"])
        tables.append("| " + label(group[0]) + " | " + " | ".join(f"{r['speedup_vs_ar']:.3f}" for r in group) + " |")
    (out / "tables.md").write_text("\n".join(tables) + "\n")
    if args.plot:
        make_plot(rows, bs, out)
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"Artifacts: {out}")


if __name__ == "__main__":
    main()
