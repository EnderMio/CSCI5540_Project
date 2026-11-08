"""Build a supplemental closed-loop table across available precision/model regimes.

The AWQ Qwen3-8B anchor is normalized separately by build_cross_hardware_tables.py.
This table preserves the non-anchor 2080 Ti FP16 and H100/H200 BF16, 32B, KV-mode,
and memory-ceiling cells instead of silently mixing them into that AWQ comparison.
"""
import argparse
import csv
import json
from pathlib import Path


FIELDS = ["hardware", "model", "precision", "kv_cache", "resource_mode", "experiment",
          "method", "k", "concurrency", "tokens_per_s", "speedup_vs_ar", "tpot_p50_ms",
          "step_ms", "tokens_per_step", "kv_usage_max", "preemptions", "errors", "requests",
          "source"]


def f(v):
    try:
        return float(v) if v not in (None, "", "None", "—") else None
    except (ValueError, TypeError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    root = a.root
    refs = root / "docs/cross_hardware_reference"
    out = a.out or root / "reports/cross_hardware/model_regime_microbench.csv"
    rows = []

    # Retain the already-normalized common AWQ 8B anchor rows as part of the
    # consolidated dataset, with all source/memory metadata intact.
    anchor = root / "reports/cross_hardware/awq8b_microbench.csv"
    if anchor.exists():
        with anchor.open(newline="", encoding="utf-8-sig") as fh:
            for x in csv.DictReader(fh):
                rows.append(dict(hardware=x["hardware"], model=x["model"], precision=x["precision"],
                                 kv_cache=x["kv_cache"], resource_mode=x["resource_mode"],
                                 experiment="Qwen3-8B-AWQ anchor", method=x["method"], k=x["k"],
                                 concurrency=f(x["concurrency"]), tokens_per_s=f(x["tokens_per_s"]),
                                 speedup_vs_ar=f(x["speedup_vs_ar"]), tpot_p50_ms=f(x["tpot_p50_ms"]),
                                 step_ms=f(x["step_ms"]), tokens_per_step=f(x["tokens_per_step"]),
                                 kv_usage_max=f(x["kv_usage_max"]), preemptions=f(x["preemptions"]),
                                 errors=f(x["errors"]), requests=None, source=x["source"]))

    # Local RTX 2080 Ti FP16 is a separate AR-only reference, not an SD sweep.
    p = refs / "2080ti/fp16_ar_concurrency_summary.csv"
    with p.open(newline="", encoding="utf-8-sig") as fh:
        for x in csv.DictReader(fh):
            tps = f(x.get("tokens_per_s"))
            rows.append(dict(hardware="RTX 2080 Ti", model="Qwen3-8B", precision="FP16",
                             kv_cache="auto", resource_mode="full-card / local FP16 run",
                             experiment="FP16 AR-only reference", method="ar", k="",
                             concurrency=f(x.get("concurrency")), tokens_per_s=tps,
                             speedup_vs_ar=1.0 if tps is not None else None,
                             tpot_p50_ms=(f(x.get("tpot_p50_s")) or 0) * 1000 or None,
                             step_ms=f(x.get("step_ms")), tokens_per_step=1.0,
                             kv_usage_max=f(x.get("kv_usage_max")),
                             preemptions=f(x.get("preemptions")), errors=f(x.get("errors")),
                             requests=f(x.get("requests_recorded")),
                             source=str(p.relative_to(root))))

    # H100 merged cells include valid closed-loop cells for AWQ/BF16 8B and
    # BF16 32B, including full-card, FP8-KV, and memory-limited experiments.
    p = refs / "h100/cells.csv"
    with p.open(newline="", encoding="utf-8-sig") as fh:
        for x in csv.DictReader(fh):
            if x.get("kind") != "conc" or x.get("measurement_valid", "").lower() != "true":
                continue
            target = x.get("target", "")
            model = {"qwen3-8b-awq": "Qwen3-8B-AWQ", "qwen3-8b": "Qwen3-8B",
                     "qwen3-32b": "Qwen3-32B"}.get(target, target)
            precision = "AWQ" if target == "qwen3-8b-awq" else "BF16"
            mem = x.get("gpu_mem_gib")
            resource = f"{mem}-GiB memory ceiling" if mem else "full-card"
            tps = f(x.get("tokens_per_s"))
            rows.append(dict(hardware="H100", model=model, precision=precision,
                             kv_cache=x.get("kv_cache_dtype") or "auto", resource_mode=resource,
                             experiment=x.get("plan"), method=x.get("method"), k=x.get("k"),
                             concurrency=f(x.get("value")), tokens_per_s=tps,
                             speedup_vs_ar=f(x.get("tokens_per_s_vs_ar")),
                             tpot_p50_ms=(f(x.get("tpot_p50")) or 0) * 1000 or None,
                             step_ms=f(x.get("step_ms")),
                             tokens_per_step=(tps * f(x.get("step_ms")) / 1000
                                              if tps is not None and f(x.get("step_ms")) is not None else None),
                             kv_usage_max=f(x.get("kv_usage_max")),
                             preemptions=f(x.get("preemptions")), errors=f(x.get("errors")),
                             requests=f(x.get("request_count")), source=str(p.relative_to(root))))

    # H200 report groups store one cell record per server and concurrency.
    for folder in sorted((refs / "h200").glob("tierA_*")):
        plan_path, cells_path = folder / "plan.json", folder / "cells.json"
        if not plan_path.exists() or not cells_path.exists():
            continue
        plan, cell_data = json.loads(plan_path.read_text()), json.loads(cells_path.read_text())
        target = plan.get("server_defaults", {}).get("target", "")
        model = {"qwen3-8b-awq": "Qwen3-8B-AWQ", "qwen3-8b": "Qwen3-8B",
                 "qwen3-32b": "Qwen3-32B"}.get(target, target)
        precision = "AWQ" if target == "qwen3-8b-awq" else "BF16"
        for srv in plan.get("servers", []):
            if not srv.get("concurrency"):
                continue
            cfg, entry = {**plan.get("server_defaults", {}), **srv}, cell_data.get(srv["name"], {})
            for conc, cell in entry.get("cells", {}).items():
                tps = f(cell.get("tokens_per_s"))
                if tps is None:
                    continue
                ar_srv = next((s for s in plan["servers"] if s.get("method") == "ar"
                               and s.get("kv_cache_dtype", "auto") == cfg.get("kv_cache_dtype", "auto")
                               and s.get("concurrency")), None)
                ar_tps = f(cell_data.get(ar_srv["name"], {}).get("cells", {}).get(conc, {}).get("tokens_per_s")) if ar_srv else None
                mem = cfg.get("gpu_mem_gib") or cfg.get("num_gpu_blocks")
                resource = f"{mem}-GiB/memory limited" if mem else "full-card"
                step = f(cell.get("step_ms"))
                rows.append(dict(hardware="H200", model=model, precision=precision,
                                 kv_cache=cfg.get("kv_cache_dtype", "auto"), resource_mode=resource,
                                 experiment=folder.name, method=cfg.get("method"), k=cfg.get("k", ""),
                                 concurrency=f(conc), tokens_per_s=tps,
                                 speedup_vs_ar=(tps / ar_tps if ar_tps else None),
                                 tpot_p50_ms=(f(cell.get("tpot_p50")) or 0) * 1000 or None,
                                 step_ms=step,
                                 tokens_per_step=(tps * step / 1000 if step is not None else None),
                                 kv_usage_max=f(cell.get("kv_usage_max")),
                                 preemptions=f(cell.get("preemptions")), errors=f(cell.get("errors")),
                                 requests=f(cell.get("n_requests_inside")),
                                 source=str(cells_path.relative_to(root))))

    rows.sort(key=lambda x: (x["hardware"], x["model"], x["precision"], x["experiment"],
                             x["method"], f(x["concurrency"]) or -1))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} normalized closed-loop rows to {out}")
    for hw in ("RTX 2080 Ti", "RTX 3090", "H100", "H200", "RTX 4060"):
        print(f"{hw}: {sum(row['hardware'] == hw for row in rows)} rows")


if __name__ == "__main__":
    main()
