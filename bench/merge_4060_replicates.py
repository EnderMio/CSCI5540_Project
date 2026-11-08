"""Publish replicated RTX 4060 B=16/64 saturation retests.

Raw Docker summaries remain ignored with the rest of docker/4060/results. This
script exports their individual measurements and overlays their means on the
tracked card/cross-card comparison tables after the standard table builder.
"""
import csv
import json
import os
import statistics
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("RESULT_ROOT", ROOT / "docker/4060/results"))
OUT = ROOT / "reports/rtx4060"
CROSS = ROOT / "reports/cross_hardware"
SOURCES = {
    ("ar", "", 16): ("ar_saturation_repeat", "ar_auto"),
    ("ar", "", 64): ("ar_saturation_repeat", "ar_auto"),
    ("suffix", "8", 16): ("sd_best_repeat", "suffix_k8_auto"),
    ("suffix", "8", 64): ("sd_competing_repeat", "suffix_k8_auto"),
    ("suffix", "16", 16): ("sd_competing_repeat", "suffix_k16_auto"),
    ("suffix", "16", 64): ("sd_best_repeat", "suffix_k16_auto"),
}
METRICS = ["tokens_per_s", "step_ms", "tokens_per_chunk", "running_mean",
           "kv_usage_max", "preemptions", "errors", "sd_mean_accept_len",
           "kv_cache_tokens", "tpot_p50", "n_responses_active_in_window",
           "ttft_p50_responses_active_in_window", "ttft_p95_responses_active_in_window",
           "tpot_p50_responses_active_in_window", "tpot_p95_responses_active_in_window",
           "e2e_p50_responses_active_in_window", "e2e_p95_responses_active_in_window"]


def measurements():
    result = {}
    raw_rows = []
    for (method, k, concurrency), (folder, server) in SOURCES.items():
        root = RESULTS / folder
        json.loads((root / "plan.json").read_text())  # Require the provenance plan to be present.
        for repeat in range(1, 4):
            cell = root / f"{server}_repeat_{repeat}" / f"conc{concurrency}" / "summary.json"
            # Some plan runners use the server name without a repeat suffix.
            if not cell.exists():
                cell = root / f"{server}_repeat_{repeat}" / f"conc{concurrency}" / "summary.json"
            if not cell.exists():
                # Results are named by the plan's server key (e.g. suffix_k8_b64_repeat_1).
                candidates = list(root.glob(f"*repeat_{repeat}/conc{concurrency}/summary.json"))
                candidates = [p for p in candidates if (json.loads(p.read_text()).get("concurrency") == concurrency)]
                if len(candidates) != 1:
                    raise FileNotFoundError(f"Cannot uniquely resolve replicate {folder} {method} k={k} B={concurrency} #{repeat}")
                cell = candidates[0]
            data = json.loads(cell.read_text())
            raw = {key: data.get(key, "") for key in METRICS}
            try:
                source = str(cell.relative_to(ROOT))
            except ValueError:
                source = str(cell)
            raw.update(hardware="RTX 4060", method=method, k=k, concurrency=concurrency,
                       repeat=repeat, plan=folder, server=server,
                       source=source)
            raw_rows.append(raw)
        group = [r for r in raw_rows if r["method"] == method and r["k"] == k and r["concurrency"] == concurrency]
        stats = {}
        for field in METRICS:
            vals = [float(r[field]) for r in group if r[field] not in ("", None)]
            stats[field] = statistics.mean(vals) if vals else ""
        stats.update(method=method, k=k, concurrency=concurrency,
                     minimum=min(float(r["tokens_per_s"]) for r in group),
                     maximum=max(float(r["tokens_per_s"]) for r in group),
                     stdev=statistics.stdev(float(r["tokens_per_s"]) for r in group),
                     n=len(group), plan=folder, server=server,
                     source=";".join(r["source"] for r in group))
        result[(method, k, concurrency)] = stats
    return result, raw_rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f)), next(csv.reader([path.open().readline().strip()]))


def update_local_csv(path, values, method, k=None):
    rows, fields = read(path)
    for row in rows:
        key = (row.get("method"), str(row.get("k") or ""), int(row["concurrency"]))
        if key not in values or row.get("method") != method or (k is not None and key[1] != str(k)):
            continue
        m = values[key]
        mapping = {"tokens_per_s":"tokens_per_s", "step_ms":"step_ms", "tau_obs":"tokens_per_chunk",
                   "running_mean":"running_mean", "kv_usage_max":"kv_usage_max", "preemptions":"preemptions",
                   "errors":"errors", "sd_mean_accept_len":"sd_mean_accept_len",
                   "tpot_p50":"tpot_p50", "n_responses_active_in_window":"n_responses_active_in_window",
                   "ttft_p50_responses_active_in_window":"ttft_p50_responses_active_in_window",
                   "ttft_p95_responses_active_in_window":"ttft_p95_responses_active_in_window",
                   "tpot_p50_responses_active_in_window":"tpot_p50_responses_active_in_window",
                   "tpot_p95_responses_active_in_window":"tpot_p95_responses_active_in_window",
                   "e2e_p50_responses_active_in_window":"e2e_p50_responses_active_in_window",
                   "e2e_p95_responses_active_in_window":"e2e_p95_responses_active_in_window"}
        for dest, src in mapping.items():
            if src in fields and m[src] != "":
                row[dest] = f"{m[src]:.6f}"
        if "kv_cache_tokens" in fields and m["kv_cache_tokens"] != "":
            row["kv_cache_tokens"] = f"{m['kv_cache_tokens']:.0f}"
        if "run" in fields:
            row["run"] = "three-run mean; see replicated_saturation.csv"
    write_csv(path, rows)


def main():
    values, raw = measurements()
    write_csv(OUT / "replicated_saturation.csv", raw)
    means = []
    for key, value in values.items():
        means.append({"hardware":"RTX 4060", "method":key[0], "k":key[1], "concurrency":key[2],
                      **{m:value[m] for m in METRICS}, "tokens_per_s_min":value["minimum"],
                      "tokens_per_s_max":value["maximum"], "tokens_per_s_stdev":value["stdev"],
                      "n":value["n"], "source":value["source"]})
    write_csv(OUT / "replicated_saturation_means.csv", means)

    # Keep existing card-local CSV schemas and plots usable, replacing the four
    # old AR/Suffix points with replicated means.
    update_local_csv(OUT / "microbench_auto_microbench.csv", values, "ar")
    update_local_csv(OUT / "microbench_auto_microbench.csv", values, "suffix", "8")
    update_local_csv(OUT / "microbench_auto_ksweep_microbench.csv", values, "suffix", "16")

    # Replace, rather than append to, the old single-run 4060 AR/Suffix anchor
    # cells so downstream best-by-concurrency selection cannot pick stale rows.
    path = CROSS / "awq8b_microbench.csv"
    rows, fields = read(path)
    kept = [r for r in rows if not (
        r.get("hardware") == "RTX 4060" and int(float(r.get("concurrency") or 0)) in (16, 64)
        and (r.get("method") == "ar" or (r.get("method") == "suffix" and str(r.get("k") or "") in ("8", "16")))
        and r.get("kv_cache") == "auto")]
    for (method, k, concurrency), m in values.items():
        row = {f:"" for f in fields}
        row.update(hardware="RTX 4060", model="Qwen3-8B-AWQ", precision="AWQ", kv_cache="auto",
                   resource_mode="physical 8-GiB card (runtime/display reservation)",
                   run="3-run replicated saturation retest", method=method, k=k,
                   concurrency=concurrency, tokens_per_s=m["tokens_per_s"],
                   tpot_p50_ms=m["tpot_p50"]*1000 if m["tpot_p50"] != "" else "",
                   step_ms=m["step_ms"], tokens_per_step=m["running_mean"],
                   kv_usage_max=m["kv_usage_max"], preemptions=m["preemptions"], errors=m["errors"],
                   trace="traces/ic_main_n800", source="reports/rtx4060/replicated_saturation_means.csv")
        kept.append(row)
    write_csv(path, kept)

    # The broader regime table also repeats the original AWQ auto-KV anchors;
    # keep its overlapping cells in sync with these same retest means.
    regime_path = CROSS / "model_regime_microbench.csv"
    if regime_path.exists():
        regime_rows, _ = read(regime_path)
        for r in regime_rows:
            if (r.get("hardware") != "RTX 4060" or r.get("experiment") != "Qwen3-8B-AWQ anchor"
                    or r.get("kv_cache") != "auto"):
                continue
            key = (r.get("method"), str(r.get("k") or ""), int(float(r.get("concurrency") or 0)))
            m = values.get(key)
            if not m:
                continue
            r["tokens_per_s"] = m["tokens_per_s"]
            r["tpot_p50_ms"] = m["tpot_p50"] * 1000 if m["tpot_p50"] != "" else ""
            r["step_ms"] = m["step_ms"]
            r["tokens_per_step"] = m["tokens_per_chunk"]
            r["kv_usage_max"] = m["kv_usage_max"]
            r["preemptions"] = m["preemptions"]
            r["errors"] = m["errors"]
            r["source"] = "reports/rtx4060/replicated_saturation_means.csv"
            if r["method"] == "ar":
                r["speedup_vs_ar"] = 1.0
            else:
                base = values[("ar", "", key[2])]["tokens_per_s"]
                r["speedup_vs_ar"] = m["tokens_per_s"] / base
        write_csv(regime_path, regime_rows)

    # Recompute same-card speedups and best method after replacing measurements.
    ar = {(r["hardware"],r["resource_mode"],r["kv_cache"],str(r["concurrency"])):float(r["tokens_per_s"])
          for r in kept if r["method"] == "ar" and r["tokens_per_s"] not in ("",None)}
    for r in kept:
        base=ar.get((r["hardware"],r["resource_mode"],r["kv_cache"],str(r["concurrency"])))
        if base and r["tokens_per_s"] not in ("",None): r["speedup_vs_ar"]=float(r["tokens_per_s"])/base
    write_csv(path, kept)
    summary_path=CROSS / "awq8b_best_by_concurrency.csv"
    summary, sf=read(summary_path)
    groups={}
    for r in kept:
        if r["kv_cache"]!="auto": continue
        key=(r["hardware"],r["resource_mode"],r["kv_cache"],str(r["concurrency"]))
        groups.setdefault(key,[]).append(r)
    out=[]
    for key,group in groups.items():
        if key[0] != "RTX 4060" or key[2] != "auto" or key[3] not in ("16", "64"):
            continue
        baseline=next((r for r in group if r["method"]=="ar"),None)
        sds=[r for r in group if r["method"]!="ar" and r["tokens_per_s"] not in ("",None) and float(r["errors"] or 0)==0]
        best=max(sds,key=lambda r:float(r["tokens_per_s"])) if sds else None
        out.append(dict(zip(sf,key)) | {"ar_tokens_per_s":"" if not baseline else baseline["tokens_per_s"],
            "best_sd_method":"" if not best else best["method"],"best_sd_k":"" if not best else best["k"],
            "best_sd_tokens_per_s":"" if not best else best["tokens_per_s"],
            "best_sd_speedup_vs_ar":"" if not best else best["speedup_vs_ar"],
            "best_sd_tpot_p50_ms":"" if not best else best["tpot_p50_ms"],
            "best_sd_kv_usage_max":"" if not best else best["kv_usage_max"],
            "best_sd_preemptions":"" if not best else best["preemptions"],
            "best_sd_errors":"" if not best else best["errors"]})
    others=[r for r in summary if r.get("hardware")!="RTX 4060" or r.get("kv_cache")!="auto" or str(r.get("concurrency")) not in ("16","64")]
    write_csv(summary_path,others+out)

    # Regenerate the per-card speedup and step-time analyses from the updated
    # means, rather than leave the pre-retest single-run values in place.
    with tempfile.TemporaryDirectory(prefix="4060-replicated-") as td:
        run = Path(td)
        for report_name in ("microbench_auto_microbench.csv", "microbench_auto_ksweep_microbench.csv"):
            data, _ = read(OUT / report_name)
            for r in data:
                server = r["server"]
                cell = run / server / f"conc{r['concurrency']}" / "summary.json"
                cell.parent.mkdir(parents=True, exist_ok=True)
                cell.write_text(json.dumps({"tokens_per_s":float(r["tokens_per_s"]),
                    "step_ms":float(r["step_ms"]),"tau_obs":float(r["tau_obs"]),
                    "kv_usage_max":float(r["kv_usage_max"]),"preemptions":float(r["preemptions"])}))
        subprocess.run(["python3", str(ROOT/"bench/speedup.py"), str(run), "--ref", "ar_auto",
                        "--tau", "obs", "--out", str(OUT/"speedup_auto.md")], check=True, cwd=ROOT,
                       stdout=subprocess.DEVNULL)
        subprocess.run(["python3", str(ROOT/"bench/steptime.py"), str(run), "--ref", "ar_auto",
                        "--out", str(OUT/"steptime_auto.md")], check=True, cwd=ROOT,
                       stdout=subprocess.DEVNULL)
    print("Published three-run means for six RTX 4060 cells and refreshed local/cross-hardware tables.")


if __name__ == "__main__":
    main()
