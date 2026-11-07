# RTX 4060 first-wave result checklist

This first wave uses the same Qwen3-8B-AWQ target, InstructCoder traces, speculative methods, concurrency points, and measured metrics as the RTX 4090D AWQ plans where the 8 GiB card can run them. It keeps the 4060 serving configuration deliberately conservative (`gpu_util=0.86`, `max_model_len=4096`, `max_num_seqs=8`, 512 batched tokens, eager mode) so the experiment produces measurements before any tuning.

## Scope against the RTX 4090D branch

The 4090D full-auto plan sweeps AR, EAGLE3 k2/4/8, GPU n-gram k2/4/8, draft-model k2/4/8, DFlash k8/16, and SuffixDecoding k8/16. Its FP8 plan uses the first k per method; smoke also checks FP8 KV and an 8 GiB memory emulation; its calibration uses AR, EAGLE3, and draft-model methods.

The physical 4060 smoke tests attempt each method at its first k with both auto and FP8 KV. EAGLE3, the 0.6B draft model, and DFlash fail to leave usable KV cache on this 8 GiB target, so their status and startup logs are feasibility results rather than missing successful performance cells. The main performance comparison covers AR, GPU n-gram, and SuffixDecoding, which passed smoke. `microbench_auto_ksweep.json` extends the 4090D full-auto k sweep for the methods that do fit: n-gram k4/k8 and SuffixDecoding k16. BF16 Qwen3-8B is outside this first wave because its weights alone exceed the card's memory budget.

## Evidence retained per cell

The raw result directory stores the exact plan, server startup and KV-capacity metadata, server logs, per-request JSONL, scraped vLLM metrics JSONL, and per-cell summaries. Closed-loop summaries cover aggregate tokens/s, observed committed tokens per engine step, p50 TPOT, inferred step time, running-request count, KV-cache peak, preemptions, speculative acceptance, completed requests, and errors. Open-loop summaries cover TTFT/TPOT/E2E percentiles, SLO attainment and goodput for tight/primary/loose calibrated SLOs, queue time and instability, KV use, preemptions, acceptance, unfinished requests, and errors.

`bench/export_summaries.py` emits portable CSVs with server settings and the measurements above. `bench/speedup.py`, `bench/steptime.py`, and `bench/compare.py` reproduce the Markdown analyses used by the H200 reports. `bench/plot_4060.py` writes SVG curves for throughput, speedup, TPOT, tokens per step, KV use, SLO goodput, attainment, TTFT p95, and TPOT p95. The report driver is `scripts/report_rtx4060.sh`.

## Final report artifacts

After smoke, microbench, calibration, and main runs are complete, `reports/rtx4060/` should contain:

- `calibration.md`, `speedup_auto.md`, `steptime_auto.md`, `speedup_fp8.md`, `steptime_fp8.md`, and `main_auto_primary.md`;
- one CSV for each smoke, calibration, main, and microbenchmark plan;
- SVG curve sets under `figures/microbench/`, `figures/calibration/`, and `figures/main_auto/`;
- an environment record and a concise conclusion describing which methods fit, the measured concurrency and arrival-rate results, and hardware-limited methods.

Raw files remain in `docker/4060/results/` and are resumable with `bench/run_cells.py --resume`. Do not call the wave complete until each planned cell has either a successful summary or a recorded explicit infeasibility/failure, and the report artifacts above have been generated and checked.
