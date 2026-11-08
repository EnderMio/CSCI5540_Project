# Sicheng 2080 Ti Submission Manifest

Author: Sicheng Leng  
Hardware: one NVIDIA GeForce RTX 2080 Ti, 22 GiB  
Shared workload: InstructCoder `ic_main_n800`, seed 5540  

## Completed experiment lines

- `Qwen3-8B-AWQ`: one full-card auto-KV scan plus earlier low-load and 1.5K-token comparisons. The scan covers AR, GPU n-gram `k=2/4/8`, draft `k=2/4/8`, EAGLE-3 `k=2/4/8`, Suffix `k=8/16`, and DFlash `k=8/16` where the DFlash `k=16`, concurrency 256 cell is recorded as a runtime limitation.
- `Qwen3-8B FP16`: AR smoke and fixed-concurrency baseline at concurrency `1/4/8/16/32/64/128/256`. FP16 speculative-decoding methods were not run; whether they are required remains a group decision.

## Derived data

- `fair_lowload_combined.csv`: AWQ rate-based fair comparison.
- `kvstress_1536_combined.csv`: AWQ 1.5K-token stress comparison.
- `full_auto_success/full_auto_success_microbench_combined.csv`: 69 successful AWQ full-card rows, including the draft `k=2` retry.
- `fp16_ar_concurrency_summary.csv`: eight FP16 AR concurrency rows.
- `calibration_2080ti_qwen3-8b-awq.json`: AWQ calibration SLOs.
- `plans/awq/`: actual AWQ full-card/probe/main plans used for the submitted runs.
- `plans/calibration/`: calibration plan, actual run plan, SLO JSON, and trace provenance.
- `runtime_limitations/dflash_k16_conc256/`: timeout summary and per-request evidence.

## Figures

- `fair_lowload_*.png`
- `kvstress_1536_*.png`
- `full_auto_figures/*.png`
- `fp16_ar_*.png`

## Runtime-limited result

DFlash `k=16` at concurrency 256 is excluded from successful CSVs and formal ranking because 116 requests reached the 900-second client timeout. The server did not report OOM or KV preemption. This limitation is described in the reports and is intentionally not plotted as an algorithm result.

## Report files

- `REPORT_SICHENG_LENG_2080TI.md`
- `REPORT_SICHENG_LENG_2080TI.pdf`
- `REPORT_SICHENG_LENG_2080TI_latest.pdf`
- `build_report_pdf.py`

## Scope boundary

This package does not claim completion of every AWQ memory setting, repeated trial, SPEED-Bench trace, or FP16 speculative-decoding sweep. It contains the single-run AWQ full-card auto-KV contribution and the FP16 AR baseline described above.

The detailed Chinese reproduction notes are in the sibling `../docs/` directory. The raw vLLM run directories remain under the repository `runs/` directory; this `out/` directory contains the report-ready summaries, calibration, environment record, figures, and manifest.
