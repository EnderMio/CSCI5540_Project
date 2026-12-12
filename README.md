# When Does Speculative Decoding Pay Off under KV-Cache Pressure?

CSCI5540 Machine Learning Systems, Group 5. A measurement study of speculative decoding (SD) in vLLM 0.32 with Qwen3
targets: how its advantage over autoregressive decoding (AR) changes with load, with the memory left for the KV cache,
and with the cost of verifying longer drafts. Methods: n-gram lookup, SuffixDecoding, a Qwen3-0.6B draft model,
EAGLE-3 and DFlash. Testbeds: one H200, one RTX 3090 and one RTX 4060.

- **Final report:** [`report/Group_5_Final_Report.pdf`](report/Group_5_Final_Report.pdf)
- **Reproduce its numbers, tables and figures:** `python report/reproduce.py` (no GPU; Python 3.9+, numpy, matplotlib).
  [`report/README.md`](report/README.md) maps every part of the report to the results and the scripts that produced
  them, and lists the known differences. [`report/output/numbers.md`](report/output/numbers.md) has every number,
  printed against reproduced.

## Layout

| Path | Contents |
| --- | --- |
| [`report/`](report/) | The final report, `reproduce.py`, and its output (all numbers, Tables 2–4, Figures 1–4) |
| `bench/` | The shared pipeline: workload sampling (`workload.py`), vLLM server launch (`server.py`), open-loop replay (`run_cells.py`, `client.py`), closed-loop microbenchmark (`microbench.py`), metrics and SLOs (`metrics.py`, `calibrate.py`), and the analyses the report uses (`speedup.py`, `steptime.py`, `criterion.py`, `agreement.py`, `export_summaries.py`) |
| `scripts/` | Per-testbed drivers, e.g. `run_h200.sh` and `make_h200_plans.py` (H200), `node_job.sh` (the CSE cluster job behind the RTX 3090 runs) |
| `plans/`, `members/*/plans/` | JSON plans; each fully specifies one job (servers, methods, k, memory settings, rates or concurrencies) |
| [`reports/h200/`](reports/h200/) | H200 results used in the report: per-plan `cells.json`, `speedup.md`, `steptime.md`, `calibration.json` |
| [`members/EnderMio/`](members/EnderMio/) | RTX 3090 (Qwen3-4B) runs: one report per run (`docs/`), plans, per-cell summary CSVs (`summaries/`), the outputs for the agreement check (`agreement/`) |
| [`members/KleinBlueC/rtx4060_profiling/`](members/KleinBlueC/rtx4060_profiling/), [`members/KleinBlueC/cudagraph_followup/`](members/KleinBlueC/cudagraph_followup/PROVENANCE.md) | RTX 4060 hierarchical profiling (L0 end to end to L4 Nsight Compute), imported from its own repository at `1b5eeba`; the CUDA-graph follow-up, from the 4060 paper's data package |
| `docs/DATA.md` | Datasets and tokenizer (pinned revisions, SHA256) and the command that rebuilds each `traces/` directory |
| `tests/` | GPU-free tests of the pipeline: `python -m unittest discover -s tests -t tests` |
| `members/<account>/`, `docs/`, `reports/rtx4060/`, `reports/cross_hardware/` | Other experiments that are not in the final report (below) |

## Running the experiments again

Traces are rebuilt from pinned dataset revisions with the commands in `docs/DATA.md` (they are not in git). Model
weights come from Hugging Face (Qwen3-4B/8B/8B-AWQ/32B, Qwen3-0.6B, `AngelSlim/Qwen3-*_eagle3`, the DFlash heads).

- **H200:** `scripts/run_h200.sh` runs the plans in `plans/h200/` (smoke, calibration, Tier A) and `scripts/run_h200.sh
  report` writes `reports/h200/`. Setup and expected times: `docs/H200_PLAN.md`; retest findings: `docs/H200_RETEST.md`.
- **RTX 3090:** each plan in `members/EnderMio/plans/` is one job. `python bench/run_cells.py --plan PLAN --models DIR
  --out DIR` starts each server in turn and replays its trace (`scripts/node_job.sh` is the cluster wrapper), and
  `bench/export_summaries.py` turns a job's results into the summary CSVs. These runs used the shared code at or
  before commit `656438b`, and the plans are in that commit's format (`members/README.md`). The run reports in
  `members/EnderMio/docs/` record the predictions written before each run and the results.
- **RTX 4060:** `members/KleinBlueC/rtx4060_profiling/REPRODUCING.md` (pinned Docker image; L0 matrix, then L1–L4).

The raw per-request logs and profiler captures are kept by the member who ran them; the summaries in this repository
are what the report and `report/reproduce.py` use.

## Reading the RTX 3090 summary CSVs

- `*_cells.csv`: one row per (server, nominal rate). `rate_realized` is the arrival rate actually seen in the
  measurement window and can differ from `rate_nominal` by 10–20%. `attainment_*` and `goodput_rps_*` are given for
  the tight, primary and loose SLOs in `members/EnderMio/summaries/slos.json`; primary is the main setting.
  `unstable` means the queue kept growing or requests were unfinished. Latencies are in seconds. `sd_*` columns are
  empty for AR.
- `*_microbench.csv`: closed loop at fixed concurrency. `step_ms` is the engine step time implied by throughput.

## Other experiments in this repository (not in the final report)

| Where | What |
| --- | --- |
| [`members/Hetailang/`](members/Hetailang/README.md), `members/Hetailang/rtx5060/`, `docker/5060/`, `plans/rtx5060/`, `scripts/*rtx5060*` | H100 study (Qwen3-8B-AWQ, 8B, 32B) and RTX 5060 study |
| `members/s2316829/` | RTX 2080 Ti runs and report (two web uploads: `2080ti_v1/` was `out 3/`, `2080ti_v2/` was at the top level until 13 Dec) |
| `docs/RTX4060_*.md`, `reports/rtx4060/`, `plans/rtx4060/`, `docker/4060/` | The earlier RTX 4060 serving study (before the profiling study above) |
| `docs/CROSS_HARDWARE_SPECULATIVE_DECODING_REPORT.md`, `docs/cross_hardware_reference/`, `reports/cross_hardware/` | Cross-hardware comparison of 8 Nov |
| `docs/B300_PLAN.md`, `plans/b300/`, `docs/4090D_PLAN.md`, `plans/4090d/` | Plans for B300 and RTX 4090D |
| `members/EnderMio/docs/` | Every RTX 3090 run, including those the report does not cite (pilot, calibration, repetitions 1 and 3, Tier A on Qwen3-8B) |
| [`docs/RERUNS_20261108.md`](docs/RERUNS_20261108.md) | The 8 Nov check of every card's results (SuffixDecoding cache reuse, DFlash on AWQ targets) |
| `slides/` | Mid-term presentation |

## Use of AI tools

The shared pipeline, the RTX 3090 experiments and their reports, and the reproduction package in `report/` were built
by Yuanzhe Shi with an AI coding agent (Claude Code). Commits made this way carry a `Co-Authored-By: Claude` trailer.
