# Speculative Decoding under KV-Cache Capacity Constraints and Online Load

CSCI5540 Group 5. A controlled measurement of when speculative decoding (SD) helps an online LLM service under a fixed
GPU memory budget, separating capacity effects (KV admission, preemption, queueing) from execution costs (drafting,
verification). Reproduction and characterization; no new decoding algorithm.

**H100 results (7 Nov 2026):** [Hetailang's experiment index](members/Hetailang/README.md),
[results and H200 comparison](members/Hetailang/docs/H100_RESULTS_20261107.md), and
[per-cell CSV](members/Hetailang/summaries/h100_overall_20261107/cells.csv).
The H100 study covers Qwen3-8B-AWQ, Qwen3-8B BF16 and Qwen3-32B BF16: 425 valid measurements and
20 explicitly excluded 80-GiB-budget cells. The original RTX 3090 study is described below.

- Methods: autoregressive (AR), n-gram prompt lookup, EAGLE-3, Qwen3-0.6B draft model.
- Target model: Qwen3-4B, non-thinking mode, served with vLLM 0.32 on one RTX 3090.
- Workloads: InstructCoder now; SPEED-Bench planned. Poisson arrivals.
- Primary metric: goodput, the number of requests per second that meet both the TTFT and mean-TPOT SLOs.

## Where things are

| Path | Contents |
| --- | --- |
| `docs/` | Shared by the group: the proposal, the working plan, group decisions |
| `docs/DATA.md` | Where the datasets and tokenizer come from (pinned revisions, SHA256) and the command that rebuilds each `traces/` directory |
| [`docs/RERUNS_20261108.md`](docs/RERUNS_20261108.md) | **Read before using any result.** The 8 Nov check of every card's results: SuffixDecoding after a server's first cell and DFlash on AWQ targets are not usable; what to rerun or correct per card; what can already go into the report |
| `members/<github-account>/` | Each member's own experiments: `docs/` (one report per experiment), `plans/` (JSON plans, each fully specifying one job), `members/EnderMio/summaries/` (one small CSV per run). See `members/README.md` |
| `members/EnderMio/summaries/` | Per-cell CSVs of the Qwen3-4B / RTX 3090 runs. **Start here for analysis and plots.** |
| [`members/Hetailang/`](members/Hetailang/README.md) | H100 scripts, pinned H200 comparison plans, results, figures, environment records and reproduction instructions |
| `docs/proposal.tex`, `docs/B300_PLAN.md`, `plans/b300/` | The current proposal; mihara-bot's B300 plan and its plans (Qwen3-8B / 32B, more SD methods and KV options) |
| `tests/` | GPU-free tests of the pipeline (`python -m unittest discover -s tests -t tests`; see `tests/README.md`) |
| `docker/5060/`, `docs/RTX5060_SETUP.md`, `plans/rtx5060/`, `scripts/*rtx5060*` | Hetailang's RTX 5060 setup, plans and campaign scripts |
| `out 3/`, and `REPORT_SICHENG_LENG_2080TI.md` / `.pdf` with its CSV, JSON and PNG files at the top level | s2316829's RTX 2080 Ti runs and report (uploaded through the web page, kept where they were uploaded; the report's `SUBMISSION_MANIFEST.md` lists its files) |
| `bench/` | The pipeline: workload sampling, vLLM server launch, replay client, metrics, comparison, microbenchmark |
| `scripts/node_job.sh` | What runs on the GPU node |

**RTX 5060 results (18 Nov 2026):** [Hetailang's report and data](members/Hetailang/rtx5060/README.md).
443 measurement/calibration cells and 32,553 requests completed without request errors. Includes three-repeat
offline/online sweeps, isolated Suffix cache controls, and explicit neural-method memory exclusions.
FP8 doubles KV capacity but changes output agreement; quality and runtime-image limitations are documented.
[Windows/WSL2 setup](docs/RTX5060_SETUP.md) and [reproduction commands](docker/5060/README.md).

## Results so far (EnderMio: Qwen3-4B on one RTX 3090)

| Run | Report | Summary files |
| --- | --- | --- |
| Feasibility pilot | `members/EnderMio/docs/PILOT_20261022.md` | — |
| Calibration (SLOs) and draft-length tuning | `members/EnderMio/docs/CALIB_20261022.md` | `members/EnderMio/summaries/slos.json`, `members/EnderMio/summaries/ktune-v1_cells.csv` |
| Main sweep, repetition 1 | `members/EnderMio/docs/MAIN_REP1_20261022.md` | `members/EnderMio/summaries/main-rep1_cells.csv` |
| Main sweep, repetition 2 (KV-bound regime) | `members/EnderMio/docs/MAIN_REP2_20261022.md` | `members/EnderMio/summaries/main-rep2_cells.csv` |
| Main sweep, repetition 3 (second arrival schedule, microbenchmark) | `members/EnderMio/docs/MAIN_REP3_20261022.md` | `members/EnderMio/summaries/main-rep3b_cells.csv`, `members/EnderMio/summaries/main-rep3b_microbench.csv` |
| Runtime v2 check (FlashInfer sampler) | `members/EnderMio/docs/RUNTIME_V2_20261022.md` | `members/EnderMio/summaries/fi-check-v1_*.csv` |
| Main sweep, repetition 4 (four arrival schedules, same requests) | `members/EnderMio/docs/MAIN_REP4_20261023.md` | `members/EnderMio/summaries/main-rep4-r_cells.csv` |
| KV-budget criterion (reanalysis, no new runs) | `members/EnderMio/docs/CRITERION_20261027.md` | `bench/criterion.py` on the repetition-4 and microbenchmark CSVs |

Main findings so far (details in the reports):
- **Same total memory:** AR beats EAGLE-3. EAGLE-3's fixed overhead (about 0.95 GiB) takes 36–43% of AR's KV capacity.
- **Same number of KV tokens:** EAGLE-3 wins. Requests finish sooner and hold KV for less time.
- **Microbenchmark:** EAGLE-3 stops paying off near 32 running requests, the draft model between 16 and 32, n-gram near 16.
- **Comparing methods:** one arrival schedule per rate supports the ordering of methods, not their absolute maximum sustainable rates. Compare SLO-attainment curves on the same schedule.
- **Why the two comparisons disagree:** the rate ratio is predicted by each method's microbenchmark throughput at the concurrency its own KV capacity allows (Little's law), within about 0.05 of the online results with no fitted parameters. Speculation wins when its throughput at its own KV-limited concurrency beats AR's at AR's.

### Reading the summary CSVs

- `*_cells.csv`: one row per (server, nominal rate).
  - `rate_realized` is the arrival rate actually seen in the measurement window. It can differ from `rate_nominal` by 10–20%.
  - `attainment_*` and `goodput_rps_*` are given for the tight, primary and loose SLOs in `members/EnderMio/summaries/slos.json`. Primary is the main setting.
  - `unstable` means the queue kept growing or requests were unfinished.
  - Latencies are in seconds.
  - `sd_*` columns are empty for AR.
- `*_microbench.csv`: closed loop at fixed concurrency. `step_ms` is the engine step time implied by throughput.
- Regenerate with `python bench/export_summaries.py --calib <calibration.json> --out members/EnderMio/summaries <run>/results ...`.

The raw per-request logs (about 2 GB so far) are not in git. Ask Yuanzhe if you need them.

## Working together

- Your own plans, reports, summaries, analysis and slides go in `members/<your-github-account>/`. Do not delete or edit files in another member's folder; ask them first if something should move.
- Shared code (`bench/`, `scripts/`, `tests/`) changes through a branch and a merge request; the GPU-free tests (`python -m unittest discover -s tests -t tests`) must pass. Do not remove a feature another member's plans still use.
- Each report or plan records the code commit it ran on, so old records stay reproducible after the shared code changes.
- Pull before you push.
- Experiments run on the CSE cluster's `csci5540` partition. The cluster-specific submission scripts are kept outside this repository, because they contain account details. A how-to-run guide will be added if others need to run jobs.

## Use of AI tools

The pipeline, the experiment runs and the reports were built by Yuanzhe with an AI coding agent (Claude Code). Commits made this way carry a `Co-Authored-By: Claude` trailer.
