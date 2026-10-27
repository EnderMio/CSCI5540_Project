# Speculative Decoding under KV-Cache Capacity Constraints and Online Load

CSCI5540 Group 5. A controlled measurement of when speculative decoding (SD) helps an online LLM service under a fixed
GPU memory budget, separating capacity effects (KV admission, preemption, queueing) from execution costs (drafting,
verification). Reproduction and characterization; no new decoding algorithm.

- Methods: autoregressive (AR), n-gram prompt lookup, EAGLE-3, Qwen3-0.6B draft model.
- Target model: Qwen3-4B, non-thinking mode, served with vLLM 0.32 on one RTX 3090.
- Workloads: InstructCoder now; SPEED-Bench planned. Poisson arrivals.
- Primary metric: goodput, the number of requests per second that meet both the TTFT and mean-TPOT SLOs.

## Where things are

| Path | Contents |
| --- | --- |
| `docs/PLAN.md` | Working plan, milestones, open decisions |
| `docs/*_2026MMDD.md` | One report per experiment: setup, predictions written before the run, results |
| `summaries/` | One small CSV per run: every server × arrival-rate cell, plus microbenchmark cells. **Start here for analysis and plots.** |
| `plans/` | JSON plans; each fully specifies one job (servers, memory settings, rates, trace) |
| `bench/` | The pipeline: workload sampling, vLLM server launch, replay client, metrics, comparison, microbenchmark |
| `scripts/node_job.sh` | What runs on the GPU node |
| `tests/fake_server.py` | A fake OpenAI-compatible server for testing the client without a GPU |

## Results so far

| Run | Report | Summary files |
| --- | --- | --- |
| Feasibility pilot | `docs/PILOT_20261022.md` | — |
| Calibration (SLOs) and draft-length tuning | `docs/CALIB_20261022.md` | `summaries/slos.json`, `summaries/ktune-v1_cells.csv` |
| Main sweep, repetition 1 | `docs/MAIN_REP1_20261022.md` | `summaries/main-rep1_cells.csv` |
| Main sweep, repetition 2 (KV-bound regime) | `docs/MAIN_REP2_20261022.md` | `summaries/main-rep2_cells.csv` |
| Main sweep, repetition 3 (second arrival schedule, microbenchmark) | `docs/MAIN_REP3_20261022.md` | `summaries/main-rep3b_cells.csv`, `summaries/main-rep3b_microbench.csv` |
| Runtime v2 check (FlashInfer sampler) | `docs/RUNTIME_V2_20261022.md` | `summaries/fi-check-v1_*.csv` |
| Main sweep, repetition 4 (four arrival schedules, same requests) | `docs/MAIN_REP4_20261023.md` | `summaries/main-rep4-r_cells.csv` |
| KV-budget criterion (reanalysis, no new runs) | `docs/CRITERION_20261027.md` | `bench/criterion.py` on the repetition-4 and microbenchmark CSVs |

Main findings so far (details in the reports):
- **Same total memory:** AR beats EAGLE-3. EAGLE-3's fixed overhead (about 0.95 GiB) takes 36–43% of AR's KV capacity.
- **Same number of KV tokens:** EAGLE-3 wins. Requests finish sooner and hold KV for less time.
- **Microbenchmark:** EAGLE-3 stops paying off near 32 running requests, the draft model between 16 and 32, n-gram near 16.
- **Comparing methods:** one arrival schedule per rate supports the ordering of methods, not their absolute maximum sustainable rates. Compare SLO-attainment curves on the same schedule.
- **Why the two comparisons disagree:** the rate ratio is predicted by each method's microbenchmark throughput at the concurrency its own KV capacity allows (Little's law), within about 0.05 of the online results with no fitted parameters. Speculation wins when its throughput at its own KV-limited concurrency beats AR's at AR's.

### Reading the summary CSVs

- `*_cells.csv`: one row per (server, nominal rate).
  - `rate_realized` is the arrival rate actually seen in the measurement window. It can differ from `rate_nominal` by 10–20%.
  - `attainment_*` and `goodput_rps_*` are given for the tight, primary and loose SLOs in `summaries/slos.json`. Primary is the main setting.
  - `unstable` means the queue kept growing or requests were unfinished.
  - Latencies are in seconds.
  - `sd_*` columns are empty for AR.
- `*_microbench.csv`: closed loop at fixed concurrency. `step_ms` is the engine step time implied by throughput.
- Regenerate with `python bench/export_summaries.py --calib <calibration.json> --out summaries <run>/results ...`.

The raw per-request logs (about 2 GB so far) are not in git. Ask Yuanzhe if you need them.

## Working together

- `bench/`, `plans/` and `scripts/` (the pipeline) are changed only by Yuanzhe. Please put your own work in your own folder, such as `analysis/` or `slides/`.
- Pull before you push.
- Experiments run on the CSE cluster's `csci5540` partition. The cluster-specific submission scripts are kept outside this repository, because they contain account details. A how-to-run guide will be added if others need to run jobs.

## Use of AI tools

The pipeline, the experiment runs and the reports were built by Yuanzhe with an AI coding agent (Claude Code). Commits made this way carry a `Co-Authored-By: Claude` trailer.
