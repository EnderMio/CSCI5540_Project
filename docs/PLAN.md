# Working Plan

Living document. `docs/proposal.tex` defines scope; this file tracks how we execute it. GPU-specific plans:
`docs/B300_PLAN.md`, `docs/4090D_PLAN.md`, `docs/H200_PLAN.md`.

## Scope (from the proposal)

On top of a production-default vLLM stack, which SD method to use, when to enable it, and with which KV techniques, across
GPUs with different memory and bandwidth.
- SD: n-gram, SuffixDecoding, Qwen3-0.6B draft model, EAGLE-3, DFlash; fixed k and dynamic SD.
- KV: prefix caching, CPU offload, FP8 KV (Tier A, serving engine); KIVI, SnapKV, StreamingLLM and compressed-KV
  self-drafting (Tier B, Transformers + kvpress).
- Targets: Qwen3-8B-AWQ, Qwen3-8B, Qwen3-32B, non-thinking mode. Drafter: Qwen3-0.6B.
- Metrics: tau, c and S = tau / c; TTFT, TPOT, throughput, goodput; KV capacity, preemptions.

## Pipeline components

| Component | Purpose | Status |
| --- | --- | --- |
| Runtime | Relocatable Python + vLLM per GPU architecture, staged for nodes without internet | B300 runtime to build |
| Model/data staging | Pinned HF revisions, copied to the GPU node, SHA-256 manifest | to stage for B300 |
| `bench/workload.py` | Sample prompts (InstructCoder, SPEED-Bench, MT-Bench, HumanEval, GSM8K, AIME, LongBench v2), length bins, seeded Poisson arrivals, disjoint calib/main halves | loaders tested on small files |
| `bench/client.py` | Open-loop replay with streaming; per-request timings; `/metrics` scraper (KV usage, queue, preemptions, SD acceptance) | works |
| `bench/server.py` | Launch vLLM per target, SD method and KV option, with a memory ceiling (fraction or GiB) or KV cap; record the actual allocation | new options untested on GPU |
| `bench/run_cells.py` | Run a plan (servers x arrival rates / concurrencies) in one job; `--resume` continues a plan split over sessions | works |
| `bench/metrics.py` | Goodput, SLO attainment, latency percentiles, queueing, committed tokens per step, unstable-overload flag | works |
| `bench/microbench.py` | Closed-loop fixed concurrency: tokens/s, TPOT, committed tokens per engine step (`tau_obs`), implied step time | tested on the fake server |
| `bench/speedup.py` | tau, c and S = tau / c per concurrency against AR, crossover B*, best k per concurrency, oracle dynamic SD | tested on the fake server |
| `bench/calibrate.py`, `bench/compare.py` | SLOs from AR light-load medians on the calib half; goodput, attainment and maximum sustainable rate | works |
| `bench/agreement.py` | Greedy-output agreement of SD against AR, with an AR-vs-AR baseline; open-loop and closed-loop cells | works |
| `bench/steptime.py` | Step-time model T(B, k) = a + bB + cB(k+1) + d per SD server, fitted on closed-loop cells; B* per server, and for other cards by bandwidth/compute ratios | tested on synthetic cells |
| `bench/score.py` | Task quality (GSM8K, AIME, LongBench v2 accuracy; HumanEval pass@1 with `--execute`), joined to references through the trace | tested on synthetic cells |

## Tests

`python -m unittest discover -s tests -t tests` (about 15 s, needs only numpy and aiohttp) covers the summarizers, the
plan generator, the vLLM argument construction and the report scripts, the last run end to end against
`tests/fake_server.py`. `tests/README.md` says what each file covers and what only a GPU job can check.

## Two comparisons

1. **Deployment comparison:** same total GPU memory ceiling; each method pays its own weights, KV and buffers, so KV
   capacity differs by method. The actual number of KV blocks is logged.
2. **Capacity-controlled diagnostic:** cap target KV blocks at a common value (`num_gpu_blocks_override`) while keeping
   each method's real overheads. In vLLM V1 a block also holds KV for drafter attention layers, so the same block count
   equalizes token capacity, not bytes. Record both.

## Measurement rules

- Report the KV capacity logged per server start; it can vary between starts with identical settings.
- Compare methods by SLO-attainment curves on the same arrival schedule, and report the realized arrival rate next to the
  nominal one; the maximum sustainable rate alone flips on small differences near the threshold.
- Exact greedy agreement is not a pass/fail test: batch-dependent numerics change AR's own outputs. Compare SD against an
  AR-vs-AR baseline, and check task quality separately.
- Fix SLOs and draft lengths on the calib half before reading the main half.

## Decisions to make with the group

- SLO rule shared by all cards (the proposal's fixed p90 TPOT ≤ 100 ms and TTFT ≤ 2 s, or multiples of AR's light-load
  medians per card).
- Sampling for main runs (greedy for agreement checks; temperature 0.7 as in the proposal).
- Multi-turn/agentic client for prefix caching and CPU offload.

## Milestone: checkpoint presentation (2 Nov)

Status of the first study (EnderMio: Qwen3-4B on one RTX 3090, results in `members/EnderMio/`):

- [x] All four methods start and generate on one RTX 3090 with Qwen3-4B (`members/EnderMio/docs/PILOT_20261022.md`).
- [x] KV capacity is controllable and the actual allocation is logged.
- [x] Replay client and metrics work end to end on a short trace.
- [x] First online sweep on InstructCoder: 4 methods x 3 arrival rates x 2 memory ceilings, one repetition,
      plus the fixed-batch microbenchmark (three repetitions, `members/EnderMio/docs/MAIN_REP1_20261022.md` to `members/EnderMio/docs/MAIN_REP3_20261022.md`).
- [x] Greedy-output agreement check between AR and each SD method, against an AR-vs-AR rerun baseline (`members/EnderMio/docs/MAIN_REP3_20261022.md`, item 5).

## Compute constraints: CSE cluster (measured 22 Oct)

- Course partition `csci5540`: nodes gpu33/gpu35 (8x RTX 3090 each). Per user: 1 job, 2 GPUs, 3 h wall time.
- Compute and login nodes have **no internet access** (PyPI, Hugging Face, GitHub unreachable):
  the runtime, model weights and datasets are prepared elsewhere and copied in.
- Node `/dev/shm` 189 GB free, RAM 377 GB, NVIDIA driver 610.57 (CUDA 13.3).
- The home quota is about 2.4 GB, too small for weights or the runtime.
