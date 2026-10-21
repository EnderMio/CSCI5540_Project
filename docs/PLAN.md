# Working Plan

Living document. The proposal (28 Sep 2026) defines scope; this file tracks how we execute it.

## Scope (from the proposal)

Controlled measurement of when speculative decoding (SD) improves an online service under a fixed GPU memory budget,
separating capacity effects (KV admission, preemption, recomputation, queueing) from execution costs
(drafting, verification, runtime overhead). Reproduction and characterization; no new decoding algorithm is promised.

- Methods: AR, n-gram prompt lookup, EAGLE-3, independent small-model drafter.
- Target: Qwen3-4B, non-thinking mode. Drafter: Qwen3-0.6B. EAGLE-3 head: `AngelSlim/Qwen3-4B_eagle3` (loads and drafts in vLLM 0.32).
- Workloads: InstructCoder (code editing), SPEED-Bench (general).
- Primary metric: goodput (requests meeting TTFT and mean-TPOT SLOs per second).

## Pipeline components

| Component | Purpose | Status |
| --- | --- | --- |
| Runtime | Relocatable Python 3.12 + vLLM 0.32.0 (torch 2.13, CUDA 13) for nodes without internet | staged on gpu33, verified |
| Model/data staging | Pinned HF revisions, copied to the GPU node | staged on gpu33 |
| `bench/workload.py` | Sample prompts, record length distributions, stratify by input length, seeded Poisson (later bursty) arrival schedule | works (pilot) |
| `bench/client.py` | Replay one schedule against the vLLM OpenAI server with streaming; per-request send/first-token/token/finish times, errors | works (pilot) |
| `/metrics` scraper (inside `bench/client.py`) | Poll KV usage, running/waiting, preemptions, spec-decode drafted/accepted tokens | works (pilot) |
| `bench/server.py` | Launch vLLM per method with an explicit memory ceiling or KV block cap; record the actual allocation from logs | works (pilot) |
| `bench/metrics.py` | Goodput, SLO attainment, p50/p95 latency, queueing, committed tokens per step, unstable-overload flag | works (pilot) |
| `bench/microbench.py` | Closed-loop fixed concurrency (B = 1..64): tokens/s, TPOT, tokens per step, implied step time; execution cost without queueing (supports, does not replace, online runs) | tested on the fake server; plans `microbench_{a,b}.json` |

## Two comparisons (proposal section 4)

1. **Deployment comparison:** same total GPU memory ceiling (`gpu_memory_utilization`); each method pays its own
   weights, KV and buffers, so KV capacity differs by method. The actual number of KV blocks is logged.
2. **Capacity-controlled diagnostic:** cap target KV blocks at a common feasible value (`num_gpu_blocks_override`)
   while keeping each method's real overheads. Note: in vLLM V1 a block also holds KV for drafter attention layers,
   so the same block count equalizes token capacity, not bytes. Record both.

## Milestone: checkpoint presentation (2 Nov)

- [x] All four methods start and generate on one RTX 3090 with Qwen3-4B (`docs/PILOT_20261022.md`).
- [x] KV capacity is controllable and the actual allocation is logged.
- [x] Replay client and metrics work end to end on a short trace.
- [ ] First online sweep on InstructCoder: 4 methods x 3 arrival rates x 2 memory ceilings, one repetition,
      plus the fixed-batch microbenchmark.
- [ ] Greedy-output agreement check between AR and each SD method, against an AR-vs-AR rerun baseline (exact agreement fails even for AR with a different block cap).

## Decisions to make with the group

- SLO thresholds (TTFT, mean TPOT): fixed on a disjoint pilot before main runs.
- Memory ceilings and the common KV cap for the diagnostic.
- Output length cap, sampling (greedy for agreement checks; temperature for main runs?).
- Draft lengths to sweep (small supported set).
- FlashInfer sampler: the pilot disables it (`VLLM_USE_FLASHINFER_SAMPLER=0`) because nodes lack ninja/nvcc. That deviates from vLLM's default; greedy runs are unaffected. For sampled runs, either keep the PyTorch sampler for all methods, or install FlashInfer's precompiled kernels (`vllm download-kernels`: flashinfer-cubin and flashinfer-jit-cache 0.7.0.post1+cu130) into the runtime and restage.

## Compute constraints (measured 22 Oct)

- Course partition `csci5540`: nodes gpu33/gpu35 (8x RTX 3090 each). Per user: 1 job, 2 GPUs, 3 h wall time.
- Compute and login nodes have **no internet access** (PyPI, Hugging Face, GitHub unreachable):
  the runtime, model weights and datasets are prepared elsewhere and copied in.
- Node `/dev/shm` 189 GB free, RAM 377 GB, NVIDIA driver 610.57 (CUDA 13.3).
- The home quota is about 2.4 GB, too small for weights or the runtime.
