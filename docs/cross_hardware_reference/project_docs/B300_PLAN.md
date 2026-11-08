# B300 plan (24 Oct 2026)

The B300 replaces the proposal's H200. It is the largest card in the study and has three jobs:
1. the datacenter end of the hardware ladder (Qwen3-8B-AWQ and Qwen3-8B, the same as on the other cards);
2. the only card that runs Qwen3-32B (BF16);
3. the capacity-vs-bandwidth diagnostic: memory is capped to a smaller card's budget, so B300 bandwidth and compute run
   with a consumer card's capacity (proposal, analysis (iii)).

| | H200 (proposal) | B300 |
| --- | --- | --- |
| Architecture | Hopper (sm_90) | Blackwell Ultra (sm_103) |
| Memory | 141 GB HBM3e | 288 GB HBM3e |
| Bandwidth | 4.8 TB/s | about 8 TB/s |
| PCIe | 5.0 | record from `nvidia-smi` (`environment.txt` now logs generation and width) |

The H100/H200 "natural pair" (same architecture, different memory and bandwidth) no longer exists. If the group still has
an H100, H100 against B300 differs in architecture as well, so it supports only the capacity comparison, through the 80 GiB
emulation on the B300.

## Method coverage

Status: **code** = an option in `bench/server.py` / plans, not yet run on a GPU (`plans/b300/smoke.json` checks each one
first); **analysis** = computed from measured cells; **not started** = no code yet.

| Knob | Option | Status | Notes |
| --- | --- | --- | --- |
| SD | AR (off) | code | |
| SD | n-gram (`ngram`, `ngram_gpu`) | code | `ngram` proposes on the CPU, `ngram_gpu` on the GPU; the plans use the GPU one |
| SD | SuffixDecoding (`suffix`) | code | needs `arctic-inference` in the runtime |
| SD | draft model, Qwen3-0.6B (`draft`) | code | |
| SD | EAGLE-3 (`eagle3`) | code | heads `AngelSlim--Qwen3-{8B,32B}_eagle3` |
| SD | DFlash (`dflash`) | code | `z-lab--Qwen3-8B-DFlash-b16`; method name in vLLM to confirm; no 32B head registered |
| SD | fixed k | code | k from the plan |
| SD | dynamic SD | analysis only | `bench/speedup.py` reports the oracle (best method per B). An in-engine policy needs a vLLM option to be found, then `spec_extra` |
| KV | prefix caching on/off | code | was hard-coded off; `prefix_caching` |
| KV | CPU offload | code | `kv_offload_gib` → vLLM native offloading connector; flag names to confirm |
| KV | FP8 KV | code | `kv_cache_dtype: fp8` |
| KV | memory ceiling (fraction / GiB) | code | `gpu_mem_gib` emulates a smaller card |
| KV | KV token cap | code | `kv_tokens` or `num_gpu_blocks` |
| KV | KIVI, SnapKV, StreamingLLM, self-drafting (Tier B) | not started | needs a separate Transformers + kvpress SD loop; not GPU-specific |
| Engine | SGLang cross-check | not started | proposal runs it on Hopper; on the B300 instead |

**CPU offload does not do what Tier C assumes.** vLLM's offloading connector stores KV blocks evicted from the GPU prefix
cache so later requests with the same prefix can load them back. It does not let running requests hold more KV than HBM,
and vLLM V1 preempts by recomputation, not swapping. So:
- with single-turn traces of unique prompts (InstructCoder, HumanEval, MT-Bench), offload has no effect beyond its overhead;
  it needs multi-turn or agentic traces with shared prefixes (LMCache traces; the client sends single-turn requests now);
- Tier C ("every decode step fetches KV over PCIe") needs an engine that streams KV from host memory per step, e.g.
  Transformers' offloaded cache in the Tier B loop.

## What changed in the code

- `bench/server.py`: targets (`qwen3-8b`, `qwen3-8b-awq`, `qwen3-32b`) with per-target drafters; methods
  `suffix` and `dflash`; `dtype`, `kv_cache_dtype`, `prefix_caching`, `kv_offload_gib`, `gpu_mem_gib`, `kv_tokens`,
  `block_size`, `draft_model`, `spec_extra`, `extra_args`. The served model name is the target key. Defaults: Qwen3-8B,
  `dtype=auto`, auto KV dtype, prefix caching off. `auto` keeps each checkpoint's dtype (BF16 for Qwen3, FP16 for the
  AWQ build); it no longer forces BF16 onto the FP16 AWQ weights. A plan still sets `dtype` to make cards comparable.
- `bench/run_cells.py`: passes every option through; `server_defaults` in a plan apply to every server; logs the resolved
  memory setting and the card's total memory.
- `bench/workload.py`: loaders for MT-Bench, HumanEval, GSM8K, AIME and LongBench v2 (local files: json, jsonl, jsonl.gz,
  parquet); `--min-input-tokens` with `--max-input-tokens` selects a length bin (1K / 8K / 32K).
- `bench/speedup.py`: from closed-loop cells, tau, c and S = tau / c per B against AR, the crossover B*, the oracle
  dynamic-SD envelope, and the draft-length table (best k per B against one fixed k; proposal, analysis iv). Without
  `--servers` it compares only the servers sharing the reference's name suffix, so `--ref ar_full` is not held against
  the `_full_fp8` servers of the same plan. Tested on `tests/fake_server.py`.
- `bench/microbench.py`: `tau_obs` is the committed tokens per engine step, counted from the streamed chunks, and
  `step_ms` now follows from the observed steps alone. The /metrics acceptance length averages only over steps that
  proposed a draft, so it overstates tau for n-gram and SuffixDecoding, which propose nothing when their lookup misses;
  on a fake server that drafts every other step it reads 3.00 against the true 2.00, and the old `step_ms` was
  overstated by the same factor. Both remain in the summary (`sd_mean_accept_len`, `step_ms_from_tau`), and
  `speedup.py --tau metrics` reproduces the old reading.
- `bench/agreement.py`: reads closed-loop `conc*` cells as well as open-loop `rate*` ones, so the Tier A plans (which
  have only `conc*` cells) can be checked for output agreement. The closed loop replays the trace cyclically, so a
  request id can recur; its first output is kept.
- `bench/run_cells.py`: prints a closing summary naming the servers that were unhealthy or skipped at the deadline.
- `scripts/node_job.sh`: `RUNTIME` is required (one runtime per GPU architecture); `TOKENIZER` sets the model used to
  build traces; logs compute capability and PCIe link.
- `scripts/make_b300_plans.py` writes `plans/b300/`. A memory setting may carry the server options its budget forces, so
  the 8 GiB emulation sets `max_model_len=4096` in the Tier A plan as it already did in the smoke plan.
- `scripts/node_job.sh`: `RUN_SECONDS` defaults to 14400 s, since one Tier A plan is about 4-5 h and servers unstarted
  at the deadline are skipped; the resolved deadline is logged to `results/environment.txt`.

## Running order

1. **Runtime for sm_103.** A vLLM/torch build with sm_103 kernels, `flashinfer-cubin` (FlashInfer's precompiled
   Blackwell kernels), the FlashInfer JIT cache for sm_103 if nodes have no compiler, and `arctic-inference`
   (SuffixDecoding).
2. **Models to stage** (pinned revisions, `<org>--<name>`): Qwen3-0.6B, Qwen3-8B, Qwen3-8B-AWQ, Qwen3-32B,
   AngelSlim Qwen3-8B_eagle3 and Qwen3-32B_eagle3, z-lab Qwen3-8B-DFlash-b16. Confirm each repository exists before staging.
3. **`plans/b300/smoke.json`** (26 servers, 16 requests each): every target × SD method, FP8 KV, prefix caching, CPU
   offload, 8 GiB emulation. Fix the server options until each starts, or record why it cannot.
4. **Tier A closed loop**, `plans/b300/tierA_<target>_<memory>.json`, one plan per GPU:

   | Target | Memory settings |
   | --- | --- |
   | Qwen3-8B-AWQ | full card, 8 GiB, 22 GiB |
   | Qwen3-8B | full card, 22 GiB, 80 GiB |
   | Qwen3-32B | full card, 80 GiB, 126 GiB (the real H200's 0.90 × 140.4 GiB) |

   - Each plan: AR and every SD method × k, at BF16 and FP8 KV, B ∈ {1, 4, 16, 64, 256}.
   - About 24–28 servers and 4–5 hours per plan. Set `RUN_SECONDS` above its default of 9000 s, or split the plan.
   - Summarize with `bench/speedup.py RUN_DIR --ref ar_<memory>` (and `--ref ar_<memory>_fp8` for the FP8 servers);
     `bench/steptime.py` with the same `--ref` fits the step-time model and gives B* per server, and with `--card`
     for cards not run.
5. **`plans/b300/calib_<target>.json`**: online load calibration on the calib half. The rate grid reaches 48 req/s, so the
   calib trace must hold rate × 60 s requests (`--n 3000` or more). Then fix SLOs and the online grid.
6. **Online main sweep, prefix caching and offload** on multi-turn traces, after the multi-turn client exists.

## Open decisions for the group

- SLOs: the proposal fixes p90 TPOT ≤ 100 ms and TTFT ≤ 2 s; `bench/calibrate.py` derives multiples of AR's light-load
  medians instead. Pick one rule for all cards.
- Qwen3-8B dtype: the proposal says FP16 (the 2080 Ti has no BF16). For cross-card comparability, decide whether the
  B300 runs FP16 too (`dtype` in the plan). The default is now `auto`, which gives BF16 for Qwen3 and FP16 for the AWQ
  build, so the plans still mix the two until this is decided.
- Emulated budgets are approximate: the memory fraction covers weights, activations and CUDA graphs, while the real card
  also loses memory to the driver and display. Compare against the real consumer card where both exist.
