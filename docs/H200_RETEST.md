# H200 smoke recovery and retest

The November 5 results contain 30 starts blocked by a surviving DFlash EngineCore and six m8 configurations with
negative KV budgets. Keep `results/h200/` as the original evidence. The retest creates new output directories and
does not use the old `DONE` files.

The subsequent `h200_retest_20261105T032052Z_5cefe3` passed lifecycle and all six ordinary-KV AWQ methods. Its AWQ
FP8 baseline failed FA3's output-dtype check. The `full` stage now contains only ordinary KV, and the separate `fp8`
stage selects FlashInfer for AWQ while retaining FP16 activations. It also tests same-backend auto-KV controls for
AR and EAGLE3. BF16 targets keep their existing backend selection.

After syncing this fix through Git, retry just that failing branch in the existing result directory:

```bash
bash scripts/run_h200.sh retest fp8 --targets qwen3-8b-awq \
  --out results/h200_retest_20261105T032052Z_5cefe3 --resume
```

This runs four configurations in a new `fp8_qwen3-8b-awq_flashinfer/` subdirectory: AR auto, AR FP8, EAGLE3 auto,
EAGLE3 FP8, all with `--attention-backend FLASHINFER`. It does not rerun the six passed FA3/auto configurations.
Then continue the untested branches (or use this command directly to continue everything):

```bash
bash scripts/run_h200.sh retest all \
  --out results/h200_retest_20261105T032052Z_5cefe3 --resume
```

The passed lifecycle and ordinary-KV results remain resumable: this fix changes the plan generator and orchestrator,
not the measured configurations or `bench/` harness. The usual fingerprint checks still require the same runtime,
model location and environment. Earlier stage summaries and environment snapshots are preserved.

## Run on the H200 host

Commit and push the fixes on `feat_zxl`, then update the existing H200 checkout with Git. Keep its `work/`, models,
traces and original results. No source archive or manual file upload is needed. `WORK` and `PY` have the same meanings
as in `run_h200.sh`; all commands below run from the repository root.

```bash
# On the H200 host, after the fixes have been pushed to feat_zxl:
git switch feat_zxl
git pull --ff-only

# Run the complete staged retest through the existing entry point, preferably inside tmux.
bash scripts/run_h200.sh retest all
```

```bash
# Inspect current GPU processes. Do not reuse a PID from the historical log without checking it.
nvidia-smi
ps -eo user,pid,ppid,pgid,sid,args | grep -E 'vllm|EngineCore'

# Recommended first check: AR -> DFlash -> AR, including real requests and memory release after every stop.
bash scripts/run_h200.sh retest lifecycle --out results/h200_retest_lifecycle_01

# Full-card methods with ordinary KV; the original full-card scheduler settings are retained.
bash scripts/run_h200.sh retest full --out results/h200_retest_full_01

# Independent FP8 stage, including paired FlashInfer controls for AWQ.
bash scripts/run_h200.sh retest fp8 --out results/h200_retest_fp8_01

# BF16 8B at 22 GiB and 32B at 80 GiB.
bash scripts/run_h200.sh retest ceilings --out results/h200_retest_ceilings_01

# AWQ at 8 GiB, with all six methods and the tuned scheduler.
bash scripts/run_h200.sh retest m8 --out results/h200_retest_m8_01
```

Alternatively, `bash scripts/run_h200.sh retest all` runs those stages in order and prints a unique output directory.
Run inside tmux. Each stage writes a `.log`, each plan writes `run_log.json` and `summary.json`, and the root writes
`environment.json` and `retest_summary.json`. A configuration failure with successful cleanup is recorded and other
independent plans continue; the overall command still exits nonzero if any selected plan failed. Lifecycle, runner,
GPU-busy, signal and cleanup failures stop the run immediately. Within an m8 feasibility plan, budget failures are
recorded and the other methods are still tested. The `full` and `fp8` stages each require their own AR baseline.
`--targets qwen3-8b-awq` restricts model selection; `--port 8010` changes the port.

If the preflight reports old GPU allocations, identify the current same-user vLLM PID first. The explicit cleanup
option checks ownership and that the process belongs to a separate server session, then terminates that process group:

```bash
# Replace 123456 with the CURRENT PID you inspected, not a PID copied from the old smoke log.
bash scripts/run_h200.sh retest lifecycle --cleanup-pid 123456 --out results/h200_retest_lifecycle_02
```

There is no global `pkill`. An unidentified or other-user process requires separate inspection. Default preflight
requires at most 1024 MiB used on the selected GPU; `--max-idle-mib` can describe a known idle baseline, but should not
be raised to accommodate a leftover inference server. Every stop also requires usage to return within 256 MiB of
the pre-start baseline. Ctrl-C and SIGTERM clean the server and client groups; SIGKILL cannot run cleanup, so the
next preflight catches any allocations left behind.

## Resume or diagnose a failed run

```bash
# Reuse only verified cells with the same configuration, harness and runtime package versions.
bash scripts/run_h200.sh retest full --out results/h200_retest_full_01 --resume

# Optional m8 diagnostic without CUDA graphs; kept separate from normal measurements.
bash scripts/run_h200.sh retest m8 --m8-eager --out results/h200_retest_m8_eager_01

# Generate plans and inspect commands without a GPU or model downloads.
python3 scripts/retest_h200.py all --dry-run --out /tmp/h200-retest-preview
```

An existing directory without `--resume` is rejected. Retried server directories are moved into that plan's
`attempts/` directory before a fresh log is opened. Old results lacking the new validation/fingerprint are rerun.
Use a new output directory after changing model files in place, driver libraries, or GPU hardware.

The m8 settings are `gpu_mem_gib=8`, `max_model_len=4096`, `max_num_seqs=64` and
`--max-num-batched-tokens 2048`. Both the H200 smoke and Tier A m8 plans use them. No method is silently removed:
DFlash may still be infeasible because its model loading alone occupied 7.86 GiB. A KV budget failure is a recorded
feasibility result, not a reason to relabel a larger budget as m8. Eager diagnostics are not interchangeable with
CUDA Graph measurements. Record or align scheduler settings when comparing the H200 with other GPUs.

## Formal-run findings (6 Nov)

**AWQ + FP8 KV + DFlash is infeasible on the H200 with vLLM 0.32.** In `tierA_qwen3-8b-awq_full_fp8` both
`dflash_k8_full_fp8_warmup` and `dflash_k8_full_fp8` failed twice with `RuntimeError: mha_fwd ... hopper/flash_api.cpp:940,
For FP16/BF16 input, output must have the same dtype as inputs. For FP8 input, output must have dtype BF16`. The plan
selects FlashInfer, and AR, EAGLE3, ngram, draft and suffix all passed with it. The DFlash drafter's attention still
reaches FlashAttention 3, which rejects FP16 activations with FP8 KV. `scripts/make_h200_plans.py` now leaves this one
combination out (`INFEASIBLE`), and the plan has five measured servers. The resume fingerprint covers the plan without
its server list plus each server's own entry, so the ten servers that passed are kept. Running AWQ with BF16 activations
instead would change the activation dtype against every FP16 AWQ anchor (all cards, auto KV), so it is not done here.
DFlash at FP8 KV is measured with BF16 activations in `tierA_qwen3-8b_full_fp8`.

**AWQ at 8 GiB fits no drafter.** In `tierA_qwen3-8b-awq_m8_auto` (CUDA graphs, `max_model_len=4096`,
`max_num_seqs=64`, `--max-num-batched-tokens 2048`), AR, ngram and suffix started and passed. EAGLE3, draft and DFlash
did not. This matches the retest's KV left after loading at the same settings: AR 0.43, ngram 0.08 and suffix 0.09 GiB,
short of the 0.56 GiB one 4096-token request needs, then enough after the warm-up's compile cache (about 0.6 GiB, as
noted in `scripts/make_h200_plans.py`). With a drafter the KV left was EAGLE3 -1.25, draft -1.08 and DFlash -3.08 GiB,
and even the eager diagnostic started only EAGLE3 (0.79 GiB, 5,552 tokens). The three drafter methods are therefore
recorded as infeasible at 8 GiB and left out of that Tier A plan (`INFEASIBLE`). They are not rerun under a larger
budget with the same name. The three passed servers keep their fingerprints and resume. `smoke_qwen3-8b-awq` still
probes every method at 8 GiB, since recording such failures is its job.

**FlashInfer JIT inside the first cells.** FlashInfer compiles kernels for new shapes on first use, and SuffixDecoding's
variable draft length produces new speculative shapes during the first requests. The start-only warm-up sends no
requests, so in the first `suffix_k8_full_fp8` run B=1 and B=4 included compilation: heartbeats showed 3–22 tok/s
before recovering, and the cells reported 61 and 411 tok/s against AR's 233 and 912. Both cells passed validation and
would otherwise be resumed. Rerun such a server after deleting its `run_log.json` entry (the old directory moves into
`attempts/`). The compiled kernels are cached, so the rerun measures steady state. Check the heartbeats of any
FlashInfer server for the same pattern.

## Pass criteria

- Every expected request exists, has nonempty text, has no request error and ends with `stop` or `length`.
- Every server stops, its process group is gone, and GPU memory returns to the baseline tolerance.
- `summary.json` has `complete: true`. `healthy: true` alone is not a pass.
- Full-card AR failure aborts the remaining configurations for that plan. GPU-busy and cleanup failures always abort.

The preflight records torch/CUDA/vLLM and runs FP16/BF16 CUDA matrix operations in a separate short-lived process.
This permits a correctly configured CUDA forward-compat installation rather than rejecting it solely on the
kernel driver's advertised CUDA version. It does not prove every vLLM kernel works; the smoke checks those paths.

Before collecting Tier A numbers, inspect the new smoke results and explicitly exclude only configurations proven
infeasible. `run_h200.sh run` now writes `DONE` only for complete passes, stops on an incomplete plan, and validates
resume records even when an older `DONE` exists. Text agreement and workload correctness remain separate from these
transport/feasibility checks; the existing `bench/agreement.py` can compare repeated AR and speculative outputs.

The committed AWQ FP8 smoke entries and Tier A FP8 plan also use FlashInfer, so formal runs do not silently return
to the failing FA3 combination. The ordinary-KV full-card anchor remains FA3. Comparing their timings includes a
backend change: use a same-FlashInfer auto-KV control for a quantitative KV-dtype comparison. The new paired smoke
controls verify feasibility only; they are not a substitute for a full matched performance sweep.
