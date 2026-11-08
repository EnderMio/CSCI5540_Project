# H200 plan (4 Nov 2026)

For the November 5 interrupted smoke, use [H200_RETEST.md](H200_RETEST.md). It documents fresh staged runs,
explicit orphan cleanup, stricter pass criteria, and the revised m8 scheduler settings.
The later retest verified all six AWQ methods with ordinary KV. AWQ FP8 now explicitly selects FlashInfer to avoid
FA3's FP16/FP8 output-dtype conflict; the retest includes paired FlashInfer auto-KV controls. Full and FP8 retest
stages are separate, and cleanly stopped configuration failures do not block independent retest plans.

The H200 is the Hopper rung of the hardware ladder: the proposal's original datacenter card, now available as one GPU on
a host in the US. With the B300 it is one of only two cards that hold Qwen3-32B in BF16. The host has direct access to
PyPI and huggingface.co, so it needs no mirrors. Sessions can be of any length, and every run resumes where the last
session stopped.

| | RTX 4090D | H200 | B300 |
| --- | --- | --- | --- |
| Architecture | Ada (sm_89) | Hopper (sm_90) | Blackwell Ultra (sm_103) |
| Memory | 24 GB | 141 GB HBM3e (140.4 GiB reported) | 288 GB HBM3e |
| Bandwidth | about 1.0 TB/s | 4.8 TB/s | about 8 TB/s |
| FP8 KV | yes | yes | yes |
| Qwen3-32B BF16 | no | yes | yes |

What the card adds:
- **Against the B300 at the same ceiling.** The H200's 8, 22 and 80 GiB plans use the B300's ceilings and server
  names. At equal capacity the two differ in bandwidth (4.8 vs about 8 TB/s) and architecture. This is the nearest the
  study gets to the proposal's lost H100/H200 pair.
- **Against the 4090D at about 22 GiB.** The H200's m22 plans sit next to the real 24 GB card, which gets 0.90 × 23.99 =
  21.6 GiB. Capacity is about the same, and bandwidth is roughly 5x higher. Compare the two by the logged KV tokens, not by
  the nominal ceiling: 0.4 GiB is about 2.8K tokens for Qwen3-8B BF16, which keeps only about 25K tokens there.
- **Qwen3-32B on a second architecture.** The full card gets 0.90 × 140.4 = 126 GiB. The B300's `m126` emulation
  (`plans/b300/tierA_qwen3-32b_m126.json`, formerly `m141`) caps at the same 126 GiB, so the H200's
  `tierA_qwen3-32b_full_*` and the B300's `m126` compare Hopper with Blackwell at equal capacity. The old 141 GiB
  ceiling would have given the B300 about 15 GiB (about 60K tokens) more KV than the real H200 has.

KV per token, from the model configs:
- **Qwen3-8B:** 36 layers × 8 KV heads × 128 × 2 = 144 KiB, or 72 KiB at FP8.
- **Qwen3-32B:** 64 layers × 8 × 128 × 2 = 256 KiB, or 128 KiB at FP8.

Estimated KV on the full card, after weights and about 4 GiB of activations and graphs (the smoke records the real
values):

| Target | Weights | KV | KV tokens |
| --- | --- | --- | --- |
| Qwen3-8B-AWQ | 5.7 GiB | about 116 GiB | about 850K |
| Qwen3-8B | 15.3 GiB | about 107 GiB | about 780K |
| Qwen3-32B | 61 GiB | about 61 GiB | about 250K |

B = 256 at about 1.2K tokens per sequence needs about 310K tokens. So on the full card only Qwen3-32B is KV-limited, and
that is where FP8 KV should matter most.

## Plans

`scripts/make_h200_plans.py` writes `plans/h200/`. It follows `scripts/make_4090d_plans.py`:
- the same methods, draft lengths and KV dtypes;
- the same server names (`ar_full`, `eagle3_k2_m22`, …), so `bench/speedup.py --ref ar_<memory>` reads every card the
  same way;
- the same start-only warm-up before each measured server;
- the same priority order inside a plan.

It takes the B300's targets and memory ceilings.

The plans run in the listed order. The hours are estimates per measured server, warm-up included:
- about 13 min with B up to 256 (8B targets);
- about 11 min with B up to 64;
- about 15 min for Qwen3-32B, which loads 61 GiB twice;
- about 3–4 min per cold smoke start.

| # | Plan | Measured servers | Hours | What it answers |
| --- | --- | --- | --- | --- |
| **Core** | | | **about 11** | |
| 0 | `smoke_qwen3-8b-awq` | 14 | about 0.7 | each method, FP8 KV and the 8 GiB emulation start and generate (16 requests each) |
| 1 | `tierA_qwen3-8b-awq_full_auto` | 14 | about 3 | the cross-card anchor: every method and k against AR, B up to 256 |
| 2 | `smoke_qwen3-8b` | 14 | about 0.7 | each method and FP8 KV start with BF16 weights; every method fits 22 GiB |
| 3 | `tierA_qwen3-8b_full_auto` | 14 | about 3 | the same at BF16; against plan 1, how much tau drops on 4-bit weights |
| 4 | `smoke_qwen3-32b` | 12 | about 0.8 | each method (no DFlash head) and FP8 KV start; every method fits 80 GiB |
| 5 | `tierA_qwen3-32b_full_auto` | 12 | about 3 | every method and k on the 32B target, KV-limited at B = 256; against the B300 |
| **FP8 KV** | | | **about 4** | |
| 6 | `tierA_qwen3-8b-awq_full_fp8` | 5 | about 1.1 | FP8 against FP16 KV, each method at its first k (no DFlash, see below) |
| 7 | `tierA_qwen3-8b_full_fp8` | 6 | about 1.3 | the same at BF16 weights |
| 8 | `tierA_qwen3-32b_full_fp8` | 5 | about 1.3 | where doubling KV should move B = 256 |
| **Emulation** | | | **about 4.5** | |
| 9 | `tierA_qwen3-8b-awq_m22_auto` | 6 | about 1.1 | against the 4090D's full card and the B300's m22 |
| 10 | `tierA_qwen3-8b-awq_m8_auto` | 3 | about 0.6 | against the RTX 4060, the 4090D's m8 and the B300's m8 (AR, ngram, suffix only, see below) |
| 11 | `tierA_qwen3-8b_m22_auto` | 6 | about 1.1 | KV-scarce BF16 (about 25K tokens), against the 4090D's `tierA_qwen3-8b_full_auto` |
| 12 | `tierA_qwen3-32b_m80_auto` | 5 | about 1.1 | an 80 GB card's budget, against the B300's m80 |
| **Calibration** | | | **about 2.5** | |
| 13 | `calib_qwen3-8b-awq` | 4 | about 0.9 | open-loop load calibration (SLOs), rates 1–40 req/s |
| 14 | `calib_qwen3-8b` | 4 | about 0.9 | the same at BF16 |
| 15 | `calib_qwen3-32b` | 3 | about 0.6 | the same for 32B, rates 1–24 req/s |

That is about 22 GPU-hours in all. Plans 0–1 are the minimum useful set, and plans 0–5 put the H200 on every card's
anchor plus 32B.

Differences from the B300 plans:
- **B.** B ∈ {1, 4, 16, 64, 256} on the full card, as on the B300. Under a ceiling, B ∈ {1, 4, 16, 64}: at 8 and
  22 GiB, and for Qwen3-32B at 80 GiB (about 15 GiB of KV), B = 256 cannot hold its KV and adds only a drain.
- **One plan per (target, memory, KV dtype).** It is run in priority order: every target's full-card sweep before FP8,
  the emulations and calibration. Inside a plan, AR comes first, then every method at its first k, then the remaining
  k. The full k sweep runs only on the full card at the default KV dtype.
- **A start-only warm-up before each measured server**, as on the 4090D (`docs/4090D_PLAN.md`). On the full card the
  first start's KV shortfall (about 0.6 GiB) does not matter. At 8 and 22 GiB it does, and keeping the warm-up
  everywhere keeps the cards' procedures the same.
- **The smoke starts every method at each target's tightest ceiling:** 8 GiB for AWQ, 22 GiB for BF16 (15.3 GiB of
  weights plus a 1.4 GiB drafter), and 80 GiB for 32B. Those ceilings are where a drafter may not fit.
- **No prefix caching or CPU offload.** Both need multi-turn traces (`docs/B300_PLAN.md`).
- **Calib trace `ic_calib_n2400`.** The calib half of InstructCoder has 2832 rows. So the top rate × 60 s stays at or
  below that: 40 req/s for the 8B targets, and 24 for 32B. The B300's `ic_calib_n3000` and its 48 req/s cannot be built
  from this file. If AR on the 8B targets has not saturated at 40 req/s, shorten `duration_s` rather than adding rows.

## Running

```bash
# on the host: clone onto the largest local disk, which needs about 125 GB free (94 GB models, 8.5 GB env, caches).
# Everything goes under the clone: the env, models, data and caches in work/ (git-ignored; WORK overrides it),
# traces/ and results/h200/ next to it.
sudo apt-get install -y aria2 tmux   # aria2c downloads with several connections; wget works without it
scripts/run_h200.sh setup            # Python 3.12 env (conda, else uv, else venv), vLLM 0.32.0, arctic-inference
scripts/run_h200.sh models           # AWQ part, 10.5 GB, pinned revisions
scripts/run_h200.sh traces           # tokenizes InstructCoder with Qwen3-8B-AWQ's tokenizer  (no GPU needed)
tmux new -s dl 'scripts/run_h200.sh models all 2>&1 | tee -a models.log'      # Qwen3-8B, Qwen3-32B, 32B EAGLE-3: 83 GB more
tmux new -s bench 'scripts/run_h200.sh run 2>&1 | tee -a run_h200.log'
scripts/run_h200.sh status           # any time; `status smoke_qwen3-32b` lists each server's start and KV capacity
scripts/run_h200.sh report           # speedup/steptime per Tier A plan, calibrate per calib plan, cell summaries:
                                     # reports/h200/ and a small reports_h200_<date>.tar.gz to download
scripts/run_h200.sh pack             # every raw cell, results_h200_<date>.tar.gz (large; report is enough for a write-up)
scripts/run_h200.sh disk             # free space and what the project occupies
```

`run` skips a plan whose models are not yet in `work/models/REVISIONS.txt` and picks it up in the next session. So
`run` can start while `models all` is still downloading. Then rerun `run` once the download finishes, so that the
skipped smoke and Tier A plans for Qwen3-8B and Qwen3-32B run.

Host notes:
- **Driver.** The runtime uses torch 2.13.0+cu130. Use a CUDA-13-compatible driver or a supported, configured CUDA
  forward-compat installation. `run` tests CUDA execution; the retest probes both FP16 and BF16. The scripts also
  warn if GPU 0 is not compute capability 9.0, or if more than one GPU is
  visible.
- **H200 NVL or SXM.** A single H200 in a server is usually the NVL (PCIe) card, with a 600 W limit, against 700 W for
  the SXM. Both have 141 GB and 4.8 TB/s. `environment.txt` logs the power limit, SM and memory clocks, and the PCIe link
  each session; record which variant it is next to the results.
- **Disk.** Keep `WORK` and the repository on local block storage: the system disk, an attached cloud disk (on Alibaba
  Cloud an ESSD, formatted ext4), or NVMe. Every Qwen3-32B start reads 61 GiB of weights, so a network disk can add minutes
  per server (44 starts in the 32B plans).
  - **No object-storage mounts** (ossfs, s3fs, gcsfuse). They cannot read a file while it is being written: `git clone`
    fails with `cannot pread pack file`. They also have no atomic rename or hard links, which the env and the compile
    caches need, and they rewrite a whole object on every random write, which is how aria2c downloads.
  - The script warns when `WORK` or the repository is on a FUSE or network mount.
  - Use such a mount only to keep the `pack` tarballs.
- **Hugging Face.** The repositories are public. Setting `HF_TOKEN` raises huggingface.co's rate limit for anonymous
  downloads. `models` sends it only with its own requests.
- **RUN_HOURS** defaults to 24. No new server starts after it. On an hourly rental, set it to the session length minus
  20 minutes, since a running 32B server can take that long to finish its cells.
- **Resuming, DONE, interrupted runs.** These work as on the 4090D:
  - `DONE` means all servers and request validations passed. Old markers do not bypass validation.
  - `bench/run_cells.py --resume` keeps verified results with matching fingerprints; changed or legacy results rerun.
  - A failed or incomplete plan stops `run` before later plans. Inspect it before resuming.
  - Every server's process group is cleaned even when its leader has exited; the next start requires idle GPU memory.
    Historical leftovers are handled explicitly as described in `H200_RETEST.md`, never with a global `pkill`.

## After the smoke

Check `scripts/run_h200.sh status smoke_<target>` for each target, and read `server.log` for each server that did not
start.
- **SuffixDecoding** needs `arctic-inference` to build and to load in vLLM 0.32.
- **DFlash** (`method=dflash`) passed the H200 AWQ ordinary-KV retest. There is no 32B head. AWQ with FP8 KV cannot
  start it in vLLM 0.32 and the plan leaves it out (`INFEASIBLE` in `scripts/make_h200_plans.py`, details in
  `H200_RETEST.md`); `tierA_qwen3-8b_full_fp8` covers DFlash at FP8 KV with BF16 activations.
- **The 32B EAGLE-3 head** (`AngelSlim/Qwen3-32B_eagle3`) ships as `pytorch_model.bin`, not safetensors. It is the first
  load of that head on any card.
- **The tight ceilings** (8 GiB AWQ, 22 GiB BF16, 80 GiB 32B) may not fit a drafter. At 8 GiB with CUDA graphs none fits:
  EAGLE3, draft and DFlash are left out of `tierA_qwen3-8b-awq_m8_auto` (`INFEASIBLE`, details in `H200_RETEST.md`),
  and AR, ngram and suffix start once their warm-up has written the compile cache. 22 and 80 GiB fit every method.
- **Attention backend.** vLLM picks a Hopper backend (FlashAttention 3 or FlashInfer) that differs from Ada's. Record the
  backend `server.log` names for AUTO and FP8 KV. A cross-card step-time difference is then partly a kernel difference.

If a method cannot start, leave it out of the remaining plans:

```bash
python scripts/make_h200_plans.py --skip suffix,dflash   # then commit plans/h200; the tests accept the skip
```

Also record from the smoke:
- the KV tokens per target and ceiling (`kv_cache_tokens`), against the estimates above;
- `environment.txt`: the driver, NVL or SXM, the PCIe link and the vLLM version.

## Open items

- **The B300's `m126` vs the H200's full card.** The ceilings match, but each card's runtime keeps a different amount
  outside the KV pool: activations, CUDA graphs and kernel workspaces. Compare them at the logged KV tokens from both
  smokes as well.
- **SLO rule and Qwen3-8B dtype.** These are the open decisions in `docs/B300_PLAN.md`. They apply here unchanged.
