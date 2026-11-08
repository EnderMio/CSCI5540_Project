# RTX 4090D plan (3 Nov 2026)

The 4090D is the Ada rung of the hardware ladder. It is rented by the hour on a single-GPU host (AutoDL or similar), so
the plans are cut to what a few sessions of a few hours can cover, and every run resumes where the last session stopped.

| | RTX 3090 (EnderMio) | RTX 4090D | RTX 4060 (proposal) | B300 m22 emulation |
| --- | --- | --- | --- | --- |
| Architecture | Ampere (sm_86) | Ada (sm_89) | Ada (sm_89) | Blackwell Ultra (sm_103) |
| Memory | 24 GB | 24 GB | 8 GB | 22 GiB ceiling |
| Bandwidth | 936 GB/s | about 1.0 TB/s | 272 GB/s | about 8 TB/s |
| FP8 KV | emulated | yes | yes | yes |

What the card adds:
- **Against the 3090:** same memory and similar bandwidth, one architecture newer, so it isolates the architecture.
- **Against the 4060, via the 8 GiB emulation:** the same architecture, so capacity and bandwidth separate without an
  architecture change. The B300's 8 GiB emulation changes the architecture as well.
- **Against the B300's m22 emulation:** about the same capacity with roughly 8x less bandwidth.

## Plans

`scripts/make_4090d_plans.py` writes `plans/4090d/`. It follows `scripts/make_b300_plans.py`: the same targets, methods,
draft lengths, KV dtypes and server names (`ar_full`, `eagle3_k2_full_fp8`, …), so `bench/speedup.py --ref ar_full`
reads every card the same way. The plans run in the listed order. The hours are estimates: about 11 min per measured
server including its warm-up, and about 3 min per cold smoke start.

The plans come in two parts:
- **AWQ part.** It needs Qwen3-8B-AWQ, the three drafters and the InstructCoder file: 10.5 GB, the default of
  `scripts/run_4090d.sh models`.
- **BF16 part.** It also needs Qwen3-8B, another 16.4 GB (`models all`). That download can run while the AWQ part
  runs.

`run` skips any plan whose models are not yet in `models/REVISIONS.txt`.

| # | Plan | Measured servers | Hours | What it answers |
| --- | --- | --- | --- | --- |
| **AWQ part** | | | **about 5.5** | |
| 0 | `smoke_qwen3-8b-awq` | 14 | about 0.7 | each method, FP8 KV and 8 GiB start and generate (16 requests each) |
| 1 | `tierA_qwen3-8b-awq_full_auto` | 14 | about 2.5 | the cross-card anchor: every method and k against AR |
| 2 | `tierA_qwen3-8b-awq_full_fp8` | 6 | about 1.1 | FP8 KV against FP16 KV, each method at its first k |
| 3 | `tierA_qwen3-8b-awq_m8_auto` | 6 | about 1 | 8 GiB emulation, to compare against the real 4060 |
| 4 | `calib_qwen3-8b-awq` | 3 | about 0.5 | open-loop load calibration (SLOs) |
| **BF16 part** | | | **about 4** | |
| 5 | `smoke_qwen3-8b` | 7 | about 0.4 | each method and FP8 KV start with BF16 weights |
| 6 | `tierA_qwen3-8b_full_auto` | 14 | about 2.5 | every method and k where KV is scarce (about 25K tokens); with plan 1, how much tau drops on 4-bit weights |
| 7 | `tierA_qwen3-8b_full_fp8` | 6 | about 1.1 | FP8 KV at BF16 weights, where doubling KV matters most |

That is about 10 GPU-hours in all. Plans 0–1 are the minimum useful set.

Differences from the B300 plans, all forced by the time budget or the card:
- **B ∈ {1, 4, 16, 64}.** On 24 GB neither target can hold the KV of 256 sequences, so B = 256 adds only a long drain
  of preempted requests.
- **Priority order inside a plan.** AR comes first, then every method at its first k (EAGLE-3 k=2, n-gram k=2,
  draft k=2, DFlash k=8, SuffixDecoding k=8), then the remaining k. A plan cut off by the end of a session still
  compares every method with AR.
- **Full k sweep only on the full card at the default KV dtype.** FP8 KV and 8 GiB take each method's first k.
- **A start-only warm-up before each measured server.** The 3090 smoke (29 Oct) found that the first start of a
  configuration reports about 0.6 GiB less KV. The warm-up (`*_warmup`, no cells) writes vLLM's compile cache, which
  lives on the data disk and stays warm across sessions. Compare the two starts' KV in `status <plan>`.
- **No prefix caching or CPU offload.** Both need multi-turn traces (`docs/B300_PLAN.md`).
- **Calib trace `ic_calib_n1000`.** The calib half of InstructCoder's `valid.json` has 2832 rows, so the B300 plans'
  `ic_calib_n3000` cannot be built from it. The top rate here is 16 req/s × 60 s = 960 requests.

## Running

```bash
# on the host, inside the repository on the data disk (/root/autodl-tmp/...)
scripts/run_4090d.sh setup     # conda env, vLLM 0.32.0, arctic-inference  (no GPU needed)
scripts/run_4090d.sh models    # AWQ part, 10.5 GB through hf-mirror with aria2c, pinned revisions  (no GPU, no env needed)
scripts/run_4090d.sh traces    # tokenizes InstructCoder with Qwen3-8B-AWQ's tokenizer  (no GPU needed)
tmux new -s bench 'RUN_HOURS=3.5 scripts/run_4090d.sh run 2>&1 | tee -a run_4090d.log'
scripts/run_4090d.sh status    # any time; `status smoke_qwen3-8b-awq` lists each server's start and KV capacity
scripts/run_4090d.sh report    # bench/speedup.py and bench/steptime.py per Tier A plan
scripts/run_4090d.sh pack      # results_4090d_<date>.tar.gz to download
scripts/run_4090d.sh disk      # data-disk use, and what grew on the system disk
scripts/run_4090d.sh models all   # Qwen3-8B for the BF16 part, e.g. in a second tmux window while the AWQ part runs
```

### AutoDL notes (from autodl.com/docs: env, qa1, miniconda, huggingface, save_money, instance_data, network_turbo)

Disks:
- **Data disk:** `/root/autodl-tmp`, 50 GB, kept across shutdowns.
- **System disk:** everything else under `/`, 30 GB. Conda (`/root/miniconda3`) and the default HF cache (`/root/.cache`)
  are on it.

This project needs about 38-41 GB, all on the data disk:

| Item | Size |
| --- | --- |
| Models | 10.5 GB for the AWQ part, 26.9 GB with Qwen3-8B |
| Env | about 8.5 GB |
| Compile caches | 1-3 GB |
| Results | 1-2 GB |

The script keeps each of these off the system disk:
- `WORK` is under `/root/autodl-tmp`, which holds the env, models, data, HF and compile caches, and conda's package cache.
- pip runs with `--no-cache-dir`, with `TMPDIR` on the data disk.
- The script warns when the repository is not under `/root/autodl-tmp`.

Check the disks with `source ~/.bashrc` (AutoDL's login banner shows both disks) or `scripts/run_4090d.sh disk`.

Instance and session rules:
- **Data disk lifetime.** The data disk is not saved into an image. An instance shut down for 15 consecutive days is
  released and all its data is deleted, so run `pack` and download the results after each session.
- **No-GPU mode.** It gives 0.5 cores and 2 GB of RAM at ¥0.1/h, enough for `setup`, `models` and `traces`. Building
  arctic-inference may be slow there. No-GPU mode releases the GPU, so a later start with a GPU can find the host's
  GPUs taken; then wait, or clone the instance.
- **Network acceleration.** `source /etc/network_turbo` accelerates huggingface.co and GitHub, not pip or conda. The
  default `HF_ENDPOINT` (hf-mirror) needs no acceleration. Turn it off afterwards with
  `unset http_proxy https_proxy`. `run` sets `NO_PROXY` for the local server either way.

- **`models` downloads like hfd.sh.** It lists the files at the pinned revision and fetches them with aria2c
  (`apt-get install -y aria2`; 4 connections per file and 5 files at once, `HFD_THREADS`/`HFD_JOBS`), or wget
  without it. It needs only curl and python3, so it can run before `setup`. Ctrl-C and rerun to resume; it checks
  every file's size at the end.
- **Do the first three steps without a GPU.** On AutoDL, use "无卡模式开机" (no-GPU mode); it bills at a much lower
  rate.
- **Driver.** vLLM 0.32.0's wheel uses torch 2.13.0+cu130, so the host's driver must support CUDA 13.0. When renting,
  pick a host whose maximum CUDA version is 13.0 or higher. `setup` and `run` both check.
- **RUN_HOURS.** No new server starts after `RUN_HOURS`. A server that has already started finishes its cells, which
  takes up to about 15 min, so set it to the session length minus a quarter of an hour.
- **Resuming.** Run the same command in the next session. `run` skips plans marked `DONE`. Inside a plan,
  `bench/run_cells.py --resume` keeps every server that started and whose cells all exited 0, and reruns the rest.
- **When a plan is DONE.** A plan is marked `DONE` once every server has been attempted and at least one started. A
  method that never starts does not block it; `status` lists it. Delete `results/4090d/<plan>/DONE` to retry.
- **Interrupted runs.** `run` stops leftover vLLM servers at start and exit, so an interrupted run never leaves one
  holding the GPU.

## After the smoke

Check `scripts/run_4090d.sh status smoke_qwen3-8b-awq` (and `smoke_qwen3-8b` later), and `server.log` for each server that did not start.
- **SuffixDecoding** needs `arctic-inference` to build and to load in vLLM 0.32.
- **DFlash's** method name in vLLM is unconfirmed (`docs/B300_PLAN.md`).
- **The 8 GiB servers** may not fit a drafter.

If a method cannot start, leave it out of the remaining plans so it does not cost two failed starts per plan:

```bash
python scripts/make_4090d_plans.py --skip suffix,dflash   # then commit plans/4090d; the tests accept the skip
```

Also record from the smoke:
- the KV tokens per target (`kv_cache_tokens`), which set the KV-limited B;
- `environment.txt`: the driver, the PCIe link and the vLLM version.
