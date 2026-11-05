# Data and request traces

`data/`, `traces/` and `models/` are not in git (see `.gitignore`). The commands below rebuild them byte for byte from
pinned Hugging Face revisions; check the results against the SHA256 values here.

## 1. Datasets and tokenizer

| What | Hugging Face repo | Revision | Files we use | SHA256 |
| --- | --- | --- | --- | --- |
| InstructCoder | `likaixin/InstructCoder` (dataset) | `6a778a720284d6520b56bd03d5c3070930d41071` | `valid.json` (5,708 rows) | `22e82c0fd4188083f287412d0f7f9f9f8f50919d04f9af9f4f3c439f6c55447b` |
| SPEED-Bench | `nvidia/SPEED-Bench` (dataset) | `fbd6dc64353a3153bf24252a113ebd6d2cff9dec` | `qualitative/`, `throughput_{1k,2k,8k}/` (one parquet each) | below |
| Tokenizer | `Qwen/Qwen3-4B` | `1cfa9a7208912126459214e8b04321603b3df60c` | `config.json`, `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt` | — |

From the repository root (needs `huggingface_hub`, `transformers`, `numpy`):

```
hf download likaixin/InstructCoder valid.json --repo-type dataset \
    --revision 6a778a720284d6520b56bd03d5c3070930d41071 --local-dir data/instructcoder
hf download Qwen/Qwen3-4B config.json tokenizer.json tokenizer_config.json vocab.json merges.txt \
    --revision 1cfa9a7208912126459214e8b04321603b3df60c --local-dir models/Qwen3-4B
hf download nvidia/SPEED-Bench --repo-type dataset \
    --revision fbd6dc64353a3153bf24252a113ebd6d2cff9dec --local-dir data/speed-bench
```

- The tokenizer only counts input tokens, for the length filter and the length strata. No weights are needed.
- `Qwen/Qwen3-8B` (revision `b968826d…`) has the same `tokenizer.json` and `tokenizer_config.json` as Qwen3-4B, so traces
  built with either one are the same.
- No trace is built from SPEED-Bench yet. Rows that still hold NVIDIA's placeholder text are skipped and counted in `meta.json`.

SPEED-Bench files:

```
4f76bc45bdffb38712a5c26d7a7c9a9a791484b392a7b64a6ffb9abe48e02e26  qualitative/test-00000-of-00001.parquet
edd654704de36b4d01d03da00d7ea138422b46507e1d0a2b9c48c14abd565f2f  throughput_1k/test-00000-of-00001.parquet
90df6c01a3cb7dc0243a54545c4fc9f6c40aa5ea472f2a8f085e76a4744704ee  throughput_2k/test-00000-of-00001.parquet
11fb562ad82bab6af8139135ac18453230bf3233dee3228235634e5fc4939a78  throughput_8k/test-00000-of-00001.parquet
```

## 2. Request traces

`bench/workload.py` samples prompts and a unit-rate Poisson arrival schedule from a seed. `bench/reschedule.py` keeps a
trace's prompts and order and draws a new schedule. From the repository root:

```
T="--dataset instructcoder --data data/instructcoder/valid.json --tokenizer models/Qwen3-4B"
python bench/workload.py $T --n 64 --seed 5540 --out traces/ic_pilot_n64
python bench/workload.py $T --part calib --n 600 --seed 5541 --out traces/ic_calib_n600
python bench/workload.py $T --part main --n 800 --seed 5540 --out traces/ic_main_n800
python bench/workload.py $T --part main --n 800 --seed 5541 --out traces/ic_main_n800_s5541
for a in 5560 5561 5562; do
  python bench/reschedule.py --trace traces/ic_main_n800 --arrival-seed $a --out traces/ic_main_n800_a$a
done
sha256sum traces/*/requests.jsonl
```

| Trace | Contents | Used by | `requests.jsonl` SHA256 |
| --- | --- | --- | --- |
| `ic_pilot_n64` | 64 prompts from all of `valid.json` | smoke tests: `pilot_feasibility`, `smoke_merged_v1`, `3090/smoke8b`, `plans/b300/smoke.json` | `640746c2a662ee0da83110adaa2bbcf65c0c6a0c470aeab8bc1864b1c7312fc0` |
| `ic_calib_n600` | 600 prompts, calib half | SLO calibration, draft-length tuning | `d31ab8c5258516fcdee57831ad926eab8cf3fa26f024a94c48c8dfa9587c0299` |
| `ic_main_n800` | 800 prompts, main half | main sweeps 1–5, microbenchmarks, sampler check, Tier A plans (3090 and B300) | `41847f98e01e540a6d2ff767a37419abc8673fe440e189ef413382d2e82d32bf` |
| `ic_main_n800_s5541` | 800 prompts, main half, new prompt sample and schedule | main sweep 3 | `63e8593cf226350486f027d2987966c0117d7a0031a53fd3754b9c14655ee69a` |
| `ic_main_n800_a5560` | `ic_main_n800` prompts, new schedule | main sweeps 4–5 | `855e4154a50637feba5479964b00f591023aff2d9da0449cb186d270b031c651` |
| `ic_main_n800_a5561` | `ic_main_n800` prompts, new schedule | main sweeps 4–5 | `5d4c25070b766f8c9e932005d6e4aaf382ab7fbabf4e102f878270f61a7acaaa` |
| `ic_main_n800_a5562` | `ic_main_n800` prompts, new schedule | main sweep 4 | `0431b3e0291d0cfb058c05f256fa01d8153c6e129775ffbda02836bb6249fc2d` |

- `--part` splits `valid.json` by a hash of each prompt's source id: 2,832 prompts in the calib half, 2,876 in the main
  half. SLOs are fixed on calib; method comparisons run on main.
- `ic_pilot_n64` was built before `--part` existed. The default `--part all` rebuilds it, so its `meta.json` has no `part` field.
- `meta.json` records the tokenizer path on the machine that built the trace. Replay does not read it.
- **`traces/ic_calib_n3000` (`plans/b300/calib_*.json`) has not been built, and cannot be built as written.** The calib half
  has 2,832 prompts, so `--part calib --n 3000` stops with `only 2832 usable prompts`. The plans' top rate needs
  48 req/s × 60 s = 2,880 requests, which is also more than 2,832. The plan needs a lower top rate, a shorter window, or
  another prompt source.
