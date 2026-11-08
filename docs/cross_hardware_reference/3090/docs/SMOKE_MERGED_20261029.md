# Smoke test of the merged code on an RTX 3090 (29 Oct)

Plan `members/EnderMio/plans/smoke_merged_v1.json`; job 22664 found gpu33's node cache wiped, re-staged it, and ran as
`smoke-merged-v1-r`. Code: main 8306a51 plus the restored `qwen3-4b` target (branch `qwen3-4b-target`). Runtime v2,
Qwen3-4B, greedy, 16 requests per server at 0.5 req/s (not a measurement).

## What runs

| Server | Starts | KV (GiB) | KV tokens | Note |
| --- | --- | --- | --- | --- |
| ngram_gpu k=2, 0.90 | yes | 12.1 | 88,080 | |
| AR, FP8 KV, 0.90 | yes | 11.77 | 171,376 | FP8 KV works on Ampere: 1.84x the BF16 token count |
| AR, prefix caching, 0.90 | yes | 12.8 | 93,200 | |
| AR, 12 GiB ceiling | yes | 3.38 | 24,576 | `gpu_mem_gib` works |
| EAGLE-3 k=2, closed loop B = 1, 8 | yes | 11.9 | 84,272 | tau_obs 2.03 / 2.05; 150 / 967 tokens/s |
| drafter k=2, 0.45 | no (both starts) | 0.34 / 0.94 | — | max_model_len 8192 needs 2.0 GiB of KV at 0.45; the 0.45 runs use 2048 |

All 16 requests completed on every server that started.

## Cold versus warm start (same settings, two starts in a row)

| Server (0.45 ceiling, max_model_len 8192) | First start KV | Second start KV | Difference |
| --- | --- | --- | --- |
| AR | 1.62 GiB (11,776 tokens) | 2.20 GiB (16,000 tokens) | +0.58 GiB |
| EAGLE-3 k=2 | 0.66 GiB (did not start) | 1.30 GiB (9,168 tokens) | +0.64 GiB |

The first start of a configuration on a freshly staged node reports about 0.6 GiB less KV; at the 0.45 ceiling this is
26–49% of the KV pool. A memory-ceiling comparison therefore needs every measured start to be warm. Repetition 5 adds a
throwaway start before each measured server.
