Reference ar_full_fp8. Cells: tau / c / S (S = tau / c); tokens/s ratio in parentheses. tau from obs.
Servers compared: dflash_k8_full_fp8, draft_k2_full_fp8, eagle3_k2_full_fp8, ngram_gpu_k2_full_fp8, suffix_k8_full_fp8.

| Server | B=1 | B=4 | B=16 | B=64 | B=256 | B* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dflash_k8_full_fp8 | 3.77 / 1.23 / 3.06 (3.06) | 3.85 / 1.26 / 3.06 (3.03) | 3.85 / 1.49 / 2.59 (2.58) | 3.84 / 3.33 / 1.15 (1.14) | 3.85 / 5.64 / 0.68 (0.69) | 100.6 |
| draft_k2_full_fp8 | 2.36 / 3.35 / 0.70 (0.70) | 2.40 / 3.31 / 0.72 (0.72) | 2.41 / 3.25 / 0.74 (0.74) | 2.41 / 2.99 / 0.80 (0.80) | 2.40 / 2.96 / 0.81 (0.82) | <1 |
| eagle3_k2_full_fp8 | 1.90 / 1.11 / 1.71 (1.69) | 1.91 / 1.12 / 1.70 (1.71) | 1.90 / 1.16 / 1.64 (1.63) | 1.91 / 1.45 / 1.31 (1.31) | 1.91 / 2.09 / 0.91 (0.92) | 188.8 |
| ngram_gpu_k2_full_fp8 | 1.25 / 1.03 / 1.22 (1.24) | 1.31 / 1.01 / 1.29 (1.30) | 1.30 / 1.05 / 1.24 (1.24) | 1.29 / 1.29 / 1.00 (1.00) | 1.30 / 1.88 / 0.69 (0.70) | 64.6 |
| suffix_k8_full_fp8 | 1.51 / 1.38 / 1.10 (1.11) | 1.71 / 1.41 / 1.21 (1.23) | 1.78 / 1.51 / 1.18 (1.18) | 2.34 / 2.31 / 1.01 (1.01) | 3.28 / 4.32 / 0.76 (0.77) | 68.3 |

Draft length (analysis iv): best k per B, against the single fixed k with the highest mean tokens/s ratio. Cells and means are tokens/s against the reference.

| Method | B=1 | B=4 | B=16 | B=64 | B=256 | Fixed k | Mean ratio, fixed / best |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dflash | k=8 (3.06) | k=8 (3.03) | k=8 (2.58) | k=8 (1.14) | k=8 (0.69) | 8 | 2.10 / 2.10 |
| draft | k=2 (0.70) | k=2 (0.72) | k=2 (0.74) | k=2 (0.80) | k=2 (0.82) | 2 | 0.76 / 0.76 |
| eagle3 | k=2 (1.69) | k=2 (1.71) | k=2 (1.63) | k=2 (1.31) | k=2 (0.92) | 2 | 1.45 / 1.45 |
| ngram_gpu | k=2 (1.24) | k=2 (1.30) | k=2 (1.24) | k=2 (1.00) | k=2 (0.70) | 2 | 1.10 / 1.10 |
| suffix | k=8 (1.11) | k=8 (1.23) | k=8 (1.18) | k=8 (1.01) | k=8 (0.77) | 8 | 1.06 / 1.06 |

Oracle dynamic SD (best tokens/s per B among AR and the servers above):

| B | Best | Tokens/s vs AR |
| ---: | --- | ---: |
| 1 | dflash_k8_full_fp8 | 3.06 |
| 4 | dflash_k8_full_fp8 | 3.03 |
| 16 | dflash_k8_full_fp8 | 2.58 |
| 64 | eagle3_k2_full_fp8 | 1.31 |
| 256 | ar_full_fp8 | 1.00 |

Per-cell checks: KV peak and preemptions (B must stay below the KV limit).

| Server | B=1 | B=4 | B=16 | B=64 | B=256 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ar_full_fp8 | 0.00 / 0 | 0.00 / 0 | 0.01 / 0 | 0.02 / 0 | 0.08 / 0 |
| dflash_k8_full_fp8 | 0.00 / 0 | 0.00 / 0 | 0.01 / 0 | 0.03 / 0 | 0.10 / 0 |
| draft_k2_full_fp8 | 0.00 / 0 | 0.00 / 0 | 0.01 / 0 | 0.04 / 0 | 0.14 / 0 |
| eagle3_k2_full_fp8 | 0.00 / 0 | 0.00 / 0 | 0.01 / 0 | 0.02 / 0 | 0.08 / 0 |
| ngram_gpu_k2_full_fp8 | 0.00 / 0 | 0.00 / 0 | 0.01 / 0 | 0.02 / 0 | 0.08 / 0 |
| suffix_k8_full_fp8 | 0.00 / 0 | 0.00 / 0 | 0.01 / 0 | 0.02 / 0 | 0.09 / 0 |
