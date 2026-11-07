Reference ar_full_fp8. Cells: tau / c / S (S = tau / c); tokens/s ratio in parentheses. tau from obs.
Servers compared: draft_k2_full_fp8, eagle3_k2_full_fp8, ngram_gpu_k2_full_fp8, suffix_k8_full_fp8.

| Server | B=1 | B=4 | B=16 | B=64 | B=256 | B* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| draft_k2_full_fp8 | 2.34 / 1.16 / 2.01 (1.93) | 2.36 / 1.17 / 2.01 (1.99) | 2.36 / 1.28 / 1.85 (1.84) | 2.36 / 1.74 / 1.36 (1.35) | 2.37 / 2.52 / 0.94 (0.93) | 209.9 |
| eagle3_k2_full_fp8 | 1.97 / 1.04 / 1.90 (1.86) | 1.97 / 1.04 / 1.90 (1.89) | 1.99 / 1.10 / 1.81 (1.81) | 1.99 / 1.54 / 1.29 (1.29) | 2.00 / 2.24 / 0.89 (0.89) | 174.7 |
| ngram_gpu_k2_full_fp8 | 1.22 / 0.99 / 1.23 (1.20) | 1.24 / 0.99 / 1.25 (1.25) | 1.27 / 1.04 / 1.22 (1.22) | 1.29 / 1.41 / 0.91 (0.91) | 1.30 / 2.03 / 0.64 (0.64) | 42.7 |
| suffix_k8_full_fp8 | 1.41 / 1.09 / 1.29 (1.29) | 1.57 / 1.10 / 1.43 (1.42) | 1.66 / 1.21 / 1.37 (1.36) | 1.83 / 1.78 / 1.03 (1.03) | 2.38 / 3.10 / 0.77 (0.76) | 75.7 |

Draft length (analysis iv): best k per B, against the single fixed k with the highest mean tokens/s ratio. Cells and means are tokens/s against the reference.

| Method | B=1 | B=4 | B=16 | B=64 | B=256 | Fixed k | Mean ratio, fixed / best |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| draft | k=2 (1.93) | k=2 (1.99) | k=2 (1.84) | k=2 (1.35) | k=2 (0.93) | 2 | 1.61 / 1.61 |
| eagle3 | k=2 (1.86) | k=2 (1.89) | k=2 (1.81) | k=2 (1.29) | k=2 (0.89) | 2 | 1.55 / 1.55 |
| ngram_gpu | k=2 (1.20) | k=2 (1.25) | k=2 (1.22) | k=2 (0.91) | k=2 (0.64) | 2 | 1.04 / 1.04 |
| suffix | k=8 (1.29) | k=8 (1.42) | k=8 (1.36) | k=8 (1.03) | k=8 (0.76) | 8 | 1.17 / 1.17 |

Oracle dynamic SD (best tokens/s per B among AR and the servers above):

| B | Best | Tokens/s vs AR |
| ---: | --- | ---: |
| 1 | draft_k2_full_fp8 | 1.93 |
| 4 | draft_k2_full_fp8 | 1.99 |
| 16 | draft_k2_full_fp8 | 1.84 |
| 64 | draft_k2_full_fp8 | 1.35 |
| 256 | ar_full_fp8 | 1.00 |

Per-cell checks: KV peak and preemptions (B must stay below the KV limit).

| Server | B=1 | B=4 | B=16 | B=64 | B=256 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ar_full_fp8 | 0.00 / 0 | 0.00 / 0 | 0.02 / 0 | 0.07 / 0 | 0.25 / 0 |
| draft_k2_full_fp8 | 0.00 / 0 | 0.01 / 0 | 0.03 / 0 | 0.10 / 0 | 0.37 / 0 |
| eagle3_k2_full_fp8 | 0.00 / 0 | 0.01 / 0 | 0.02 / 0 | 0.07 / 0 | 0.26 / 0 |
| ngram_gpu_k2_full_fp8 | 0.00 / 0 | 0.01 / 0 | 0.02 / 0 | 0.06 / 0 | 0.25 / 0 |
| suffix_k8_full_fp8 | 0.00 / 0 | 0.01 / 0 | 0.02 / 0 | 0.06 / 0 | 0.23 / 0 |
