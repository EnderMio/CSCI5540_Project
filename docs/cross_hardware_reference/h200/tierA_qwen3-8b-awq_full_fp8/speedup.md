Reference ar_full_fp8. Cells: tau / c / S (S = tau / c); tokens/s ratio in parentheses. tau from obs.
Servers compared: draft_k2_full_fp8, eagle3_k2_full_fp8, ngram_gpu_k2_full_fp8, suffix_k8_full_fp8.

| Server | B=1 | B=4 | B=16 | B=64 | B=256 | B* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| draft_k2_full_fp8 | 2.37 / 5.37 / 0.44 (0.45) | 2.39 / 5.16 / 0.46 (0.46) | 2.41 / 5.14 / 0.47 (0.47) | 2.41 / 4.69 / 0.51 (0.51) | 2.41 / 4.49 / 0.54 (0.61) | <1 |
| eagle3_k2_full_fp8 | 1.92 / 1.31 / 1.47 (1.50) | 1.92 / 1.24 / 1.55 (1.52) | 1.92 / 1.48 / 1.30 (1.29) | 1.92 / 1.83 / 1.05 (1.04) | 1.92 / 2.68 / 0.72 (0.81) | 78.7 |
| ngram_gpu_k2_full_fp8 | 1.30 / 1.18 / 1.10 (1.13) | 1.32 / 1.11 / 1.20 (1.18) | 1.32 / 1.33 / 0.99 (0.99) | 1.31 / 1.65 / 0.79 (0.80) | 1.31 / 2.44 / 0.54 (0.61) | 15.4 |
| suffix_k8_full_fp8 | 1.56 / 1.59 / 0.98 (1.01) | 1.71 / 1.68 / 1.02 (1.01) | 1.84 / 2.12 / 0.87 (0.86) | 2.19 / 3.17 / 0.69 (0.69) | 3.15 / 6.00 / 0.53 (0.59) | 4.6 |

Draft length (analysis iv): best k per B, against the single fixed k with the highest mean tokens/s ratio. Cells and means are tokens/s against the reference.

| Method | B=1 | B=4 | B=16 | B=64 | B=256 | Fixed k | Mean ratio, fixed / best |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| draft | k=2 (0.45) | k=2 (0.46) | k=2 (0.47) | k=2 (0.51) | k=2 (0.61) | 2 | 0.50 / 0.50 |
| eagle3 | k=2 (1.50) | k=2 (1.52) | k=2 (1.29) | k=2 (1.04) | k=2 (0.81) | 2 | 1.23 / 1.23 |
| ngram_gpu | k=2 (1.13) | k=2 (1.18) | k=2 (0.99) | k=2 (0.80) | k=2 (0.61) | 2 | 0.94 / 0.94 |
| suffix | k=8 (1.01) | k=8 (1.01) | k=8 (0.86) | k=8 (0.69) | k=8 (0.59) | 8 | 0.83 / 0.83 |

Oracle dynamic SD (best tokens/s per B among AR and the servers above):

| B | Best | Tokens/s vs AR |
| ---: | --- | ---: |
| 1 | eagle3_k2_full_fp8 | 1.50 |
| 4 | eagle3_k2_full_fp8 | 1.52 |
| 16 | eagle3_k2_full_fp8 | 1.29 |
| 64 | eagle3_k2_full_fp8 | 1.04 |
| 256 | ar_full_fp8 | 1.00 |

Per-cell checks: KV peak and preemptions (B must stay below the KV limit).

| Server | B=1 | B=4 | B=16 | B=64 | B=256 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ar_full_fp8 | 0.00 / 0 | 0.00 / 0 | 0.01 / 0 | 0.02 / 0 | 0.07 / 0 |
| draft_k2_full_fp8 | 0.00 / 0 | 0.00 / 0 | 0.01 / 0 | 0.04 / 0 | 0.14 / 0 |
| eagle3_k2_full_fp8 | 0.00 / 0 | 0.00 / 0 | 0.01 / 0 | 0.02 / 0 | 0.08 / 0 |
| ngram_gpu_k2_full_fp8 | 0.00 / 0 | 0.00 / 0 | 0.01 / 0 | 0.02 / 0 | 0.08 / 0 |
| suffix_k8_full_fp8 | 0.00 / 0 | 0.00 / 0 | 0.01 / 0 | 0.02 / 0 | 0.08 / 0 |
