Reference ar_m22. Cells: tau / c / S (S = tau / c); tokens/s ratio in parentheses. tau from obs.
Servers compared: dflash_k8_m22, draft_k2_m22, eagle3_k2_m22, ngram_gpu_k2_m22, suffix_k8_m22.

| Server | B=1 | B=4 | B=16 | B=64 | B* |
| --- | ---: | ---: | ---: | ---: | ---: |
| dflash_k8_m22 | 2.91 / 1.29 / 2.25 (2.30) | 2.60 / 1.47 / 1.77 (1.74) | 1.26 / 2.04 / 0.62 (0.62) | 1.00 / 3.22 / 0.31 (0.31) | 10.1 |
| draft_k2_m22 | 2.38 / 4.13 / 0.58 (0.59) | 2.42 / 3.97 / 0.61 (0.60) | 2.42 / 3.71 / 0.65 (0.65) | 2.41 / 2.69 / 0.90 (0.89) | <1 |
| eagle3_k2_m22 | 1.91 / 1.17 / 1.64 (1.67) | 1.92 / 1.13 / 1.70 (1.69) | 1.93 / 1.35 / 1.43 (1.42) | 1.92 / 1.55 / 1.24 (1.24) | >64 |
| ngram_gpu_k2_m22 | 1.29 / 1.03 / 1.24 (1.27) | 1.33 / 1.01 / 1.31 (1.31) | 1.32 / 1.22 / 1.08 (1.09) | 1.31 / 1.39 / 0.94 (0.94) | 36.4 |
| suffix_k8_m22 | 1.55 / 1.59 / 0.97 (0.99) | 1.69 / 1.56 / 1.09 (1.09) | 1.75 / 1.82 / 0.96 (0.96) | 3.70 / 2.76 / 1.34 (1.32) | 10.6 |

Draft length (analysis iv): best k per B, against the single fixed k with the highest mean tokens/s ratio. Cells and means are tokens/s against the reference.

| Method | B=1 | B=4 | B=16 | B=64 | Fixed k | Mean ratio, fixed / best |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dflash | k=8 (2.30) | k=8 (1.74) | k=8 (0.62) | k=8 (0.31) | 8 | 1.24 / 1.24 |
| draft | k=2 (0.59) | k=2 (0.60) | k=2 (0.65) | k=2 (0.89) | 2 | 0.68 / 0.68 |
| eagle3 | k=2 (1.67) | k=2 (1.69) | k=2 (1.42) | k=2 (1.24) | 2 | 1.50 / 1.50 |
| ngram_gpu | k=2 (1.27) | k=2 (1.31) | k=2 (1.09) | k=2 (0.94) | 2 | 1.15 / 1.15 |
| suffix | k=8 (0.99) | k=8 (1.09) | k=8 (0.96) | k=8 (1.32) | 8 | 1.09 / 1.09 |

Oracle dynamic SD (best tokens/s per B among AR and the servers above):

| B | Best | Tokens/s vs AR |
| ---: | --- | ---: |
| 1 | dflash_k8_m22 | 2.30 |
| 4 | dflash_k8_m22 | 1.74 |
| 16 | eagle3_k2_m22 | 1.42 |
| 64 | suffix_k8_m22 | 1.32 |

Per-cell checks: KV peak and preemptions (B must stay below the KV limit).

| Server | B=1 | B=4 | B=16 | B=64 |
| --- | ---: | ---: | ---: | ---: |
| ar_m22 | 0.01 / 0 | 0.03 / 0 | 0.10 / 0 | 0.35 / 0 |
| dflash_k8_m22 | 0.02 / 0 | 0.04 / 0 | 0.13 / 0 | 0.52 / 0 |
| draft_k2_m22 | 0.02 / 0 | 0.06 / 0 | 0.20 / 0 | 0.66 / 0 |
| eagle3_k2_m22 | 0.01 / 0 | 0.04 / 0 | 0.11 / 0 | 0.41 / 0 |
| ngram_gpu_k2_m22 | 0.01 / 0 | 0.04 / 0 | 0.09 / 0 | 0.34 / 0 |
| suffix_k8_m22 | 0.01 / 0 | 0.03 / 0 | 0.10 / 0 | 0.35 / 0 |
