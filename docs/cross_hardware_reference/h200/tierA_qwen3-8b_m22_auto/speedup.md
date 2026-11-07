Reference ar_m22. Cells: tau / c / S (S = tau / c); tokens/s ratio in parentheses. tau from obs.
Servers compared: dflash_k8_m22, draft_k2_m22, eagle3_k2_m22, ngram_gpu_k2_m22, suffix_k8_m22.

| Server | B=1 | B=4 | B=16 | B=64 | B* |
| --- | ---: | ---: | ---: | ---: | ---: |
| dflash_k8_m22 | 3.80 / 1.23 / 3.09 (3.06) | 3.86 / 1.28 / 3.02 (3.01) | 3.88 / 1.50 / 2.59 (2.56) | 3.81 / 1.60 / 2.38 (0.75) | >64 |
| draft_k2_m22 | 2.36 / 3.30 / 0.71 (0.69) | 2.40 / 3.37 / 0.71 (0.71) | 2.42 / 3.24 / 0.74 (0.74) | 2.40 / 2.80 / 0.86 (0.39) | <1 |
| eagle3_k2_m22 | 1.89 / 1.10 / 1.72 (1.69) | 1.91 / 1.13 / 1.70 (1.69) | 1.91 / 1.16 / 1.65 (1.64) | 1.90 / 1.39 / 1.37 (0.88) | >64 |
| ngram_gpu_k2_m22 | 1.27 / 1.01 / 1.25 (1.25) | 1.30 / 1.01 / 1.29 (1.28) | 1.30 / 1.05 / 1.24 (1.24) | 1.30 / 1.32 / 0.98 (0.98) | 58.5 |
| suffix_k8_m22 | 1.50 / 1.38 / 1.09 (1.09) | 1.68 / 1.42 / 1.19 (1.19) | 1.77 / 1.52 / 1.16 (1.16) | 3.01 / 2.45 / 1.23 (1.21) | >64 |

Draft length (analysis iv): best k per B, against the single fixed k with the highest mean tokens/s ratio. Cells and means are tokens/s against the reference.

| Method | B=1 | B=4 | B=16 | B=64 | Fixed k | Mean ratio, fixed / best |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dflash | k=8 (3.06) | k=8 (3.01) | k=8 (2.56) | k=8 (0.75) | 8 | 2.34 / 2.34 |
| draft | k=2 (0.69) | k=2 (0.71) | k=2 (0.74) | k=2 (0.39) | 2 | 0.63 / 0.63 |
| eagle3 | k=2 (1.69) | k=2 (1.69) | k=2 (1.64) | k=2 (0.88) | 2 | 1.48 / 1.48 |
| ngram_gpu | k=2 (1.25) | k=2 (1.28) | k=2 (1.24) | k=2 (0.98) | 2 | 1.19 / 1.19 |
| suffix | k=8 (1.09) | k=8 (1.19) | k=8 (1.16) | k=8 (1.21) | 8 | 1.16 / 1.16 |

Oracle dynamic SD (best tokens/s per B among AR and the servers above):

| B | Best | Tokens/s vs AR |
| ---: | --- | ---: |
| 1 | dflash_k8_m22 | 3.06 |
| 4 | dflash_k8_m22 | 3.01 |
| 16 | dflash_k8_m22 | 2.56 |
| 64 | suffix_k8_m22 | 1.21 |

Per-cell checks: KV peak and preemptions (B must stay below the KV limit).

| Server | B=1 | B=4 | B=16 | B=64 |
| --- | ---: | ---: | ---: | ---: |
| ar_m22 | 0.03 / 0 | 0.08 / 0 | 0.28 / 0 | 0.99 / 10 |
| dflash_k8_m22 | 0.11 / 0 | 0.37 / 0 | 0.99 / 36 | 1.00 / 1566 |
| draft_k2_m22 | 0.08 / 0 | 0.20 / 0 | 0.71 / 0 | 1.00 / 833 |
| eagle3_k2_m22 | 0.05 / 0 | 0.17 / 0 | 0.53 / 0 | 1.00 / 1914 |
| ngram_gpu_k2_m22 | 0.03 / 0 | 0.09 / 0 | 0.29 / 0 | 1.00 / 169 |
| suffix_k8_m22 | 0.03 / 0 | 0.09 / 0 | 0.28 / 0 | 1.00 / 226 |
