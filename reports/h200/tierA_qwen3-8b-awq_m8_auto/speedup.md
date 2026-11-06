Reference ar_m8. Cells: tau / c / S (S = tau / c); tokens/s ratio in parentheses. tau from obs.
Servers compared: ngram_gpu_k2_m8, suffix_k8_m8.

| Server | B=1 | B=4 | B=16 | B=64 | B* |
| --- | ---: | ---: | ---: | ---: | ---: |
| ngram_gpu_k2_m8 | 1.29 / 1.02 / 1.26 (1.28) | 1.32 / 1.01 / 1.31 (1.30) | 1.32 / 1.21 / 1.09 (1.04) | 1.32 / 1.18 / 1.12 (0.85) | >64 |
| suffix_k8_m8 | 1.56 / 1.50 / 1.04 (1.05) | 1.69 / 1.48 / 1.14 (1.13) | 1.78 / 1.80 / 0.99 (0.85) | 2.95 / 1.75 / 1.68 (1.09) | 14.7 |

Draft length (analysis iv): best k per B, against the single fixed k with the highest mean tokens/s ratio. Cells and means are tokens/s against the reference.

| Method | B=1 | B=4 | B=16 | B=64 | Fixed k | Mean ratio, fixed / best |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ngram_gpu | k=2 (1.28) | k=2 (1.30) | k=2 (1.04) | k=2 (0.85) | 2 | 1.12 / 1.12 |
| suffix | k=8 (1.05) | k=8 (1.13) | k=8 (0.85) | k=8 (1.09) | 8 | 1.03 / 1.03 |

Oracle dynamic SD (best tokens/s per B among AR and the servers above):

| B | Best | Tokens/s vs AR |
| ---: | --- | ---: |
| 1 | ngram_gpu_k2_m8 | 1.28 |
| 4 | ngram_gpu_k2_m8 | 1.30 |
| 16 | ngram_gpu_k2_m8 | 1.04 |
| 64 | suffix_k8_m8 | 1.09 |

Per-cell checks: KV peak and preemptions (B must stay below the KV limit).

| Server | B=1 | B=4 | B=16 | B=64 |
| --- | ---: | ---: | ---: | ---: |
| ar_m8 | 0.10 / 0 | 0.28 / 0 | 0.96 / 3 | 1.00 / 908 |
| ngram_gpu_k2_m8 | 0.13 / 0 | 0.44 / 0 | 1.00 / 203 | 1.00 / 781 |
| suffix_k8_m8 | 0.17 / 0 | 0.49 / 0 | 1.00 / 344 | 1.00 / 940 |
