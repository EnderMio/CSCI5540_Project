Reference ar_fp8. Cells: tau / c / S (S = tau / c); tokens/s ratio in parentheses. tau from obs.
Servers compared: ngram_gpu_k2_fp8, suffix_k8_fp8.

| Server | B=1 | B=4 | B=16 | B=64 | B* |
| --- | ---: | ---: | ---: | ---: | ---: |
| ngram_gpu_k2_fp8 | 1.32 / 1.06 / 1.24 (1.21) | 1.26 / 1.18 / 1.07 (1.07) | 1.29 / 1.36 / 0.95 (0.95) | 1.29 / 1.34 / 0.96 (0.96) | 9.0 |
| suffix_k8_fp8 | 1.54 / 1.16 / 1.33 (1.30) | 1.63 / 1.23 / 1.33 (1.32) | 1.92 / 1.29 / 1.49 (1.48) | 3.04 / 1.48 / 2.05 (2.02) | >64 |

Draft length (analysis iv): best k per B, against the single fixed k with the highest mean tokens/s ratio. Cells and means are tokens/s against the reference.

| Method | B=1 | B=4 | B=16 | B=64 | Fixed k | Mean ratio, fixed / best |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ngram_gpu | k=2 (1.21) | k=2 (1.07) | k=2 (0.95) | k=2 (0.96) | 2 | 1.05 / 1.05 |
| suffix | k=8 (1.30) | k=8 (1.32) | k=8 (1.48) | k=8 (2.02) | 8 | 1.53 / 1.53 |

Oracle dynamic SD (best tokens/s per B among AR and the servers above):

| B | Best | Tokens/s vs AR |
| ---: | --- | ---: |
| 1 | suffix_k8_fp8 | 1.30 |
| 4 | suffix_k8_fp8 | 1.32 |
| 16 | suffix_k8_fp8 | 1.48 |
| 64 | suffix_k8_fp8 | 2.02 |

Per-cell checks: KV peak and preemptions (B must stay below the KV limit).

| Server | B=1 | B=4 | B=16 | B=64 |
| --- | ---: | ---: | ---: | ---: |
| ar_fp8 | 0.07 / 0 | 0.27 / 0 | 0.48 / 0 | 0.41 / 0 |
| ngram_gpu_k2_fp8 | 0.07 / 0 | 0.24 / 0 | 0.43 / 0 | 0.49 / 0 |
| suffix_k8_fp8 | 0.07 / 0 | 0.27 / 0 | 0.58 / 0 | 0.48 / 0 |
