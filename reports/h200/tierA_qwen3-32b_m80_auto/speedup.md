Reference ar_m80. Cells: tau / c / S (S = tau / c); tokens/s ratio in parentheses. tau from obs.
Servers compared: draft_k2_m80, eagle3_k2_m80, ngram_gpu_k2_m80, suffix_k8_m80.

| Server | B=1 | B=4 | B=16 | B=64 | B* |
| --- | ---: | ---: | ---: | ---: | ---: |
| draft_k2_m80 | 2.35 / 1.18 / 2.00 (1.96) | 2.37 / 1.18 / 2.01 (1.99) | 2.38 / 1.28 / 1.87 (1.86) | 2.37 / 1.73 / 1.37 (1.36) | >64 |
| eagle3_k2_m80 | 1.94 / 1.05 / 1.85 (1.84) | 1.99 / 1.04 / 1.92 (1.91) | 1.98 / 1.11 / 1.79 (1.79) | 1.99 / 1.52 / 1.31 (1.31) | >64 |
| ngram_gpu_k2_m80 | 1.24 / 1.01 / 1.23 (1.23) | 1.27 / 0.99 / 1.28 (1.28) | 1.29 / 1.04 / 1.24 (1.24) | 1.29 / 1.41 / 0.91 (0.91) | 44.2 |
| suffix_k8_m80 | 1.39 / 1.08 / 1.29 (1.27) | 1.63 / 1.11 / 1.47 (1.47) | 1.70 / 1.22 / 1.39 (1.39) | 1.84 / 1.72 / 1.06 (1.06) | >64 |

Draft length (analysis iv): best k per B, against the single fixed k with the highest mean tokens/s ratio. Cells and means are tokens/s against the reference.

| Method | B=1 | B=4 | B=16 | B=64 | Fixed k | Mean ratio, fixed / best |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| draft | k=2 (1.96) | k=2 (1.99) | k=2 (1.86) | k=2 (1.36) | 2 | 1.79 / 1.79 |
| eagle3 | k=2 (1.84) | k=2 (1.91) | k=2 (1.79) | k=2 (1.31) | 2 | 1.71 / 1.71 |
| ngram_gpu | k=2 (1.23) | k=2 (1.28) | k=2 (1.24) | k=2 (0.91) | 2 | 1.16 / 1.16 |
| suffix | k=8 (1.27) | k=8 (1.47) | k=8 (1.39) | k=8 (1.06) | 8 | 1.30 / 1.30 |

Oracle dynamic SD (best tokens/s per B among AR and the servers above):

| B | Best | Tokens/s vs AR |
| ---: | --- | ---: |
| 1 | draft_k2_m80 | 1.96 |
| 4 | draft_k2_m80 | 1.99 |
| 16 | draft_k2_m80 | 1.86 |
| 64 | draft_k2_m80 | 1.36 |

Per-cell checks: KV peak and preemptions (B must stay below the KV limit).

| Server | B=1 | B=4 | B=16 | B=64 |
| --- | ---: | ---: | ---: | ---: |
| ar_m80 | 0.01 / 0 | 0.04 / 0 | 0.13 / 0 | 0.53 / 0 |
| draft_k2_m80 | 0.02 / 0 | 0.07 / 0 | 0.27 / 0 | 0.89 / 0 |
| eagle3_k2_m80 | 0.02 / 0 | 0.06 / 0 | 0.21 / 0 | 0.66 / 0 |
| ngram_gpu_k2_m80 | 0.01 / 0 | 0.04 / 0 | 0.16 / 0 | 0.54 / 0 |
| suffix_k8_m80 | 0.01 / 0 | 0.04 / 0 | 0.15 / 0 | 0.51 / 0 |
