Reference ar_auto_b256. Cells: tau / c / S (S = tau / c); tokens/s ratio in parentheses. tau from obs.
Servers compared: ngram_gpu_k2_auto_b256, ngram_gpu_k4_auto_b256, ngram_gpu_k8_auto_b256, suffix_k16_auto_b256, suffix_k8_auto_b256.

| Server | B=256 | B* |
| --- | ---: | ---: |
| ngram_gpu_k2_auto_b256 | 1.32 / 1.09 / 1.21 (1.21) | >256 |
| ngram_gpu_k4_auto_b256 | 1.35 / 1.29 / 1.05 (1.05) | >256 |
| ngram_gpu_k8_auto_b256 | 1.37 / 1.97 / 0.70 (0.70) | <256 |
| suffix_k16_auto_b256 | 1.66 / 1.22 / 1.36 (1.35) | >256 |
| suffix_k8_auto_b256 | 1.64 / 1.28 / 1.29 (1.28) | >256 |

Draft length (analysis iv): best k per B, against the single fixed k with the highest mean tokens/s ratio. Cells and means are tokens/s against the reference.

| Method | B=256 | Fixed k | Mean ratio, fixed / best |
| --- | ---: | ---: | ---: |
| ngram_gpu | k=2 (1.21) | 2 | 1.21 / 1.21 |
| suffix | k=16 (1.35) | 16 | 1.35 / 1.35 |

Oracle dynamic SD (best tokens/s per B among AR and the servers above):

| B | Best | Tokens/s vs AR |
| ---: | --- | ---: |
| 256 | suffix_k16_auto_b256 | 1.35 |

Per-cell checks: KV peak and preemptions (B must stay below the KV limit).

| Server | B=256 |
| --- | ---: |
| ar_auto_b256 | 0.75 / 0 |
| ngram_gpu_k2_auto_b256 | 0.73 / 0 |
| ngram_gpu_k4_auto_b256 | 0.70 / 0 |
| ngram_gpu_k8_auto_b256 | 0.70 / 0 |
| suffix_k16_auto_b256 | 0.67 / 0 |
| suffix_k8_auto_b256 | 0.70 / 0 |
