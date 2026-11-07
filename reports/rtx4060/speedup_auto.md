Reference ar_auto. Cells: tau / c / S (S = tau / c); tokens/s ratio in parentheses. tau from obs.
Servers compared: ngram_gpu_k2_auto, ngram_gpu_k4_auto, ngram_gpu_k8_auto, suffix_k16_auto, suffix_k8_auto.

| Server | B=1 | B=4 | B=16 | B=64 | B* |
| --- | ---: | ---: | ---: | ---: | ---: |
| ngram_gpu_k2_auto | 1.34 / 0.89 / 1.51 (1.48) | 1.25 / 0.91 / 1.37 (1.38) | 1.31 / 0.98 / 1.33 (1.33) | 1.31 / 0.94 / 1.40 (1.40) | >64 |
| ngram_gpu_k4_auto | 1.42 / 0.90 / 1.58 (1.54) | 1.31 / 0.88 / 1.49 (1.49) | 1.41 / 1.14 / 1.24 (1.24) | 1.35 / 1.12 / 1.21 (1.21) | >64 |
| ngram_gpu_k8_auto | 1.49 / 1.01 / 1.48 (1.48) | 1.35 / 1.05 / 1.29 (1.28) | 1.33 / 1.72 / 0.77 (0.77) | 1.37 / 1.71 / 0.80 (0.80) | 8.6 |
| suffix_k16_auto | 1.61 / 1.12 / 1.44 (1.42) | 1.53 / 1.05 / 1.46 (1.44) | 2.03 / 1.13 / 1.79 (1.77) | 4.33 / 1.46 / 2.97 (2.89) | >64 |
| suffix_k8_auto | 1.60 / 1.23 / 1.30 (1.29) | 1.52 / 1.06 / 1.44 (1.45) | 2.11 / 1.17 / 1.80 (1.78) | 3.92 / 1.40 / 2.80 (2.75) | >64 |

Draft length (analysis iv): best k per B, against the single fixed k with the highest mean tokens/s ratio. Cells and means are tokens/s against the reference.

| Method | B=1 | B=4 | B=16 | B=64 | Fixed k | Mean ratio, fixed / best |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ngram_gpu | k=4 (1.54) | k=4 (1.49) | k=2 (1.33) | k=2 (1.40) | 2 | 1.40 / 1.44 |
| suffix | k=16 (1.42) | k=8 (1.45) | k=8 (1.78) | k=16 (2.89) | 16 | 1.88 / 1.89 |

Oracle dynamic SD (best tokens/s per B among AR and the servers above):

| B | Best | Tokens/s vs AR |
| ---: | --- | ---: |
| 1 | ngram_gpu_k4_auto | 1.54 |
| 4 | ngram_gpu_k4_auto | 1.49 |
| 16 | suffix_k8_auto | 1.78 |
| 64 | suffix_k16_auto | 2.89 |

Per-cell checks: KV peak and preemptions (B must stay below the KV limit).

| Server | B=1 | B=4 | B=16 | B=64 |
| --- | ---: | ---: | ---: | ---: |
| ar_auto | 0.14 / 0 | 0.50 / 0 | 0.89 / 0 | 0.99 / 0 |
| ngram_gpu_k2_auto | 0.13 / 0 | 0.47 / 0 | 0.83 / 0 | 0.87 / 0 |
| ngram_gpu_k4_auto | 0.13 / 0 | 0.50 / 0 | 0.88 / 0 | 0.86 / 0 |
| ngram_gpu_k8_auto | 0.14 / 0 | 0.50 / 0 | 0.82 / 0 | 0.91 / 0 |
| suffix_k16_auto | 0.18 / 0 | 0.54 / 0 | 0.98 / 0 | 0.98 / 7 |
| suffix_k8_auto | 0.18 / 0 | 0.51 / 0 | 0.86 / 0 | 0.96 / 3 |
