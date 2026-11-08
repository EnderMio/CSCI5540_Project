Reference ar_auto. Cells: tau / c / S (S = tau / c); tokens/s ratio in parentheses. tau from obs.
Servers compared: ngram_gpu_k2_auto, ngram_gpu_k4_auto, ngram_gpu_k8_auto, suffix_k16_auto, suffix_k8_auto.

| Server | B=1 | B=4 | B=16 | B=64 | B* |
| --- | ---: | ---: | ---: | ---: | ---: |
| ngram_gpu_k2_auto | 1.34 / 0.89 / 1.51 (1.48) | 1.25 / 0.91 / 1.37 (1.38) | 1.31 / 1.21 / 1.09 (1.08) | 1.31 / 1.16 / 1.13 (1.12) | >64 |
| ngram_gpu_k4_auto | 1.42 / 0.90 / 1.58 (1.54) | 1.31 / 0.88 / 1.49 (1.49) | 1.41 / 1.39 / 1.01 (1.00) | 1.35 / 1.38 / 0.98 (0.97) | 24.6 |
| ngram_gpu_k8_auto | 1.49 / 1.01 / 1.48 (1.48) | 1.35 / 1.05 / 1.29 (1.28) | 1.33 / 2.11 / 0.63 (0.63) | 1.37 / 2.11 / 0.65 (0.64) | 7.3 |
| suffix_k16_auto | 1.61 / 1.12 / 1.44 (1.42) | 1.53 / 1.05 / 1.46 (1.44) | 2.03 / 1.19 / 1.71 (1.38) | 4.33 / 1.22 / 3.54 (1.33) | >64 |
| suffix_k8_auto | 1.60 / 1.23 / 1.30 (1.29) | 1.52 / 1.06 / 1.44 (1.45) | 2.11 / 1.18 / 1.78 (1.38) | 3.92 / 1.17 / 3.35 (1.38) | >64 |

Draft length (analysis iv): best k per B, against the single fixed k with the highest mean tokens/s ratio. Cells and means are tokens/s against the reference.

| Method | B=1 | B=4 | B=16 | B=64 | Fixed k | Mean ratio, fixed / best |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ngram_gpu | k=4 (1.54) | k=4 (1.49) | k=2 (1.08) | k=2 (1.12) | 2 | 1.27 / 1.31 |
| suffix | k=16 (1.42) | k=8 (1.45) | k=8 (1.38) | k=8 (1.38) | 16 | 1.39 / 1.41 |

Oracle dynamic SD (best tokens/s per B among AR and the servers above):

| B | Best | Tokens/s vs AR |
| ---: | --- | ---: |
| 1 | ngram_gpu_k4_auto | 1.54 |
| 4 | ngram_gpu_k4_auto | 1.49 |
| 16 | suffix_k8_auto | 1.38 |
| 64 | suffix_k8_auto | 1.38 |

Per-cell checks: KV peak and preemptions (B must stay below the KV limit).

| Server | B=1 | B=4 | B=16 | B=64 |
| --- | ---: | ---: | ---: | ---: |
| ar_auto | 0.14 / 0 | 0.50 / 0 | 0.77 / 0 | 0.85 / 0 |
| ngram_gpu_k2_auto | 0.13 / 0 | 0.47 / 0 | 0.83 / 0 | 0.87 / 0 |
| ngram_gpu_k4_auto | 0.13 / 0 | 0.50 / 0 | 0.88 / 0 | 0.86 / 0 |
| ngram_gpu_k8_auto | 0.14 / 0 | 0.50 / 0 | 0.82 / 0 | 0.91 / 0 |
| suffix_k16_auto | 0.18 / 0 | 0.54 / 0 | 0.75 / 0 | 0.83 / 0 |
| suffix_k8_auto | 0.18 / 0 | 0.51 / 0 | 0.74 / 0 | 0.77 / 0 |
