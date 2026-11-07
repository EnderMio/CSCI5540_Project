Step-time model fitted on 24 cells of ar_auto and 5 SD servers. T_step(B, k) = a + b B + c B (k+1) + d_s, RMSE 4.56 ms.

| Term | Fitted | Stands for |
| --- | ---: | --- |
| a | 30.432 ms | weights streamed per step, W / BW |
| b | 0.0711 ms | KV streamed per running request, L s_kv / BW |
| c | 0.0157 ms | verification compute per verified token, F / P |
| d (ngram_gpu_k2_auto) | -2.828 ms | fixed drafting cost of this server, T_draft |
| d (ngram_gpu_k4_auto) | -0.825 ms | fixed drafting cost of this server, T_draft |
| d (ngram_gpu_k8_auto) | 9.887 ms | fixed drafting cost of this server, T_draft |
| d (suffix_k16_auto) | 1.023 ms | fixed drafting cost of this server, T_draft |
| d (suffix_k8_auto) | 4.323 ms | fixed drafting cost of this server, T_draft |

Measured against fitted step time, and which term the roofline form puts in charge.

| Server | B | k | tau | Measured | Fitted | Memory | Compute | Bound by |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ar_auto | 1 | 0 | 1.00 | 29.2 | 30.5 | 30.5 | 0.0 | memory |
| ar_auto | 4 | 0 | 1.00 | 32.4 | 30.8 | 30.7 | 0.1 | memory |
| ar_auto | 16 | 0 | 1.00 | 33.5 | 31.8 | 31.6 | 0.3 | memory |
| ar_auto | 64 | 0 | 1.00 | 34.0 | 36.0 | 35.0 | 1.0 | memory |
| ngram_gpu_k2_auto | 1 | 2 | 1.34 | 25.9 | 27.7 | 30.5 | -2.8 | memory |
| ngram_gpu_k2_auto | 4 | 2 | 1.25 | 29.5 | 28.1 | 30.7 | -2.6 | memory |
| ngram_gpu_k2_auto | 16 | 2 | 1.31 | 33.0 | 29.5 | 31.6 | -2.1 | memory |
| ngram_gpu_k2_auto | 64 | 2 | 1.31 | 32.0 | 35.2 | 35.0 | 0.2 | memory |
| ngram_gpu_k4_auto | 1 | 4 | 1.42 | 26.3 | 29.8 | 30.5 | -0.7 | memory |
| ngram_gpu_k4_auto | 4 | 4 | 1.31 | 28.6 | 30.2 | 30.7 | -0.5 | memory |
| ngram_gpu_k4_auto | 16 | 4 | 1.41 | 38.2 | 32.0 | 31.6 | 0.4 | memory |
| ngram_gpu_k4_auto | 64 | 4 | 1.35 | 38.0 | 39.2 | 35.0 | 4.2 | memory |
| ngram_gpu_k8_auto | 1 | 8 | 1.49 | 29.5 | 40.5 | 30.5 | 10.0 | memory |
| ngram_gpu_k8_auto | 4 | 8 | 1.35 | 34.1 | 41.2 | 30.7 | 10.5 | memory |
| ngram_gpu_k8_auto | 16 | 8 | 1.33 | 57.7 | 43.7 | 31.6 | 12.1 | memory |
| ngram_gpu_k8_auto | 64 | 8 | 1.37 | 58.1 | 53.9 | 35.0 | 18.9 | memory |
| suffix_k16_auto | 1 | 16 | 1.61 | 32.8 | 31.8 | 30.5 | 1.3 | memory |
| suffix_k16_auto | 4 | 16 | 1.53 | 34.1 | 32.8 | 30.7 | 2.1 | memory |
| suffix_k16_auto | 16 | 16 | 2.03 | 38.0 | 36.9 | 31.6 | 5.3 | memory |
| suffix_k16_auto | 64 | 16 | 4.33 | 49.6 | 53.0 | 35.0 | 18.1 | memory |
| suffix_k8_auto | 1 | 8 | 1.60 | 36.0 | 35.0 | 30.5 | 4.5 | memory |
| suffix_k8_auto | 4 | 8 | 1.52 | 34.2 | 35.6 | 30.7 | 4.9 | memory |
| suffix_k8_auto | 16 | 8 | 2.11 | 39.2 | 38.1 | 31.6 | 6.6 | memory |
| suffix_k8_auto | 64 | 8 | 3.92 | 47.6 | 48.3 | 35.0 | 13.3 | memory |

Crossover B* from the fit, at each server's mean tau. A card is given as NAME:BW_RATIO:COMPUTE_RATIO relative to the measured one; "never" means SD is already behind at B = 1 and "always" that it stays ahead over the whole range.

| Server | k | tau | measured card |
| --- | ---: | ---: | ---: |
| ngram_gpu_k2_auto | 2 | 1.30 | 2477.5 |
| ngram_gpu_k4_auto | 4 | 1.37 | 402.5 |
| ngram_gpu_k8_auto | 8 | 1.38 | 19.8 |
| suffix_k16_auto | 16 | 2.38 | 311.3 |
| suffix_k8_auto | 8 | 2.29 | 2596.3 |
