Step-time model fitted on 12 cells of ar_fp8 and 2 SD servers. T_step(B, k) = a + b B + c B (k+1) + d_s, RMSE 2.07 ms.

| Term | Fitted | Stands for |
| --- | ---: | --- |
| a | 27.619 ms | weights streamed per step, W / BW |
| b | 0.0184 ms | KV streamed per running request, L s_kv / BW |
| c | 0.0142 ms | verification compute per verified token, F / P |
| d (ngram_gpu_k2_fp8) | 6.098 ms | fixed drafting cost of this server, T_draft |
| d (suffix_k8_fp8) | 5.773 ms | fixed drafting cost of this server, T_draft |

Measured against fitted step time, and which term the roofline form puts in charge.

| Server | B | k | tau | Measured | Fitted | Memory | Compute | Bound by |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ar_fp8 | 1 | 0 | 1.00 | 27.5 | 27.7 | 27.6 | 0.0 | memory |
| ar_fp8 | 4 | 0 | 1.00 | 28.6 | 27.7 | 27.7 | 0.1 | memory |
| ar_fp8 | 16 | 0 | 1.00 | 28.8 | 28.1 | 27.9 | 0.2 | memory |
| ar_fp8 | 64 | 0 | 1.00 | 28.4 | 29.7 | 28.8 | 0.9 | memory |
| ngram_gpu_k2_fp8 | 1 | 2 | 1.32 | 29.2 | 33.8 | 27.6 | 6.1 | memory |
| ngram_gpu_k2_fp8 | 4 | 2 | 1.26 | 33.6 | 34.0 | 27.7 | 6.3 | memory |
| ngram_gpu_k2_fp8 | 16 | 2 | 1.29 | 39.2 | 34.7 | 27.9 | 6.8 | memory |
| ngram_gpu_k2_fp8 | 64 | 2 | 1.29 | 38.0 | 37.6 | 28.8 | 8.8 | memory |
| suffix_k8_fp8 | 1 | 8 | 1.54 | 31.7 | 33.5 | 27.6 | 5.9 | memory |
| suffix_k8_fp8 | 4 | 8 | 1.63 | 35.1 | 34.0 | 27.7 | 6.3 | memory |
| suffix_k8_fp8 | 16 | 8 | 1.92 | 37.1 | 35.7 | 27.9 | 7.8 | memory |
| suffix_k8_fp8 | 64 | 8 | 3.04 | 42.0 | 42.7 | 28.8 | 13.9 | memory |

Crossover B* from the fit, at each server's mean tau. A card is given as NAME:BW_RATIO:COMPUTE_RATIO relative to the measured one; "never" means SD is already behind at B = 1 and "always" that it stays ahead over the whole range.

| Server | k | tau | measured card |
| --- | ---: | ---: | ---: |
| ngram_gpu_k2_fp8 | 2 | 1.29 | 100.5 |
| suffix_k8_fp8 | 8 | 2.03 | 285.3 |
