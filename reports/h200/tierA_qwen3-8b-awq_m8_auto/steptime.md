Step-time model fitted on 12 cells of ar_m8 and 2 SD servers. T_step(B, k) = a + b B + c B (k+1) + d_s, RMSE 0.50 ms.

| Term | Fitted | Stands for |
| --- | ---: | --- |
| a | 4.433 ms | weights streamed per step, W / BW |
| b | 0.0206 ms | KV streamed per running request, L s_kv / BW |
| c | 0.0039 ms | verification compute per verified token, F / P |
| d (ngram_gpu_k2_m8) | 0.396 ms | fixed drafting cost of this server, T_draft |
| d (suffix_k8_m8) | 2.542 ms | fixed drafting cost of this server, T_draft |

Measured against fitted step time, and which term the roofline form puts in charge.

| Server | B | k | tau | Measured | Fitted | Memory | Compute | Bound by |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ar_m8 | 1 | 0 | 1.00 | 4.4 | 4.5 | 4.5 | 0.0 | memory |
| ar_m8 | 4 | 0 | 1.00 | 4.5 | 4.5 | 4.5 | 0.0 | memory |
| ar_m8 | 16 | 0 | 1.00 | 5.1 | 4.8 | 4.8 | 0.1 | memory |
| ar_m8 | 64 | 0 | 1.01 | 5.8 | 6.0 | 5.7 | 0.2 | memory |
| ngram_gpu_k2_m8 | 1 | 2 | 1.29 | 4.5 | 4.9 | 4.5 | 0.4 | memory |
| ngram_gpu_k2_m8 | 4 | 2 | 1.32 | 4.6 | 5.0 | 4.5 | 0.4 | memory |
| ngram_gpu_k2_m8 | 16 | 2 | 1.32 | 6.1 | 5.3 | 4.8 | 0.6 | memory |
| ngram_gpu_k2_m8 | 64 | 2 | 1.32 | 6.9 | 6.9 | 5.7 | 1.1 | memory |
| suffix_k8_m8 | 1 | 8 | 1.56 | 6.6 | 7.0 | 4.5 | 2.6 | memory |
| suffix_k8_m8 | 4 | 8 | 1.69 | 6.7 | 7.2 | 4.5 | 2.7 | memory |
| suffix_k8_m8 | 16 | 8 | 1.78 | 9.1 | 7.9 | 4.8 | 3.1 | memory |
| suffix_k8_m8 | 64 | 8 | 2.95 | 10.2 | 10.5 | 5.7 | 4.8 | memory |

Crossover B* from the fit, at each server's mean tau. A card is given as NAME:BW_RATIO:COMPUTE_RATIO relative to the measured one; "never" means SD is already behind at B = 1 and "always" that it stays ahead over the whole range.

| Server | k | tau | measured card |
| --- | ---: | ---: | ---: |
| ngram_gpu_k2_m8 | 2 | 1.31 | 5294.4 |
| suffix_k8_m8 | 8 | 2.00 | 275.8 |
