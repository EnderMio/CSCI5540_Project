Step-time model fitted on 24 cells of ar_m22 and 5 SD servers. T_step(B, k) = a + b B + c B (k+1) + d_s, RMSE 0.81 ms.

| Term | Fitted | Stands for |
| --- | ---: | --- |
| a | 4.672 ms | weights streamed per step, W / BW |
| b | 0.0018 ms | KV streamed per running request, L s_kv / BW |
| c | 0.0277 ms | verification compute per verified token, F / P |
| d (dflash_k8_m22) | 1.534 ms | fixed drafting cost of this server, T_draft |
| d (draft_k2_m22) | 12.055 ms | fixed drafting cost of this server, T_draft |
| d (eagle3_k2_m22) | 0.594 ms | fixed drafting cost of this server, T_draft |
| d (ngram_gpu_k2_m22) | -0.141 ms | fixed drafting cost of this server, T_draft |
| d (suffix_k8_m22) | 0.829 ms | fixed drafting cost of this server, T_draft |

Measured against fitted step time, and which term the roofline form puts in charge.

| Server | B | k | tau | Measured | Fitted | Memory | Compute | Bound by |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ar_m22 | 1 | 0 | 1.00 | 4.3 | 4.7 | 4.7 | 0.0 | memory |
| ar_m22 | 4 | 0 | 1.00 | 4.5 | 4.8 | 4.7 | 0.1 | memory |
| ar_m22 | 16 | 0 | 1.00 | 5.0 | 5.1 | 4.7 | 0.4 | memory |
| ar_m22 | 64 | 0 | 1.00 | 7.4 | 6.6 | 4.8 | 1.8 | memory |
| dflash_k8_m22 | 1 | 8 | 2.91 | 5.6 | 6.5 | 4.7 | 1.8 | memory |
| dflash_k8_m22 | 4 | 8 | 2.60 | 6.7 | 7.2 | 4.7 | 2.5 | memory |
| dflash_k8_m22 | 16 | 8 | 1.26 | 10.1 | 10.2 | 4.7 | 5.5 | compute |
| dflash_k8_m22 | 64 | 8 | 1.00 | 23.8 | 22.3 | 4.8 | 17.5 | compute |
| draft_k2_m22 | 1 | 2 | 2.38 | 17.8 | 16.8 | 4.7 | 12.1 | compute |
| draft_k2_m22 | 4 | 2 | 2.42 | 18.0 | 17.1 | 4.7 | 12.4 | compute |
| draft_k2_m22 | 16 | 2 | 2.42 | 18.4 | 18.1 | 4.7 | 13.4 | compute |
| draft_k2_m22 | 64 | 2 | 2.41 | 19.9 | 22.2 | 4.8 | 17.4 | compute |
| eagle3_k2_m22 | 1 | 2 | 1.91 | 5.0 | 5.4 | 4.7 | 0.7 | memory |
| eagle3_k2_m22 | 4 | 2 | 1.92 | 5.1 | 5.6 | 4.7 | 0.9 | memory |
| eagle3_k2_m22 | 16 | 2 | 1.93 | 6.7 | 6.6 | 4.7 | 1.9 | memory |
| eagle3_k2_m22 | 64 | 2 | 1.92 | 11.4 | 10.7 | 4.8 | 5.9 | compute |
| ngram_gpu_k2_m22 | 1 | 2 | 1.29 | 4.5 | 4.6 | 4.7 | -0.1 | memory |
| ngram_gpu_k2_m22 | 4 | 2 | 1.33 | 4.6 | 4.9 | 4.7 | 0.2 | memory |
| ngram_gpu_k2_m22 | 16 | 2 | 1.32 | 6.0 | 5.9 | 4.7 | 1.2 | memory |
| ngram_gpu_k2_m22 | 64 | 2 | 1.31 | 10.3 | 10.0 | 4.8 | 5.2 | compute |
| suffix_k8_m22 | 1 | 8 | 1.55 | 6.9 | 5.8 | 4.7 | 1.1 | memory |
| suffix_k8_m22 | 4 | 8 | 1.69 | 7.0 | 6.5 | 4.7 | 1.8 | memory |
| suffix_k8_m22 | 16 | 8 | 1.75 | 9.0 | 9.5 | 4.7 | 4.8 | compute |
| suffix_k8_m22 | 64 | 8 | 3.70 | 20.4 | 21.5 | 4.8 | 16.8 | compute |

Crossover B* from the fit, at each server's mean tau. A card is given as NAME:BW_RATIO:COMPUTE_RATIO relative to the measured one; "never" means SD is already behind at B = 1 and "always" that it stays ahead over the whole range.

| Server | k | tau | measured card |
| --- | ---: | ---: | ---: |
| dflash_k8_m22 | 8 | 1.94 | 14.9 |
| draft_k2_m22 | 2 | 2.41 | never |
| eagle3_k2_m22 | 2 | 1.92 | 131.7 |
| ngram_gpu_k2_m22 | 2 | 1.31 | 34.4 |
| suffix_k8_m22 | 8 | 2.17 | 24.9 |
