Step-time model fitted on 24 cells of ar_m22 and 5 SD servers. T_step(B, k) = a + b B + c B (k+1) + d_s, RMSE 0.72 ms.

| Term | Fitted | Stands for |
| --- | ---: | --- |
| a | 5.031 ms | weights streamed per step, W / BW |
| b | 0.0201 ms | KV streamed per running request, L s_kv / BW |
| c | 0.0107 ms | verification compute per verified token, F / P |
| d (dflash_k8_m22) | 0.558 ms | fixed drafting cost of this server, T_draft |
| d (draft_k2_m22) | 11.778 ms | fixed drafting cost of this server, T_draft |
| d (eagle3_k2_m22) | 0.721 ms | fixed drafting cost of this server, T_draft |
| d (ngram_gpu_k2_m22) | 0.190 ms | fixed drafting cost of this server, T_draft |
| d (suffix_k8_m22) | 2.427 ms | fixed drafting cost of this server, T_draft |

Measured against fitted step time, and which term the roofline form puts in charge.

| Server | B | k | tau | Measured | Fitted | Memory | Compute | Bound by |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ar_m22 | 1 | 0 | 1.00 | 5.1 | 5.1 | 5.1 | 0.0 | memory |
| ar_m22 | 4 | 0 | 1.00 | 5.2 | 5.2 | 5.1 | 0.0 | memory |
| ar_m22 | 16 | 0 | 1.00 | 5.6 | 5.5 | 5.4 | 0.2 | memory |
| ar_m22 | 64 | 0 | 1.00 | 6.9 | 7.0 | 6.3 | 0.7 | memory |
| dflash_k8_m22 | 1 | 8 | 3.80 | 6.3 | 5.7 | 5.1 | 0.7 | memory |
| dflash_k8_m22 | 4 | 8 | 3.86 | 6.6 | 6.1 | 5.1 | 0.9 | memory |
| dflash_k8_m22 | 16 | 8 | 3.88 | 8.4 | 7.5 | 5.4 | 2.1 | memory |
| dflash_k8_m22 | 64 | 8 | 3.81 | 11.0 | 13.0 | 6.3 | 6.7 | compute |
| draft_k2_m22 | 1 | 2 | 2.36 | 16.8 | 16.9 | 5.1 | 11.8 | compute |
| draft_k2_m22 | 4 | 2 | 2.40 | 17.4 | 17.0 | 5.1 | 11.9 | compute |
| draft_k2_m22 | 16 | 2 | 2.42 | 18.1 | 17.6 | 5.4 | 12.3 | compute |
| draft_k2_m22 | 64 | 2 | 2.40 | 19.3 | 20.2 | 6.3 | 13.8 | compute |
| eagle3_k2_m22 | 1 | 2 | 1.89 | 5.6 | 5.8 | 5.1 | 0.8 | memory |
| eagle3_k2_m22 | 4 | 2 | 1.91 | 5.8 | 6.0 | 5.1 | 0.8 | memory |
| eagle3_k2_m22 | 16 | 2 | 1.91 | 6.5 | 6.6 | 5.4 | 1.2 | memory |
| eagle3_k2_m22 | 64 | 2 | 1.90 | 9.5 | 9.1 | 6.3 | 2.8 | memory |
| ngram_gpu_k2_m22 | 1 | 2 | 1.27 | 5.1 | 5.3 | 5.1 | 0.2 | memory |
| ngram_gpu_k2_m22 | 4 | 2 | 1.30 | 5.2 | 5.4 | 5.1 | 0.3 | memory |
| ngram_gpu_k2_m22 | 16 | 2 | 1.30 | 5.9 | 6.1 | 5.4 | 0.7 | memory |
| ngram_gpu_k2_m22 | 64 | 2 | 1.30 | 9.1 | 8.6 | 6.3 | 2.2 | memory |
| suffix_k8_m22 | 1 | 8 | 1.50 | 7.0 | 7.6 | 5.1 | 2.5 | memory |
| suffix_k8_m22 | 4 | 8 | 1.68 | 7.3 | 7.9 | 5.1 | 2.8 | memory |
| suffix_k8_m22 | 16 | 8 | 1.77 | 8.5 | 9.3 | 5.4 | 4.0 | memory |
| suffix_k8_m22 | 64 | 8 | 3.01 | 16.9 | 14.9 | 6.3 | 8.6 | compute |

Crossover B* from the fit, at each server's mean tau. A card is given as NAME:BW_RATIO:COMPUTE_RATIO relative to the measured one; "never" means SD is already behind at B = 1 and "always" that it stays ahead over the whole range.

| Server | k | tau | measured card |
| --- | ---: | ---: | ---: |
| dflash_k8_m22 | 8 | 3.84 | always |
| draft_k2_m22 | 2 | 2.39 | never |
| eagle3_k2_m22 | 2 | 1.90 | always |
| ngram_gpu_k2_m22 | 2 | 1.29 | 102.0 |
| suffix_k8_m22 | 8 | 1.99 | 46.4 |
