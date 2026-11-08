Step-time model fitted on 30 cells of ar_full_fp8 and 5 SD servers. T_step(B, k) = a + b B + c B (k+1) + d_s, RMSE 2.68 ms.

| Term | Fitted | Stands for |
| --- | ---: | --- |
| a | 4.784 ms | weights streamed per step, W / BW |
| b | 0.0135 ms | KV streamed per running request, L s_kv / BW |
| c | 0.0291 ms | verification compute per verified token, F / P |
| d (dflash_k8_full_fp8) | 2.575 ms | fixed drafting cost of this server, T_draft |
| d (draft_k2_full_fp8) | 12.249 ms | fixed drafting cost of this server, T_draft |
| d (eagle3_k2_full_fp8) | 0.425 ms | fixed drafting cost of this server, T_draft |
| d (ngram_gpu_k2_full_fp8) | -0.788 ms | fixed drafting cost of this server, T_draft |
| d (suffix_k8_full_fp8) | -2.503 ms | fixed drafting cost of this server, T_draft |

Measured against fitted step time, and which term the roofline form puts in charge.

| Server | B | k | tau | Measured | Fitted | Memory | Compute | Bound by |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ar_full_fp8 | 1 | 0 | 1.00 | 5.2 | 4.8 | 4.8 | 0.0 | memory |
| ar_full_fp8 | 4 | 0 | 1.00 | 5.3 | 5.0 | 4.8 | 0.1 | memory |
| ar_full_fp8 | 16 | 0 | 1.00 | 5.7 | 5.5 | 5.0 | 0.5 | memory |
| ar_full_fp8 | 64 | 0 | 1.00 | 6.9 | 7.5 | 5.6 | 1.9 | memory |
| ar_full_fp8 | 256 | 0 | 1.00 | 15.2 | 15.7 | 8.2 | 7.4 | memory |
| dflash_k8_full_fp8 | 1 | 8 | 3.77 | 6.4 | 7.6 | 4.8 | 2.8 | memory |
| dflash_k8_full_fp8 | 4 | 8 | 3.85 | 6.7 | 8.5 | 4.8 | 3.6 | memory |
| dflash_k8_full_fp8 | 16 | 8 | 3.85 | 8.6 | 11.8 | 5.0 | 6.8 | compute |
| dflash_k8_full_fp8 | 64 | 8 | 3.84 | 23.0 | 25.0 | 5.6 | 19.3 | compute |
| dflash_k8_full_fp8 | 256 | 8 | 3.85 | 85.9 | 77.7 | 8.2 | 69.5 | compute |
| draft_k2_full_fp8 | 1 | 2 | 2.36 | 17.4 | 17.1 | 4.8 | 12.3 | compute |
| draft_k2_full_fp8 | 4 | 2 | 2.40 | 17.7 | 17.4 | 4.8 | 12.6 | compute |
| draft_k2_full_fp8 | 16 | 2 | 2.41 | 18.7 | 18.6 | 5.0 | 13.6 | compute |
| draft_k2_full_fp8 | 64 | 2 | 2.41 | 20.6 | 23.5 | 5.6 | 17.8 | compute |
| draft_k2_full_fp8 | 256 | 2 | 2.40 | 45.1 | 42.8 | 8.2 | 34.6 | compute |
| eagle3_k2_full_fp8 | 1 | 2 | 1.90 | 5.7 | 5.3 | 4.8 | 0.5 | memory |
| eagle3_k2_full_fp8 | 4 | 2 | 1.91 | 6.0 | 5.6 | 4.8 | 0.8 | memory |
| eagle3_k2_full_fp8 | 16 | 2 | 1.90 | 6.7 | 6.8 | 5.0 | 1.8 | memory |
| eagle3_k2_full_fp8 | 64 | 2 | 1.91 | 10.0 | 11.7 | 5.6 | 6.0 | compute |
| eagle3_k2_full_fp8 | 256 | 2 | 1.91 | 31.9 | 31.0 | 8.2 | 22.7 | compute |
| ngram_gpu_k2_full_fp8 | 1 | 2 | 1.25 | 5.3 | 4.1 | 4.8 | -0.7 | memory |
| ngram_gpu_k2_full_fp8 | 4 | 2 | 1.31 | 5.4 | 4.4 | 4.8 | -0.4 | memory |
| ngram_gpu_k2_full_fp8 | 16 | 2 | 1.30 | 6.0 | 5.6 | 5.0 | 0.6 | memory |
| ngram_gpu_k2_full_fp8 | 64 | 2 | 1.29 | 8.9 | 10.4 | 5.6 | 4.8 | memory |
| ngram_gpu_k2_full_fp8 | 256 | 2 | 1.30 | 28.6 | 29.8 | 8.2 | 21.5 | compute |
| suffix_k8_full_fp8 | 1 | 8 | 1.51 | 7.2 | 2.6 | 4.8 | -2.2 | memory |
| suffix_k8_full_fp8 | 4 | 8 | 1.71 | 7.5 | 3.4 | 4.8 | -1.5 | memory |
| suffix_k8_full_fp8 | 16 | 8 | 1.78 | 8.7 | 6.7 | 5.0 | 1.7 | memory |
| suffix_k8_full_fp8 | 64 | 8 | 2.34 | 16.0 | 19.9 | 5.6 | 14.2 | compute |
| suffix_k8_full_fp8 | 256 | 8 | 3.28 | 65.8 | 72.7 | 8.2 | 64.4 | compute |

Crossover B* from the fit, at each server's mean tau. A card is given as NAME:BW_RATIO:COMPUTE_RATIO relative to the measured one; "never" means SD is already behind at B = 1 and "always" that it stays ahead over the whole range.

| Server | k | tau | measured card |
| --- | ---: | ---: | ---: |
| dflash_k8_full_fp8 | 8 | 3.83 | 97.9 |
| draft_k2_full_fp8 | 2 | 2.39 | never |
| eagle3_k2_full_fp8 | 2 | 1.90 | 198.8 |
| ngram_gpu_k2_full_fp8 | 2 | 1.29 | 47.6 |
| suffix_k8_full_fp8 | 8 | 2.13 | 42.8 |
