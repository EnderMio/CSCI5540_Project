Step-time model fitted on 25 cells of ar_full_fp8 and 4 SD servers. T_step(B, k) = a + b B + c B (k+1) + d_s, RMSE 1.57 ms.

| Term | Fitted | Stands for |
| --- | ---: | --- |
| a | 2.977 ms | weights streamed per step, W / BW |
| b | 0.0234 ms | KV streamed per running request, L s_kv / BW |
| c | 0.0286 ms | verification compute per verified token, F / P |
| d (draft_k2_full_fp8) | 21.058 ms | fixed drafting cost of this server, T_draft |
| d (eagle3_k2_full_fp8) | 2.407 ms | fixed drafting cost of this server, T_draft |
| d (ngram_gpu_k2_full_fp8) | 1.161 ms | fixed drafting cost of this server, T_draft |
| d (suffix_k8_full_fp8) | 2.136 ms | fixed drafting cost of this server, T_draft |

Measured against fitted step time, and which term the roofline form puts in charge.

| Server | B | k | tau | Measured | Fitted | Memory | Compute | Bound by |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ar_full_fp8 | 1 | 0 | 1.00 | 4.2 | 3.0 | 3.0 | 0.0 | memory |
| ar_full_fp8 | 4 | 0 | 1.00 | 4.4 | 3.2 | 3.1 | 0.1 | memory |
| ar_full_fp8 | 16 | 0 | 1.00 | 4.7 | 3.8 | 3.4 | 0.5 | memory |
| ar_full_fp8 | 64 | 0 | 1.00 | 6.6 | 6.3 | 4.5 | 1.8 | memory |
| ar_full_fp8 | 256 | 0 | 1.00 | 12.7 | 16.3 | 9.0 | 7.3 | memory |
| draft_k2_full_fp8 | 1 | 2 | 2.37 | 22.4 | 24.1 | 3.0 | 21.1 | compute |
| draft_k2_full_fp8 | 4 | 2 | 2.39 | 22.6 | 24.5 | 3.1 | 21.4 | compute |
| draft_k2_full_fp8 | 16 | 2 | 2.41 | 24.3 | 25.8 | 3.4 | 22.4 | compute |
| draft_k2_full_fp8 | 64 | 2 | 2.41 | 31.0 | 31.0 | 4.5 | 26.5 | compute |
| draft_k2_full_fp8 | 256 | 2 | 2.41 | 57.1 | 52.0 | 9.0 | 43.0 | compute |
| eagle3_k2_full_fp8 | 1 | 2 | 1.92 | 5.5 | 5.5 | 3.0 | 2.5 | memory |
| eagle3_k2_full_fp8 | 4 | 2 | 1.92 | 5.5 | 5.8 | 3.1 | 2.7 | memory |
| eagle3_k2_full_fp8 | 16 | 2 | 1.92 | 7.0 | 7.1 | 3.4 | 3.8 | compute |
| eagle3_k2_full_fp8 | 64 | 2 | 1.92 | 12.1 | 12.4 | 4.5 | 7.9 | compute |
| eagle3_k2_full_fp8 | 256 | 2 | 1.92 | 34.1 | 33.3 | 9.0 | 24.3 | compute |
| ngram_gpu_k2_full_fp8 | 1 | 2 | 1.30 | 4.9 | 4.2 | 3.0 | 1.2 | memory |
| ngram_gpu_k2_full_fp8 | 4 | 2 | 1.32 | 4.9 | 4.6 | 3.1 | 1.5 | memory |
| ngram_gpu_k2_full_fp8 | 16 | 2 | 1.32 | 6.3 | 5.9 | 3.4 | 2.5 | memory |
| ngram_gpu_k2_full_fp8 | 64 | 2 | 1.31 | 10.9 | 11.1 | 4.5 | 6.6 | compute |
| ngram_gpu_k2_full_fp8 | 256 | 2 | 1.31 | 31.0 | 32.1 | 9.0 | 23.1 | compute |
| suffix_k8_full_fp8 | 1 | 8 | 1.56 | 6.6 | 5.4 | 3.0 | 2.4 | memory |
| suffix_k8_full_fp8 | 4 | 8 | 1.71 | 7.4 | 6.2 | 3.1 | 3.2 | compute |
| suffix_k8_full_fp8 | 16 | 8 | 1.84 | 10.0 | 9.6 | 3.4 | 6.2 | compute |
| suffix_k8_full_fp8 | 64 | 8 | 2.19 | 20.9 | 23.1 | 4.5 | 18.6 | compute |
| suffix_k8_full_fp8 | 256 | 8 | 3.15 | 76.3 | 76.9 | 9.0 | 68.0 | compute |

Crossover B* from the fit, at each server's mean tau. A card is given as NAME:BW_RATIO:COMPUTE_RATIO relative to the measured one; "never" means SD is already behind at B = 1 and "always" that it stays ahead over the whole range.

| Server | k | tau | measured card |
| --- | ---: | ---: | ---: |
| draft_k2_full_fp8 | 2 | 2.40 | never |
| eagle3_k2_full_fp8 | 2 | 1.92 | 36.7 |
| ngram_gpu_k2_full_fp8 | 2 | 1.31 | never |
| suffix_k8_full_fp8 | 8 | 2.09 | 6.5 |
