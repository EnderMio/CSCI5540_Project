Step-time model fitted on 25 cells of ar_full_fp8 and 4 SD servers. T_step(B, k) = a + b B + c B (k+1) + d_s, RMSE 7.57 ms.

| Term | Fitted | Stands for |
| --- | ---: | --- |
| a | 10.179 ms | weights streamed per step, W / BW |
| b | 0.1948 ms | KV streamed per running request, L s_kv / BW |
| c | 0.0424 ms | verification compute per verified token, F / P |
| d (draft_k2_full_fp8) | 15.329 ms | fixed drafting cost of this server, T_draft |
| d (eagle3_k2_full_fp8) | 9.887 ms | fixed drafting cost of this server, T_draft |
| d (ngram_gpu_k2_full_fp8) | 6.559 ms | fixed drafting cost of this server, T_draft |
| d (suffix_k8_full_fp8) | 3.212 ms | fixed drafting cost of this server, T_draft |

Measured against fitted step time, and which term the roofline form puts in charge.

| Server | B | k | tau | Measured | Fitted | Memory | Compute | Bound by |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ar_full_fp8 | 1 | 0 | 1.00 | 19.1 | 10.4 | 10.4 | 0.0 | memory |
| ar_full_fp8 | 4 | 0 | 1.00 | 19.4 | 11.1 | 11.0 | 0.2 | memory |
| ar_full_fp8 | 16 | 0 | 1.00 | 19.9 | 14.0 | 13.3 | 0.7 | memory |
| ar_full_fp8 | 64 | 0 | 1.00 | 23.1 | 25.4 | 22.6 | 2.7 | memory |
| ar_full_fp8 | 256 | 0 | 1.00 | 50.3 | 70.9 | 60.1 | 10.9 | memory |
| draft_k2_full_fp8 | 1 | 2 | 2.34 | 22.2 | 25.8 | 10.4 | 15.5 | compute |
| draft_k2_full_fp8 | 4 | 2 | 2.36 | 22.8 | 26.8 | 11.0 | 15.8 | compute |
| draft_k2_full_fp8 | 16 | 2 | 2.36 | 25.4 | 30.7 | 13.3 | 17.4 | compute |
| draft_k2_full_fp8 | 64 | 2 | 2.36 | 40.1 | 46.1 | 22.6 | 23.5 | compute |
| draft_k2_full_fp8 | 256 | 2 | 2.37 | 126.9 | 108.0 | 60.1 | 47.9 | memory |
| eagle3_k2_full_fp8 | 1 | 2 | 1.97 | 19.8 | 20.4 | 10.4 | 10.0 | memory |
| eagle3_k2_full_fp8 | 4 | 2 | 1.97 | 20.1 | 21.4 | 11.0 | 10.4 | memory |
| eagle3_k2_full_fp8 | 16 | 2 | 1.99 | 21.8 | 25.2 | 13.3 | 11.9 | memory |
| eagle3_k2_full_fp8 | 64 | 2 | 1.99 | 35.6 | 40.7 | 22.6 | 18.0 | memory |
| eagle3_k2_full_fp8 | 256 | 2 | 2.00 | 112.8 | 102.5 | 60.1 | 42.5 | memory |
| ngram_gpu_k2_full_fp8 | 1 | 2 | 1.22 | 18.9 | 17.1 | 10.4 | 6.7 | memory |
| ngram_gpu_k2_full_fp8 | 4 | 2 | 1.24 | 19.2 | 18.0 | 11.0 | 7.1 | memory |
| ngram_gpu_k2_full_fp8 | 16 | 2 | 1.27 | 20.7 | 21.9 | 13.3 | 8.6 | memory |
| ngram_gpu_k2_full_fp8 | 64 | 2 | 1.29 | 32.7 | 37.4 | 22.6 | 14.7 | memory |
| ngram_gpu_k2_full_fp8 | 256 | 2 | 1.30 | 102.0 | 99.2 | 60.1 | 39.1 | memory |
| suffix_k8_full_fp8 | 1 | 8 | 1.41 | 20.9 | 14.0 | 10.4 | 3.6 | memory |
| suffix_k8_full_fp8 | 4 | 8 | 1.57 | 21.3 | 15.7 | 11.0 | 4.7 | memory |
| suffix_k8_full_fp8 | 16 | 8 | 1.66 | 24.1 | 22.6 | 13.3 | 9.3 | memory |
| suffix_k8_full_fp8 | 64 | 8 | 1.83 | 41.0 | 50.3 | 22.6 | 27.6 | compute |
| suffix_k8_full_fp8 | 256 | 8 | 2.38 | 156.2 | 161.0 | 60.1 | 100.9 | compute |

Crossover B* from the fit, at each server's mean tau. A card is given as NAME:BW_RATIO:COMPUTE_RATIO relative to the measured one; "never" means SD is already behind at B = 1 and "always" that it stays ahead over the whole range.

| Server | k | tau | measured card |
| --- | ---: | ---: | ---: |
| draft_k2_full_fp8 | 2 | 2.36 | never |
| eagle3_k2_full_fp8 | 2 | 1.98 | always |
| ngram_gpu_k2_full_fp8 | 2 | 1.26 | never |
| suffix_k8_full_fp8 | 8 | 1.77 | 29.5 |
