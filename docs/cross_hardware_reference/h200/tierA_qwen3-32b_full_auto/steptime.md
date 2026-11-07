Step-time model fitted on 60 cells of ar_full and 11 SD servers. T_step(B, k) = a + b B + c B (k+1) + d_s, RMSE 20.88 ms.

| Term | Fitted | Stands for |
| --- | ---: | --- |
| a | -0.073 ms | weights streamed per step, W / BW |
| b | 0.3474 ms | KV streamed per running request, L s_kv / BW |
| c | 0.0384 ms | verification compute per verified token, F / P |
| d (draft_k2_full) | 16.049 ms | fixed drafting cost of this server, T_draft |
| d (draft_k4_full) | 34.832 ms | fixed drafting cost of this server, T_draft |
| d (draft_k8_full) | 80.236 ms | fixed drafting cost of this server, T_draft |
| d (eagle3_k2_full) | 10.391 ms | fixed drafting cost of this server, T_draft |
| d (eagle3_k4_full) | 19.655 ms | fixed drafting cost of this server, T_draft |
| d (eagle3_k8_full) | 37.552 ms | fixed drafting cost of this server, T_draft |
| d (ngram_gpu_k2_full) | 7.007 ms | fixed drafting cost of this server, T_draft |
| d (ngram_gpu_k4_full) | 15.051 ms | fixed drafting cost of this server, T_draft |
| d (ngram_gpu_k8_full) | 30.018 ms | fixed drafting cost of this server, T_draft |
| d (suffix_k16_full) | -11.079 ms | fixed drafting cost of this server, T_draft |
| d (suffix_k8_full) | 7.949 ms | fixed drafting cost of this server, T_draft |

Measured against fitted step time, and which term the roofline form puts in charge.

| Server | B | k | tau | Measured | Fitted | Memory | Compute | Bound by |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ar_full | 1 | 0 | 1.00 | 18.8 | 0.3 | 0.3 | 0.0 | memory |
| ar_full | 4 | 0 | 1.00 | 19.0 | 1.5 | 1.3 | 0.2 | memory |
| ar_full | 16 | 0 | 1.00 | 19.6 | 6.1 | 5.5 | 0.6 | memory |
| ar_full | 64 | 0 | 1.00 | 23.2 | 24.6 | 22.2 | 2.5 | memory |
| ar_full | 256 | 0 | 1.00 | 50.6 | 98.7 | 88.9 | 9.8 | memory |
| draft_k2_full | 1 | 2 | 2.34 | 22.7 | 16.4 | 0.3 | 16.2 | compute |
| draft_k2_full | 4 | 2 | 2.37 | 22.6 | 17.8 | 1.3 | 16.5 | compute |
| draft_k2_full | 16 | 2 | 2.38 | 24.9 | 23.4 | 5.5 | 17.9 | compute |
| draft_k2_full | 64 | 2 | 2.37 | 40.3 | 45.6 | 22.2 | 23.4 | compute |
| draft_k2_full | 256 | 2 | 2.38 | 127.2 | 134.4 | 88.9 | 45.5 | memory |
| draft_k4_full | 1 | 4 | 3.08 | 33.9 | 35.3 | 0.3 | 35.0 | compute |
| draft_k4_full | 4 | 4 | 3.18 | 33.6 | 36.9 | 1.3 | 35.6 | compute |
| draft_k4_full | 16 | 4 | 3.18 | 35.8 | 43.4 | 5.5 | 37.9 | compute |
| draft_k4_full | 64 | 4 | 3.19 | 59.1 | 69.3 | 22.2 | 47.1 | compute |
| draft_k4_full | 256 | 4 | 3.22 | 195.2 | 172.8 | 88.9 | 83.9 | memory |
| draft_k8_full | 1 | 8 | 3.75 | 64.4 | 80.9 | 0.3 | 80.6 | compute |
| draft_k8_full | 4 | 8 | 3.90 | 67.3 | 82.9 | 1.3 | 81.6 | compute |
| draft_k8_full | 16 | 8 | 3.89 | 67.6 | 91.2 | 5.5 | 85.8 | compute |
| draft_k8_full | 64 | 8 | 3.99 | 113.2 | 124.5 | 22.2 | 102.3 | compute |
| draft_k8_full | 256 | 8 | 4.12 | 324.6 | 257.5 | 88.9 | 168.6 | compute |
| eagle3_k2_full | 1 | 2 | 1.94 | 19.9 | 10.8 | 0.3 | 10.5 | compute |
| eagle3_k2_full | 4 | 2 | 1.99 | 19.7 | 12.2 | 1.3 | 10.9 | compute |
| eagle3_k2_full | 16 | 2 | 1.98 | 21.6 | 17.7 | 5.5 | 12.2 | compute |
| eagle3_k2_full | 64 | 2 | 1.99 | 35.5 | 39.9 | 22.2 | 17.8 | memory |
| eagle3_k2_full | 256 | 2 | 2.00 | 112.7 | 128.7 | 88.9 | 39.9 | memory |
| eagle3_k4_full | 1 | 4 | 2.17 | 20.1 | 20.1 | 0.3 | 19.8 | compute |
| eagle3_k4_full | 4 | 4 | 2.28 | 20.6 | 21.7 | 1.3 | 20.4 | compute |
| eagle3_k4_full | 16 | 4 | 2.23 | 24.5 | 28.2 | 5.5 | 22.7 | compute |
| eagle3_k4_full | 64 | 4 | 2.26 | 49.4 | 54.1 | 22.2 | 31.9 | compute |
| eagle3_k4_full | 256 | 4 | 2.29 | 167.2 | 157.6 | 88.9 | 68.8 | memory |
| eagle3_k8_full | 1 | 8 | 2.26 | 21.9 | 38.2 | 0.3 | 37.9 | compute |
| eagle3_k8_full | 4 | 8 | 2.33 | 23.0 | 40.2 | 1.3 | 38.9 | compute |
| eagle3_k8_full | 16 | 8 | 2.32 | 28.8 | 48.6 | 5.5 | 43.1 | compute |
| eagle3_k8_full | 64 | 8 | 2.33 | 76.7 | 81.8 | 22.2 | 59.6 | compute |
| eagle3_k8_full | 256 | 8 | 2.38 | 273.2 | 214.8 | 88.9 | 125.9 | compute |
| ngram_gpu_k2_full | 1 | 2 | 1.25 | 19.0 | 7.4 | 0.3 | 7.1 | compute |
| ngram_gpu_k2_full | 4 | 2 | 1.27 | 18.8 | 8.8 | 1.3 | 7.5 | compute |
| ngram_gpu_k2_full | 16 | 2 | 1.29 | 20.4 | 14.3 | 5.5 | 8.8 | compute |
| ngram_gpu_k2_full | 64 | 2 | 1.28 | 32.8 | 36.5 | 22.2 | 14.4 | memory |
| ngram_gpu_k2_full | 256 | 2 | 1.30 | 101.4 | 125.3 | 88.9 | 36.5 | memory |
| ngram_gpu_k4_full | 1 | 4 | 1.27 | 18.9 | 15.5 | 0.3 | 15.2 | compute |
| ngram_gpu_k4_full | 4 | 4 | 1.32 | 19.1 | 17.1 | 1.3 | 15.8 | compute |
| ngram_gpu_k4_full | 16 | 4 | 1.35 | 22.3 | 23.6 | 5.5 | 18.1 | compute |
| ngram_gpu_k4_full | 64 | 4 | 1.35 | 45.0 | 49.5 | 22.2 | 27.3 | compute |
| ngram_gpu_k4_full | 256 | 4 | 1.37 | 153.4 | 153.0 | 88.9 | 64.2 | memory |
| ngram_gpu_k8_full | 1 | 8 | 1.27 | 18.6 | 30.6 | 0.3 | 30.4 | compute |
| ngram_gpu_k8_full | 4 | 8 | 1.38 | 19.6 | 32.7 | 1.3 | 31.4 | compute |
| ngram_gpu_k8_full | 16 | 8 | 1.38 | 25.0 | 41.0 | 5.5 | 35.5 | compute |
| ngram_gpu_k8_full | 64 | 8 | 1.38 | 70.2 | 74.3 | 22.2 | 52.1 | compute |
| ngram_gpu_k8_full | 256 | 8 | 1.42 | 252.5 | 207.3 | 88.9 | 118.4 | compute |
| suffix_k16_full | 1 | 16 | 1.46 | 21.3 | -10.2 | 0.3 | -10.4 | memory |
| suffix_k16_full | 4 | 16 | 1.64 | 21.9 | -7.2 | 1.3 | -8.5 | memory |
| suffix_k16_full | 16 | 16 | 1.66 | 25.3 | 4.8 | 5.5 | -0.6 | memory |
| suffix_k16_full | 64 | 16 | 1.88 | 42.0 | 52.8 | 22.2 | 30.7 | compute |
| suffix_k16_full | 256 | 16 | 2.90 | 174.6 | 244.7 | 88.9 | 155.9 | compute |
| suffix_k8_full | 1 | 8 | 1.44 | 20.9 | 8.6 | 0.3 | 8.3 | compute |
| suffix_k8_full | 4 | 8 | 1.62 | 21.5 | 10.6 | 1.3 | 9.3 | compute |
| suffix_k8_full | 16 | 8 | 1.67 | 24.5 | 19.0 | 5.5 | 13.5 | compute |
| suffix_k8_full | 64 | 8 | 1.86 | 41.4 | 52.2 | 22.2 | 30.0 | compute |
| suffix_k8_full | 256 | 8 | 2.80 | 167.3 | 185.2 | 88.9 | 96.3 | compute |

Crossover B* from the fit, at each server's mean tau. A card is given as NAME:BW_RATIO:COMPUTE_RATIO relative to the measured one; "never" means SD is already behind at B = 1 and "always" that it stays ahead over the whole range.

| Server | k | tau | measured card |
| --- | ---: | ---: | ---: |
| draft_k2_full | 2 | 2.37 | never |
| draft_k4_full | 4 | 3.17 | never |
| draft_k8_full | 8 | 3.93 | never |
| eagle3_k2_full | 2 | 1.98 | never |
| eagle3_k4_full | 4 | 2.25 | never |
| eagle3_k8_full | 8 | 2.33 | never |
| ngram_gpu_k2_full | 2 | 1.28 | never |
| ngram_gpu_k4_full | 4 | 1.33 | never |
| ngram_gpu_k8_full | 8 | 1.37 | never |
| suffix_k16_full | 16 | 1.91 | 41.8 |
| suffix_k8_full | 8 | 1.88 | never |
