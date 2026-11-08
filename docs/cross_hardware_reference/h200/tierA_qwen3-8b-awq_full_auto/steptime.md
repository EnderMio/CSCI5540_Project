Step-time model fitted on 70 cells of ar_full and 13 SD servers. T_step(B, k) = a + b B + c B (k+1) + d_s, RMSE 3.48 ms.

| Term | Fitted | Stands for |
| --- | ---: | --- |
| a | 3.445 ms | weights streamed per step, W / BW |
| b | 0.0339 ms | KV streamed per running request, L s_kv / BW |
| c | 0.0286 ms | verification compute per verified token, F / P |
| d (dflash_k16_full) | 3.228 ms | fixed drafting cost of this server, T_draft |
| d (dflash_k8_full) | 2.570 ms | fixed drafting cost of this server, T_draft |
| d (draft_k2_full) | 12.849 ms | fixed drafting cost of this server, T_draft |
| d (draft_k4_full) | 27.984 ms | fixed drafting cost of this server, T_draft |
| d (draft_k8_full) | 57.710 ms | fixed drafting cost of this server, T_draft |
| d (eagle3_k2_full) | 1.092 ms | fixed drafting cost of this server, T_draft |
| d (eagle3_k4_full) | 1.723 ms | fixed drafting cost of this server, T_draft |
| d (eagle3_k8_full) | 3.072 ms | fixed drafting cost of this server, T_draft |
| d (ngram_gpu_k2_full) | -0.204 ms | fixed drafting cost of this server, T_draft |
| d (ngram_gpu_k4_full) | -0.429 ms | fixed drafting cost of this server, T_draft |
| d (ngram_gpu_k8_full) | -0.796 ms | fixed drafting cost of this server, T_draft |
| d (suffix_k16_full) | -4.515 ms | fixed drafting cost of this server, T_draft |
| d (suffix_k8_full) | 5.907 ms | fixed drafting cost of this server, T_draft |

Measured against fitted step time, and which term the roofline form puts in charge.

| Server | B | k | tau | Measured | Fitted | Memory | Compute | Bound by |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ar_full | 1 | 0 | 1.00 | 4.4 | 3.5 | 3.5 | 0.0 | memory |
| ar_full | 4 | 0 | 1.01 | 4.6 | 3.7 | 3.6 | 0.1 | memory |
| ar_full | 16 | 0 | 1.00 | 5.0 | 4.4 | 4.0 | 0.5 | memory |
| ar_full | 64 | 0 | 1.00 | 7.4 | 7.4 | 5.6 | 1.8 | memory |
| ar_full | 256 | 0 | 1.00 | 17.1 | 19.4 | 12.1 | 7.3 | memory |
| dflash_k16_full | 1 | 16 | 3.16 | 5.8 | 7.2 | 3.5 | 3.7 | compute |
| dflash_k16_full | 4 | 16 | 2.77 | 7.7 | 8.8 | 3.6 | 5.2 | compute |
| dflash_k16_full | 16 | 16 | 1.27 | 15.7 | 15.0 | 4.0 | 11.0 | compute |
| dflash_k16_full | 64 | 16 | 1.00 | 40.0 | 40.0 | 5.6 | 34.3 | compute |
| dflash_k16_full | 256 | 16 | 1.00 | 141.5 | 139.8 | 12.1 | 127.7 | compute |
| dflash_k8_full | 1 | 8 | 2.91 | 5.6 | 6.3 | 3.5 | 2.8 | memory |
| dflash_k8_full | 4 | 8 | 2.56 | 6.7 | 7.2 | 3.6 | 3.6 | compute |
| dflash_k8_full | 16 | 8 | 1.26 | 10.1 | 10.7 | 4.0 | 6.7 | compute |
| dflash_k8_full | 64 | 8 | 1.00 | 24.2 | 24.7 | 5.6 | 19.0 | compute |
| dflash_k8_full | 256 | 8 | 1.00 | 82.8 | 80.6 | 12.1 | 68.5 | compute |
| draft_k2_full | 1 | 2 | 2.38 | 17.5 | 16.4 | 3.5 | 12.9 | compute |
| draft_k2_full | 4 | 2 | 2.42 | 18.0 | 16.8 | 3.6 | 13.2 | compute |
| draft_k2_full | 16 | 2 | 2.42 | 18.0 | 18.2 | 4.0 | 14.2 | compute |
| draft_k2_full | 64 | 2 | 2.41 | 19.8 | 24.0 | 5.6 | 18.3 | compute |
| draft_k2_full | 256 | 2 | 2.41 | 49.1 | 46.9 | 12.1 | 34.8 | compute |
| draft_k4_full | 1 | 4 | 3.22 | 33.5 | 31.6 | 3.5 | 28.1 | compute |
| draft_k4_full | 4 | 4 | 3.22 | 33.9 | 32.1 | 3.6 | 28.6 | compute |
| draft_k4_full | 16 | 4 | 3.31 | 35.0 | 34.3 | 4.0 | 30.3 | compute |
| draft_k4_full | 64 | 4 | 3.29 | 37.0 | 42.7 | 5.6 | 37.1 | compute |
| draft_k4_full | 256 | 4 | 3.29 | 78.1 | 76.7 | 12.1 | 64.6 | compute |
| draft_k8_full | 1 | 8 | 3.83 | 64.0 | 61.4 | 3.5 | 58.0 | compute |
| draft_k8_full | 4 | 8 | 4.01 | 64.7 | 62.3 | 3.6 | 58.7 | compute |
| draft_k8_full | 16 | 8 | 4.13 | 66.0 | 65.8 | 4.0 | 61.8 | compute |
| draft_k8_full | 64 | 8 | 4.19 | 76.3 | 79.8 | 5.6 | 74.2 | compute |
| draft_k8_full | 256 | 8 | 4.18 | 134.0 | 135.7 | 12.1 | 123.6 | compute |
| eagle3_k2_full | 1 | 2 | 1.91 | 4.9 | 4.7 | 3.5 | 1.2 | memory |
| eagle3_k2_full | 4 | 2 | 1.92 | 5.1 | 5.0 | 3.6 | 1.4 | memory |
| eagle3_k2_full | 16 | 2 | 1.93 | 6.7 | 6.5 | 4.0 | 2.5 | memory |
| eagle3_k2_full | 64 | 2 | 1.92 | 11.6 | 12.2 | 5.6 | 6.6 | compute |
| eagle3_k2_full | 256 | 2 | 1.92 | 35.0 | 35.2 | 12.1 | 23.1 | compute |
| eagle3_k4_full | 1 | 4 | 2.15 | 5.5 | 5.3 | 3.5 | 1.9 | memory |
| eagle3_k4_full | 4 | 4 | 2.17 | 5.6 | 5.9 | 3.6 | 2.3 | memory |
| eagle3_k4_full | 16 | 4 | 2.18 | 8.0 | 8.0 | 4.0 | 4.0 | compute |
| eagle3_k4_full | 64 | 4 | 2.16 | 16.6 | 16.5 | 5.6 | 10.9 | compute |
| eagle3_k4_full | 256 | 4 | 2.17 | 50.5 | 50.4 | 12.1 | 38.3 | compute |
| eagle3_k8_full | 1 | 8 | 2.23 | 6.3 | 6.8 | 3.5 | 3.3 | memory |
| eagle3_k8_full | 4 | 8 | 2.24 | 7.7 | 7.7 | 3.6 | 4.1 | compute |
| eagle3_k8_full | 16 | 8 | 2.27 | 11.2 | 11.2 | 4.0 | 7.2 | compute |
| eagle3_k8_full | 64 | 8 | 2.24 | 24.5 | 25.2 | 5.6 | 19.5 | compute |
| eagle3_k8_full | 256 | 8 | 2.24 | 82.2 | 81.1 | 12.1 | 69.0 | compute |
| ngram_gpu_k2_full | 1 | 2 | 1.28 | 4.5 | 3.4 | 3.5 | -0.1 | memory |
| ngram_gpu_k2_full | 4 | 2 | 1.32 | 4.6 | 3.7 | 3.6 | 0.1 | memory |
| ngram_gpu_k2_full | 16 | 2 | 1.32 | 6.0 | 5.2 | 4.0 | 1.2 | memory |
| ngram_gpu_k2_full | 64 | 2 | 1.31 | 10.5 | 10.9 | 5.6 | 5.3 | memory |
| ngram_gpu_k2_full | 256 | 2 | 1.31 | 31.4 | 33.9 | 12.1 | 21.8 | compute |
| ngram_gpu_k4_full | 1 | 4 | 1.36 | 4.6 | 3.2 | 3.5 | -0.3 | memory |
| ngram_gpu_k4_full | 4 | 4 | 1.41 | 4.6 | 3.7 | 3.6 | 0.1 | memory |
| ngram_gpu_k4_full | 16 | 4 | 1.40 | 6.8 | 5.8 | 4.0 | 1.9 | memory |
| ngram_gpu_k4_full | 64 | 4 | 1.38 | 14.7 | 14.3 | 5.6 | 8.7 | compute |
| ngram_gpu_k4_full | 256 | 4 | 1.39 | 44.8 | 48.3 | 12.1 | 36.2 | compute |
| ngram_gpu_k8_full | 1 | 8 | 1.45 | 4.5 | 2.9 | 3.5 | -0.5 | memory |
| ngram_gpu_k8_full | 4 | 8 | 1.46 | 5.6 | 3.8 | 3.6 | 0.2 | memory |
| ngram_gpu_k8_full | 16 | 8 | 1.45 | 8.9 | 7.3 | 4.0 | 3.3 | memory |
| ngram_gpu_k8_full | 64 | 8 | 1.43 | 21.2 | 21.3 | 5.6 | 15.7 | compute |
| ngram_gpu_k8_full | 256 | 8 | 1.44 | 72.4 | 77.2 | 12.1 | 65.1 | compute |
| suffix_k16_full | 1 | 16 | 1.57 | 6.4 | -0.6 | 3.5 | -4.0 | memory |
| suffix_k16_full | 4 | 16 | 1.69 | 6.8 | 1.0 | 3.6 | -2.6 | memory |
| suffix_k16_full | 16 | 16 | 1.79 | 9.4 | 7.3 | 4.0 | 3.3 | memory |
| suffix_k16_full | 64 | 16 | 3.95 | 21.9 | 32.2 | 5.6 | 26.6 | compute |
| suffix_k16_full | 256 | 16 | 9.50 | 127.5 | 132.1 | 12.1 | 119.9 | compute |
| suffix_k8_full | 1 | 8 | 1.56 | 6.7 | 9.6 | 3.5 | 6.2 | compute |
| suffix_k8_full | 4 | 8 | 1.71 | 6.9 | 10.5 | 3.6 | 6.9 | compute |
| suffix_k8_full | 16 | 8 | 1.76 | 9.1 | 14.0 | 4.0 | 10.0 | compute |
| suffix_k8_full | 64 | 8 | 3.58 | 20.5 | 28.0 | 5.6 | 22.4 | compute |
| suffix_k8_full | 256 | 8 | 7.23 | 102.8 | 83.9 | 12.1 | 71.8 | compute |

Crossover B* from the fit, at each server's mean tau. A card is given as NAME:BW_RATIO:COMPUTE_RATIO relative to the measured one; "never" means SD is already behind at B = 1 and "always" that it stays ahead over the whole range.

| Server | k | tau | measured card |
| --- | ---: | ---: | ---: |
| dflash_k16_full | 16 | 1.84 | never |
| dflash_k8_full | 8 | 1.75 | never |
| draft_k2_full | 2 | 2.41 | never |
| draft_k4_full | 4 | 3.26 | never |
| draft_k8_full | 8 | 4.07 | never |
| eagle3_k2_full | 2 | 1.92 | always |
| eagle3_k4_full | 4 | 2.17 | 55.1 |
| eagle3_k8_full | 8 | 2.24 | 8.0 |
| ngram_gpu_k2_full | 2 | 1.31 | 33.3 |
| ngram_gpu_k4_full | 4 | 1.39 | 19.6 |
| ngram_gpu_k8_full | 8 | 1.44 | 11.6 |
| suffix_k16_full | 16 | 3.70 | 47.8 |
| suffix_k8_full | 8 | 3.17 | 16.6 |
