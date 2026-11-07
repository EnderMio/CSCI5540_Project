Step-time model fitted on 70 cells of ar_full and 13 SD servers. T_step(B, k) = a + b B + c B (k+1) + d_s, RMSE 3.48 ms.

| Term | Fitted | Stands for |
| --- | ---: | --- |
| a | 4.751 ms | weights streamed per step, W / BW |
| b | 0.0162 ms | KV streamed per running request, L s_kv / BW |
| c | 0.0294 ms | verification compute per verified token, F / P |
| d (dflash_k16_full) | 1.676 ms | fixed drafting cost of this server, T_draft |
| d (dflash_k8_full) | 2.300 ms | fixed drafting cost of this server, T_draft |
| d (draft_k2_full) | 12.146 ms | fixed drafting cost of this server, T_draft |
| d (draft_k4_full) | 26.122 ms | fixed drafting cost of this server, T_draft |
| d (draft_k8_full) | 55.789 ms | fixed drafting cost of this server, T_draft |
| d (eagle3_k2_full) | 0.380 ms | fixed drafting cost of this server, T_draft |
| d (eagle3_k4_full) | 0.464 ms | fixed drafting cost of this server, T_draft |
| d (eagle3_k8_full) | 0.162 ms | fixed drafting cost of this server, T_draft |
| d (ngram_gpu_k2_full) | -0.890 ms | fixed drafting cost of this server, T_draft |
| d (ngram_gpu_k4_full) | -1.705 ms | fixed drafting cost of this server, T_draft |
| d (ngram_gpu_k8_full) | -3.551 ms | fixed drafting cost of this server, T_draft |
| d (suffix_k16_full) | -5.362 ms | fixed drafting cost of this server, T_draft |
| d (suffix_k8_full) | 2.841 ms | fixed drafting cost of this server, T_draft |

Measured against fitted step time, and which term the roofline form puts in charge.

| Server | B | k | tau | Measured | Fitted | Memory | Compute | Bound by |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ar_full | 1 | 0 | 1.00 | 5.2 | 4.8 | 4.8 | 0.0 | memory |
| ar_full | 4 | 0 | 1.00 | 5.3 | 4.9 | 4.8 | 0.1 | memory |
| ar_full | 16 | 0 | 1.00 | 5.6 | 5.5 | 5.0 | 0.5 | memory |
| ar_full | 64 | 0 | 1.00 | 7.0 | 7.7 | 5.8 | 1.9 | memory |
| ar_full | 256 | 0 | 1.00 | 16.2 | 16.4 | 8.9 | 7.5 | memory |
| dflash_k16_full | 1 | 16 | 4.17 | 6.3 | 6.9 | 4.8 | 2.2 | memory |
| dflash_k16_full | 4 | 16 | 4.27 | 6.9 | 8.5 | 4.8 | 3.7 | memory |
| dflash_k16_full | 16 | 16 | 4.27 | 12.3 | 14.7 | 5.0 | 9.7 | compute |
| dflash_k16_full | 64 | 16 | 4.23 | 39.3 | 39.5 | 5.8 | 33.7 | compute |
| dflash_k16_full | 256 | 16 | 4.25 | 143.4 | 138.6 | 8.9 | 129.7 | compute |
| dflash_k8_full | 1 | 8 | 3.80 | 6.2 | 7.3 | 4.8 | 2.6 | memory |
| dflash_k8_full | 4 | 8 | 3.90 | 6.5 | 8.2 | 4.8 | 3.4 | memory |
| dflash_k8_full | 16 | 8 | 3.87 | 8.5 | 11.5 | 5.0 | 6.5 | compute |
| dflash_k8_full | 64 | 8 | 3.86 | 23.4 | 25.0 | 5.8 | 19.2 | compute |
| dflash_k8_full | 256 | 8 | 3.87 | 86.4 | 79.0 | 8.9 | 70.1 | compute |
| draft_k2_full | 1 | 2 | 2.37 | 17.5 | 17.0 | 4.8 | 12.2 | compute |
| draft_k2_full | 4 | 2 | 2.41 | 17.8 | 17.3 | 4.8 | 12.5 | compute |
| draft_k2_full | 16 | 2 | 2.42 | 18.3 | 18.6 | 5.0 | 13.6 | compute |
| draft_k2_full | 64 | 2 | 2.41 | 20.1 | 23.6 | 5.8 | 17.8 | compute |
| draft_k2_full | 256 | 2 | 2.42 | 46.4 | 43.7 | 8.9 | 34.7 | compute |
| draft_k4_full | 1 | 4 | 3.16 | 32.1 | 31.0 | 4.8 | 26.3 | compute |
| draft_k4_full | 4 | 4 | 3.23 | 32.5 | 31.5 | 4.8 | 26.7 | compute |
| draft_k4_full | 16 | 4 | 3.29 | 33.8 | 33.5 | 5.0 | 28.5 | compute |
| draft_k4_full | 64 | 4 | 3.28 | 37.5 | 41.3 | 5.8 | 35.5 | compute |
| draft_k4_full | 256 | 4 | 3.29 | 74.1 | 72.7 | 8.9 | 63.8 | compute |
| draft_k8_full | 1 | 8 | 4.06 | 64.1 | 60.8 | 4.8 | 56.1 | compute |
| draft_k8_full | 4 | 8 | 4.01 | 64.4 | 61.7 | 4.8 | 56.8 | compute |
| draft_k8_full | 16 | 8 | 4.06 | 66.1 | 65.0 | 5.0 | 60.0 | compute |
| draft_k8_full | 64 | 8 | 4.14 | 78.3 | 78.5 | 5.8 | 72.7 | compute |
| draft_k8_full | 256 | 8 | 4.17 | 125.6 | 132.5 | 8.9 | 123.6 | compute |
| eagle3_k2_full | 1 | 2 | 1.90 | 5.8 | 5.2 | 4.8 | 0.5 | memory |
| eagle3_k2_full | 4 | 2 | 1.91 | 5.9 | 5.5 | 4.8 | 0.7 | memory |
| eagle3_k2_full | 16 | 2 | 1.91 | 6.6 | 6.8 | 5.0 | 1.8 | memory |
| eagle3_k2_full | 64 | 2 | 1.91 | 10.2 | 11.8 | 5.8 | 6.0 | compute |
| eagle3_k2_full | 256 | 2 | 1.91 | 32.9 | 31.9 | 8.9 | 23.0 | compute |
| eagle3_k4_full | 1 | 4 | 2.11 | 6.2 | 5.4 | 4.8 | 0.6 | memory |
| eagle3_k4_full | 4 | 4 | 2.15 | 6.4 | 5.9 | 4.8 | 1.1 | memory |
| eagle3_k4_full | 16 | 4 | 2.15 | 7.2 | 7.8 | 5.0 | 2.8 | memory |
| eagle3_k4_full | 64 | 4 | 2.15 | 14.0 | 15.7 | 5.8 | 9.9 | compute |
| eagle3_k4_full | 256 | 4 | 2.15 | 47.9 | 47.0 | 8.9 | 38.1 | compute |
| eagle3_k8_full | 1 | 8 | 2.13 | 7.2 | 5.2 | 4.8 | 0.4 | memory |
| eagle3_k8_full | 4 | 8 | 2.22 | 7.4 | 6.0 | 4.8 | 1.2 | memory |
| eagle3_k8_full | 16 | 8 | 2.21 | 9.0 | 9.4 | 5.0 | 4.4 | memory |
| eagle3_k8_full | 64 | 8 | 2.21 | 21.4 | 22.9 | 5.8 | 17.1 | compute |
| eagle3_k8_full | 256 | 8 | 2.21 | 75.4 | 76.9 | 8.9 | 68.0 | compute |
| ngram_gpu_k2_full | 1 | 2 | 1.27 | 5.2 | 4.0 | 4.8 | -0.8 | memory |
| ngram_gpu_k2_full | 4 | 2 | 1.30 | 5.3 | 4.3 | 4.8 | -0.5 | memory |
| ngram_gpu_k2_full | 16 | 2 | 1.30 | 5.9 | 5.5 | 5.0 | 0.5 | memory |
| ngram_gpu_k2_full | 64 | 2 | 1.30 | 9.1 | 10.5 | 5.8 | 4.8 | memory |
| ngram_gpu_k2_full | 256 | 2 | 1.30 | 29.3 | 30.6 | 8.9 | 21.7 | compute |
| ngram_gpu_k4_full | 1 | 4 | 1.32 | 5.2 | 3.2 | 4.8 | -1.6 | memory |
| ngram_gpu_k4_full | 4 | 4 | 1.37 | 5.4 | 3.7 | 4.8 | -1.1 | memory |
| ngram_gpu_k4_full | 16 | 4 | 1.37 | 6.0 | 5.7 | 5.0 | 0.6 | memory |
| ngram_gpu_k4_full | 64 | 4 | 1.37 | 12.0 | 13.5 | 5.8 | 7.7 | compute |
| ngram_gpu_k4_full | 256 | 4 | 1.37 | 42.3 | 44.9 | 8.9 | 36.0 | compute |
| ngram_gpu_k8_full | 1 | 8 | 1.36 | 5.3 | 1.5 | 4.8 | -3.3 | memory |
| ngram_gpu_k8_full | 4 | 8 | 1.42 | 5.5 | 2.3 | 4.8 | -2.5 | memory |
| ngram_gpu_k8_full | 16 | 8 | 1.43 | 6.8 | 5.7 | 5.0 | 0.7 | memory |
| ngram_gpu_k8_full | 64 | 8 | 1.41 | 18.2 | 19.2 | 5.8 | 13.4 | compute |
| ngram_gpu_k8_full | 256 | 8 | 1.42 | 66.1 | 73.1 | 8.9 | 64.2 | compute |
| suffix_k16_full | 1 | 16 | 1.52 | 7.3 | -0.1 | 4.8 | -4.9 | memory |
| suffix_k16_full | 4 | 16 | 1.70 | 7.6 | 1.5 | 4.8 | -3.4 | memory |
| suffix_k16_full | 16 | 16 | 1.81 | 9.0 | 7.7 | 5.0 | 2.6 | memory |
| suffix_k16_full | 64 | 16 | 3.72 | 19.8 | 32.4 | 5.8 | 26.7 | compute |
| suffix_k16_full | 256 | 16 | 10.74 | 129.3 | 131.6 | 8.9 | 122.7 | compute |
| suffix_k8_full | 1 | 8 | 1.49 | 7.3 | 7.9 | 4.8 | 3.1 | memory |
| suffix_k8_full | 4 | 8 | 1.67 | 7.6 | 8.7 | 4.8 | 3.9 | memory |
| suffix_k8_full | 16 | 8 | 1.77 | 8.8 | 12.1 | 5.0 | 7.1 | compute |
| suffix_k8_full | 64 | 8 | 2.92 | 17.2 | 25.6 | 5.8 | 19.8 | compute |
| suffix_k8_full | 256 | 8 | 6.80 | 92.9 | 79.5 | 8.9 | 70.6 | compute |

Crossover B* from the fit, at each server's mean tau. A card is given as NAME:BW_RATIO:COMPUTE_RATIO relative to the measured one; "never" means SD is already behind at B = 1 and "always" that it stays ahead over the whole range.

| Server | k | tau | measured card |
| --- | ---: | ---: | ---: |
| dflash_k16_full | 16 | 4.24 | 42.4 |
| dflash_k8_full | 8 | 3.86 | 107.6 |
| draft_k2_full | 2 | 2.40 | never |
| draft_k4_full | 4 | 3.25 | never |
| draft_k8_full | 8 | 4.09 | never |
| eagle3_k2_full | 2 | 1.91 | 226.9 |
| eagle3_k4_full | 4 | 2.14 | 75.5 |
| eagle3_k8_full | 8 | 2.20 | 30.5 |
| ngram_gpu_k2_full | 2 | 1.29 | 50.2 |
| ngram_gpu_k4_full | 4 | 1.36 | 33.9 |
| ngram_gpu_k8_full | 8 | 1.41 | 25.3 |
| suffix_k16_full | 16 | 3.90 | 56.5 |
| suffix_k8_full | 8 | 2.93 | 43.0 |
