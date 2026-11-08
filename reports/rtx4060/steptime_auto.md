Step-time model fitted on 24 cells of ar_auto and 5 SD servers. T_step(B, k) = a + b B + c B (k+1) + d_s, RMSE 5.58 ms.

| Term | Fitted | Stands for |
| --- | ---: | --- |
| a | 27.516 ms | weights streamed per step, W / BW |
| b | 0.0739 ms | KV streamed per running request, L s_kv / BW |
| c | 0.0018 ms | verification compute per verified token, F / P |
| d (ngram_gpu_k2_auto) | 0.914 ms | fixed drafting cost of this server, T_draft |
| d (ngram_gpu_k4_auto) | 3.507 ms | fixed drafting cost of this server, T_draft |
| d (ngram_gpu_k8_auto) | 15.400 ms | fixed drafting cost of this server, T_draft |
| d (suffix_k16_auto) | 3.543 ms | fixed drafting cost of this server, T_draft |
| d (suffix_k8_auto) | 4.271 ms | fixed drafting cost of this server, T_draft |

Measured against fitted step time, and which term the roofline form puts in charge.

| Server | B | k | tau | Measured | Fitted | Memory | Compute | Bound by |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ar_auto | 1 | 0 | 1.00 | 29.2 | 27.6 | 27.6 | 0.0 | memory |
| ar_auto | 4 | 0 | 1.00 | 32.4 | 27.8 | 27.8 | 0.0 | memory |
| ar_auto | 16 | 0 | 1.00 | 27.4 | 28.7 | 28.7 | 0.0 | memory |
| ar_auto | 64 | 0 | 1.00 | 27.5 | 32.4 | 32.2 | 0.1 | memory |
| ngram_gpu_k2_auto | 1 | 2 | 1.34 | 25.9 | 28.5 | 27.6 | 0.9 | memory |
| ngram_gpu_k2_auto | 4 | 2 | 1.25 | 29.5 | 28.7 | 27.8 | 0.9 | memory |
| ngram_gpu_k2_auto | 16 | 2 | 1.31 | 33.0 | 29.7 | 28.7 | 1.0 | memory |
| ngram_gpu_k2_auto | 64 | 2 | 1.31 | 32.0 | 33.5 | 32.2 | 1.3 | memory |
| ngram_gpu_k4_auto | 1 | 4 | 1.42 | 26.3 | 31.1 | 27.6 | 3.5 | memory |
| ngram_gpu_k4_auto | 4 | 4 | 1.31 | 28.6 | 31.4 | 27.8 | 3.5 | memory |
| ngram_gpu_k4_auto | 16 | 4 | 1.41 | 38.2 | 32.3 | 28.7 | 3.6 | memory |
| ngram_gpu_k4_auto | 64 | 4 | 1.35 | 38.0 | 36.3 | 32.2 | 4.1 | memory |
| ngram_gpu_k8_auto | 1 | 8 | 1.49 | 29.5 | 43.0 | 27.6 | 15.4 | memory |
| ngram_gpu_k8_auto | 4 | 8 | 1.35 | 34.1 | 43.3 | 27.8 | 15.5 | memory |
| ngram_gpu_k8_auto | 16 | 8 | 1.33 | 57.7 | 44.4 | 28.7 | 15.7 | memory |
| ngram_gpu_k8_auto | 64 | 8 | 1.37 | 58.1 | 48.7 | 32.2 | 16.4 | memory |
| suffix_k16_auto | 1 | 16 | 1.61 | 32.8 | 31.2 | 27.6 | 3.6 | memory |
| suffix_k16_auto | 4 | 16 | 1.53 | 34.1 | 31.5 | 27.8 | 3.7 | memory |
| suffix_k16_auto | 16 | 16 | 2.03 | 32.6 | 32.7 | 28.7 | 4.0 | memory |
| suffix_k16_auto | 64 | 16 | 4.33 | 33.6 | 37.7 | 32.2 | 5.5 | memory |
| suffix_k8_auto | 1 | 8 | 1.60 | 36.0 | 31.9 | 27.6 | 4.3 | memory |
| suffix_k8_auto | 4 | 8 | 1.52 | 34.2 | 32.1 | 27.8 | 4.3 | memory |
| suffix_k8_auto | 16 | 8 | 2.11 | 32.4 | 33.2 | 28.7 | 4.5 | memory |
| suffix_k8_auto | 64 | 8 | 3.92 | 32.2 | 37.5 | 32.2 | 5.3 | memory |

Crossover B* from the fit, at each server's mean tau. A card is given as NAME:BW_RATIO:COMPUTE_RATIO relative to the measured one; "never" means SD is already behind at B = 1 and "always" that it stays ahead over the whole range.

| Server | k | tau | measured card |
| --- | ---: | ---: | ---: |
| ngram_gpu_k2_auto | 2 | 1.30 | always |
| ngram_gpu_k4_auto | 4 | 1.37 | always |
| ngram_gpu_k8_auto | 8 | 1.38 | never |
| suffix_k16_auto | 16 | 2.38 | always |
| suffix_k8_auto | 8 | 2.29 | always |
