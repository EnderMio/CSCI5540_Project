Step-time model fitted on 20 cells of ar_m80 and 4 SD servers. T_step(B, k) = a + b B + c B (k+1) + d_s, RMSE 1.67 ms.

| Term | Fitted | Stands for |
| --- | ---: | --- |
| a | 16.312 ms | weights streamed per step, W / BW |
| b | 0.1519 ms | KV streamed per running request, L s_kv / BW |
| c | 0.0226 ms | verification compute per verified token, F / P |
| d (draft_k2_m80) | 6.291 ms | fixed drafting cost of this server, T_draft |
| d (eagle3_k2_m80) | 2.969 ms | fixed drafting cost of this server, T_draft |
| d (ngram_gpu_k2_m80) | 1.605 ms | fixed drafting cost of this server, T_draft |
| d (suffix_k8_m80) | 2.337 ms | fixed drafting cost of this server, T_draft |

Measured against fitted step time, and which term the roofline form puts in charge.

| Server | B | k | tau | Measured | Fitted | Memory | Compute | Bound by |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ar_m80 | 1 | 0 | 1.00 | 18.6 | 16.5 | 16.5 | 0.0 | memory |
| ar_m80 | 4 | 0 | 1.00 | 18.8 | 17.0 | 16.9 | 0.1 | memory |
| ar_m80 | 16 | 0 | 1.00 | 19.4 | 19.1 | 18.7 | 0.4 | memory |
| ar_m80 | 64 | 0 | 1.00 | 23.3 | 27.5 | 26.0 | 1.4 | memory |
| draft_k2_m80 | 1 | 2 | 2.35 | 21.9 | 22.8 | 16.5 | 6.4 | memory |
| draft_k2_m80 | 4 | 2 | 2.37 | 22.1 | 23.5 | 16.9 | 6.6 | memory |
| draft_k2_m80 | 16 | 2 | 2.38 | 24.8 | 26.1 | 18.7 | 7.4 | memory |
| draft_k2_m80 | 64 | 2 | 2.37 | 40.3 | 36.7 | 26.0 | 10.6 | memory |
| eagle3_k2_m80 | 1 | 2 | 1.94 | 19.5 | 19.5 | 16.5 | 3.0 | memory |
| eagle3_k2_m80 | 4 | 2 | 1.99 | 19.5 | 20.2 | 16.9 | 3.2 | memory |
| eagle3_k2_m80 | 16 | 2 | 1.98 | 21.5 | 22.8 | 18.7 | 4.1 | memory |
| eagle3_k2_m80 | 64 | 2 | 1.99 | 35.3 | 33.3 | 26.0 | 7.3 | memory |
| ngram_gpu_k2_m80 | 1 | 2 | 1.24 | 18.8 | 18.1 | 16.5 | 1.7 | memory |
| ngram_gpu_k2_m80 | 4 | 2 | 1.27 | 18.6 | 18.8 | 16.9 | 1.9 | memory |
| ngram_gpu_k2_m80 | 16 | 2 | 1.29 | 20.2 | 21.4 | 18.7 | 2.7 | memory |
| ngram_gpu_k2_m80 | 64 | 2 | 1.29 | 32.7 | 32.0 | 26.0 | 5.9 | memory |
| suffix_k8_m80 | 1 | 8 | 1.39 | 20.1 | 19.0 | 16.5 | 2.5 | memory |
| suffix_k8_m80 | 4 | 8 | 1.63 | 20.8 | 20.1 | 16.9 | 3.1 | memory |
| suffix_k8_m80 | 16 | 8 | 1.70 | 23.7 | 24.3 | 18.7 | 5.6 | memory |
| suffix_k8_m80 | 64 | 8 | 1.84 | 40.1 | 41.4 | 26.0 | 15.3 | memory |

Crossover B* from the fit, at each server's mean tau. A card is given as NAME:BW_RATIO:COMPUTE_RATIO relative to the measured one; "never" means SD is already behind at B = 1 and "always" that it stays ahead over the whole range.

| Server | k | tau | measured card |
| --- | ---: | ---: | ---: |
| draft_k2_m80 | 2 | 2.37 | always |
| eagle3_k2_m80 | 2 | 1.98 | always |
| ngram_gpu_k2_m80 | 2 | 1.27 | always |
| suffix_k8_m80 | 8 | 1.64 | 116.5 |
