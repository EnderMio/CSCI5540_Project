SLO setting primary: TTFT 1.403 s, mean TPOT 37.1 ms; sustainable = attainment >= 0.9 and stable queue.

| Server | KV tokens | 0.05 | 0.1 | 0.15 | 0.2 | 0.25 | 0.3 | 0.35 | 0.5 | 1 | Max sustainable rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ar | 7,136 | 0.03 | 0.06 | 0.09 | 0.12 | 0.16 | 0.19 | 0.23 | 0.30 | 0.24* | 0.5 |
| ngram_gpu_k2 | 7,168 | 0.03 | 0.06 | 0.09 | 0.12 | 0.16 | 0.19 | 0.23 | 0.32 | 0.33* | 0.5 |
| suffix_k8 | 6,800 | 0.03 | 0.06 | 0.09 | 0.12 | 0.16 | 0.19 | 0.23 | 0.32 | 0.67* | 0.5 |

Cells show goodput (requests meeting both SLOs per second); * marks attainment below the threshold or an unstable queue.

SLO attainment per cell. The maximum sustainable rate flips on small differences near the threshold; compare methods on the same arrival schedule by these curves.

| Server | 0.05 | 0.1 | 0.15 | 0.2 | 0.25 | 0.3 | 0.35 | 0.5 | 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ar | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.95 | 0.25 |
| ngram_gpu_k2 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.35 |
| suffix_k8 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.71 |

Realized arrival rate in the measurement window (req/s): 0.05 -> 0.03, 0.1 -> 0.06, 0.15 -> 0.09, 0.2 -> 0.12, 0.25 -> 0.16, 0.3 -> 0.19, 0.35 -> 0.23, 0.5 -> 0.32, 1 -> 0.94.
