# Calibration summary (/results/calib_lightload)

AR light-load medians at 0.05 req/s: TTFT 0.281 s, TPOT 24.7 ms.

| SLO setting | TTFT (s) | TPOT (ms) |
| --- | ---: | ---: |
| tight (3x, 1.25x) | 0.842 | 30.9 |
| primary (5x, 1.5x) | 1.403 | 37.1 |
| loose (10x, 2.0x) | 2.806 | 49.4 |

| Method | Rate | Requests | Done/s | TTFT p50/p95 (s) | TPOT p50/p95 (ms) | Tokens/step | KV max | Preempt | Goodput tight | Goodput primary | Goodput loose | Unstable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ar | 0.05 | 30 | 0.05 | 0.28/0.41 | 24.7/25.5 | 1.00 | 0.31 | 0 | 0.05 | 0.05 | 0.05 |  |
