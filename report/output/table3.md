Table 3. Qwen3-8B (BF16) at B=64, full H200 vs a 22 GiB ceiling.

| Method | KV full GPU | KV 22 GiB | Speedup B=64 full | Speedup B=64 22 GiB | Preemptions 22 GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| AR | 791,744 | 35,008 | 1.00 | 1.00 | 10 |
| n-gram k=2 | 789,248 | 32,512 | 0.99 | 0.98 | 169 |
| EAGLE-3 k=2 | 754,960 | 18,688 | 1.30 | 0.88 | 1,914 |
| Draft 0.6B k=2 | 439,328 | 13,664 | 0.83 | 0.39 | 833 |
| DFlash k=8 | 673,936 | 9,472 | 1.14 | 0.75 | 1,566 |
