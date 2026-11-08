# DFlash k=16 runtime-limited cell

- Method: DFlash, `k=16`
- Trace: `traces/ic_main_n800`
- Concurrency: 256
- Result: 116 request timeouts at the 900-second client deadline
- Server: no OOM, no KV preemption, and approximately 30% KV usage
- Interpretation: runtime/queueing limitation; excluded from successful performance CSVs and ranking

The accompanying `summary.json` and `requests.jsonl` are copied from:

`runs/local_2080ti_awq_full_auto_overnight/dflash_k16_full/conc256/`
