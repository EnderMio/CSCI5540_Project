# AWQ online rerun reproduction commands

Working directory:

```bash
cd /mnt/d/CSCI5540/CSCI5540_Project-main
```

## Main request sequence

```bash
python bench/workload.py \
  --dataset instructcoder \
  --data data/instructcoder/valid.json \
  --tokenizer models/Qwen3-4B \
  --part main \
  --n 800 \
  --seed 5540 \
  --out traces/ic_main_n800
```

## Calibration sequence

```bash
python bench/workload.py \
  --dataset instructcoder \
  --data data/instructcoder/valid.json \
  --tokenizer /home/keith/models/Qwen3-8B-tokenizer \
  --part all \
  --n 1000 \
  --seed 5540 \
  --out traces/ic_calib_n1000
```

## Calibration run

```bash
python bench/run_cells.py \
  --plan plans/local_2080ti_calib_ar.json \
  --models /home/keith/models \
  --out runs/local_2080ti_calib_ar_compile4096

python bench/calibrate.py \
  runs/local_2080ti_calib_ar_compile4096 \
  --out runs/local_2080ti_calib_ar_compile4096/calibration_summary.md
```

## Formal AWQ online run

```bash
python bench/run_cells.py \
  --plan plans/local_2080ti_awq_online_rerun.json \
  --models /home/keith/models \
  --out runs/local_2080ti_awq_online_rerun
```

The plan runs AR, GPU n-gram k=2, EAGLE-3 k=2, draft model k=2, Suffix k=8 with normal caching, and Suffix k=8 with `suffix_decoding_max_cached_requests=0`. Each rate is `0.25, 0.5, 0.75, 1, 1.5, 2 req/s`, with 90 seconds of arrivals and a 10-second warmup / 5-second cooldown measurement window.

## Packaging summaries and figures

```bash
python members/Sicheng/scripts/finalize_awq_online_rerun.py \
  --run runs/local_2080ti_awq_online_rerun \
  --calib runs/local_2080ti_calib_ar_compile4096/calibration.json \
  --out members/Sicheng/out
```

The custom packaging script is also copied to `out/scripts/finalize_awq_online_rerun.py`. Raw request logs, metrics, server logs, and `summary.json` files remain in the run directory.

Copied benchmark scripts:
- scripts/bench/workload.py
- scripts/bench/run_cells.py
- scripts/bench/calibrate.py
- scripts/bench/export_summaries.py
- scripts/bench/metrics.py
- scripts/bench/server.py
- scripts/bench/client.py
