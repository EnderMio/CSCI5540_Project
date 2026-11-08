# RTX 4060 投机解码第一轮结果（已完成）

> 第一轮实验与计划核验已完成。本报告由保存的逐请求记录、vLLM 指标和计划日志汇总；原始数据保留在本地 `docker/4060/results/`。

## 实验设置

| 项目 | 当前设置 |
| --- | --- |
| GPU | RTX 4060 8 GiB（实测显存总量 8188 MiB；运行时留有桌面占用） |
| Target | Qwen3-8B-AWQ，固定 Hugging Face revision，见 `plans/rtx4060/input_manifest.json` |
| Runtime | Docker；vLLM 0.32.0、PyTorch 2.13.0+cu130、Python 3.12；具体镜像 ID 见最终环境记录 |
| 4060 serving config | gpu_util 0.86；max_model_len 4096；max_num_seqs 8；batched tokens 512；eager；无 CPU offload / prefix caching |
| Workload | InstructCoder；pilot n64、calibration n1000、main n800；greedy；max output 1024（smoke 为 256） |
| 4090D 对照范围 | AWQ auto-KV 并发 B={1,4,16,64}；GPU n-gram k={2,4,8}；Suffix k={8,16}；FP8 首选 k；校准 60 秒速率单元 |

## 运行覆盖情况

| 阶段 | 状态 | 说明 |
| --- | --- | --- |
| `awq_smoke_all` | 6/6 server entries complete; startup failures=3 | AWQ / auto KV feasibility；AR、ngram2、suffix8 应有请求结果；学习型 draft 的启动失败单独记录。 |
| `awq_smoke_fp8` | 6/6 server entries complete; startup failures=3 | AWQ / FP8 KV feasibility；与 auto smoke 相同方法集合。 |
| `microbench_auto` | 6/6 server entries complete; startup failures=0 | auto KV 闭环基准：AR、ngram2、suffix8 × 并发 1/4/16/64。 |
| `microbench_auto_ksweep` | 6/6 server entries complete; startup failures=0 | auto KV k 扩展：ngram4/8、suffix16 × 并发 1/4/16/64。 |
| `ar_saturation_repeat` | 6/6 cells complete; 3 restarts per concurrency | AR B=16/64 plateau retest under the original eight-sequence server cap. |
| `sd_best_repeat` | 6/6 cells complete; 3 restarts per cell | Retests Suffix k8 B=16 and k16 B=64 against the revised AR baseline. |
| `sd_competing_repeat` | 6/6 cells complete; 3 restarts per cell | Compares Suffix k8/k16 at B=16/64; all cells had zero errors and preemptions. |
| `microbench_fp8` | 6/6 server entries complete; startup failures=0 | FP8 KV 闭环基准：AR、ngram2、suffix8 × 并发 1/4/16/64。 |
| `microbench_auto_b256` | 12/12 server entries complete; startup failures=0 | auto KV 扩展：AR、ngram k=2/4/8、Suffix k=8/16 @ B=256。 |
| `calib` | 6/6 server entries complete; startup failures=0 | 速率扫描：AR、ngram2、suffix8 × 9 个 arrival rates；用于确认饱和拐点。 |
| `calib_lightload` | 2/2 server entries complete; startup failures=0 | 轻载 SLO 基线：AR @ 0.05 req/s，30 个请求；primary=(5×TTFT p50, 1.5×TPOT p50)。 |
| `main_auto` | 6/6 server entries complete; startup failures=0 | 主实验：AR、GPU n-gram k=2、Suffix k=8 使用同一轨迹，覆盖 0.05–1 req/s 的 9 个速率点。 |
| `lowload_2080_comparable` | 6/6 server entries complete; startup failures=0 | RTX 2080 Ti 对照：同一 InstructCoder 轨迹、4 个低负载速率，max_model_len=2048 / max_num_seqs=4。 |
| `kvstress_1536` | 6/6 server entries complete; startup failures=0 | 长上下文压力：32 条约 1.5K-token 提示、AR/ngram2/Suffix8，比较 KV 占用和服务延迟。 |

## Closed-loop microbenchmark

Aggregate throughput and per-step metrics. The machine-readable CSVs preserve all fields; this table is the concise result view.

| KV | Method | k | Concurrency | Tokens/s | TPOT p50 (ms) | Step (ms) | Tokens/step | KV max | Preemptions | Errors |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| auto | ar | — | 1 | 34.22 | 28.55 | 29.22 | 1.00 | 13.9 | 0 | 0 |
| auto | ar | — | 4 | 122.56 | 32.38 | 32.39 | 1.00 | 50.0 | 0 | 0 |
| auto | ar | — | 16 | 293.92 | 27.49 | 27.38 | 1.00 | 76.7 | 0 | 0 |
| auto | ar | — | 64 | 292.58 | — | 27.50 | 1.00 | 84.9 | 0 | 0 |
| auto | ngram_gpu | 2 | 1 | 50.72 | 19.45 | 25.92 | 1.34 | 12.9 | 0 | 0 |
| auto | ngram_gpu | 2 | 4 | 168.60 | 22.94 | 29.55 | 1.25 | 46.6 | 0 | 0 |
| auto | ngram_gpu | 2 | 16 | 318.14 | 24.29 | 33.00 | 1.31 | 83.0 | 0 | 0 |
| auto | ngram_gpu | 2 | 64 | 327.86 | — | 31.99 | 1.31 | 87.4 | 0 | 0 |
| auto | suffix | 8 | 1 | 44.00 | 23.57 | 36.00 | 1.60 | 17.7 | 0 | 0 |
| auto | suffix | 8 | 4 | 177.28 | 22.51 | 34.19 | 1.52 | 51.2 | 0 | 0 |
| auto | suffix | 8 | 16 | 406.34 | 18.51 | 32.43 | 1.74 | 74.2 | 0 | 0 |
| auto | suffix | 8 | 64 | 403.03 | — | 32.17 | — | 77.3 | 0 | 0 |
| auto | ngram_gpu | 4 | 1 | 52.86 | 18.97 | 26.30 | 1.42 | 13.2 | 0 | 0 |
| auto | ngram_gpu | 4 | 4 | 183.04 | 21.65 | 28.62 | 1.31 | 49.6 | 0 | 0 |
| auto | ngram_gpu | 4 | 16 | 294.64 | 26.23 | 38.19 | 1.41 | 87.6 | 0 | 0 |
| auto | ngram_gpu | 4 | 64 | 284.24 | — | 38.02 | 1.35 | 85.6 | 0 | 0 |
| auto | ngram_gpu | 8 | 1 | 50.68 | 20.34 | 29.46 | 1.49 | 13.7 | 0 | 0 |
| auto | ngram_gpu | 8 | 4 | 157.34 | 24.80 | 34.08 | 1.35 | 49.9 | 0 | 0 |
| auto | ngram_gpu | 8 | 16 | 183.90 | 44.90 | 57.69 | 1.33 | 81.6 | 0 | 0 |
| auto | ngram_gpu | 8 | 64 | 187.66 | — | 58.08 | 1.37 | 90.7 | 0 | 0 |
| auto | suffix | 16 | 1 | 48.62 | 21.57 | 32.80 | 1.61 | 18.0 | 0 | 0 |
| auto | suffix | 16 | 4 | 176.70 | 21.54 | 34.07 | 1.53 | 54.1 | 0 | 0 |
| auto | suffix | 16 | 16 | 404.99 | 18.70 | 32.58 | 1.76 | 74.7 | 0 | 0 |
| auto | suffix | 16 | 64 | 388.69 | — | 33.64 | — | 82.7 | 0 | 0 |
| fp8 | ar | — | 1 | 36.42 | 26.97 | 27.46 | 1.00 | 7.0 | 0 | 0 |
| fp8 | ar | — | 4 | 139.72 | 28.38 | 28.56 | 1.00 | 26.6 | 0 | 0 |
| fp8 | ar | — | 16 | 277.50 | 29.10 | 28.83 | 1.00 | 47.9 | 0 | 0 |
| fp8 | ar | — | 64 | 281.32 | — | 28.40 | 1.00 | 41.0 | 0 | 0 |
| fp8 | ngram_gpu | 2 | 1 | 44.18 | 22.93 | 29.21 | 1.32 | 6.6 | 0 | 0 |
| fp8 | ngram_gpu | 2 | 4 | 149.32 | 25.51 | 33.60 | 1.26 | 24.1 | 0 | 0 |
| fp8 | ngram_gpu | 2 | 16 | 262.58 | 29.74 | 39.21 | 1.29 | 42.8 | 0 | 0 |
| fp8 | ngram_gpu | 2 | 64 | 270.82 | — | 38.03 | 1.29 | 48.7 | 0 | 0 |
| fp8 | suffix | 8 | 1 | 47.46 | 21.23 | 31.73 | 1.54 | 6.7 | 0 | 0 |
| fp8 | suffix | 8 | 4 | 184.54 | 20.93 | 35.14 | 1.63 | 26.9 | 0 | 0 |
| fp8 | suffix | 8 | 16 | 410.92 | 21.35 | 37.12 | 1.92 | 57.5 | 0 | 0 |
| fp8 | suffix | 8 | 64 | 568.50 | — | 41.98 | 3.04 | 47.9 | 0 | 0 |
| auto | ar | — | 256 | 276.20 | — | 28.93 | 1.00 | 74.8 | 0 | 0 |
| auto | ngram_gpu | 2 | 256 | 334.30 | — | 31.42 | 1.32 | 72.7 | 0 | 0 |
| auto | ngram_gpu | 4 | 256 | 289.36 | — | 37.23 | 1.35 | 69.6 | 0 | 0 |
| auto | ngram_gpu | 8 | 256 | 192.50 | — | 57.03 | 1.37 | 69.9 | 0 | 0 |
| auto | suffix | 8 | 256 | 354.38 | — | 36.90 | 1.64 | 70.2 | 0 | 0 |
| auto | suffix | 16 | 256 | 372.22 | — | 35.30 | 1.66 | 66.6 | 0 | 0 |

## 在线校准与主实验

TTFT/TPOT SLO 由校准 trace 的 AR 低负载中位数确定：primary=(5×TTFT p50, 1.5×TPOT p50)，并保留 tight=(3×,1.25×) 和 loose=(10×,2×) 敏感性结果。主实验使用独立 main trace。

| Plan | Method | Rate (req/s) | Completed requests | SLO attainment primary | Goodput primary (req/s) | TTFT p50/p95 (s) | TPOT p50/p95 (ms) | Queue stable | KV max | Errors | Cell status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `calib` | ar k— | 0.25 | 25 | 1.000 | 0.241 | 0.13/0.18 | 29.4/30.1 | 是 | 75.9 | 0 | 已汇总 |
| `calib` | ar k— | 0.5 | 20 | 0.500 | 0.226 | 2.72/7.40 | 29.8/30.2 | 否（不稳定） | 94.4 | 0 | 已汇总 |
| `calib` | ar k— | 0.75 | 32 | 0.188 | 0.107 | 12.24/18.05 | 30.0/31.5 | 否（不稳定） | 99.4 | 0 | 已汇总 |
| `calib` | ar k— | 1 | 42 | 0.024 | 0.018 | 24.85/37.37 | 30.5/31.0 | 否（不稳定） | 99.4 | 0 | 已汇总 |
| `calib` | ar k— | 1.5 | 69 | 0.000 | 0.000 | 49.58/92.88 | 28.8/30.5 | 否（不稳定） | 99.4 | 0 | 已汇总 |
| `calib` | ar k— | 2 | 82 | 0.000 | 0.000 | 76.79/126.12 | 29.2/30.2 | 否（不稳定） | 100.0 | 0 | 已汇总 |
| `calib` | ar k— | 3 | 122 | 0.000 | 0.000 | 130.96/210.89 | 28.5/29.4 | 否（不稳定） | 99.2 | 0 | 已汇总 |
| `calib` | ar k— | 4 | 187 | 0.000 | 0.000 | 192.45/340.68 | 28.2/30.8 | 否（不稳定） | 99.7 | 0 | 已汇总 |
| `calib` | ar k— | 6 | 280 | 0.000 | 0.000 | 343.07/550.56 | 29.6/30.8 | 否（不稳定） | 98.6 | 0 | 已汇总 |
| `calib` | ngram_gpu k2 | 0.25 | 25 | 1.000 | 0.241 | 0.11/0.16 | 20.2/22.4 | 是 | 53.3 | 0 | 已汇总 |
| `calib` | ngram_gpu k2 | 0.5 | 20 | 0.900 | 0.407 | 0.13/1.67 | 22.3/25.3 | 是 | 77.9 | 0 | 已汇总 |
| `calib` | ngram_gpu k2 | 0.75 | 32 | 0.531 | 0.303 | 0.90/6.83 | 23.0/25.5 | 是 | 89.5 | 0 | 已汇总 |
| `calib` | ngram_gpu k2 | 1 | 42 | 0.119 | 0.091 | 10.03/15.00 | 23.3/25.8 | 否（不稳定） | 94.9 | 0 | 已汇总 |
| `calib` | ngram_gpu k2 | 1.5 | 69 | 0.000 | 0.000 | 30.42/58.34 | 23.0/25.2 | 否（不稳定） | 92.8 | 0 | 已汇总 |
| `calib` | ngram_gpu k2 | 2 | 82 | 0.000 | 0.000 | 53.02/90.09 | 23.2/26.6 | 否（不稳定） | 91.3 | 0 | 已汇总 |
| `calib` | ngram_gpu k2 | 3 | 122 | 0.000 | 0.000 | 98.28/163.84 | 23.6/26.9 | 否（不稳定） | 92.8 | 0 | 已汇总 |
| `calib` | ngram_gpu k2 | 4 | 187 | 0.000 | 0.000 | 232.94/421.46 | 33.8/38.9 | 否（不稳定） | 99.7 | 0 | 已汇总 |
| `calib` | ngram_gpu k2 | 6 | 280 | 0.000 | 0.000 | 382.70/620.28 | 32.7/38.0 | 否（不稳定） | 99.7 | 0 | 已汇总 |
| `calib` | suffix k8 | 0.25 | 25 | 1.000 | 0.241 | 0.11/0.20 | 19.1/21.5 | 是 | 49.3 | 0 | 已汇总 |
| `calib` | suffix k8 | 0.5 | 20 | 1.000 | 0.452 | 0.10/0.19 | 3.6/8.3 | 是 | 47.3 | 0 | 已汇总 |
| `calib` | suffix k8 | 0.75 | 32 | 1.000 | 0.570 | 0.11/0.17 | 4.3/19.8 | 是 | 56.2 | 0 | 已汇总 |
| `calib` | suffix k8 | 1 | 42 | 1.000 | 0.763 | 0.11/0.19 | 3.9/19.4 | 是 | 41.8 | 0 | 已汇总 |
| `calib` | suffix k8 | 1.5 | 69 | 0.739 | 1.049 | 0.14/14.56 | 6.1/23.1 | 否（不稳定） | 77.4 | 0 | 已汇总 |
| `calib` | suffix k8 | 2 | 82 | 0.439 | 0.784 | 1.81/7.60 | 7.4/23.3 | 否（不稳定） | 89.1 | 0 | 已汇总 |
| `calib` | suffix k8 | 3 | 122 | 0.000 | 0.000 | 18.11/57.07 | 7.7/23.4 | 否（不稳定） | 91.8 | 0 | 已汇总 |
| `calib` | suffix k8 | 4 | 187 | 0.000 | 0.000 | 33.45/92.69 | 8.1/23.9 | 否（不稳定） | 92.5 | 0 | 已汇总 |
| `calib` | suffix k8 | 6 | 280 | 0.000 | 0.000 | 77.50/173.38 | 8.1/22.1 | 否（不稳定） | 92.3 | 0 | 已汇总 |
| `calib_lightload` | ar k— | 0.05 | 27 | 1.000 | 0.047 | 0.28/0.41 | 24.7/25.5 | 是 | 31.1 | 0 | 已汇总 |
| `main_auto` | ar k— | 0.05 | 27 | 1.000 | 0.034 | 0.26/0.41 | 25.0/26.5 | 是 | 19.8 | 0 | 已汇总 |
| `main_auto` | ar k— | 0.1 | 25 | 1.000 | 0.064 | 0.10/0.38 | 25.7/27.4 | 是 | 29.9 | 0 | 已汇总 |
| `main_auto` | ar k— | 0.15 | 24 | 1.000 | 0.093 | 0.10/0.33 | 25.5/27.6 | 是 | 43.6 | 0 | 已汇总 |
| `main_auto` | ar k— | 0.2 | 23 | 1.000 | 0.122 | 0.09/0.37 | 24.7/25.5 | 是 | 49.2 | 0 | 已汇总 |
| `main_auto` | ar k— | 0.25 | 23 | 1.000 | 0.155 | 0.09/0.33 | 25.4/26.3 | 是 | 61.3 | 0 | 已汇总 |
| `main_auto` | ar k— | 0.3 | 23 | 1.000 | 0.190 | 0.08/0.12 | 25.0/25.6 | 是 | 66.5 | 0 | 已汇总 |
| `main_auto` | ar k— | 0.35 | 23 | 1.000 | 0.227 | 0.09/0.12 | 25.8/27.0 | 是 | 65.2 | 0 | 已汇总 |
| `main_auto` | ar k— | 0.5 | 21 | 0.952 | 0.300 | 0.10/0.15 | 24.7/25.0 | 是 | 63.1 | 0 | 已汇总 |
| `main_auto` | ar k— | 1 | 48 | 0.250 | 0.235 | 9.95/27.98 | 25.9/27.2 | 否（不稳定） | 70.1 | 0 | 已汇总 |
| `main_auto` | ngram_gpu k2 | 0.05 | 27 | 1.000 | 0.034 | 0.30/0.39 | 18.2/19.9 | 是 | 21.3 | 0 | 已汇总 |
| `main_auto` | ngram_gpu k2 | 0.1 | 25 | 1.000 | 0.064 | 0.17/0.38 | 17.8/20.7 | 是 | 23.7 | 0 | 已汇总 |
| `main_auto` | ngram_gpu k2 | 0.15 | 24 | 1.000 | 0.093 | 0.10/0.34 | 18.3/20.3 | 是 | 32.9 | 0 | 已汇总 |
| `main_auto` | ngram_gpu k2 | 0.2 | 23 | 1.000 | 0.122 | 0.10/0.35 | 19.3/21.0 | 是 | 43.2 | 0 | 已汇总 |
| `main_auto` | ngram_gpu k2 | 0.25 | 23 | 1.000 | 0.155 | 0.10/0.36 | 19.0/21.4 | 是 | 46.3 | 0 | 已汇总 |
| `main_auto` | ngram_gpu k2 | 0.3 | 23 | 1.000 | 0.190 | 0.10/0.31 | 19.1/21.2 | 是 | 51.7 | 0 | 已汇总 |
| `main_auto` | ngram_gpu k2 | 0.35 | 23 | 1.000 | 0.227 | 0.10/0.30 | 18.6/21.9 | 是 | 52.8 | 0 | 已汇总 |
| `main_auto` | ngram_gpu k2 | 0.5 | 21 | 1.000 | 0.315 | 0.09/0.32 | 20.2/22.4 | 是 | 65.5 | 0 | 已汇总 |
| `main_auto` | ngram_gpu k2 | 1 | 48 | 0.354 | 0.333 | 6.24/16.76 | 21.3/24.2 | 否（不稳定） | 67.8 | 0 | 已汇总 |
| `main_auto` | suffix k8 | 0.05 | 27 | 1.000 | 0.034 | 0.30/0.38 | 17.8/21.1 | 是 | 19.6 | 0 | 已汇总 |
| `main_auto` | suffix k8 | 0.1 | 25 | 1.000 | 0.064 | 0.28/0.37 | 3.5/9.0 | 是 | 16.7 | 0 | 已汇总 |
| `main_auto` | suffix k8 | 0.15 | 24 | 1.000 | 0.093 | 0.25/0.34 | 3.3/3.5 | 是 | 18.4 | 0 | 已汇总 |
| `main_auto` | suffix k8 | 0.2 | 23 | 1.000 | 0.122 | 0.25/0.37 | 3.3/3.6 | 是 | 19.1 | 0 | 已汇总 |
| `main_auto` | suffix k8 | 0.25 | 23 | 1.000 | 0.155 | 0.22/0.37 | 3.3/3.6 | 是 | 19.3 | 0 | 已汇总 |
| `main_auto` | suffix k8 | 0.3 | 23 | 1.000 | 0.190 | 0.20/0.35 | 3.4/3.6 | 是 | 22.4 | 0 | 已汇总 |
| `main_auto` | suffix k8 | 0.35 | 23 | 1.000 | 0.227 | 0.22/0.36 | 3.3/3.5 | 是 | 21.5 | 0 | 已汇总 |
| `main_auto` | suffix k8 | 0.5 | 21 | 1.000 | 0.315 | 0.11/0.33 | 3.3/3.5 | 是 | 22.2 | 0 | 已汇总 |
| `main_auto` | suffix k8 | 1 | 48 | 0.708 | 0.666 | 0.13/8.09 | 11.7/21.8 | 否（不稳定） | 69.6 | 0 | 已汇总 |
| `lowload_2080_comparable` | ar k— | 0.05 | 27 | 1.000 | 0.034 | 0.26/0.39 | 24.3/25.2 | 是 | 20.0 | 0 | 已汇总 |
| `lowload_2080_comparable` | ar k— | 0.1 | 25 | 1.000 | 0.064 | 0.10/0.37 | 24.8/25.5 | 是 | 29.4 | 0 | 已汇总 |
| `lowload_2080_comparable` | ar k— | 0.25 | 23 | 0.783 | 0.121 | 0.09/7.25 | 25.0/27.0 | 是 | 42.9 | 0 | 已汇总 |
| `lowload_2080_comparable` | ar k— | 0.5 | 36 | 0.278 | 0.115 | 14.51/28.38 | 24.4/25.4 | 否（不稳定） | 44.7 | 0 | 已汇总 |
| `lowload_2080_comparable` | ngram_gpu k2 | 0.05 | 27 | 1.000 | 0.034 | 0.30/0.42 | 17.5/20.4 | 是 | 20.7 | 0 | 已汇总 |
| `lowload_2080_comparable` | ngram_gpu k2 | 0.1 | 25 | 1.000 | 0.064 | 0.22/0.37 | 17.7/20.2 | 是 | 23.9 | 0 | 已汇总 |
| `lowload_2080_comparable` | ngram_gpu k2 | 0.25 | 23 | 0.826 | 0.128 | 0.13/2.73 | 18.8/20.8 | 是 | 39.0 | 0 | 已汇总 |
| `lowload_2080_comparable` | ngram_gpu k2 | 0.5 | 36 | 0.472 | 0.196 | 2.80/10.59 | 18.2/20.6 | 是 | 40.1 | 0 | 已汇总 |
| `lowload_2080_comparable` | suffix k8 | 0.05 | 27 | 1.000 | 0.034 | 0.28/0.37 | 17.7/20.3 | 是 | 19.1 | 0 | 已汇总 |
| `lowload_2080_comparable` | suffix k8 | 0.1 | 25 | 1.000 | 0.064 | 0.29/0.39 | 3.6/9.8 | 是 | 22.3 | 0 | 已汇总 |
| `lowload_2080_comparable` | suffix k8 | 0.25 | 23 | 1.000 | 0.155 | 0.21/0.38 | 3.7/4.3 | 是 | 19.6 | 0 | 已汇总 |
| `lowload_2080_comparable` | suffix k8 | 0.5 | 36 | 0.889 | 0.369 | 0.12/4.95 | 3.8/19.0 | 是 | 29.5 | 0 | 已汇总 |
| `kvstress_1536` | ar k— | 0.25 | 26 | 0.577 | 0.155 | 1.08/9.60 | 35.3/42.6 | 是 | 99.8 | 0 | 已汇总 |
| `kvstress_1536` | ar k— | 0.5 | 22 | 0.045 | 0.024 | 6.50/21.24 | 38.8/40.7 | 否（不稳定） | 100.0 | 0 | 已汇总 |
| `kvstress_1536` | ngram_gpu k2 | 0.25 | 26 | 0.577 | 0.155 | 1.10/6.71 | 29.9/37.9 | 是 | 97.1 | 0 | 已汇总 |
| `kvstress_1536` | ngram_gpu k2 | 0.5 | 22 | 0.227 | 0.122 | 3.42/14.25 | 34.2/39.7 | 否（不稳定） | 96.0 | 0 | 已汇总 |
| `kvstress_1536` | suffix k8 | 0.25 | 26 | 0.577 | 0.155 | 1.10/6.31 | 29.5/38.9 | 是 | 98.2 | 0 | 已汇总 |
| `kvstress_1536` | suffix k8 | 0.5 | 22 | 0.545 | 0.293 | 1.31/4.35 | 10.0/24.8 | 是 | 96.6 | 0 | 已汇总 |

## 显存可行性与主要发现

| Method | Auto KV | FP8 KV | 结果解读 |
| --- | --- | --- | --- |
| AR | 全部并发通过 | 全部并发通过 | B=256 吞吐 276.2 token/s；适合作为同卡基线。 |
| GPU n-gram | k=2/4/8 通过 | k=2 通过 | auto KV 下 k=4 在 B=1/4 最快；k=2 在 B=16/64 更稳；B=256 k=2/4 分别为 334.3/289.4 token/s，k=8 降至 192.5 token/s。 |
| Suffix | k=8/16 通过 | k=8 通过 | B=16/64 的 k=8、k=16 均完成三次复测且无抢占；最高均值为 k=8（406.3 / 403.0 token/s）。B=256 k=16 达 372.2 token/s、1.35× AR，零抢占。 |
| EAGLE-3 k=2 | 未能启动 | 未能启动 | 需要的 KV cache 大于剩余显存；auto 估算需要 0.58 GiB，实际可用 0.02 GiB。FP8 需要 0.29 GiB，实际可用 0.02 GiB。 |
| Qwen3-0.6B draft k=2 | 未能启动 | 未能启动 | vLLM 没有可分配的 KV cache block；启动日志记录原因。 |
| DFlash k=8 | 未能启动 | 未能启动 | vLLM 没有可分配的 KV cache block；启动日志记录原因。 |

主要结论：投机方法的收益随并发和实现而变化，不能只看 k 值或峰值 tokens/s。闭环 B=1/4 由 GPU n-gram k=4 领先；B=16/64 的最高复测均值均由 Suffix k=8 取得，分别为 406.34/403.03 token/s，且三次复测均无抢占。B=256 Suffix k=16 取得最高吞吐，且本格未见抢占。FP8 KV 提高了 AR 的容量与吞吐，但并不保证每个 SD 方法都比 auto KV 快。

B=16/64 的 AR 与 Suffix 复测结果、范围及逐次观测见 [`replicated_saturation_means.csv`](../reports/rtx4060/replicated_saturation_means.csv) 和 [`replicated_saturation.csv`](../reports/rtx4060/replicated_saturation.csv)。各配置均使用 max_num_seqs=8，AR 的 running_mean 接近 8；因此 B=16 到 B=64 的 AR 平台是本服务配置下的现象，不代表显卡无服务端并发限制时的物理吞吐上限。旧的单次 Suffix B=64 高吞吐点未能复现，已从当前汇总和图表中替换。

在独立校准的 primary SLO（TTFT 1.403 s、TPOT 37.1 ms）下，主实验 0.5 req/s 是本轮可持续速率网格中的最高点：AR、GPU n-gram k=2、Suffix k=8 的队列均稳定，达标率分别为 95.2%、100%、100%。1 req/s 三者均进入队列不稳定状态。0.5 req/s 的低负载 2080 Ti 对照中，4060 的 Suffix 队列虽稳定，但 SLO attainment 为 88.9%，所以“队列稳定”不等同于“达到 SLO”。

1.5K 长提示压力实验显示 4060 的 KV 池接近饱和：0.25 req/s 时 AR/ngram2/Suffix8 峰值分别为 99.8%/97.1%/98.2%，AR 和 Suffix 分别有 4/1 次抢占；0.5 req/s 下 AR 与 n-gram 队列不稳定，Suffix k=8 仍稳定。对应 2080 Ti 的 KV 使用率低于 16%，但可用容量预算不同，且其原始压力 trace/hash 未留档，不能视作逐 prompt 同一的严格控制实验。

## 完整图表与复现

- [x] 校准、速度提升、主实验报告和机器可读 CSV 已生成到 `reports/rtx4060/`；B=256 的 step-time 使用实测值，没有拟合数据不足的八参数模型。
- [x] 闭环吞吐、速度提升、TPOT、tokens/step、KV 使用率图已生成。
- [x] AR 与 Suffix 的 B=16/64 复测逐次数据及均值范围已写入 `reports/rtx4060/replicated_saturation*.csv`，并已回填跨硬件 CSV、图表和报告。
- [x] 校准、主实验、低负载对照和长提示压力曲线已生成。
- [x] GPU、driver、Docker image ID 和 Torch/vLLM/Transformers 版本已写入 `reports/rtx4060/environment.txt`；模型 revision 和输入指纹见 `plans/rtx4060/input_manifest.json`。
- [x] 所有计划 server/cell 均已核验；可运行方法的请求错误数为 0，EAGLE-3、draft 和 DFlash 的启动失败有日志证据。

复现汇总和图表：

先按 `docker/4060/README.md` 从 `.env.example` 建立本地 `.env`，并设置 Docker 可见的模型与数据目录。

```bash
IMAGE_ID=$(docker image inspect --format '{{.Id}}' csci5540-4060:local4060)
docker compose --env-file docker/4060/.env -f docker/4060/compose.yaml run --rm --no-deps \
  -e IMAGE_REFERENCE=csci5540-4060:local4060 -e IMAGE_ID="$IMAGE_ID" bench bash -lc \
  'RESULT_ROOT=/results REPORT_ROOT=/workspace/reports/rtx4060 bash scripts/report_rtx4060.sh'
```

逐格重跑使用 `bench/run_cells.py --resume --plan plans/rtx4060/<plan>.json`。本地原始日志在 `docker/4060/results/`（该目录被 Git 忽略）；计划和输入清单在 `plans/rtx4060/`。
