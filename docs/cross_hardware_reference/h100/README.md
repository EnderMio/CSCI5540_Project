# H100 整体结果表格说明

本目录是 2026-11-07 的最终合并快照：445 行参考配置，425 个有效结果，20 个容量排除行。上层[实验索引](../../README.md)说明原始数据位置和复现方法，[结果报告](../../docs/H100_RESULTS_20261107.md)解释主要结论。

## 文件

| 文件 | 内容 |
| --- | --- |
| [cells.csv](cells.csv) | 全部闭环和开放环路配置，含未测的容量排除行 |
| [groups.csv](groups.csv) | 13 组的覆盖数、状态、抢占/不稳定点数和匹配吞吐比 |
| [best_per_plan.csv](best_per_plan.csv) | 有效闭环组各并发下，测试网格内吞吐最高的方法 |
| [fp8_pairs.csv](fp8_pairs.csv) | 80 个同模型、方法、k、并发的 FP8/普通 KV 配对 |
| [calibration_capacity.csv](calibration_capacity.csv) | 两卡各方法的 SLO 阈值、最高测试稳定到达率和峰值 goodput |
| [statistics.json](statistics.json) | 总数、分析规则、输入文件 SHA-256 和上述派生统计 |
| [full_card_speedup.png](full_card_speedup.png) / [PDF](full_card_speedup.pdf) | 全卡普通 KV，最佳方法相对各卡自身 AR 的加速比 |

## cells.csv 的关键字段

| 字段 | 含义和单位 |
| --- | --- |
| `plan, server, kind, value` | 联合唯一键。`kind=conc` 的 value 为客户端并发 B；`kind=rate` 为标称 req/s |
| `target, method, k` | 目标、方法和配置的投机长度；AR 的 k 为空 |
| `kv_cache_dtype, gpu_util, gpu_mem_gib` | KV 类型、显存比例或固定 GiB 预算；空值不代表 0 |
| `group_state` | `passed` 或 `infeasible_memory_budget`；后者没有实际性能值 |
| `transport_valid, measurement_valid` | CSV 文本 `True/False`；分析性能前筛选 `measurement_valid=True` |
| `tokens_per_s` | 闭环测量窗口内聚合生成吞吐量，token/s |
| `tokens_per_s_vs_ar` | 同卡、同 plan、同并发相对 AR 的吞吐比 |
| `h200_tokens_per_s, h100_over_h200_tps` | 固定 H200 参考的匹配配置吞吐量，以及 H100/H200 比值 |
| `h200_speedup_vs_ar` | 该配置在 H200 上相对 H200 AR 的吞吐比 |
| `tau_obs` | 观测到的每步平均推进 token 数，不能直接当作接受率 |
| `step_ms, step_ms_from_tau` | 推导的步时估计，毫秒；不是直接的 kernel profiler 测量 |
| `ttft_*, tpot_*, e2e_*` | 延迟，秒；列名里的 p50/p95 为分位数 |
| `kv_cache_tokens` | 启动日志报告的 KV token 容量，CSV 可能带千位逗号 |
| `kv_usage_max, kv_usage_mean` | KV 使用比例，0–1 |
| `preemptions` | 对应测量窗口内的抢占计数 |
| `request_count, errors` | 保留请求数和请求错误数；0 errors 不表示质量评测通过 |
| `latency_window_empty` | 闭环窗口没有满足完整延迟统计条件的请求；相关延迟为空 |
| `goodput_rps, slo_attainment, unstable` | 开放环路下的达标请求率、达标比例、不稳定标志 |
| `source_run` | 原始主机上的作业目录，用于查找原始记录，其他机器需映射路径 |

闭环与开放环路列共存，因此不适用的字段为空。不要把空值填成零再计算均值，也不要把容量排除行当作零吞吐。图表的加速比比较与 `h100_over_h200_tps` 的绝对吞吐比较是两个不同指标。

`calibration_capacity.csv` 的 `primary_ttft_ms/primary_tpot_ms` 单位为毫秒，与 cells.csv 的延迟秒数不同。两卡各自校准阈值；`max_tested_stable_rate_with_95pct_attainment` 只取实测、稳定且达标率 ≥95% 的最大到达率，没有插值。`peak_goodput_unstable=True` 的峰值不能作为可持续负载。

## 读取示例

下面只需 Python 标准库，从仓库根目录执行，列出 8B BF16 普通 KV 在 B=16 的有效配置：

```python
import csv
from pathlib import Path

path = Path('members/Hetailang/summaries/h100_overall_20261107/cells.csv')
with path.open(newline='') as stream:
    rows = list(csv.DictReader(stream))
selected = [r for r in rows if r['measurement_valid'] == 'True'
            and r['plan'] == 'tierA_qwen3-8b_full_auto'
            and r['kind'] == 'conc' and r['value'] == '16']
for row in sorted(selected, key=lambda r: float(r['tokens_per_s']), reverse=True):
    print(row['method_label'], row['tokens_per_s'], row['tokens_per_s_vs_ar'])
```

纠错或新增结果请另存新的日期目录并说明来源；不要覆盖本快照或将补测目录再次加进本表。
