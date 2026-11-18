# RTX 5060：实验结果汇总（2026-11-18）

负责人：Hetailang。单张 RTX 5060 8 GB、Qwen3-8B-AWQ、InstructCoder。
本轮可运行配置已于 **2026-11-18 04:39（北京时间）** 完成：**443 组测量/校准、32,553 次请求，0 请求错误、0 空输出**。
这表示本轮队列完成，不表示 proposal 的全部实验完成。

普通 KV 下，0.4 req/s 时 Suffix k=8 缓存开启的 SLO 达标率为 **83.6%**，AR 为 **64.9%**；
有效吞吐分别为 **0.335 / 0.236 req/s**。FP8 使可分配 KV token 容量翻倍，但性能收益不一致。
**FP8 的输出一致性明显变化，且镜像中的 CUDA 系统依赖也变化；不能宣称无质量损失，也不能将全部差异归因于 KV 精度。**

## 文件入口

| 文件 | 内容 |
| --- | --- |
| [audit.json](audit.json) | 七阶段原始请求核验、48 组在线均值与范围、输出一致性 |
| [cells.json](cells.json) | 443 个测量/校准单元的配置、请求数、结束原因、KV 容量；255 个离线单元含指标 |
| [offline_groups.json](offline_groups.json) / [OFFLINE.md](OFFLINE.md) | 85 组离线配置的三次重复均值、范围、实际 running、抢占 |
| [ONLINE.md](ONLINE.md) | 48 组在线主 SLO 汇总表 |
| [analysis_auto.json](analysis_auto.json) / [analysis_fp8.json](analysis_fp8.json) | 各 72 个在线单元的 tight/primary/loose 指标与逐组一致性 |
| [calibration_scores.json](calibration_scores.json) | 44 个校准单元的三组固定 SLO 分数，单独展示，不混入主测试 |
| [calibration_review.json](calibration_review.json) | 原始 AR 轻载基线、固定 SLO 和 20 个首轮校准单元 |
| [plans/](plans/) | 实际执行的七阶段计划；与默认探索网格区分 |
| [provenance/runs.json](provenance/runs.json) | 镜像、运行时间、实验源码 SHA-256 及其发布路径 |
| [provenance/evidence_sha256.json](provenance/evidence_sha256.json) | 原始请求、trace、计划、分析与源码快照的 SHA-256 |
| [export_results.py](export_results.py) | 无 GPU 的可重复导出和原始请求审计工具 |

## 完成情况

| 阶段 | 测量/校准单元 | 请求数 | 错误 | 达到输出上限 |
| --- | ---: | ---: | ---: | ---: |
| 普通 KV 离线 | 120 | 11,112 | 0 | 375 |
| 首轮 FP8 AR 历史基线 | 15 | 1,353 | 0 | 50 |
| 普通 KV 校准 | 20 | 672 | 0 | 48 |
| 普通 KV 在线 | 72 | 3,744 | 0 | 73 |
| 修复镜像 FP8 离线 | 120 | 11,112 | 0 | 437 |
| 修复镜像 FP8 校准 | 24 | 816 | 0 | 70 |
| FP8 在线 | 72 | 3,744 | 0 | 118 |

离线共 255 单元，校准 44 单元，在线 144 单元。**不计入预热或 smoke**。
两套完整离线矩阵各 120 单元：8 个方法/k/缓存配置 × 5 个并发 × 3 次重复，每单元另有一次独立启动预热。
首轮 FP8 AR 的 15 单元只保留为历史结果，修复镜像重新跑了 AR，未跨镜像拼接基线。
在线每种 KV 为 6 个到达率 × 4 个方法配置 × 3 次重复。

原始请求数量与 run_log 相符；所有单元完成与清理状态正常；单元内无重复或未知 ID，
trace 内 source_id 唯一，calib 与 main 的 source_id 无交叉。问题列表为空。
共 **1,171 次（3.60%）** 以 `length` 结束；这不是传输错误，但可能截断答案，质量评估须考虑它。

## 环境与测量口径

| 项目 | 实际设置 |
| --- | --- |
| GPU | RTX 5060，8151 MiB，SM 12.0，driver 595.95，读取功耗上限 145 W，未调整 |
| 主机 | Windows 11 / WSL2 Ubuntu 24.04；Linux 6.18.58.1；Docker Desktop |
| 软件 | Python 3.12.3、PyTorch 2.13.0/CUDA 13.0、vLLM 0.32.0、arctic-inference 0.3.0、FlashInfer 0.7.0.post1 |
| 目标 | Qwen3-8B-AWQ；模型、数据、tokenizer 固定版本与 SHA-256 见[输入清单](../../../plans/rtx5060/input_manifest.json) |
| 内存/调度 | gpu_util=0.86；max_model_len=4096；max_num_seqs=8；max_num_batched_tokens=512 |
| 执行/采样 | eager；prefix cache 关闭；不启用 CPU offload；temperature=0；最多输出 1024 tokens |
| 请求 | InstructCoder valid，calib/main 依据 source_id 稳定哈希分离；主集三次 seed=5540/5541/5542，每个 trace 2000 条唯一请求 |
| 离线 | 客户端并发 B=1/4/16/64/256；60 秒，丢弃前 10 秒；不循环 trace，耗尽即失败 |
| 在线 | Poisson 到达；0.05/0.2/0.3/0.4/0.6/0.8 req/s；120 秒到达窗口，至少 30 请求，低负载可长于 120 秒 |
| 隔离 | 每个方法/k/KV/B 或 rate/repeat 启动独立服务；Suffix 跨请求响应缓存分别设为 0 / 10000 |

B=16/64/256 是**客户端提交并发**，实际运行上限仍是 8，不能称作实际 batch size。
Suffix 每单元新服务且不重复提示，针对 [8 Nov 缓存污染问题](../../../docs/RERUNS_20261108.md) 做了隔离。

在线窗口按计划到达时间选择 `[10 秒, 最后到达时间 − 5 秒]` 内的请求。
goodput = 同时满足 TTFT 和平均 TPOT 限制的请求数 / 窗口秒数；attainment = 达标请求数 / 窗口请求数。
TTFT 从计划到达算至首个内容 token，包含排队；TPOT 为首 token 后时间 / (输出 token 数 − 1)。
`unstable` 表示有未完成请求，或等待队列线性斜率 >0.05 请求/秒。
所有均值等权汇总三次重复；P95 列是**三个单次 P95 的均值**，并非合并请求的 P95；未作显著性检验。
同 seed 的请求可跨负载/方法复用，不视作独立问题。

固定 SLO 来自首轮 AR 轻载校准，两种 KV 均使用同一组阈值：

| SLO | TTFT 秒 | TPOT 毫秒/token |
| --- | ---: | ---: |
| tight | 0.374809444 | 39.791933 |
| primary | 0.624682406 | 47.750320 |
| loose | 1.249364812 | 63.667093 |

## 在线主要结果：0.4 req/s

| KV | 方法 | goodput req/s | 达标率 | TTFT P95 秒 | TPOT P50 毫秒 |
| --- | --- | ---: | ---: | ---: | ---: |
| auto | AR | 0.236 | 64.9% | 7.07 | 31.1 |
| auto | n-gram k=2 | 0.332 | 82.2% | 3.82 | 23.8 |
| auto | Suffix k=8，缓存关 | 0.286 | 74.0% | 4.65 | 23.9 |
| auto | Suffix k=8，缓存开 | 0.335 | 83.6% | 3.77 | 22.0 |
| fp8 | AR | 0.251 | 67.4% | 6.82 | 28.9 |
| fp8 | n-gram k=2 | 0.328 | 82.0% | 3.78 | 24.1 |
| fp8 | Suffix k=8，缓存关 | 0.296 | 75.6% | 4.82 | 25.3 |
| fp8 | Suffix k=8，缓存开 | 0.318 | 79.7% | 4.01 | 23.9 |

普通 KV 下 n-gram 与 Suffix 缓存开启降低了该负载下的延迟均值，改善了达标率。
FP8 没有统一提高各配置表现：AR 达标率 64.9%→67.4%，n-gram 82.2%→82.0%，Suffix 缓存开启 83.6%→79.7%。
0.8 req/s 时，两种 KV 的 AR 均 3/3 次被标为队列不稳定，三种 SD 配置均为 2/3 次；不能把这个负载称作稳定容量。
完整六个负载以及 goodput 的 min/max 见 [ONLINE.md](ONLINE.md)。

AR/n-gram 的 KV 容量为 **7,472→14,944 tokens**；Suffix k=8 为 **7,152→14,304 tokens**。
可分配容量翻倍不等于吞吐或实际并发翻倍。离线各 k 与并发的吞吐见 [OFFLINE.md](OFFLINE.md)。

## 离线吞吐观察

下表在已测 k/缓存配置中按三次吞吐均值选出最大值，并与**同阶段、同 B 的 AR** 比较。
这是描述性选择，未对选择偏差或显著性作检验；FP8 输出质量限制仍适用。

| KV | 客户端 B | 最大均值配置 | tokens/s | AR tokens/s | 比值 |
| --- | ---: | --- | ---: | ---: | ---: |
| auto | 1 | ngram_gpu_k8_auto | 46.01 | 31.65 | 1.45× |
| auto | 4 | suffix_k16_cache_on_auto | 182.79 | 123.03 | 1.49× |
| auto | 16 | suffix_k16_cache_on_auto | 327.33 | 239.44 | 1.37× |
| auto | 64 | suffix_k16_cache_on_auto | 326.04 | 256.37 | 1.27× |
| auto | 256 | ngram_gpu_k2_auto | 334.46 | 233.87 | 1.43× |
| fp8 | 1 | ngram_gpu_k8_fp8 | 45.06 | 35.88 | 1.26× |
| fp8 | 4 | ngram_gpu_k4_fp8 | 174.28 | 140.68 | 1.24× |
| fp8 | 16 | suffix_k8_cache_on_fp8 | 328.29 | 262.54 | 1.25× |
| fp8 | 64 | suffix_k16_cache_on_fp8 | 333.23 | 263.51 | 1.26× |
| fp8 | 256 | ngram_gpu_k4_fp8 | 328.19 | 274.57 | 1.20× |

B 大于 8 时服务器运行数仍接近 8；不能据此外推大 batch 的加速收益。全部配置及范围见 [OFFLINE.md](OFFLINE.md)。

## 输出一致性与质量限制

| KV | 方法/对照 | 比较次数 | 逐字相同 |
| --- | --- | ---: | ---: |
| auto | n-gram k=2 | 936 | 73.4% |
| auto | Suffix k=8，缓存关 | 936 | 75.3% |
| auto | Suffix k=8，缓存开 | 936 | 75.1% |
| auto | AR 跨负载对照 | 450 | 73.6% |
| fp8 | n-gram k=2 | 936 | 20.9% |
| fp8 | Suffix k=8，缓存关 | 936 | 22.6% |
| fp8 | Suffix k=8，缓存开 | 936 | 21.0% |
| fp8 | AR 跨负载对照 | 450 | 23.6% |

SD 与同 trace、同 rate 的 AR 比较；AR 跨负载对照与该 trace 最轻负载比较。
同一个提示可以跨 rate 多次计入，**逐字一致率不是任务准确率**。

同方法、同 trace、同 rate 的 auto/FP8 输出逐字一致率：
AR 1.07%（936 次）；n-gram k=2 1.71%（936 次）；Suffix k=8，缓存关 1.39%（936 次）；Suffix k=8，缓存开 1.50%（936 次）。

普通 KV 的 SD→AR 一致率约 73–75%，与 AR 自身跨负载约 74% 接近；FP8 相应约 21–23%，AR 自身约 24%。
这说明输出敏感性发生变化，不能据此直接断言任务准确率下降、SD 实现错误或质量保持不变。
FP8 日志提示缩放因子不合适可能影响精度；启动参数没有显式开启 KV 动态尺度计算。
这是待验证线索，尚未证明是差异根因。InstructCoder 在此仅用于性能/一致性，仍需有标准答案的质量评估。

## 排除项与未完成范围

Draft、EAGLE3、DFlash 在当前 8 GB、gpu_util=0.86、4096 上下文配置下均未通过可用性检查。
修复 FP8 后 Draft/DFlash 无可用 KV blocks；EAGLE3 需 0.29 GiB 而只有 0.23 GiB，可估计支持的上下文为 3264。
完整失败原因见 [首轮筛选](provenance/initial_selection.json) 和 [FP8 筛选](provenance/fp8_selection.json)。
这些是固定配置下的容量排除，不代表这些方法在 RTX 5060 的所有设置下都不可运行。
DFlash-on-AWQ 另有仓库已记录的正确性限制，因此即使启动成功也只作诊断。

首轮镜像缺少 nvcc，FP8 投机方法遇到 FlashInfer JIT 编译失败；修复镜像加入编译器后完成重测。
APT 同时改变了部分 CUDA 13.0 系统依赖，详见 [JIT 系统包](provenance/jit-system-packages.txt) 和
[JIT Python 包](provenance/jit-python-packages.txt)。修复镜像的 AR 重新测量，**auto/FP8 不是严格只改变 KV 精度的消融**。
两阶段主要 Python 包一致，完整环境记录见 provenance；镜像 ID 固定在 runs.json，Dockerfile 并不保证未来重建逐字节一致。

proposal 尚待补充：任务准确率与 FP8 缩放核查、其他工作负载、长上下文/多轮、prefix caching、CPU KV offload、
INT8 KV 后端支持验证、独立命名的 4B fallback、compiled/CUDA Graph 对照。
跨 GPU 比较须控制目标模型精度、eager、调度上限与 WSL/WDDM 桌面环境，不能将这些差异当作纯硬件差异。

## 复现与原始记录

实验在 `a779a450dbb95a951f5d09bb47ad016101b37ae0` 基础上的未提交工作区运行。
该基础提交及本次发布提交均不能单独代表实验当时的完整源码。
[runs.json](provenance/runs.json) 对每阶段给出冻结源码 SHA-256 和发布文件映射；
与本次文件不同的历史版本保存在 `historical_sources/`，原始 ZIP 仍由负责人保管。

原始记录在实验机仓库下，由 Hetailang 保管：

- `results/rtx5060/campaign_20261116/`：初轮 smoke、离线与校准。
- `results/rtx5060/continuation_20261117/auto/`：普通 KV 在线。
- `results/rtx5060/continuation_20261117/fp8/`：FP8 smoke、完整离线/校准/在线。
- `traces/rtx5060/`：校准与三个主 trace。

原始请求文本、逐请求日志、权重、数据和 `.env` 不在 Git 中。克隆仓库即可阅读报告和汇总；
逐请求重算需要向负责人获取上述原始目录。JSON 中 `/workspace`、`/models` 等是当时容器内路径。
已提交的七个实际计划仅将 `calibration_review` 的容器绝对路径改为仓库内发布路径，参数不变；原文件 SHA-256 仍可核验。

在含原始目录的 checkout 中，从仓库根目录导出至新目录：

```bash
python members/Hetailang/rtx5060/export_results.py --out work/rtx5060-reanalysis
```

导出器使用 Python 标准库，逐条审计原始请求并重新汇总，保留离线单元的现成统计和在线 analysis 中的单次分数。
若要从逐请求记录和服务指标重算在线分数，使用以下命令（需要 NumPy）：

```bash
python scripts/summarize_rtx5060_online.py \
  --run results/rtx5060/continuation_20261117/auto/online \
  --review members/Hetailang/rtx5060/calibration_review.json \
  --out work/auto-analysis-recomputed.json
# FP8 替换为 fp8/online，使用相同 review。
# 校准分数可对 campaign_20261116/calibration 或 continuation_20261117/fp8/calibration_fp8
# 使用相同命令与固定 review 重算；calibration_scores.json 只保留这些结果的 scores。
```

重新跑 GPU 实验参见 [5060 环境说明](../../../docker/5060/README.md)；先验证输入、GPU 和 smoke，
使用本目录 `plans/` 中的实际计划与新的输出目录。FP8 必须使用 JIT 镜像并重新检查可用性。
默认 `plans/rtx5060/online.json` 是初始探索网格，不是本报告最终在线网格。
验证记录见 [publication_checks.json](provenance/publication_checks.json)。
