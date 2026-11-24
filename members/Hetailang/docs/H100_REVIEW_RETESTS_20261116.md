# H100 受控补测（2026-11-16）

本轮针对 main 的 `docs/RERUNS_20261108.md` 以及本成员的 [proposal 审计](PROPOSAL_AUDIT_20261116.md) 中两项可疑结果补测。历史 CSV、日志及 11 月 7 日 PPT 保留；它们不自动获得本轮验证。

**本轮 27/27 个 cell 全部完成：初始诊断 5 个、四格精度对照 4 个、Suffix 三轮对照 18 个。** 共保留 26,697 条请求，零请求错误、cell 内重复 ID、trace 耗尽或 KV 抢占；27 次服务清理后显存均为 0 MiB，最终 GPU 空闲。完成状态见 [validation.json](../summaries/review_retests_20261116/validation.json)。

两个主要结论：在本次 H100/vLLM 0.32/B16/k8 配置下，DFlash 的低接受长度跟随 FP16 设置出现，BF16 设置恢复到约 3.9；Suffix 在无重复请求、每格独立启动的 B64/B256 复测中均未超过 AR。这不代表 proposal 的全部实验已完成，也不将历史 67 个待复核记录全部改判为有效结论。

## DFlash：精度对照将问题缩小到 FP16/BF16 路径

四格均为 compiled、B=16、k=8、同一个 DFlash 模型 revision、同一份唯一 trace 和完全相同的 shared-sequential benchmark。每格一次；本表报告绝对吞吐量，没有同精度、同调度的 AR 时不计算加速比。

| 目标权重 | 显式 dtype | tokens/s | 引擎平均接受长度 | τ_obs |
| --- | --- | ---: | ---: | ---: |
| Qwen3-8B-AWQ，4-bit | FP16 | 1,872.54 | 1.287 | 1.283 |
| Qwen3-8B-AWQ，4-bit | BF16 | 5,393.24 | 3.874 | 3.840 |
| 未量化 Qwen3-8B | FP16 | 2,112.30 | 1.244 | 1.242 |
| 未量化 Qwen3-8B | BF16 | 6,292.86 | 3.916 | 3.877 |

AWQ 改用 BF16 后，目标权重仍为 4-bit，目标加草稿的加载占用仍为 7.86 GiB；两种 dtype 均使用 MacheteLinearKernel 和 FLASH_ATTN。未量化模型改用 FP16 也出现低接受长度，因此“AWQ 量化权重本身”不足以解释本次现象；优先排查精度路径更有依据。初始 eager 对照见下一节，它没有使接受率恢复。

为控制不同吞吐量导致的请求子集差异，另对四格共有的 **232 条 prompt** 统计完整响应的 token 数/正增量流式 chunk 数：AWQ FP16/BF16 分别 **1.289 / 3.845**，未量化 FP16/BF16 分别 **1.237 / 3.891**。该子集仍保留差异，输出长度中位数在 435–461 tokens，详见 [dtype_common_prompts.csv](../summaries/review_retests_20261116/dtype_common_prompts.csv)。此离线指标包含预热和 drain，不与上表的窗口 τ_obs 或引擎接受长度混用。

`--dtype` 同时影响目标和继承设置的草稿模型，`kv_cache_dtype=auto` 也跟随模型精度；本轮没有分别隔离这些因素或定位到具体算子。因此结论限定为上述精度设置下的观测，不宣称 FP16 普遍不可用，亦未验证整个 AWQ 网格或任务质量已修复。若将 BF16 用作后续正式设置，须补同精度 AR、独立重复和质量检查，再扩展并发、k、KV 和预算矩阵。

## 初始接受率诊断

B=16，DFlash k=8，单次测量；1,723 条请求，零错误、重复 ID、trace 耗尽或 KV 抢占。

| 目标/计算精度 | 方法/执行模式 | tokens/s | 平均接受长度 | 对同模式 AR 的吞吐比 |
| --- | --- | ---: | ---: | ---: |
| AWQ / FP16 | AR compiled | 2,987.66 | — | 1.00× |
| AWQ / FP16 | DFlash compiled | 1,861.86 | 1.277 | 0.62× |
| AWQ / FP16 | DFlash eager | 975.34 | 1.260 | 未配对 eager AR |
| 未量化 8B / BF16 | AR compiled | 2,215.96 | — | 1.00× |
| 未量化 8B / BF16 | DFlash compiled | 6,281.06 | 3.922 | 2.83× |

这里的接受长度为 `sd_mean_accept_len`。AWQ 低接受率复现，关闭编译和 CUDA Graph 没有使其恢复；同一个 DFlash 模型在 BF16 目标上工作正常。这排除了“只需 enforce-eager 即可恢复”的解释，还不能证明某一个底层算子就是根因。AWQ 两组均采用 MacheteLinearKernel / FLASH_ATTN，日志中的 BF16→FP16 权重转换本身不等于错误。三组 DFlash 的推理期 JIT 告警均出现在前 10 秒预热阶段。

逐 cell 数值见 [cells.csv](../summaries/review_retests_20261116/cells.csv)，重复统计见 [aggregates.csv](../summaries/review_retests_20261116/aggregates.csv)，文本一致性见 [agreement.csv](../summaries/review_retests_20261116/agreement.csv)。

## Suffix：原有高并发优势没有在受控协议中复现

Qwen3-8B BF16、Suffix k=16、普通 KV、全卡预算。每一格独立启动服务，每个配置重复三次；吞吐比按重复编号与同轮 AR 配对。下表的 ± 为三次比值的样本标准差，不是置信区间。

| B | 方法 | 平均 tokens/s | 对 AR 吞吐比，均值 ± SD | 比值范围 | 平均 τ_obs |
| ---: | --- | ---: | ---: | ---: | ---: |
| 64 | AR | 7,497.09 | 1.000× | — | 1.000 |
| 64 | Suffix，cache=10,000 | 7,257.48 | 0.968 ± 0.009× | 0.958–0.973× | 1.779 |
| 64 | Suffix，cache=0 | 6,974.81 | 0.930 ± 0.003× | 0.928–0.933× | 1.466 |
| 256 | AR | 15,265.56 | 1.000× | — | 1.000 |
| 256 | Suffix，cache=10,000 | 9,572.92 | 0.627 ± 0.006× | 0.621–0.633× | 1.795 |
| 256 | Suffix，cache=0 | 10,921.00 | 0.715 ± 0.005× | 0.709–0.720× | 1.462 |

历史 `h100_overall_20261107/cells.csv` 中同目标、全卡普通 KV、k=16 的 B64/B256 结果为 **1.615× / 1.398×**，对应引擎平均接受长度 **3.865 / 11.577**；本轮 cache-on 的平均接受长度为 **1.821 / 1.832**。旧协议使用 800 条循环请求、同一服务跨 B 复用缓存；新协议使用 2,800 条唯一请求且每格重启。协议同时控制了这两项因素，因此不能将全部数值差异唯一归因于某一个开关，但旧版“高并发 Suffix 最优”不能继续作为这一无重复负载的结论。

B256 中 cache-off 的吞吐高于 cache-on，尽管 τ_obs 更低。这是三轮一致的观测，具体开销仍需 profiling。AR 有约 394,400 个 KV tokens，Suffix 约 393,472 个；所有 cell 均无抢占，未见容量压力解释这一差异。Suffix 使用 V1 model runner、AR 使用 V2 的实现差异仍保留，见下文协议。

## 文本一致性与结果边界

在三轮 Suffix 测量中，B64 的 SD-vs-AR 文本完全一致率为 **18.5%–22.2%**，AR-vs-AR 自身重复为 **20.7%–23.0%**；B256 分别为 **97.6%–98.9%** 和 **92.7%–93.8%**。这说明不能把所有文本不一致都归因于投机方法，但也不能据此宣称逐 token 无损已经验证。greedy 下不同运行的批处理与数值路径可能改变输出；本轮没有独立的任务正确率评分。

`agreement.csv` 保留各对照的共有请求数、文本完全一致率、首次不同字符的相对位置。它不等于代码任务正确率、token-level first divergence 或 proposal 的质量评测。

全部 26,697 条记录中，1,123 条 `completion_tokens=1024`（4.21%），1,121 条 `finish_reason=length`。统计包括 warmup 和 drain，两个口径分别保留；触及输出上限不等于任务完成或答案正确。

## 协议

- 单张 H100 80GB HBM3，驱动 580.95.05；Python 3.11.15、vLLM 0.32.0、torch 2.13.0、CUDA 13.0，与旧实验的包版本一致。
- 使用原有固定 revision 的模型；`gpu_util=0.9`、`max_model_len=8192`、`max_num_seqs=256`、KV dtype auto，关闭 prefix caching；其余服务器默认参数沿用旧实验。
- 日志确认 vLLM 0.32 对 Suffix 自动回退到 V1 runner；AR/DFlash 使用 V2。本轮保留默认行为，Suffix 对 AR 的吞吐比包含执行引擎差异，不能全部归因于算法本身。缓存开/关对照均使用 V1。
- InstructCoder main split，seed 5540，2,800 条消息内容互不重复的请求，greedy，最大生成 1,024 tokens。trace SHA-256：`310e018f00939f7b238dbf7646f49d4a24d0ff2cd23e6b2c479430735e72f345`。
- 每 cell 60 秒，前 10 秒不计入吞吐量窗口，最后等待在途请求完成。每个 cell 独立启动和清理服务；初始化编译不计入窗口。本轮没有额外的 start-only warm-up 服务，应核对实际 KV 容量与抢占。
- 新增 `bench/microbench.py --no-repeat`，由 plan 的 `trace_cycle: false` 启用。Suffix 使用所有 worker 共享的顺序请求流。数据耗尽会保留记录并返回失败，不能用降低实际并发后的结果充当有效点。
- 最先启动的 5 组接受率诊断使用冻结代码的“不循环、worker stride”版本；同组的 AR、compiled、eager 均使用相同调度。Suffix 使用随后完善的共享顺序版本，避免某个 worker 提前耗尽自己的数据切片。两个版本均不重复请求，源码分别保存在各作业目录。

## 范围

1. 接受率诊断：B=16，AWQ+DFlash k=8 compiled/eager，BF16+DFlash k=8 compiled，以及 AWQ、BF16 的 compiled AR。此阶段每组一次，主要判断异常是否复现及 eager 是否恢复接受率。
2. 精度诊断：在初始两组 AWQ 都复现低接受长度后，增加 AWQ 权重 + BF16 计算、未量化 8B 权重 + FP16 计算两组 DFlash k=8、B=16 对照。仅用于定位影响因素，没有对应精度的 AR 时不计算加速比。
3. Suffix 受控复测：Qwen3-8B BF16，B=64/256，AR、Suffix k=16 global cache=10,000、Suffix k=16 global cache=0，各 3 次。每次都重新启动服务，并轮换三种方法的顺序。
4. 同调度精度参照：补充 AWQ+FP16 和未量化 8B+BF16 的 DFlash k=8、B=16，均使用与第 2 项完全相同的冻结 replay 代码与 trace，形成“量化/未量化 × FP16/BF16”的 2×2 对照，避免混淆初始诊断的 worker stride 与后续 shared sequential 调度。

在当前 vLLM 配置中，草稿模型继承目标模型的 `dtype`，普通 auto KV 也采用模型 dtype；本轮没有单独隔离这些精度因素。不能把接受率恢复等同于所有并发、k、KV dtype 或版本的完整修复。

`suffix_decoding_max_cached_requests=0` 控制 Suffix 的跨请求响应缓存，保留提示内的 suffix tree；它不是 prefix caching 开关。cache-on 组在单个 cell 中仍可从不同请求之间重复的片段受益，这是允许测量的效果。

这一范围不能替代所有 57 个历史 Suffix 点，也不覆盖完整的 AWQ、32B、FP8、显存 ceiling、在线率网格或 proposal 的其他缺项。

## 运行与复核

在仓库根目录、H100 空闲时顺序执行；`--out` 必须是新目录：

```bash
.venv/bin/python members/Hetailang/run_review_retests.py \
  --phase diagnostic --out results/h100/new_review_diagnostic
.venv/bin/python members/Hetailang/run_review_retests.py \
  --phase dtype-matrix --out results/h100/new_review_dtype_matrix
.venv/bin/python members/Hetailang/run_review_retests.py \
  --phase suffix --repeats 3 --out results/h100/new_review_suffix
```

`--prepare-only` 只校验资产、冻结代码和生成 trace。随后用相同参数加 `--resume` 执行；输入或代码发生变化时拒绝恢复。每个目录保留模型 revision、环境、输入身份、源码及 SHA-256、plan、实际命令、启动日志、请求记录、metrics 和清理结果。

上述可复用入口生成 5+4+18=27 个 cell；本轮实际四格精度对照分为先 2 格、后 2 格，后者复制前者的冻结 benchmark 与 trace。初始 5 格的历史 worker-stride 版本也已单独保留。实际 plan、服务器参数、环境、运行记录、源码压缩包和指纹见 [复现材料](../provenance/review_retests_20261116/README.md)，字段定义见 [表格说明](../summaries/review_retests_20261116/README.md)。

```bash
.venv/bin/python members/Hetailang/analyze_review_retests.py \
  results/h100/review_diagnostic_20261116_v2 \
  results/h100/review_dtype_20261116 \
  results/h100/review_suffix_20261116_v2 \
  results/h100/review_dtype_matched_controls_20261116 \
  --out members/Hetailang/summaries/review_retests_20261116
```

分析器只给相同目标、B、重复编号、执行模式、trace 和调度方式的 AR 配对。eager 诊断没有对应 eager AR，因此不报告相对 compiled AR 的“加速比”。`tau_obs` 来自实际流式输出；`sd_mean_accept_len` 来自引擎接受计数，对 Suffix 会遗漏没有提出草稿的步骤，两者不能混用。

`agreement.csv` 比较相同 prompt 的文本完全一致率，并给出 AR-vs-AR 重复实验对照。它用于数值一致性排查，不等于代码任务正确率或逐 token 无损证明。请求错误、重复 ID、trace 耗尽、输出上限命中、KV 容量及抢占在汇总表中单独记录。

复核通过：27 个 cell 的原始请求检查、四份 trace 指纹及唯一性、全部冻结源码 SHA-256、复现压缩包 CRC；相关 microbench、fake-HTTP、生命周期测试通过，最终补测工具的 5 项测试通过（包含数据耗尽、四格精度完整性、同 prompt 选样与 trace 隔离）。旧 CSV、图和 PPT 保留原版本，引用其 headline 时应同时引用本报告。
