# 2026-11-16 H100 受控补测表格

结论与协议见 [补测报告](../../docs/H100_REVIEW_RETESTS_20261116.md)。本目录单独保存受控复测，不与 11 月 7 日的历史数据合并为重复样本。

| 文件 | 用途 |
| --- | --- |
| [cells.csv](cells.csv) | 每个新启动服务的一次测量，包含实际参数、请求检查、吞吐量、接受长度、显存容量和清理结果。 |
| [aggregates.csv](aggregates.csv) | 有效测量按 run、目标、dtype、方法、k、B、执行模式和缓存设置聚合；输出均值、最小值、最大值、样本标准差。 |
| [agreement.csv](agreement.csv) | 相同 prompt 的 SD-vs-AR 文本一致性及 AR-vs-AR 重复运行对照。 |
| [dtype_common_prompts.csv](dtype_common_prompts.csv) | 四格精度对照在共有 prompt 上的每个正增量流式 chunk 平均 token 数，控制快慢方法消费的请求子集差异。 |
| [validation.json](validation.json) | 四个原始作业的完成状态、计划/有效测量数、请求数和错误检查。 |

`tokens_per_s` 是第 10–60 秒的流式输出 token 吞吐量；`requests` 包括预热、测量窗口和最后 drain 的全部保留请求。`B` 是闭环客户端并发上限，实际服务并发均值另见 `running_mean`。

`speedup` 仅配对同一 run、目标、dtype、B、重复编号、compiled/eager、trace SHA 和 replay 调度的 AR。它是吞吐量比，不是单请求延迟比。重复统计使用每次配对比值的均值；单次测量的标准差为空。四格精度对照没有同精度、同调度的 AR，故不填加速比。

`dtype=auto` 的实际精度为 AWQ→FP16、未量化 Qwen3-8B→BF16，已核对服务日志。显式 dtype 同时影响目标、继承该设置的 DFlash 草稿模型及 auto KV 的精度；AWQ 权重仍是 4-bit。`model_runner` 指 vLLM 的模型执行器版本，不是引擎名称：日志中的 “V1 LLM engine” 可以使用 Model Runner V2。

`tau_obs` 是测量窗口内每个流式提交步骤的平均 token 数；`sd_mean_accept_len` 是引擎草稿计数定义的接受长度（含验证步骤提交的 token）。Suffix 没有提出草稿的步骤不计入后一指标的分母，不能将两个指标互换。

`valid` 表示服务正常、全部请求返回有效非空文本、清理成功、ID 不重复且 trace 未耗尽。它不是任务准确率认证。`output_cap_hits` 按 `completion_tokens=1024` 计数，`finish_length` 按 `finish_reason=length` 计数，两个口径分别保留。

`agreement.csv` 的 `n` 是两个 cell 共有的请求数；`exact` 为文本完全一致比例；`first_diff_median` 是不一致文本的首个不同字符位置除以较长文本长度的中位数。它不是 token 位置或任务评分，也不能独自证明数值差异的原因。

`dtype_common_prompts.csv` 只在同 trace、调度、k、B、重复编号和执行模式下的四格显式 dtype 对照齐全时生成。`tokens_per_positive_chunk` 按四组共有 ID 的完整输出 token 总数除以正 token 增量 chunk 总数计算，包含 warmup/drain；它不是测量窗口的 `tau_obs`、引擎平均接受长度或加速比。共有 ID 的 SHA-256、样本数、输出长度和上限命中另列，便于检查选样。

实际源码、命令、模型 revision 和逐 cell 汇总见 [复现包](../../provenance/review_retests_20261116/README.md)。要从逐请求数据重新生成 CSV，请使用补测报告中的四目录分析命令；原始请求保存在实验主机，不包含在仓库中。
