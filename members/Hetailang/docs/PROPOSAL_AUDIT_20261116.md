# Proposal 实验完成情况核对

核对日期：2026-11-16（北京时间）。范围：远程全部六个分支、已提交计划与结果、H100 本地保留日志。**尚未完成 proposal 的全部实验；已完成的主体是 vLLM、InstructCoder、固定 k、显存预算与普通/FP8 KV 的部分组合。** 运行完成、启动不可行、统计有效和结论可用是不同状态，不能用一个“完成率”替代。

本次已执行 `git fetch origin --prune`，并将当前 `h100_zhw` 与其 upstream 做 fast-forward-only 同步，返回 Already up to date。当前工作分支仍为 `h100_zhw`。下述其他分支通过远程提交对象核对。`docs/proposal.tex` 在当前分支和最新 main 的 blob 均为 `3b846cad628214718ec9fa84f514a273cba1337a`，尚未修改为缩减后的实验范围。

## 远程更新与分支覆盖

| 分支 | 核对提交 | 结果与合并状态 |
| --- | --- | --- |
| `main` | `a779a45`，11 月 8 日 | 已合并 H100、H200、4060、第一版 2080 Ti 和新版 3090 Tier A 结果；新增 [补测审计][reruns]。 |
| `h100_zhw` | `9b15013`，11 月 7 日 | H100 的 425 个有效运行测量点、20 个容量排除点、PPT 均已进入 main；无后续补测提交。 |
| `feat_zxl` | `4e0a4f7`，11 月 6 日 | H200 的 13 个报告组已进入 main；4090D/B300 为计划，未见实测结果。 |
| `feat/cqh-4060` | `ad5aa66`，11 月 8 日 | AWQ 普通/FP8 KV、闭环/在线、1.5K 提示压力和部分三次复测，已进入 main。 |
| `qwen3-4b-target` | `3574ad1`，10 月 29 日 | 早期 3090 的 Qwen3-4B 服务实验，已进入 main。新的 8B/AWQ Tier A 结果另由 `63b4bfc` 合入 main，不能只看此旧分支。 |
| `2080ti_lsc_v2` | `ea98b86`，11 月 14 日 | **比 main 多 1 个提交、44 个新增文件**。增加 36 个 compiled AWQ 在线点、同配置 SLO 校准，以及逐 rate 独立服务的 Suffix 缓存开/关对照。该提交尚未进入 main。 |

分支 SHA、计数和核对证据见 [audit.json](../summaries/proposal_audit_20261116/audit.json)。分支上的复制快照不能再算一份独立实验。

## 对照 proposal 逐项判断

依据 [proposal][proposal] 第 76–80、93–121、126–158 行；“未见结果”指本次所有远程分支和本地 H100 结果中没有可核验的已完成结果，不推断其他成员未提交的机器状态。

| 要求 | 当前证据 | 判断与缺口 |
| --- | --- | --- |
| O1：可复现 SD×KV 基准及 τ、c、S | vLLM runner、计划、环境记录、CSV、`speedup.py` 已有，H100 原始请求仍在本机 | 主体已实现，但不覆盖全部 KV/工作负载；有效完成不等于算法正确性已验证。 |
| AR、n-gram、Suffix、Draft、EAGLE-3、DFlash 与固定 k | H100/H200 有主要 k 扫描；3090/2080 Ti/4060 有部分对应实测和失败记录 | 部分完成。32B 无 DFlash 头；4060 神经 drafter 启动不可行；3090 draft k8 启动失败。Suffix 与 AWQ+DFlash 还需按下节复核。 |
| fixed-off / fixed-on / dynamic SD 比较 | AR 与固定方法实测；`speedup.py` 有逐 B 最优的 oracle envelope | **缺实际动态策略和在线切换实验**。离线取最大值不是动态策略运行结果。 |
| prefix caching on/off × 各 SD | 3090 有 AR prefix-cache 启动 smoke；正式主矩阵通常关闭 prefix cache | **缺正式性能交叉矩阵**，也与 proposal 的 production-default baseline 有偏离。Suffix 自己的缓存开关不等于 prefix-cache 开关。 |
| GPU-only / CPU offload × 各 SD | launcher 有参数，B300 smoke 有计划 | **未见正式 offload 性能结果**；无多轮/agentic 实测。 |
| 普通 KV / FP8 / INT8 | H100/H200/3090 有普通与 FP8；4060 部分方法有 FP8；2080 Ti 以 auto 为主 | FP8 部分完成，**未见 INT8 KV 实测**；FP8 和受限预算组也未都做完整 k 扫描。AWQ 的 attention backend 差异需控制。 |
| 每种配置均有 offline 和 online | 多卡闭环吞吐；3090/4060 有在线主实验，2080 Ti 新增在线复测 | 部分完成。H100/H200 主要为闭环主矩阵与校准 trace 上的在线网格，缺各 KV/预算的独立 main 在线覆盖。实际 offline 是固定并发循环回放。 |
| SGLang 交叉验证 | [工作计划][working] 和 [B300 计划][b300] 仍列为待开展 | **未见实现/实测结果**。 |
| Tier B：KIVI、SnapKV、StreamingLLM，KV 压缩 2/4/8× | 有文字规划，没有对应 Transformers+kvpress SD 实验结果 | **未完成**：还缺 EAGLE-3/DFlash 的 τ 下降、首次分歧和任务质量曲线。 |
| Tier B：compressed-KV self-drafting | 文字规划 | **未见实测结果**。 |
| Tier C：KV 超过 HBM、逐步经 PCIe 取 KV | 1.5K 提示压力不满足该条件；现有 native prefix-cache offload 的语义也不同 | **Stretch 未完成**，应单独标为扩展目标。 |
| 六张指定卡及自然对照 | 已见 H100、H200、4060、2080 Ti，另有 3090 | **缺 5060、3070 Ti**。3090 的加入不能替代原先 3070 Ti/4060 与 2080 Ti/3070 Ti 自然对照。H100 实测名称为 H100 80GB HBM3、700W，需与 proposal 的 H100 PCIe 硬件描述统一。 |
| 8B-AWQ、8B 全精度、32B BF16 | H100/H200 三种目标齐全，3090 有 8B BF16/AWQ；2080 Ti 有 FP16 AR 基线 | 部分完成。2080 Ti **未做 FP16 SD 扫描**；Hopper 8B 使用 BF16，与 proposal 的 FP16 要求不完全一致。 |
| SPEED-Bench、MT-Bench、HumanEval、GSM8K/AIME、LongBench v2、LMCache traces | 已提交实测集中于 InstructCoder；其他 loader/评分器存在 | **未见所列数据集的正式实测矩阵**。支持读取数据不等于已经完成实验。 |
| 输入 1K/8K/32K，输出 256/2K，temperature 0/0.7 | 主 trace 以短提示为主；部分 1.5K padding；主实验输出上限 1024，greedy | **缺规定长度与温度网格**。1.5K padding 不能替代 8K/32K 真实长上下文。 |
| 每格 warm-up 后 3 次运行 | 3090 有多次/多 arrival schedules；4060 的 6 个 AR/Suffix 格各做 3 次，共 18 行 | **未普遍满足**。H100/H200 和多数 2080 Ti 点仍为单次保留测量。 |
| 固定 SLO：p90 TPOT≤100ms、TTFT≤2s | 当前多采用各卡 AR 低载中位数倍数得到的 TTFT/平均 TPOT 阈值 | **协议已偏离且缺统一对照统计**；不能直接把各卡 goodput 排成统一 SLA 的硬件名次。 |
| greedy token-for-token、accuracy、first divergence | 3090 有 AR-vs-AR 与 SD-vs-AR 一致性分析；`score.py` 存在 | 部分完成。3090 并非逐 token 全匹配；缺各目标/FP8 下的任务质量和 Tier B 分歧结果。零请求错误不等于质量通过。 |
| O4：容量与执行成本分离、跨 GPU 预测 B*、决策指南 | 有显存 ceiling、3090 等 KV-token 诊断、H200/4060 step-time 拟合与跨卡报告 | 部分完成。H100/H200 的总显存 ceiling 不等于严格相同 target KV token 池；模型实际采用 sum surrogate，未见留出 GPU 的预测误差验证；报告仍有下述数据混用和异常结论。 |

不可行配置应进入兼容性矩阵并解释原因，不需要把物理不可行点硬跑成“成功”。但它们也不能计作完成的性能测量。原 proposal 的部分目标可以通过组内确认缩减；目前仓库中的 proposal 并未作这种修订。

## 新的补测和仍未解决的问题

### H100 与 H200

最新 main 的 [11 月 8 日审计][reruns] 对 Suffix 跨 cell 复用响应缓存、AWQ+DFlash 异常提出了补测要求。在本次远程核对时，H100 与 H200 的远程分支均没有其后的修复/复测提交，本机 H100 目录也只见 11 月 5–7 日原有作业。随后启动的本机实验单独记录在 [11 月 16 日受控补测](H100_REVIEW_RETESTS_20261116.md)；以下清单保留核对当时的状态。

**后续执行结果：H100 已新增 27 次有效测量。** 其中 Suffix 的 8B BF16、k16、B64/B256 每格独立启动并做缓存开/关与 AR 三次配对，旧高并发优势未复现；DFlash 完成 compiled/eager 诊断及量化×dtype 四格对照，精度相关差异得到缩小定位。此次没有覆盖所有历史 Suffix/AWQ 点或其他 proposal 缺项，67 行历史复核清单因此保留，不作为当前未执行作业的精确计数。

- **H100 Suffix：** 57 个有效记录，其中 **45 个 B>1 的非首点**，涉及跨并发共享 Suffix 缓存。应每点独立启动、控制 trace 内重复，并做 global suffix cache 开/关对照，再更新“高并发 Suffix 最优”的结论。其余 12 个首点也仍需要重复实验和工作负载边界说明。
- **H100 AWQ+DFlash：** 共 **22 点**：全卡普通 KV 10 点、22 GiB 4 点、在线校准 8 点。接受长度随负载降至约 1 是观测事实；原因尚未被证实。按最新项目审计，这些点应标为“异常待定位”，暂不作为方法加速/失效的最终结论。先用 compiled/eager 对照和服务日志排查，解决后才重测；BF16 DFlash 不因此整体作废。
- **32B 容量影响：** H100 高并发出现抢占，不能把它与 H200 无抢占的全卡结果解释成纯带宽/算力差距。`m80` 的 20 个容量排除点仍合理保留；80 GiB 大于本卡 79.647 GiB 可见容量。
- **报告与 PPT：** 本项目保留的 **11 月 7 日版本**是当时测量的记录。后续正式版需更新 AWQ+DFlash 标注、Suffix 最优表、复测统计及模型/预算比较条件，不能因运行日志完整就直接沿用所有 headline。

需要复核的 67 行已单独列入 [h100_cells_needing_review.csv](../summaries/proposal_audit_20261116/h100_cells_needing_review.csv)。该清单增加结论使用限制，不覆盖原 CSV 中表示运行完成的 `measurement_valid` 字段。

### 2080 Ti 新分支已补的内容

[11 月 14 日提交的在线重测][2080report] 已统一 compiled/CUDA-graph 执行模式、4096 batched tokens，并在相同服务器设置下重新校准 SLO（TTFT 0.407s、TPOT 19.0ms）。核验 [实际计划][2080plan]、[CSV][2080csv] 和 run log：32 个服务 entry 均 healthy，36 个正式 rate cell 的 errors 与 unfinished 均为 0。

AR、n-gram、EAGLE-3、Draft 各 6 点；Suffix 正常缓存和关闭缓存各 6 点，且每个 rate 单独启动服务。它补上了原 eager/compiled 混用及在线 Suffix 对照的关键缺陷，不能继续把这部分全部列为“未补测”。但旧闭环 Suffix、FP16 SD、INT8、全格重复等仍未补齐。

该分支 manifest 宣称的 `scripts/finalize_awq_online_rerun.py`、`scripts/bench/`、`online_summaries/`、`provenance/` 等路径未随该提交出现；根目录有实际 plan、CSV、校准 JSON、运行日志和报告，可核验主要结果，完整复现打包仍需整理。旧 `out 3/` 与新根目录文件也要避免混用。

### 4060 复测与审计文字存在需要澄清的地方

不能直接照抄 11 月 8 日审计中“4060 所有 Suffix 收益都因跨 cell 缓存作废”的说法。检查现有 [sd_best_repeat 计划][4060repeat]、`sd_competing_repeat.json` 和 `microbench_auto_b256.json`，Suffix 的这些复测服务每个只有一个 B，已经隔离了跨 B 缓存；B16/64 的 12 个 Suffix 复测记录是 4 格×3 次。原 `microbench_auto`、FP8 和多 rate 在线计划仍共享服务，需分别判断。

这些独立服务复测仍没有完整的缓存关闭配对及原始请求唯一性审计，因此保留“部分控制已完成、仍待统一复核”的状态，不一概认定已经解决所有 Suffix 问题。

### 跨硬件总报告尚未更新到正确的 3090 8B 结果

[跨硬件报告][cross] 仍写 3090 B1 AR=83.5 token/s、EAGLE-3 k3=1.87×，并声称没有 B256；这些来自 **Qwen3-4B** 的旧数据。main 已有[真正的 3090 8B/AWQ Tier A 结果][3090]：AWQ B1 AR 约 129 token/s、EAGLE-3 k2 约 1.43×，且有 B256。必须重新生成相同模型的跨卡表，不能只补一句免责声明。

## 本次补齐的 H100 输出上限统计

从 425 个测量点的原始 `requests.jsonl` 逐行读取，并逐格核对保留请求数与原 CSV 一致；共 **228,258 条记录**，无缺失文件。共有 **9,827 条 completion_tokens=1024**；按 `finish_reason=length` 则计为 **9,804 条**。两种口径分别保留，不将触及上限直接等同于因长度限制结束。

| 目标 | 保留请求数 | 恰好达到 1024 tokens | 比例 |
| --- | ---: | ---: | ---: |
| Qwen3-8B-AWQ | 95,228 | 4,839 | 5.08% |
| Qwen3-8B BF16 | 104,150 | 4,222 | 4.05% |
| Qwen3-32B BF16 | 28,880 | 766 | 2.65% |

此表涵盖 warmup、测量窗口和 drain 的全部保留请求，且包含重复回放；是描述性汇总，不是各配置等权平均，也不是模型质量分数。逐格口径见 [h100_output_cap_by_cell.csv](../summaries/proposal_audit_20261116/h100_output_cap_by_cell.csv) 和 [统计说明](../summaries/proposal_audit_20261116/h100_output_cap_audit.json)。这补上了最新审计的一项统计缺口，不代表完成 2K 输出实验。

## 建议推进顺序

1. **先修正现有证据。** H100/H200 优先重测受影响的 Suffix，定位 AWQ+DFlash；跨卡报告换用正确 3090 8B 数据，纳入 2080 Ti 新在线结果，统一标注抢占与单次测量。将 4060 单点复测与旧多点复用服务分开审核。
2. **完成核心服务实验。** 主结论配置至少三次独立运行/arrival seeds；H100/H200 做独立 main 在线扫描并细化饱和附近 rate；统一执行模式、SLO 口径和实际 KV 容量记录。
3. **决定如何兑现 proposal。** 若保持原范围，需增加 prefix/offload 的代表性多轮矩阵、真实动态策略、SGLang、跨任务与长度/温度网格、Tier B 和缺失硬件。若收缩范围，应明确写入修订版 proposal/最终报告；Tier C 可以按 stretch 未完成报告，但不能把 Tier A/B 缺口一并算作已完成。

[proposal]: https://github.com/EnderMio/CSCI5540_Project/blob/a779a450dbb95a951f5d09bb47ad016101b37ae0/docs/proposal.tex
[working]: https://github.com/EnderMio/CSCI5540_Project/blob/a779a450dbb95a951f5d09bb47ad016101b37ae0/docs/PLAN.md
[b300]: https://github.com/EnderMio/CSCI5540_Project/blob/a779a450dbb95a951f5d09bb47ad016101b37ae0/docs/B300_PLAN.md
[reruns]: https://github.com/EnderMio/CSCI5540_Project/blob/a779a450dbb95a951f5d09bb47ad016101b37ae0/docs/RERUNS_20261108.md
[2080report]: https://github.com/EnderMio/CSCI5540_Project/blob/ea98b865c8117e8661daad3b9fae1777e63df430/REPORT_SICHENG_LENG_2080TI.md
[2080plan]: https://github.com/EnderMio/CSCI5540_Project/blob/ea98b865c8117e8661daad3b9fae1777e63df430/plan_awq_online_2080ti_compile4096.json
[2080csv]: https://github.com/EnderMio/CSCI5540_Project/blob/ea98b865c8117e8661daad3b9fae1777e63df430/awq_online_2080ti_compile4096_cells.csv
[4060repeat]: https://github.com/EnderMio/CSCI5540_Project/blob/a779a450dbb95a951f5d09bb47ad016101b37ae0/plans/rtx4060/sd_best_repeat.json
[cross]: https://github.com/EnderMio/CSCI5540_Project/blob/a779a450dbb95a951f5d09bb47ad016101b37ae0/docs/CROSS_HARDWARE_SPECULATIVE_DECODING_REPORT.md
[3090]: https://github.com/EnderMio/CSCI5540_Project/blob/a779a450dbb95a951f5d09bb47ad016101b37ae0/members/EnderMio/docs/TIER_A_3090_20261030.md
