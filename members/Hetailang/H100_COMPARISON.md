# H100 与 H200 完整实验对比运行说明

2026-11-07 状态：合并原 AWQ 全卡实验、comparison 和 AWQ 8 GiB 补测后，425 点有效，20 点因 80 GiB 预算超过本卡容量而排除。阅读结果请从[实验索引](README.md)和[整体结果报告](docs/H100_RESULTS_20261107.md)进入；下文用于复现和恢复作业。

使用 `run_h100_comparison.sh` 在 ACP 的一张 H100 上补跑 H200 已提交的其他实验组。默认保留已完成的 AWQ 普通 KV 全卡结果，新增 12 组、375 个参考测量点；无法满足的显存预算会单独记录。

## ACP 启动命令

选择已有项目环境和模型目录所在的存储，分配一张完整 H100。32B 组需要较多主机内存，建议分配 128 GiB RAM。脚本前台运行，将日志、退出状态和取消信号交给 ACP；不安装依赖、不下载模型。

第一次补跑全部额外实验，填写：

```bash
bash /data/260010071/CSCI5540_Project/members/Hetailang/run_h100_comparison.sh \
  --group extra \
  --out /data/260010071/CSCI5540_Project/results/h100/comparison_extra
```

如果作业中断，使用相同的选择和输出目录，加 `--resume`：

```bash
bash /data/260010071/CSCI5540_Project/members/Hetailang/run_h100_comparison.sh \
  --group extra \
  --out /data/260010071/CSCI5540_Project/results/h100/comparison_extra \
  --resume
```

新作业不能覆盖已有目录。默认 Python 为项目的 `.venv/bin/python`，可用 `H100_PYTHON` 指定其他已配置环境；`--models`、`--data`、`--cache-root`、`--port` 可按 ACP 挂载调整。缓存默认放在节点本地 `/tmp`，原始结果放在 `--out`。

作业时长较紧时可以按组提交，每组用独立输出目录；同一 GPU 上顺序运行：

| `--group` | 内容 | 参考测量点 |
| --- | --- | ---: |
| `extra`（默认） | 以下四类合计 | 375 |
| `full` | 8B BF16、32B BF16，普通 KV 全卡 | 130 |
| `fp8` | AWQ、8B BF16、32B BF16 的 FP8 KV | 80 |
| `memory` | AWQ 8/22 GiB、8B BF16 22 GiB、32B BF16 80 GiB | 80 |
| `calib` | AWQ、8B BF16、32B BF16 的开放环路负载校准 | 85 |
| `all` | extra 加已完成的 AWQ 全卡 70 点，显式要求重跑全套 | 445 |

例如仅补 8B BF16 普通 KV：

```bash
bash /data/260010071/CSCI5540_Project/members/Hetailang/run_h100_comparison.sh \
  --plan tierA_qwen3-8b_full_auto \
  --out /data/260010071/CSCI5540_Project/results/h100/comparison_bf16_8b
```

`--plan` 可以重复使用，会覆盖 `--group` 的选择。`--list` 显示所选配置和数量，不检查模型、不访问 GPU。断点续跑须保持原来的组/计划选择；要换组请使用另一个目录。

## 配置对齐

13 份模板逐字复制自 `feat_zxl` 提交 `4e0a4f7b95afd19e3d02a9236d1b9b80c0daf9c1` 的 **reports/h200 各组 plan.json**，存于 `members/Hetailang/plans/h200_comparison/`。manifest.json 记录每份源文件位置、SHA-256 和参考测量点数。运行不依赖远程 Git、被忽略的 work/h100/upstream 目录或网络连接。

方法、k、并发/到达率、dtype、KV 类型、attention backend、显存预算及调度参数保持原样。执行时只将 trace 改为该次运行的绝对路径，将启动等待上限设为 1800 秒，并在 AR 基线失败后停止该组。

- Tier A：InstructCoder main 分区 800 条，seed=5540；单配置运行 60 秒，前 10 秒不计入吞吐测量，随后等待在途请求完成；每个正式服务前保留 H200 的仅启动预热。
- Calib：同一数据集的独立 calib 分区 2,400 条，seed=5540。按 H200 原始 rates 发送开放环路请求，每个 rate 使用 `max(30, ceil(rate × 60))` 条。这不是固定并发测试，实际排空时间可能超过 60 秒。校准组沿用原计划，没有增加 start-only 预热。
- 三种模型均使用 H200 相同的 Qwen3-8B-AWQ tokenizer 生成 trace；模型 revision 沿用已验证下载清单。启动前检查所需 revision、配置、权重分片存在性及大小；不会重新读取全部大权重进行全量哈希校验。
- 主实验 trace 的 requests.jsonl SHA-256 为 `41847f98e01e540a6d2ff767a37419abc8673fe440e189ef413382d2e82d32bf`；本机生成的 calib trace 为 `eafef5ca3ed5a225a1a364023f7bf1445ebc43d6673982efebebcd5afb54bd89`。

## 容量边界和 H200 已排除的组合

本机 H100 记录的可见总显存为 81,559 MiB，即约 **79.647 GiB**。H200 的 `tierA_qwen3-32b_m80_auto` 要求 **80 GiB**，超出本卡容量。脚本根据实际分配 GPU 的可见显存检查，记录 `infeasible_memory_budget`，保留原始 80 GiB 参数，不将更小预算冒充同一配置。

因此默认 375 个参考点中，有 20 点在这张卡上预计被容量检查排除，最多尝试其余 **355 点**。32B 全卡的某些方法或高负载也可能遇到 KV 不足、抢占或运行失败；这些必须由实际运行记录确定，不提前标记成功或缩小配置。

以下组合在 H200 的已提交性能计划中已被排除，此处同样不列入参考矩阵：

- AWQ + FP8 KV + DFlash：H200 记录 FP16/FP8 attention dtype 不兼容。AWQ FP8 的其他方法保留 `FLASHINFER` backend。
- AWQ 8 GiB 的 EAGLE3、Draft、DFlash：H200 记录显存不足。8 GiB 组只包含 AR、N-gram GPU、Suffix，保留上下文 4096、max_num_seqs=64、max_num_batched_tokens=2048。

这些排除项是对齐已提交实验的范围，不代表在本 H100 上又做了一次可行性验证。AWQ 的 FP8 与普通 KV 对比同时涉及 attention backend 的变化；仅隔离 KV 精度影响还需要同 backend 的额外对照，当前 13 组没有新增这个对照。

## 恢复和 JIT 处理

### 单独复测 AWQ 8 GiB

`run_h100_awq_m8.sh` 只运行 `tierA_qwen3-8b-awq_m8_auto`：AR、N-gram GPU k=2、Suffix k=8，分别测 B=1/4/16/64，共 12 点。使用独立结果目录，保留已完成的整套 comparison 原始结果。ACP 分配一张完整 H100，填写：

```bash
bash /data/260010071/CSCI5540_Project/members/Hetailang/run_h100_awq_m8.sh \
  --out /data/260010071/CSCI5540_Project/results/h100/awq_m8_retest_20261107
```

8 GiB 是实验显存预算，仍需分配完整 GPU。固定上下文 4096、max_num_seqs=64、max_num_batched_tokens=2048、普通 KV、CUDA graphs，以及 60 秒运行/前 10 秒排除的测量窗口。脚本不调整这些配置。

缓存默认复用该节点的 `/tmp/csci5540-h100-runtime-<uid>`，与 comparison 脚本一致；原 ACP 使用 root 时对应 `/tmp/csci5540-h100-runtime-0`。可用 `--cache-root` 指定同一节点上已有的可写缓存。换节点或容器后该缓存可能不存在；脚本会在本次作业内生成缓存，后续启动保持同一路径，不删除缓存。

每个仅启动预热的服务，如果因“至少一个 4096-token 请求所需 KV 超出可用空间”失败，且清理成功，允许保留缓存后自动恢复一次。每个预热服务最多一次此类自动重试，次数记录在 `retest.json`，`--resume` 不重置预算。其他启动错误、正式测量失败、JIT 重跑后仍受污染、GPU 清理失败或取消信号，不触发这类重试。原有 comparison 的 JIT 检查和最多一次测量重跑仍保留。

作业中断时，对**这个专用目录**使用相同命令并加 `--resume`；CPU 预检查可加 `--prepare-only`，之后在 ACP 去掉该参数、加 `--resume`。`--list` 仅列出 12 点，不读取模型或访问 GPU。专用脚本拒绝将原来的 375 点 comparison 目录用作恢复目标。

结果文件仍使用下文的 `status.json`、`reports/cells.csv` 和 `runs/<计划名>/` 结构，额外保存 `retest.json`（重试原因与次数）及 `retest_source/`（专用入口快照）。首轮失败日志由运行器归档保留。完整通过返回 0，仍失败返回非零；AR 预热再次失败时，该组后续服务保留为基线失败后的跳过，不将它们算成已测失败。正式对比时把本目录有效的 12 点补入原矩阵，不重复计数；原 comparison 汇总不会自动被改写。

### 通用恢复

每次运行保存冻结的 bench 源码、运行器、配置、输入指纹和 trace 哈希。`--resume` 会拒绝修改过的代码、数据、模型清单或 trace，并检查 Python、包版本、CUDA、GPU 型号/驱动/显存/功率设置。允许 ACP 更换同配置 GPU 的 UUID。

恢复以完整服务为单位。被中断或结果文件缺失的服务会重跑，并重新执行相应 start-only 预热。旧目录由 bench/run_cells.py 移入该组的 attempts 子目录，原始记录保留。已经完成的其他服务会复用。

H200 曾发现 FlashInfer 在首批请求中编译内核。脚本扫描服务就绪后、关闭前的编译/JIT 标记；若出现，保留首轮证据，在缓存就绪后自动重跑受影响的服务一次。第二轮仍检测到标记时，该服务被标为需要重跑，其测量值不计入有效结果。日志扫描不能替代完整性能追踪。

人工检查发现其他需要复测的配置时，可明确指定，例如：

```bash
bash /data/260010071/CSCI5540_Project/members/Hetailang/run_h100_comparison.sh \
  --group extra \
  --out /data/260010071/CSCI5540_Project/results/h100/comparison_extra \
  --resume \
  --rerun-server tierA_qwen3-8b-awq_full_fp8/suffix_k8_full_fp8
```

普通方法启动失败或请求失败会留在结果中，在完成该组后继续其他独立组。AR 基线失败会停止该组；GPU 无法释放、端口残留或 runner 内部错误会停止整套任务。不会按进程名称清理其他人的 GPU 作业。

## 结果文件与解释

`--out` 下保存：

- `status.json`：总体和逐组状态；仅所有参考组通过时 `complete=true`。
- `runs/<计划名>/`：逐服务、逐 conc/rate 的请求、metrics、日志和原始汇总。
- `reports/cells.csv`：每个参考测量点一行，包括未运行、失败和容量排除项；区分 `transport_valid` 和 `measurement_valid`。只有有效 Tier A 数据且同组同并发 AR 有效时才计算加速比。
- `reports/summary.json`：预期/有效点数、逐组状态及全部行。
- 成功的 Tier A 组提供 `speedup.md`；成功的校准组提供 `calibration.json` 和 `calibration.md`，包含 tight/primary/loose 三套 SLO。
- `source/`、`inputs.json`、`source_sha256.json`、`reference.json`、`environment.json`、`traces/`：复现与恢复需要的记录。

全通过退出码为 0；若只有明确的物理显存预算排除，也退出 0，但状态为 `finished_with_exclusions` 且 `complete=false`。其他不完整/失败退出非零；不能仅凭 ACP 的退出码将所有参考点算为成功。

Calib 的 CSV 展示 primary SLO 的统计，完整三套阈值在 calibration.json 中。阈值取本卡 AR 最低到达率的延迟中位数，再乘固定系数，与 H200 使用同一规则；两卡各自校准得到的绝对 SLO 不一定相等。跨卡比较 goodput 时要同时查看阈值。

全卡 90% 显存设置依然具有 H100/H200 物理容量差异。Tier A 数据需结合 KV 使用率、抢占和完成窗口内样本数解读；无完整窗口请求时，延迟分位数保持缺失。每个配置单轮测量，JIT 首轮被重跑时不作为独立重复样本合并。

## 本地检查

不使用 GPU 地检查全部额外配置、模型文件和 trace：

```bash
bash members/Hetailang/run_h100_comparison.sh --list
bash members/Hetailang/run_h100_comparison.sh --prepare-only \
  --out /data/260010071/CSCI5540_Project/results/h100/comparison_prepared
```

随后在 ACP 上用同一输出目录加 `--resume`，去掉 `--prepare-only` 即可正式运行。准备后若修改了运行器代码，必须重新准备新的目录。

无 GPU 自动检查：

```bash
.venv/bin/python -m unittest discover -s members/Hetailang/tests -p 'test_*experiments.py' -v
.venv/bin/python -m unittest discover -s members/Hetailang/tests -p 'test_awq_m8_retest.py' -v
bash -n members/Hetailang/run_h100_comparison.sh
bash -n members/Hetailang/run_h100_awq_m8.sh
```

开发验证包含真实 tokenizer 生成两个 trace，以及合成请求经真实 calibrate.py 生成校准汇总。ACP 正式运行及 AWQ 8 GiB 补测现已完成，逐组状态与实际覆盖范围见[整体结果报告](docs/H100_RESULTS_20261107.md)。
