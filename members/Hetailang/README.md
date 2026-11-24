# Hetailang 的 H100 实验

> **RTX 5060 新增结果（2026-11-18）：** [443 组测量/校准汇总与复现记录](rtx5060/README.md)。下文保留原 H100 实验索引。

在一张 NVIDIA H100 80GB HBM3 上复现 H200 已提交的投机解码实验，工作分支为 `h100_zhw`。截至 2026-11-07，13 组、445 个参考配置中，**425 点通过运行检查，20 点因物理显存不足而排除**。11 月后续审计要求复核其中的 Suffix 缓存效应和 AWQ+DFlash 异常；运行完成不等于这些结论已经验证，也不等于 proposal 的全部实验已经完成。

**2026-11-16 已完成 27 次受控补测。** DFlash 的四格对照显示接受长度随 FP16/BF16 设置明显变化；无重复请求、每格独立启动的 Suffix 在 B64/B256 的三轮复测均未超过 AR。最新结论、复现材料和范围限制见 [补测报告](docs/H100_REVIEW_RETESTS_20261116.md)。

## 查询结果

| 想查什么 | 文件 |
| --- | --- |
| 主要结论、配置覆盖、最佳方法、跨卡比较限制 | [整体结果报告](docs/H100_RESULTS_20261107.md) |
| 每个配置的 H100/H200 吞吐量、延迟、KV、抢占和有效性 | [cells.csv](summaries/h100_overall_20261107/cells.csv) |
| 各组完成数量与异常统计 | [groups.csv](summaries/h100_overall_20261107/groups.csv) |
| 各组各并发的最佳吞吐方法 | [best_per_plan.csv](summaries/h100_overall_20261107/best_per_plan.csv) |
| 同模型、同方法、同 k 的普通/FP8 KV 对照 | [fp8_pairs.csv](summaries/h100_overall_20261107/fp8_pairs.csv) |
| 开放环路负载与 SLO | [calibration_capacity.csv](summaries/h100_overall_20261107/calibration_capacity.csv) |
| CSV 字段、单位、筛选方式 | [表格说明](summaries/h100_overall_20261107/README.md) |
| 全卡加速比图 | [PNG](summaries/h100_overall_20261107/full_card_speedup.png) / [PDF](summaries/h100_overall_20261107/full_card_speedup.pdf) |
| 对应 H200 总结页的三页英文 PPT 与四张独立图 | [幻灯片与图像](slides/README.md) |
| 2026-11-16 全部分支与 proposal 完成情况、需补测清单 | [实验覆盖核对](docs/PROPOSAL_AUDIT_20261116.md) |
| 2026-11-16 本机 H100 接受率诊断与 Suffix 缓存对照 | [受控补测](docs/H100_REVIEW_RETESTS_20261116.md) |
| 原始作业环境、源码指纹、数据和模型来源 | [复现记录](provenance/runs.json) |
| 11 月 16 日实际 plan、环境、源码快照与完整性校验 | [补测复现包](provenance/review_retests_20261116/README.md) |
| H200 参考计划及 SHA-256 | [manifest.json](plans/h200_comparison/manifest.json) |
| 2026-11-07 远程配置核对 | [核对记录](summaries/h100_remote_audit_20261107.json) |

`h100_overall_20261107` 保存 11 月 7 日的完整参考矩阵；使用其中的结论时，请同时查看后续审计和受控补测。新旧协议的测量不能直接合并为重复实验。较早的 `tierA_..._analysis` 只覆盖 AWQ 全卡，`awq_m8_retest_..._analysis` 是补测分析，不能将这些目录的行数再加到整体表上。

## 环境与下载

查看表格和报告不需要 GPU 或 Python 环境。重新运行实验需要完整 H100、项目环境和模型；32B 组建议分配 128 GiB 主机内存。以下命令从仓库根目录执行，假定 `uv` 已安装在 `$HOME/.local/bin/uv`：

```bash
h100_uv="$HOME/.local/bin/uv"
h100_python_root="$PWD/.python-runtime"
"$h100_uv" python install 3.11 --install-dir "$h100_python_root"
UV_PYTHON_INSTALL_DIR="$h100_python_root" "$h100_uv" venv \
  --managed-python --python 3.11 --seed --prompt CSCI5540_project .venv
"$h100_uv" pip install --python .venv/bin/python \
  -r members/Hetailang/requirements-lock.txt
.venv/bin/python members/Hetailang/download_assets.py all --dry-run
.venv/bin/python members/Hetailang/download_assets.py all
```

[requirements.txt](requirements.txt) 列出直接依赖，[requirements-lock.txt](requirements-lock.txt) 固定包版本。实测运行环境为 Python 3.11.15、vLLM 0.32.0、torch 2.13.0、CUDA 13.0、driver 580.95.05；安装 Python 包不会安装宿主机 GPU 驱动。

下载使用当前环境的 Hugging Face Hub 缓存（可由 `HF_HUB_CACHE` / `HF_HOME` 指定）；`work/h100/` 保存已验证快照的链接和清单。所有模型与数据 revision 固定在 [download_assets.py](download_assets.py) 中。重复同一下载命令可恢复并校验文件。

## 提交 ACP 作业

ACP 支持填写 Bash 启动命令。模型和环境就绪后，以下命令用于在新目录重跑完整 445 点参考矩阵（含容量排除检查）：

```bash
bash members/Hetailang/run_h100_comparison.sh --group all --list
bash members/Hetailang/run_h100_comparison.sh --group all \
  --out "$PWD/results/h100/new_full_run"
```

运行目录必须是新目录，恢复相同作业才加 `--resume`。`--group extra` 默认跳过 AWQ 普通 KV 全卡 70 点，不能用于新机器上的整套实验。AWQ 8 GiB 冷启动预算失败的专用恢复入口、分组命令、JIT 检查及容量排除规则见 [H100_COMPARISON.md](H100_COMPARISON.md)。多个组应在同一 GPU 上顺序运行。

## 原始记录与重新统计

原始作业位于实验主机 `/data/260010071/CSCI5540_Project/` 下，由 Hetailang 保管：

| 相对目录 | 在最终汇总中的用途 |
| --- | --- |
| `results/h100/tierA_20261105T140729Z_dd021b/` | AWQ 全卡普通 KV，70 个有效点 |
| `results/h100/comparison_extra_ready_20261106/` | 343 个有效点，以及保留的初次失败/容量排除记录 |
| `results/h100/awq_m8_retest_ready_20261107/` | AWQ 8 GiB 补测的 12 个有效点，替代 comparison 中该组失败记录 |

上述历史作业的原始请求文本、逐请求日志、运行器快照、模型、数据、虚拟环境和编译缓存没有上传到 Git。11 月 16 日补测另提供了源码复现包。合作者可直接下载仓库中的 CSV/JSON/图表进行二次分析；需要逐请求重算或检查原始输出时，请向 Hetailang 获取对应作业目录。历史 CSV/JSON 中的绝对路径是原始主机定位信息，在其他机器上不会自动存在。

在拥有这三个作业目录的完整 checkout 中，先导出固定 H200 参考报告，再重算到一个新目录：

```bash
git fetch origin
mkdir -p work/h100/upstream/feat_zxl-4e0a4f7
git archive 4e0a4f7b95afd19e3d02a9236d1b9b80c0daf9c1 reports/h200 \
  | tar -x -C work/h100/upstream/feat_zxl-4e0a4f7
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python members/Hetailang/summarize_h100_results.py \
  --out work/h100/reanalysis
```

该脚本按上表的历史作业目录合并，并校验参考矩阵、实际计划、trace、保留的运行日志和逐点汇总。它不是任意新作业的通用导入器。加 `--plot` 需要所选 Python 另有 `matplotlib`；当前实验 `.venv` 未包含它。已有图表可直接使用。完整统计不等于再次逐行审计全部请求，之前的原始请求审计记录另存于各分析目录。

11 月 5–7 日实验发生在 `8b508c5` 基础上的未提交工作区。每次作业冻结了实际源码，不能仅用这个基础 commit 代表实验代码；[复现记录](provenance/runs.json) 提供实际文件 SHA-256 与仓库路径对应关系。11 月 16 日作业的基础 commit 和冻结源码另见补测复现包。

## 发布检查

11 月 7 日发布前通过 167 项共享代码测试和 39 项 H100 工具测试；重新统计得到的 5 份 CSV 与发布快照逐字节一致。历史检查记录见 [publication_checks_20261107.json](provenance/publication_checks_20261107.json)，11 月 16 日补测检查见补测报告。测试不运行 GPU 实验，其中共享测试需要允许本机 HTTP 端口和测试子进程。

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m unittest discover -s tests -t tests
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m unittest discover -s members/Hetailang/tests
```
