# RTX 5060 本机设置

对应物理 RTX 5060 8 GB 的保守起始配置。完整参数、计划范围和已完成的主机检查见 [RTX5060_SETUP.md](../../docs/RTX5060_SETUP.md)。2026-11-18 本轮实验已完成，见 [结果与复现记录](../../members/Hetailang/rtx5060/README.md)。

## Windows 环境准备

本机已于 2026-11-16 安装 WSL 3.0.5、Ubuntu 24.04 和 Docker Desktop 4.99.0，并通过容器 GPU 验证。以下安装步骤保留供其他机器复现。vLLM 的官方 GPU 安装说明要求 Linux；本项目选择 WSL2 + Docker Desktop 的 Linux 容器路线。

1. 在管理员 PowerShell 中运行 `wsl --install -d Ubuntu-24.04`，按系统要求重启，再完成 Ubuntu 用户初始化。
2. 安装 Docker Desktop，启用 WSL2 后端及 Ubuntu 集成。驱动使用 Windows NVIDIA 驱动，不在 WSL 内另装 Linux 显卡驱动。
3. 在 Ubuntu 中确认 `nvidia-smi` 和 `docker version` 成功。把仓库放在 WSL 的 Linux 文件系统内更利于容器缓存和文件访问；当前 Windows 仓库也可以通过 `/mnt/c/...` 访问。

本机无需重复上述安装。模型和数据目录通过本地 `.env` 配置；不要提交包含本机路径或代理信息的 `.env`。容器 CUDA 小型运算已验证，AWQ/FP8 的实际模型可行性仍以 smoke 为准。

## 准备输入与镜像

以下命令均在 Ubuntu/WSL2、仓库根目录中运行。下载目标模型与三种 drafter 约需 10.5 GB 模型权重，另需镜像、缓存和运行输出空间。

```bash
# 本机已安装 python3、curl 和 aria2。
export HF_ROOT="$HOME/csci5540-inputs"
export HF_ENDPOINT=https://huggingface.co
bash scripts/stage_rtx4060_inputs.sh
test -f docker/5060/.env || cp docker/5060/.env.example docker/5060/.env
# 本机 .env 已配置好；新机器需把 MODEL_DIR 和 DATA_DIR 写成展开后的绝对路径。
docker compose --env-file docker/5060/.env -f docker/5060/compose.yaml build
docker compose --env-file docker/5060/.env -f docker/5060/compose.yaml run --rm bench
```

复用 4060 的下载脚本是为了保持模型 revision 一致；它生成的 `rtx4060-inputs.sha256` 是输入清单名称，不是 5060 的实验结果。预期权重和数据 SHA256 见 `plans/rtx5060/input_manifest.json`。下载后还需核对这些预期值，不能只检查文件大小。

镜像沿用仓库的 Python 3.12、PyTorch 2.13.0、vLLM 0.32.0、CUDA 13.0 和 arctic-inference 0.3.0，并增加源码构建需要的编译工具与 Python 开发头文件。这里只固定主要运行包；实际完整依赖以构建后的 `pip freeze` 为准。构建失败或 CUDA 检查失败时保留错误，不自动更换版本。

本机镜像已构建，完整依赖版本和验证结果保存在 `results/rtx5060/`。Compose 的 `.env` 已配置本机路径、官方 PyPI 和 Docker 内部代理；后续重建可直接运行上面的 Compose build 命令。

镜像按照 `vllm download-kernels --dry-run` 给出的官方安装计划，安装与 FlashInfer 版本及 CUDA 13.0 匹配的 cubin/JIT 缓存包。GPU 预检实际执行 PyTorch 矩阵运算和 vLLM、FlashInfer RMSNorm。生成缓存保存在 Compose 的持久卷中。

## 自动连续执行

`scripts/run_rtx5060_campaign.py` 会依次校验固定版本输入的大小与 SHA256、检查 GPU、生成请求集、运行全部 smoke，再按 auto/fp8 分别筛选可用配置，运行三次离线实验和负载校准。Suffix 的跨请求缓存开/关分别筛选；每种 KV 必须先有通过的 AR 基线。DFlash-on-AWQ 仅保留诊断，原因见 `docs/RERUNS_20261108.md`。在线到达率留待分析真实校准结果后确定。

```bash
docker compose --env-file docker/5060/.env -f docker/5060/compose.yaml run -d --no-deps \
  --name csci5540-5060-campaign-20261116 \
  -e RTX5060_IMAGE_ID="$(docker image inspect csci5540-5060:vllm032-torch213-cu130 --format '{{.Id}}')" \
  bench python scripts/run_rtx5060_campaign.py --out results/rtx5060/campaign_20261116
docker logs -f csci5540-5060-campaign-20261116
# 如需中断，给实验进程充分的时间保存记录并释放 GPU：
docker stop -t 180 csci5540-5060-campaign-20261116
# 代码和镜像保持一致时，可继续已有任务；已通过的 cell 会复用：
docker start csci5540-5060-campaign-20261116
```

状态保存在 `campaign-status.json`，筛选依据保存在 `selection.json`，每阶段保留完整日志。输入指纹、源代码快照和镜像 ID 一起保存；代码或镜像变化时必须使用新的输出目录，避免混合结果。全网格需要长时间运行，关闭终端后容器仍会继续，关机或停止 Docker 会中断。

## 手动启动顺序

### 2026-11-17 后续实验

首轮完成 135 组离线测量及 20 组校准。校准分析记录在
`results/rtx5060/continuation_20261117/calibration-review.json`。固定主 SLO 为 TTFT
0.624682 秒、TPOT 0.0477503 秒/token，另保留 tight/loose 敏感性设置。
AR 在 0.4 req/s 时 SLO 达成率降至 65.2%，0.8 时为 14.7%；其他可行方法在 0.8
时为 17.6%–32.4%。因此正式在线选择 0.05/0.2/0.3/0.4/0.6/0.8 req/s，增加过渡区域密度。
三次重复共 72 组（AR、n-gram、Suffix 缓存关闭/开启）。原有配置及原始记录保留。

`scripts/continue_rtx5060.py --phase auto --out results/rtx5060/continuation_20261117/auto`
使用原镜像接着跑在线。`--phase fp8 --out results/rtx5060/continuation_20261117/fp8`
在修复镜像内重新检查全部 FP8 方法，只有通过实际请求的配置进入三次离线、校准及在线测量。
两阶段必须串行。本次后台队列已于 2026-11-18 04:39（北京时间）完成并释放防休眠状态。

原镜像缺少 `/usr/local/cuda/bin/nvcc`，未命中的 FlashInfer XQA 内核无法编译。
`Dockerfile.jit` 和 `compose.jit.yaml` 提供独立的 `-jit` 镜像，安装 CUDA 13.0 编译器和开发头文件。
APT 同时更新了部分 CUDA 13.0 系统依赖；完整版本记录在镜像
`/opt/experiment/jit-system-packages.txt`，因此修复阶段重新测量 AR 基线，结果与原镜像分开保存。
不把这次编译器缺失解释为显卡不支持 FP8。

每阶段保存镜像 ID、源代码快照、输入校验、逐请求记录、GPU 遥测和最终 `analysis.json`。
分析使用固定 SLO，并按同一 trace/到达率比较 SD 与 AR 输出，同时保留 AR 不同负载的对照。
这只是 greedy 输出一致性检查，InstructCoder 此处不计作任务准确率评估。
DFlash-on-AWQ 的正确性问题及 neural drafter 的显存失败继续保留为限制，不静默更换目标模型。

```bash
# 保存实际软件环境，并生成互不混用的 calibration/main 请求集。
mkdir -p results/rtx5060
docker compose --env-file docker/5060/.env -f docker/5060/compose.yaml run --rm bench python -m pip freeze > results/rtx5060/pip-freeze.txt
docker compose --env-file docker/5060/.env -f docker/5060/compose.yaml run --rm bench python scripts/run_rtx5060.py traces
docker compose --env-file docker/5060/.env -f docker/5060/compose.yaml run --rm bench python scripts/run_rtx5060.py run --plan smoke
```

检查 `results/rtx5060/smoke/run_log.json`、各项 `server.log` 和请求结果，确认 AR、所需方法和对应 KV 类型通过，再选择一个正式计划：

```bash
docker compose --env-file docker/5060/.env -f docker/5060/compose.yaml run --rm bench python scripts/run_rtx5060.py run --plan offline_auto --resume
docker compose --env-file docker/5060/.env -f docker/5060/compose.yaml run --rm bench python scripts/run_rtx5060.py run --plan offline_fp8 --resume
docker compose --env-file docker/5060/.env -f docker/5060/compose.yaml run --rm bench python scripts/run_rtx5060.py run --plan calibration --resume
# 根据 calibration 确定在线 rates，重新生成到一个新计划目录后再运行 online。
# 例如下方 0.05,0.1,0.2 仅演示格式，不是实测饱和点。
docker compose --env-file docker/5060/.env -f docker/5060/compose.yaml run --rm bench python scripts/make_rtx5060_plans.py --out work/rtx5060-calibrated --rates 0.05,0.1,0.2
docker compose --env-file docker/5060/.env -f docker/5060/compose.yaml run --rm bench python scripts/run_rtx5060.py run --plans work/rtx5060-calibrated --plan online --out results/rtx5060-calibrated --resume
```

若 neural drafter 在 8 GB 上失败，先保存失败证据；可用 `--methods ar,ngram_gpu,suffix` 生成到新的目录，并在运行时指定 `--plans`。这仅缩减可行实验范围，不能把被排除的方法标成完成。不同 KV 类型可能有不同可行方法集合，应分别保存计划。

输出均在仓库 `results/rtx5060/`，原始请求、指标、服务日志、容量记录、计划和恢复指纹由现有 runner 保存。`--resume` 仅保留匹配当前计划、代码和运行环境的成功结果。首次正式运行前还应保存模型校验值、Git 版本、镜像 ID 以及 GPU 功耗/时钟状态。

参考：[vLLM 官方 GPU 安装](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/)、[NVIDIA CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)。
