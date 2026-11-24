# RTX 5060 设置与实验入口

状态：2026-11-18 本轮可行配置已全部运行并完成核验，443 组测量/校准、32,553 次请求。结果、排除项、FP8 质量限制和复现记录见 [实验汇总](../members/Hetailang/rtx5060/README.md)。以下保留安装历史和设置说明；安装及运行命令见 [docker/5060/README.md](../docker/5060/README.md)。

## 2026-11-16 主机检查

| 项目 | 检查结果 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5060 |
| 总显存 | 8151 MiB，约 8 GB |
| 空闲显存（检查时） | 7895 MiB，随桌面程序变化 |
| 驱动 | 595.95 |
| Compute capability | 12.0（sm_120） |
| 功耗限制 | 145 W，读取值，未调整 |
| WSL Linux | WSL 3.0.5，Ubuntu 24.04，默认用户 csci5540 |
| Docker | Desktop 4.99.0；Engine 29.9.3；Compose 5.7.0 |
| 模型 / PyTorch CUDA / vLLM | GPU 小型运算、vLLM 扩展与 CLI 通过；模型尚未加载 |

`python scripts/preflight_rtx5060.py` 可重新读取主机状态；`--runtime` 必须在 Linux 容器内运行，并实际执行一个小型 CUDA 运算。预检成功仍需模型 smoke 检查，尤其是 sm_120 的 AWQ、FP8 和各 SD 内核。

## 默认参数

| 参数 | 值与用途 |
| --- | --- |
| Target | Qwen3-8B-AWQ，与其他卡的 AWQ 基线对齐 |
| 显存预算 | `gpu_util=0.86`，为 Windows 显示占用留余量；显存不足时记录失败 |
| 上下文 / 输出 | 4096 / 最多 1024 tokens；输入筛选上限 3072，预留输出空间 |
| 调度 | `max_num_seqs=8`，`max_num_batched_tokens=512` |
| 执行 | eager，沿用 4060 保守设置；不代表编译或 CUDA Graph 最佳性能 |
| KV | auto 和 fp8 分开跑；不假定 fp8 一定可用或更快 |
| Prefix / CPU offload | 关闭 / 不启用，属于后续独立消融 |
| 采样 | greedy，temperature=0；不传逐请求 seed |
| 方法 | AR、ngram_gpu、Suffix、Qwen3-0.6B draft、EAGLE3、DFlash |
| k | ngram/draft/EAGLE3: 2/4/8；Suffix: 8/16；DFlash: 8/16 |
| 离线客户端并发 B | 1/4/16/64/256；实际运行数上限 8，大 B 是排队压力测试 |
| 重复 | 正式 offline 和 online 各 3 次，seed 5540/5541/5542 |
| 窗口 | offline 60 秒，前 10 秒不计入；online 120 秒到达窗口，至少 30 请求 |

不会根据 4060 的失败推断 5060 也失败。6 种方法都进入 smoke；auto/fp8 各自检查。某个低 k 启动成功也不保证更大 k 能运行，所有正式 cell 都保留失败状态。当前 8B AWQ 失败时不静默切到 4B；4B 必须使用另外命名的计划，不能混入共同 8B 基线。

`plans/rtx5060/` 包含 smoke、offline_auto、offline_fp8、calibration 和 online 五个计划。默认包含全部方法，只是待执行配置；方法组合与到达率由 `scripts/make_rtx5060_plans.py` 可重复生成。在线默认 rates=0.05/0.1/0.2/0.4/0.8 req/s 是初始探索网格，不能当作已测得的饱和点。

## 测量约束

每个方法/k/KV/B 或 rate/repeat 都启动独立服务，防止跨测试点缓存残留。offline 每个测量启动前另有同配置 start-only warmup，用于稳定编译缓存；测量内仍丢弃前 10 秒。Suffix 另分跨请求响应缓存关闭（0）/开启（10000）的对照，两者都不启用 prefix caching。

offline 设置 `trace_cycle=false`，共享代码新增对应 `--no-repeat` 支持，旧计划保持原默认行为。2000 条唯一 main 请求提前用完时保留输出并使 cell 失败，不循环，不把下降后的并发当成固定 B。每次重复的 main trace 使用不同固定 seed；calib/main 按 source_id 的稳定哈希分离，因此更换 seed 不改变所属集合。

smoke 使用 64 条 calib 提示中的前 8 条；calibration 使用 1000 条 calib 提示。online 最少 30 条请求意味着低 rate 的到达时间可超过名义窗口，最终应读取实际时间。统计 TPOT、TTFT、吞吐、实际 running、KV 占用和 preemptions；B=16/64/256 的结果只能按实际运行数和排队解释。

## proposal 中仍待补的部分

本轮已完成 smoke、可行方法的三次离线/在线主实验和校准；输出一致性已检查，任务准确率仍待评估。还需 prefix caching、CPU KV offload、INT8 KV 的支持验证、4B fallback、编译/CUDA Graph 对照、长上下文/多轮/其他工作负载。INT8 KV 未预设为可用；必须验证后端支持后再建立独立方案。

需报告本机 WSL2、WDDM 桌面占用、eager 和调度上限等边界。与其他 GPU 比较时采用一致设置或明确分层；不能把桌面环境、目标精度或调度参数差异解释成纯硬件差异。

## 本次设置验证

Windows 上执行了仓库 GPU-free 测试发现命令：123 项通过，2 项因缺少可选 pyarrow 跳过；8 个测试模块因原有 Linux `fcntl` 依赖无法导入，这是安装前的 Windows 检查记录；安装后的完整 Linux 测试结果见下文。新增的 12 项配置与 noncycling 测试全部通过，其中包含对模拟 HTTP 推理服务的实际请求，以及请求集耗尽时保留结果并失败的验证。

安装后已通过完整 Linux 测试，可按以下命令复验：

```bash
docker compose --env-file docker/5060/.env -f docker/5060/compose.yaml run --rm bench python -m unittest discover -s tests -t tests
```

安装环境后，完整 Linux 套件运行 257 项测试并通过；增加输入校验和持续实验流程后，264 项测试全部通过；2026-11-18 发布前完整 Linux 测试为 267 项通过。Docker 构建、容器 GPU 运算、依赖一致性、vLLM 原生扩展、FlashInfer、SuffixDecoding 与 vLLM CLI 均已验证。权重和数据已下载；模型启动与性能测量由 campaign 单独记录，不能把安装测试当作实验结果。

验证记录在 `results/rtx5060/`：`preflight-runtime.json`、`linux-cpu-tests.txt`、`pip-freeze.txt`、`image-inspect.json` 与 `environment-validation.json`。本机 `.env` 已设置 Linux 模型目录和 Docker 内部代理；WSL 使用镜像网络匹配现有 Windows 代理。
