"""Turn the generated RTX 4060 measurement snapshot into a final report."""
import argparse
from pathlib import Path


CONCLUSIONS = r'''## 显存可行性与主要发现

| Method | Auto KV | FP8 KV | 结果解读 |
| --- | --- | --- | --- |
| AR | 全部并发通过 | 全部并发通过 | B=256 吞吐 276.2 token/s；适合作为同卡基线。 |
| GPU n-gram | k=2/4/8 通过 | k=2 通过 | auto KV 下 k=4 在 B=1/4 最快；k=2 在 B=16/64 更稳；B=256 k=2/4 分别为 334.3/289.4 token/s，k=8 降至 192.5 token/s。 |
| Suffix | k=8/16 通过 | k=8 通过 | B=16 k=8 最佳；B=64 k=16 达 678.8 token/s、2.89× AR，但出现 7 次 KV 抢占。B=256 k=16 达 372.2 token/s、1.35× AR，零抢占。 |
| EAGLE-3 k=2 | 未能启动 | 未能启动 | 需要的 KV cache 大于剩余显存；auto 估算需要 0.58 GiB，实际可用 0.02 GiB。FP8 需要 0.29 GiB，实际可用 0.02 GiB。 |
| Qwen3-0.6B draft k=2 | 未能启动 | 未能启动 | vLLM 没有可分配的 KV cache block；启动日志记录原因。 |
| DFlash k=8 | 未能启动 | 未能启动 | vLLM 没有可分配的 KV cache block；启动日志记录原因。 |

主要结论：投机方法的收益随并发和实现而变化，不能只看 k 值或峰值 tokens/s。闭环 B=1/4 由 GPU n-gram k=4 领先；B=16 由 Suffix k=8 领先；B=64 Suffix k=16 吞吐最高但伴随 7 次 KV 抢占；B=256 Suffix k=16 取得最高吞吐，且本格未见抢占。FP8 KV 提高了 AR 的容量与吞吐，但并不保证每个 SD 方法都比 auto KV 快。

在独立校准的 primary SLO（TTFT 1.403 s、TPOT 37.1 ms）下，主实验 0.5 req/s 是本轮可持续速率网格中的最高点：AR、GPU n-gram k=2、Suffix k=8 的队列均稳定，达标率分别为 95.2%、100%、100%。1 req/s 三者均进入队列不稳定状态。0.5 req/s 的低负载 2080 Ti 对照中，4060 的 Suffix 队列虽稳定，但 SLO attainment 为 88.9%，所以“队列稳定”不等同于“达到 SLO”。

1.5K 长提示压力实验显示 4060 的 KV 池接近饱和：0.25 req/s 时 AR/ngram2/Suffix8 峰值分别为 99.8%/97.1%/98.2%，AR 和 Suffix 分别有 4/1 次抢占；0.5 req/s 下 AR 与 n-gram 队列不稳定，Suffix k=8 仍稳定。对应 2080 Ti 的 KV 使用率低于 16%，但可用容量预算不同，且其原始压力 trace/hash 未留档，不能视作逐 prompt 同一的严格控制实验。

## 完整图表与复现

- [x] 校准、速度提升、主实验报告和机器可读 CSV 已生成到 `reports/rtx4060/`；B=256 的 step-time 使用实测值，没有拟合数据不足的八参数模型。
- [x] 闭环吞吐、速度提升、TPOT、tokens/step、KV 使用率图已生成。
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

逐格重跑使用 `bench/run_cells.py --resume --plan plans/rtx4060/<plan>.json`。本地原始日志在 `docker/4060/results/`（该目录被 Git 忽略）；计划和输入清单在 `plans/rtx4060/`。'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--path', default='docs/RTX4060_RESULTS.md')
    args = ap.parse_args()
    path = Path(args.path)
    text = path.read_text(encoding='utf-8')
    text = text.replace('# RTX 4060 投机解码第一轮结果（进行中）', '# RTX 4060 投机解码第一轮结果（已完成）')
    text = text.replace(
        '> 本文由 `bench/write_4060_draft.py` 根据当前 raw results 更新。尚未完成的单元格保留“待测”；只有实际结果文件落盘后才写数值。',
        '> 第一轮实验与计划核验已完成。本报告由保存的逐请求记录、vLLM 指标和计划日志汇总；原始数据保留在本地 `docker/4060/results/`。')
    start = next((text.find(h) for h in (
        '## 显存可行性与结论占位', '## 显存可行性与主要发现') if text.find(h) >= 0), None)
    if start is None:
        raise ValueError('could not find the generated feasibility/conclusion section')
    text = text[:start] + CONCLUSIONS + '\n'
    path.write_text(text, encoding='utf-8')
    print(f'Finalized {path}')


if __name__ == '__main__':
    main()
