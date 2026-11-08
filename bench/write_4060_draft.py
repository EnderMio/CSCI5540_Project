"""Create/update the living RTX 4060 result summary, leaving unmeasured cells marked pending."""
import argparse
import csv
import json
from pathlib import Path

import metrics


def load_run(root):
    plan = json.loads((root / 'plan.json').read_text())
    log_path = root / 'run_log.json'
    entries = {e['name']: e for e in json.loads(log_path.read_text())} if log_path.exists() else {}
    return plan, entries


def f(value, digits=2, scale=1):
    if value is None:
        return '—'
    try:
        return f'{float(value) * scale:.{digits}f}'
    except (ValueError, TypeError):
        return '—'


def cell_state(entry, cell):
    if not entry:
        return 'pending'
    if entry.get('skipped'):
        return 'skipped'
    if entry.get('healthy') is False:
        return 'does not fit / startup failed'
    if cell.is_file():
        return 'measured'
    if entry.get('complete') is False:
        return 'running / pending'
    return 'pending'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='docker/4060/results')
    ap.add_argument('--out', default='docs/RTX4060_RESULTS_DRAFT.md')
    args = ap.parse_args()
    results, out = Path(args.results), Path(args.out)
    lines = [
        '# RTX 4060 投机解码第一轮结果（进行中）', '',
        '> 本文由 `bench/write_4060_draft.py` 根据当前 raw results 更新。尚未完成的单元格保留“待测”；只有实际结果文件落盘后才写数值。', '',
        '## 实验设置', '',
        '| 项目 | 当前设置 |', '| --- | --- |',
        '| GPU | RTX 4060 8 GiB（实测显存总量 8188 MiB；运行时留有桌面占用） |',
        '| Target | Qwen3-8B-AWQ，固定 Hugging Face revision，见 `plans/rtx4060/input_manifest.json` |',
        '| Runtime | Docker；vLLM 0.32.0、PyTorch 2.13.0+cu130、Python 3.12；具体镜像 ID 见最终环境记录 |',
        '| 4060 serving config | gpu_util 0.86；max_model_len 4096；max_num_seqs 8；batched tokens 512；eager；无 CPU offload / prefix caching |',
        '| Workload | InstructCoder；pilot n64、calibration n1000、main n800；greedy；max output 1024（smoke 为 256） |',
        '| 4090D 对照范围 | AWQ auto-KV 并发 B={1,4,16,64}；GPU n-gram k={2,4,8}；Suffix k={8,16}；FP8 首选 k；校准 60 秒速率单元 |',
        '', '## 运行覆盖情况', '',
        '| 阶段 | 状态 | 说明 |', '| --- | --- | --- |',
    ]

    descriptions = {
        'awq_smoke_all': 'AWQ / auto KV feasibility；AR、ngram2、suffix8 应有请求结果；学习型 draft 的启动失败单独记录。',
        'awq_smoke_fp8': 'AWQ / FP8 KV feasibility；与 auto smoke 相同方法集合。',
        'ar_saturation_repeat': 'AR B=16/64 饱和平台复测；每个并发三次独立重启。',
        'sd_best_repeat': 'Suffix k8 B=16、k16 B=64 与新 AR 基线配对复测；每格三次。',
        'sd_competing_repeat': 'Suffix k8/k16 在 B=16/64 三次重复对比，用于验证最佳均值配置。',
        'microbench_auto': 'auto KV 闭环基准：AR、ngram2、suffix8 × 并发 1/4/16/64。',
        'microbench_auto_ksweep': 'auto KV k 扩展：ngram4/8、suffix16 × 并发 1/4/16/64。',
        'microbench_fp8': 'FP8 KV 闭环基准：AR、ngram2、suffix8 × 并发 1/4/16/64。',
        'microbench_auto_b256': 'auto KV 扩展：AR、ngram k=2/4/8、Suffix k=8/16 @ B=256。',
        'calib': '速率扫描：AR、ngram2、suffix8 × 9 个 arrival rates；用于确认饱和拐点。',
        'calib_lightload': '轻载 SLO 基线：AR @ 0.05 req/s，30 个请求；primary=(5×TTFT p50, 1.5×TPOT p50)。',
        'main_auto': '主实验：AR、GPU n-gram k=2、Suffix k=8 使用同一轨迹，覆盖 0.05–1 req/s 的 9 个速率点。',
        'lowload_2080_comparable': 'RTX 2080 Ti 对照：同一 InstructCoder 轨迹、4 个低负载速率，max_model_len=2048 / max_num_seqs=4。',
        'kvstress_1536': '长上下文压力：32 条约 1.5K-token 提示、AR/ngram2/Suffix8，比较 KV 占用和服务延迟。',
    }
    for name, description in descriptions.items():
        root = results / name
        if not (root / 'plan.json').exists():
            state = '待开始'
        else:
            _, entries = load_run(root)
            plan = json.loads((root / 'plan.json').read_text())
            total = len(plan['servers'])
            done = sum(1 for e in entries.values() if e.get('complete') or (e.get('complete') is None and 'server_returncode' in e))
            failed = sum(1 for e in entries.values() if e.get('healthy') is False)
            state = f'{done}/{total} server entries complete; startup failures={failed}'
        lines.append(f'| `{name}` | {state} | {description} |')

    lines += ['', '## Closed-loop microbenchmark', '',
              'Aggregate throughput and per-step metrics. The machine-readable CSVs preserve all fields; this table is the concise result view.', '',
              '| KV | Method | k | Concurrency | Tokens/s | TPOT p50 (ms) | Step (ms) | Tokens/step | KV max | Preemptions | Errors |',
              '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    micro_dirs = ['microbench_auto', 'microbench_auto_ksweep', 'microbench_fp8', 'microbench_auto_b256']
    repeat_path = Path(__file__).resolve().parents[1] / 'reports/rtx4060/replicated_saturation_means.csv'
    repeat_means = {}
    if repeat_path.exists():
        with repeat_path.open(newline='', encoding='utf-8-sig') as f_csv:
            for row in csv.DictReader(f_csv):
                repeat_means[(row['method'], str(row.get('k') or ''), int(row['concurrency']))] = row
    for run_name in micro_dirs:
        root = results / run_name
        if not (root / 'plan.json').exists():
            continue
        plan, entries = load_run(root)
        defaults = plan.get('server_defaults', {})
        for srv in plan['servers']:
            cfg = {**defaults, **srv}
            if not cfg.get('concurrency'):
                continue
            entry = entries.get(cfg['name'])
            for concurrency in cfg['concurrency']:
                summary = root / cfg['name'] / f'conc{concurrency}' / 'summary.json'
                state = cell_state(entry, summary)
                kv = cfg.get('kv_cache_dtype', 'auto')
                if summary.exists():
                    s = json.loads(summary.read_text())
                    replicated = repeat_means.get((cfg['method'], str(cfg.get('k') or ''), int(concurrency))) \
                        if run_name in ('microbench_auto', 'microbench_auto_ksweep') and kv == 'auto' else None
                    if replicated:
                        s = {**s, 'tokens_per_s': float(replicated['tokens_per_s']),
                             'tpot_p50': float(replicated['tpot_p50']) if replicated.get('tpot_p50') else None,
                             'step_ms': float(replicated['step_ms']),
                             'tau_obs': float(replicated['tokens_per_chunk']) if replicated.get('tokens_per_chunk') else None,
                             'kv_usage_max': float(replicated['kv_usage_max']),
                             'preemptions': float(replicated['preemptions']),
                             'errors': float(replicated['errors'])}
                    vals = [f(s.get('tokens_per_s')), f(s.get('tpot_p50'), 2, 1000), f(s.get('step_ms')),
                            f(s.get('tau_obs')), f(s.get('kv_usage_max'), 1, 100), f(s.get('preemptions'), 0),
                            str(s.get('errors', '—'))]
                else:
                    vals = [state] + ['—'] * 6
                lines.append(f'| {kv} | {cfg["method"]} | {cfg.get("k", "—")} | {concurrency} | ' + ' | '.join(vals) + ' |')

    lines += ['', 'B=16/64 的 AR 与 Suffix 均值替换了原单次测量；逐次数据、最小/最大值和标准差见 `reports/rtx4060/replicated_saturation.csv` 与 `reports/rtx4060/replicated_saturation_means.csv`。该复测中服务端 `max_num_seqs=8`，且 AR `running_mean` 接近 8；吞吐平台描述的是这套服务配置，不是显卡不受服务端限制时的硬件上限。旧的 Suffix k16 B=64 高吞吐点未能复现。', '',
              '## 在线校准与主实验', '',
              'TTFT/TPOT SLO 由校准 trace 的 AR 低负载中位数确定：primary=(5×TTFT p50, 1.5×TPOT p50)，并保留 tight=(3×,1.25×) 和 loose=(10×,2×) 敏感性结果。主实验使用独立 main trace。', '',
        '| Plan | Method | Rate (req/s) | Completed requests | SLO attainment primary | Goodput primary (req/s) | TTFT p50/p95 (s) | TPOT p50/p95 (ms) | Queue stable | KV max | Errors | Cell status |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |']
    calib = results / 'calib'
    # The main SLO baseline is the dedicated unsaturated 0.05 req/s AR run,
    # not the 0.25 req/s first point in the wider rate scan.
    calib_path = results / 'calib_lightload' / 'calibration.json'
    slos = None
    if calib_path.exists():
        slos = json.loads(calib_path.read_text()).get('slos')
    for run_name in ('calib', 'calib_lightload', 'main_auto', 'lowload_2080_comparable', 'kvstress_1536'):
        root = results / run_name
        if not (root / 'plan.json').exists():
            lines.append(f'| `{run_name}` | — | — | — | — | — | — | — | — | — | — | 待开始 |')
            continue
        plan, entries = load_run(root)
        defaults = plan.get('server_defaults', {})
        for srv in plan['servers']:
            cfg = {**defaults, **srv}
            if not cfg.get('rates'):
                continue
            entry = entries.get(cfg['name'])
            for rate in cfg['rates']:
                cell = root / cfg['name'] / f'rate{float(rate):g}'
                reqs = cell / 'requests.jsonl'
                state = cell_state(entry, reqs)
                request_rows = [json.loads(line) for line in reqs.open()] if reqs.exists() else []
                completed = sum(1 for r in request_rows if not r.get('error') and r.get('finish_reason') in ('stop', 'length'))
                if reqs.exists() and slos and 'primary' in slos:
                    t, p = slos['primary']
                    s = metrics.summarize(cell, t, p, 10.0, 5.0)
                    vals = [str(s.get('n_ok', completed)), f(s.get('slo_attainment'), 3), f(s.get('goodput_rps'), 3),
                            f(s.get('ttft_p50')) + '/' + f(s.get('ttft_p95')),
                            f(s.get('tpot_p50'), 1, 1000) + '/' + f(s.get('tpot_p95'), 1, 1000),
                            '否（不稳定）' if s.get('unstable') else '是', f(s.get('kv_usage_max'), 1, 100),
                            str(s.get('errors', '—')), '已汇总']
                elif reqs.exists():
                    vals = [str(completed)] + ['—'] * 7 + ['已测量，等待 SLO 汇总']
                else:
                    vals = ['—'] * 8 + [state]
                lines.append(f'| `{run_name}` | {cfg["method"]} k{cfg.get("k", "—")} | {float(rate):g} | ' + ' | '.join(vals) + ' |')

    lines += ['', '## 显存可行性与结论占位', '',
              '| Method | Auto KV | FP8 KV | 观察 / 后续结论 |', '| --- | --- | --- | --- |',
              '| AR | 可运行；KV token 数见 smoke / server metadata | 可运行 | [待填：吞吐、延迟和在线 goodput 结论] |',
              '| GPU n-gram k2/k4/k8 | 可运行 | k2 可运行 | [待填：最佳 k 与负载区间] |',
              '| Suffix k8/k16 | 可运行 | k8 可运行 | B=16/64 auto-KV 复测三次，k8 均值最高，所有复测零抢占；逐次数据见 replicated_saturation.csv。 |',
              '| EAGLE3 k2 | smoke 启动失败；无可用 KV cache | smoke 启动失败 | [待填：日志原因与 4060 显存限制] |',
              '| Qwen3-0.6B draft k2 | smoke 启动失败；无可用 KV cache | smoke 启动失败 | [待填：日志原因与 4060 显存限制] |',
              '| DFlash k8 | smoke 启动失败；无可用 KV cache | smoke 启动失败 | [待填：日志原因与 4060 显存限制] |',
              '', '## 最终图表与交付检查', '',
              '- [ ] `reports/rtx4060/` 中生成 calibration、speedup、step-time、main comparison Markdown 和分条件 CSV。',
              '- [ ] 生成闭环吞吐、speedup、TPOT、tokens/step、KV 使用率曲线。',
              '- [ ] 生成校准 / 主实验的 goodput、SLO attainment、TTFT p95、TPOT p95 曲线。',
              '- [ ] 复测均值、范围和逐次数据已写入 `reports/rtx4060/replicated_saturation*.csv`，跨硬件汇总应通过 `bench/merge_4060_replicates.py` 更新。',
              '- [ ] 写入 GPU、driver、Docker image ID、Torch/vLLM 版本、输入 revision 与 SHA-256。',
              '- [ ] 核对每个计划单元格：成功单元格有 summary/request/metrics 文件；不适配方法有启动失败日志。',
              '- [ ] 汇总主要发现、局限、可复现命令与详细 commit。', '',
              '原始日志位于 `docker/4060/results/`（本地忽略，不提交 Git）；可复现计划在 `plans/rtx4060/`。']
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'Updated {out}')


if __name__ == '__main__':
    main()
