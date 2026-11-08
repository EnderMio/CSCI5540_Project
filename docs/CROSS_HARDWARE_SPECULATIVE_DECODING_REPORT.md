# Cross-hardware speculative decoding: findings and evidence

## TL;DR

- **Speculative decoding gains depend on GPU and concurrency; no method or card wins every point.** At B=1, H100/H200 DFlash reaches about 2.4×, while the 3090's best EAGLE-3 gain is 1.87×. At B=64, 3090 EAGLE-3 falls below AR (0.80×), while H100/H200 Suffix stays near 1.3×. The 2080 Ti remains around 1.2×; the RTX 4060's replicated Suffix gains are about 1.38× at both B=16 and B=64, with no preemptions in the retests.
- **Absolute throughput and relative speedup tell different stories.** H100/H200 lead absolute AR throughput at every shared concurrency point. RTX 3090 scales ahead of RTX 2080 Ti as concurrency rises, even while its speculative-decoding gain declines. The 4060 has the lowest absolute throughput in this deployment set, despite high relative gains at larger batches.
- **At B=256, results are available for four GPUs, not five.** H100/H200 deliver about 18.3–18.7K tokens/s with stable Suffix gains; the 4060 reaches 372 tokens/s at 1.35× AR with no preemptions; 2080 Ti is effectively break-even and has 51 preemptions. RTX 3090 has no B=256 measurement.
- **Service-load evidence is narrower than the closed-loop comparison.** The matched low-load table covers 2080 Ti and 4060 only, with independently calibrated SLOs. It supports a workload-specific comparison, not a shared-SLA ranking across the five GPUs.
- **These are deployment comparisons, not equal-memory hardware benchmarks.** Card budgets, sequence limits, runtimes, and some attention backends differ. RTX 4090D and B300 are plans only in the fetched sources and have no measured results here.

## Findings and supporting evidence

### 1. Speculative-decoding gains change with concurrency

The relative gain curves show three distinct patterns: the 2080 Ti is modest and fairly steady, the 3090's EAGLE-3 gain erodes below AR at high concurrency, and H100/H200 move from DFlash at B=1 to EAGLE-3/Suffix as concurrency rises. The RTX 4060's revised B=16/64 points come from three-run retests: AR averages 293.92 and 292.58 tokens/s, while the best mean Suffix results are 406.34 (k8) and 403.03 tokens/s (k8), respectively. The ratios are 1.38× at both points. This confirms an AR throughput plateau under the tested service configuration: the server was capped at `max_num_seqs=8`, and observed `running_mean` stayed near eight at both client concurrency levels. The plateau is a property of this configured deployment; it does not establish the RTX 4060's physical throughput ceiling. The previous 2.89× B=64 result (Suffix k16, seven preemptions) did not reproduce: the three retests averaged 388.69 tokens/s with no preemptions. Suffix k8 and k16 means are close at B=16 and overlap in observed ranges at B=64, so k8 is the highest measured mean, not a demonstrated statistically significant winner.

#### RTX 4060 saturation retest (three independent restarts)

| Method | B | Mean tokens/s | Run range | Mean step (ms) | Mean peak KV | Preemptions (each run) | Errors (each run) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AR | 16 | 293.92 | 256.58–316.52 | 27.38 | 76.7% | 0 | 0 |
| AR | 64 | 292.58 | 261.84–309.16 | 27.50 | 84.9% | 0 | 0 |
| Suffix k8 | 16 | 406.34 | 402.80–413.38 | 32.43 | 74.2% | 0 | 0 |
| Suffix k16 | 16 | 404.99 | 398.40–412.22 | 32.58 | 74.7% | 0 | 0 |
| Suffix k8 | 64 | 403.03 | 396.28–409.72 | 32.17 | 77.3% | 0 | 0 |
| Suffix k16 | 64 | 388.69 | 376.06–398.30 | 33.64 | 82.7% | 0 | 0 |

All six cells used the same Qwen3-8B-AWQ image, trace, 60-second measurement window, `gpu_memory_utilization=0.86`, `max_model_len=4096`, and `max_num_seqs=8`. Each replicate restarted the server. The client concurrency value controls offered requests; the server limit of eight active sequences explains why `running_mean` remains near eight for both B=16 and B=64. B=1/4 points remain the original single measurements. The result supports a configured-service throughput plateau between B=16 and B=64, not a claim about the card's unconstrained hardware ceiling.

By contrast, H100 AR throughput grows from 213.8 to 8,108.6 tokens/s between B=1 and B=64 (about 38×), while its best SD throughput grows from 510.2 to 10,845.9 (about 21×); H200 shows a similar pattern. The 3090 AR grows about 31× over that span while best EAGLE-3 grows about 13×, crossing below AR at B=64. Those faster-growing AR baselines explain the downward speedup ratios on these cards. The 2080 Ti's best EAGLE-3 stays within 1.16–1.26×, with a small dip at B=4/16 and recovery to 1.24× at B=64; it is not strictly decreasing.

![Best measured SD speedup by GPU and concurrency](figures/cross_hardware/awq8b_speedup_by_concurrency.svg)

### 2. Absolute AR throughput favors H100/H200, while 3090 scales past 2080 Ti

The logarithmic plot makes the deployment throughput gap visible without implying equal resource budgets. H100/H200 are close to one another; RTX 3090 and RTX 2080 Ti are nearly tied at B=1, then diverge with concurrency. RTX 4060's absolute baseline remains much lower in this physical 8-GiB deployment, even where its per-card SD ratio is high.

![AR throughput across GPUs and concurrency](figures/cross_hardware/awq8b_ar_throughput_by_concurrency.svg)

AR throughput (tokens/s), B=1 / 4 / 16 / 64:

| RTX 2080 Ti | RTX 3090 | H100 | H200 | RTX 4060 (auto KV) |
| --- | --- | --- | --- | --- |
| 84.8 / 264.5 / 592.5 / 817.4 | 83.5 / 318.3 / 1,036.8 / 2,560.7 | 213.8 / 827.3 / 2,993.2 / 8,108.6 | 223.4 / 869.5 / 3,187.1 / 8,591.7 | 34.2 / 122.6 / 293.9 / 292.6 |

### 3. B=256 shows different capacity and method outcomes

The four measured cards span distinct throughput and stability outcomes. H100/H200 Suffix gains have no preemptions; 2080 Ti EAGLE-3 is effectively break-even with full KV and 51 preemptions; 4060 Suffix is 1.35× AR without preemptions. The 3090 point is absent, so do not infer its B=256 behavior from its B≤64 curve.

![B=256 AR and best SD throughput across measured GPUs](figures/cross_hardware/b256_absolute_throughput.svg)

The chart uses a square-root scale so the 4060 remains visible beside the much higher-throughput datacenter GPUs. Its numeric source table and the exact server limits are given in the B=256 supporting-data section below.

### 4. Open-loop service evidence supports only a two-card comparison

The currently matched low-load protocol covers RTX 2080 Ti and RTX 4060. At 0.25 req/s, Suffix k8 attains 87.0% / 100.0% under each card's own SLO; at 0.5 req/s, the respective attainment is 52.8% / 88.9%, with the 2080 Ti queue stable and the 4060 queue stable for this method. Because SLO thresholds are card-specific and the other three GPUs lack this exact matched sweep, these data do not establish a five-card service ranking.

| Offered rate | Method | RTX 2080 Ti SLO attainment | RTX 4060 SLO attainment |
| ---: | --- | ---: | ---: |
| 0.25 req/s | AR | 0.0% | 78.3% |
| 0.25 req/s | GPU n-gram k2 | 0.0% | 82.6% |
| 0.25 req/s | Suffix k8 | 87.0% | 100.0% |
| 0.50 req/s | AR | 0.0% | 27.8% |
| 0.50 req/s | GPU n-gram k2 | 0.0% | 47.2% |
| 0.50 req/s | Suffix k8 | 52.8% | 88.9% |

![Matched low-load SLO attainment for RTX 2080 Ti and RTX 4060](figures/cross_hardware/lowload_slo_attainment_2080ti_4060.svg)

## Scope and provenance

This report compares measured Qwen3-8B-AWQ speculative decoding on RTX 2080 Ti, RTX 3090, H100, H200, and RTX 4060. The local 2080 Ti report, fetched 3090/H100/H200 branch snapshots, and current 4060 data are audited below. The detailed 4060 experiment record is in [RTX4060_RESULTS.md](RTX4060_RESULTS.md); here it is one card among the five compared systems.

### Comparison rules

- Primary shared target: Qwen3-8B-AWQ, InstructCoder `ic_main_n800`, greedy decoding. Input revision and file hashes are recorded in [`plans/rtx4060/input_manifest.json`](../plans/rtx4060/input_manifest.json).
- Closed-loop comparisons report tokens/s and speedup against that card's own AR result. The common concurrency points are B=1/4/16/64. B=256 is reported separately because the 4060 and other cards use materially different `max_model_len`, `max_num_seqs`, and memory ceilings.
- The 4060 is a physical 8-GiB desktop GPU with runtime/display reservations, `gpu_memory_utilization=0.86`, `max_model_len=4096`, and `max_num_seqs=8`. The 2080 Ti full-card scan used an 18-GiB budget, `max_model_len=8192`, `max_num_seqs=256`; H100/H200 full-card plans used their card's 90% memory allocation. These are deployment comparisons, not equal-memory tests.
- SLOs are calibrated per card from its own light-load measurements. Raw latency and SLO-relative attainment are both shown; goodput under different card-specific SLOs is not a shared-SLA ranking.
- Peak KV use, preemptions, request errors, and capacity failures are retained beside throughput. A zero-error cell is not a quality evaluation.
- FP8-KV comparisons are within-card and within-method. Attention backend differences are retained as a caveat where branch records show a backend change.

### Source audit

| Hardware | Audited source | Measured scope and boundary |
| --- | --- | --- |
| RTX 4060 | Current `feat/cqh-4060` branch; Docker image `csci5540-4060:local4060`, ID `a8b8c6890998` | AWQ 8B auto/FP8 KV, B=1/4/16/64, B=256 auto-KV extension, 9-rate calibration and main scans, matched low-load and long-prompt studies, plus three-restart AR/Suffix B=16/64 retests. Retest plans and individual/mean CSVs are tracked; raw `docker/4060/results/` remains local and Git-ignored. |
| RTX 2080 Ti | Local folder `Qwen3-8B AWQ and FP16 results with full card v3`; copied audit snapshot in [`docs/cross_hardware_reference/2080ti/`](cross_hardware_reference/2080ti/). | AWQ full-card method scan B=1/4/16/64/256, low-load and 1.5K stress; separate FP16 AR-only baseline. The 1.5K raw trace/hash was not present in the archive. |
| RTX 3090 | `origin/qwen3-4b-target` at `3574ad1`; snapshot in [`docs/cross_hardware_reference/3090/`](cross_hardware_reference/3090/). | Qwen3-8B-AWQ main repetitions 1–4 and a distinct Qwen3-4B repetition 5. Preserve repetitions and target size separately; do not pool Qwen3-4B with 8B. |
| H100 | `origin/h100_zhw` at `9b15013`; [H100 result snapshot](cross_hardware_reference/h100/H100_RESULTS_20261107.md). | 445 source rows: 425 valid measurements and 20 capacity-excluded rows; AWQ 8B, BF16 8B/32B, auto/FP8 KV, full-card and memory ceilings, plus calibration. |
| H200 | `origin/feat_zxl` at `4e0a4f7`; 13 measured report groups in [`docs/cross_hardware_reference/h200/`](cross_hardware_reference/h200/). | AWQ/BF16 8B and BF16 32B across full-card, FP8-KV, and fixed memory ceilings; retain each budget and model as a separate regime. |
| RTX 4090D | `origin/feat_zxl` at `4e0a4f7`; [`4090D plan`](cross_hardware_reference/project_docs/4090D_PLAN.md). | Plans/instructions only; no measured result table in the fetched snapshot. |
| B300 | `origin/feat_zxl` at `4e0a4f7`; [`B300 plan`](cross_hardware_reference/project_docs/B300_PLAN.md). | Plans/instructions only; no measured result table in the fetched snapshot. |

The comparison follows the repository measurement rules: fix methods and SLOs using calibration data before reading the main trace, use actual KV allocation and realized arrival rates, and keep capacity exclusions separate from measured zero-throughput cells. See [`docs/cross_hardware_reference/project_docs/PLAN.md`](cross_hardware_reference/project_docs/PLAN.md) and the H100 [field guide](cross_hardware_reference/h100/README.md).

## AWQ 8B closed-loop results

### Best measured SD speedup at common concurrency

Each value is the fastest measured SD configuration at that card/concurrency divided by that same card's AR throughput. The k and method are shown; ratios do not equate card capacity.

| Card | B=1 | B=4 | B=16 | B=64 |
| --- | --- | --- | --- | --- |
| RTX 2080 Ti | 1.26× EAGLE-3 k2 | 1.16× EAGLE-3 k2 | 1.16× EAGLE-3 k2 | 1.24× EAGLE-3 k2 |
| RTX 3090 | 1.87× EAGLE-3 k3 | 1.70× EAGLE-3 k3 | 1.46× EAGLE-3 k3 | 0.80× EAGLE-3 k3 |
| H100 | 2.39× DFlash k16 | 1.74× EAGLE-3 k4 | 1.44× EAGLE-3 k2 | 1.34× Suffix k16 |
| H200 | 2.45× DFlash k16 | 1.74× EAGLE-3 k4 | 1.43× EAGLE-3 k2 | 1.32× Suffix k16 |
| RTX 4060, auto KV | 1.54× GPU n-gram k4 | 1.49× GPU n-gram k4 | 1.38× Suffix k8 | 1.38× Suffix k8 |

The 4060 B=16/64 AR and Suffix values are means of three independent restarts; per-cell means, ranges, and individual replicates are in [`replicated_saturation_means.csv`](../reports/rtx4060/replicated_saturation_means.csv) and [`replicated_saturation.csv`](../reports/rtx4060/replicated_saturation.csv). The older single-run B=64 Suffix k16 point is superseded because it did not reproduce. Full cross-card measurements are in [`awq8b_best_by_concurrency.csv`](../reports/cross_hardware/awq8b_best_by_concurrency.csv) and [`awq8b_microbench.csv`](../reports/cross_hardware/awq8b_microbench.csv). The 4060's cell-level curves are shown below.

The absolute AR baselines reinforce that relative gains and absolute throughput answer different questions. Across B=1/4/16/64, the RTX 2080 Ti records 84.84/264.48/592.48/817.4 tokens/s and the RTX 3090 83.48/318.32/1036.84/2560.68. H100 records 213.84/827.28/2993.16/8108.64 and H200 223.38/869.52/3187.12/8591.68; the 4060 auto-KV baseline is 34.22/122.56/293.92/292.58, with B=16/64 as three-run means. Thus H100/H200 lead absolute throughput at each common point, while 3090 scales more strongly than 2080 Ti as concurrency rises. The 3090's best EAGLE-3 ratio simultaneously falls from 1.87× at B=1 to 0.80× at B=64. These are same-model descriptive measurements; hardware, runtime, memory budgets, and serving limits differ by source branch.

The following per-card plot is a detailed view of the 4060 measurements; the cross-card ratios and AR baselines above and in the table are the main comparison.

![RTX 4060 closed-loop throughput by concurrency](../reports/rtx4060/figures/microbench/tokens_s_vs_concurrency.svg)

### B=256 saturation extension

The following B=256 rows use the same Qwen3-8B-AWQ / InstructCoder family and 60-second measurement window, but not identical server limits. The 4060 used max sequence length 4096 and eight server sequences; the 2080 Ti used 8192 and 256. H100/H200 were full-card deployments. Use the per-card AR ratio as a method-effect comparison and absolute throughput as descriptive system performance.

| Card | Resource mode | AR tokens/s | Best measured SD | SD tokens/s | SD / AR | Peak KV | Preemptions |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| RTX 2080 Ti | full card, 18-GiB budget | 1301.5 | EAGLE-3 k2 | 1299.9 | 1.00× | 100.0% | 51 |
| H100 | full card | 14493.9 | Suffix k16 | 18673.0 | 1.29× | 28.7% | 0 |
| H200 | full card | 14769.3 | Suffix k16 | 18327.1 | 1.24× | 15.0% | 0 |
| RTX 4060 | physical 8-GiB card, 0.86 GPU budget | 276.2 | Suffix k16 | 372.2 | 1.35× | 66.6% | 0 |

The 2080 Ti's best B=256 EAGLE-3 row is not a clean stable win: it had 51 preemptions and full KV use. The RTX 3090 branch has no B=256 result. The 4060 method breakdown, including n-gram k2/k4/k8 and Suffix k8, is in [`microbench_auto_b256_microbench.csv`](../reports/rtx4060/microbench_auto_b256_microbench.csv); its six cells all had zero request errors and zero preemptions. B=256 was not fitted to the repository's eight-parameter step-time model because one concurrency point per method cannot identify that model; the measured step time remains in the CSV.

## KV representation and resource regime

On the 4060, FP8 KV AR throughput was 36.4/139.7/277.5/281.3 tokens/s at B=1/4/16/64. The retested auto-KV AR means at B=16/64 are 293.9/292.6 tokens/s. For SD, the new auto-KV Suffix k8 mean was 403.0 tokens/s at B=64 with no preemptions; the earlier 644.8 single-run point with three preemptions was not reproduced. FP8 Suffix k8 measured 568.5 tokens/s at B=64 with no preemptions in its original run. Since the auto and FP8 points have different repeat counts, this is a descriptive comparison, not a controlled estimate of the KV-format effect.

The other hardware results include more precision and capacity regimes. [`model_regime_microbench.csv`](../reports/cross_hardware/model_regime_microbench.csv) contains 993 normalized rows and keeps model, precision, KV mode, resource ceiling, and source file explicit. It includes the RTX 2080 Ti FP16 AR-only sweep, RTX 3090 Qwen3-4B repetition 5, H100/H200 BF16 8B and 32B, and memory-ceiling/FP8 plans. These regimes establish what each card could run and how capacity changed; their absolute throughput must not be mixed into the AWQ 8B ranking.

## Open-loop service and prompt-length pressure

The complete [`awq_openloop.csv`](../reports/cross_hardware/awq_openloop.csv) has 663 cell records across the 2080 Ti, 3090, H100, H200, and 4060 snapshots. It preserves nominal and realized rate, card-specific SLO attainment/goodput, TTFT/TPOT, KV peak, preemptions, errors, trace, and source. It includes H100/H200 calibration, 3090 repetitions, 4060's main grid, and the comparable 2080 Ti low-load/stress measurements. Rates and SLOs vary between experiments, so the file is analyzed within each source regime instead of forming one global goodput rank.

The 4060 primary SLO was calibrated from an independent light-load AR cell: TTFT 1.403 s and TPOT 37.1 ms. On its main grid, all three methods were stable and met the primary SLO at 0.5 req/s; at 1 req/s all three became queue-unstable. On the four-rate 2080 Ti comparison, queue stability and SLO attainment separated: at 0.5 req/s the 4060 Suffix queue was stable but only 88.9% of requests met its SLO. The 2080 Ti thresholds are independently calibrated, so its goodput column is not a shared absolute SLA. See [`main_auto_primary.md`](../reports/rtx4060/main_auto_primary.md), the 4060 [low-load cells](../reports/rtx4060/lowload_2080_comparable_cells.csv), and the 2080 Ti source report.

The matched low-load protocol uses the same InstructCoder main trace, 1024-token output cap, 2048-token model limit, four server sequences, and offered rates 0.1/0.25/0.5 req/s. The two machines still have different GPU budgets, and each uses its own calibrated SLO.

| Rate | Method | Card | TTFT p50 | TPOT p50 | Attainment | Goodput req/s |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 0.25 | AR | RTX 2080 Ti | 23.468 s | 84.2 ms | 0.0% | 0.000 |
| 0.25 | AR | RTX 4060 | 0.093 s | 25.0 ms | 78.3% | 0.121 |
| 0.25 | GPU n-gram k2 | RTX 2080 Ti | 12.747 s | 62.8 ms | 0.0% | 0.000 |
| 0.25 | GPU n-gram k2 | RTX 4060 | 0.128 s | 18.8 ms | 82.6% | 0.128 |
| 0.25 | Suffix k8 | RTX 2080 Ti | 0.163 s | 10.7 ms | 87.0% | 0.135 |
| 0.25 | Suffix k8 | RTX 4060 | 0.214 s | 3.7 ms | 100.0% | 0.155 |
| 0.5 | AR | RTX 2080 Ti | 146.435 s | 82.4 ms | 0.0% | 0.000 |
| 0.5 | AR | RTX 4060 | 14.507 s | 24.4 ms | 27.8% | 0.115 |
| 0.5 | GPU n-gram k2 | RTX 2080 Ti | 92.494 s | 61.9 ms | 0.0% | 0.000 |
| 0.5 | GPU n-gram k2 | RTX 4060 | 2.799 s | 18.2 ms | 47.2% | 0.196 |
| 0.5 | Suffix k8 | RTX 2080 Ti | 0.179 s | 10.2 ms | 52.8% | 0.219 |
| 0.5 | Suffix k8 | RTX 4060 | 0.120 s | 3.8 ms | 88.9% | 0.369 |

These rows are descriptive: SLO attainment uses card-specific thresholds, so the raw latency and attainment columns must be read together. In particular, a nonzero goodput from one card does not establish that it meets the other card's SLA.

The 1.5K stress runs use AWQ 8B, max model length 2048, eight server sequences, 256 output tokens, and offered rates 0.25/0.5 req/s. The 4060 trace is deterministically padded to 1,542 tokens; the 2080 Ti archive describes 1,538–1,552 token prompts but lacks the raw trace/hash, so exact per-prompt identity is unverified.

| Rate | Method | RTX 2080 Ti TTFT / TPOT p50 | RTX 4060 TTFT / TPOT p50 | 2080 Ti peak KV / preemptions | 4060 peak KV / preemptions | Queue stable (2080 Ti / 4060) |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 0.25 | AR | 0.955 s / 109.4 ms | 1.077 s / 35.3 ms | 15.7% / 0 | 99.8% / 4 | yes / yes |
| 0.25 | GPU n-gram k2 | 0.942 s / 87.4 ms | 1.101 s / 29.9 ms | 15.4% / 0 | 97.1% / 0 | yes / yes |
| 0.25 | Suffix k8 | 0.904 s / 74.9 ms | 1.100 s / 29.5 ms | 13.8% / 0 | 98.2% / 1 | yes / yes |
| 0.5 | AR | 22.868 s / 109.1 ms | 6.499 s / 38.8 ms | 16.1% / 0 | 100.0% / 3 | no / no |
| 0.5 | GPU n-gram k2 | 14.686 s / 95.3 ms | 3.424 s / 34.2 ms | 15.9% / 0 | 96.0% / 0 | no / no |
| 0.5 | Suffix k8 | 0.962 s / 34.5 ms | 1.306 s / 10.0 ms | 15.8% / 0 | 96.6% / 0 | yes / yes |

This is workload-shape/configuration alignment, not an equal-capacity or byte-for-byte trace match. It shows the 4060 running close to its KV ceiling while the 2080 Ti retains substantial cache headroom. The 4060 Suffix cell remained stable at 0.5 req/s, while AR and n-gram did not.

## Interpretation and limits

1. No GPU or speculative method dominates every comparison dimension. H100/H200 lead measured absolute throughput at common AWQ 8B concurrency; 3090 has large low-load EAGLE-3 gains and strong throughput scaling; 2080 Ti has smaller, relatively consistent gains; and 4060 shows large ratios at higher concurrency under a much tighter memory budget.
2. The best method changes with concurrency. EAGLE-3 is strongest for 3090 at B=1/4/16, while its B=64 throughput is below AR; H100/H200 shift from DFlash at B=1 to EAGLE-3 at B=4/16 and Suffix at B=64; 2080 Ti's best rows are EAGLE-3 k2; 4060 favors GPU n-gram at B=1/4 and Suffix at B=16/64. Capacity events qualify the 4060 B=64 result and the 2080 Ti B=256 result.
3. At B=256, H100/H200 Suffix provide stable measured gains without preemptions, 4060 Suffix provides a 1.35× gain without preemptions, and the 2080 Ti EAGLE-3 result is effectively break-even with 51 preemptions. The 3090 has no B=256 result, so that point cannot be treated as a five-card comparison.
4. The 4060 first wave also provides detailed auto/FP8 KV, calibrated open-loop, low-load, long-context, and method-fit evidence. Neural draft methods could not fit under its selected context and memory settings. These findings document that card's feasibility envelope; they do not imply a general ranking over the other GPUs.
5. The common AWQ table is single-run per cell for several source snapshots; it does not supply uniform confidence intervals. The 3090 rows contain repeated runs with different schedules and a separate 4B repetition. The local 2080 Ti prompt-stress source is incomplete for exact trace matching. Hardware, runtime, memory ceilings, and server limits differ, so absolute performance is descriptive and within-card ratios are the cleaner method comparison.
6. 4090D and B300 have no fetched measured cells. BF16/FP16 and 32B data remain separate model/precision regimes. Task-quality scoring and exact-output agreement are not part of this report.

## Reproducibility and data files

The 4060 used Docker image `csci5540-4060:local4060` (`a8b8c6890998`), PyTorch 2.13.0+cu130, vLLM 0.32.0, Transformers 5.19.0, Python 3.12, and driver 610.88. The GPU was an NVIDIA RTX 4060, compute capability 8.9, 8188 MiB. The full environment is in [`environment.txt`](../reports/rtx4060/environment.txt); the experiment plans and input hashes are in [`plans/rtx4060/`](../plans/rtx4060/).

The report pipeline regenerates the 4060 summaries/plots and the cross-hardware CSVs. The four cross-card SVG figures in this report are regenerated from the normalized and audited source CSVs with:

```bash
python3 scripts/generate_cross_hardware_figures.py
```

First copy `docker/4060/.env.example` to `.env` and set the absolute model/data paths visible to Docker. See [`docker/4060/README.md`](../docker/4060/README.md).

```bash
IMAGE_ID=$(docker image inspect --format '{{.Id}}' csci5540-4060:local4060)
docker compose --env-file docker/4060/.env -f docker/4060/compose.yaml run --rm --no-deps \
  -e IMAGE_REFERENCE=csci5540-4060:local4060 -e IMAGE_ID="$IMAGE_ID" bench bash -lc \
  'RESULT_ROOT=/results REPORT_ROOT=/workspace/reports/rtx4060 bash scripts/report_rtx4060.sh'
```

Cross-hardware normalized artifacts: [`awq8b_microbench.csv`](../reports/cross_hardware/awq8b_microbench.csv) (285 common closed-loop rows), [`awq8b_best_by_concurrency.csv`](../reports/cross_hardware/awq8b_best_by_concurrency.csv), [`awq_openloop.csv`](../reports/cross_hardware/awq_openloop.csv) (663 open-loop rows), and [`model_regime_microbench.csv`](../reports/cross_hardware/model_regime_microbench.csv) (993 model/precision/resource-regime rows). Each row retains its source file. Raw 4060 JSONL is local under the Git-ignored `docker/4060/results/`; reference snapshots and their branch revisions are retained under `docs/cross_hardware_reference/`.
