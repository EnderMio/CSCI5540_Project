# Cross-GPU speculative decoding report (draft)

This draft records the comparison scope and source audit while the RTX 4060 run is in progress. The final report will replace pending fields with verified values and plots; plan-only hardware will remain clearly marked as lacking measurements.

## Comparison dimensions

| Dimension | Metrics | Hardware/data that can support it | RTX 4060 coverage |
| --- | --- | --- | --- |
| Method feasibility and memory fit | server start, KV tokens, model weights, failures and reason | RTX 4060, RTX 2080 Ti, RTX 3090, H100, H200; plan-only RTX 4090D/B300 as context | AWQ auto/FP8 smoke done; EAGLE-3, draft and DFlash start failures recorded |
| Decode throughput and latency | tokens/s, TPOT p50, observed engine step time | 2080 Ti, 3090, H100, H200, RTX 4060 | auto-KV and FP8-KV k=2 anchors done; full runnable k sweep done for auto KV |
| Concurrency scaling and saturation | B=1/4/16/64, plus B=256, KV peak and preemptions | 2080 Ti, H100/H200 8-GiB runs, RTX 4060 | B=1/4/16/64 done; B=256 extension pending |
| Speculative method and draft-length effect | GPU n-gram k=2/4/8; Suffix k=8/16; speedup against same-card AR | 2080 Ti, H100/H200 full-card and 8-GiB runs, RTX 4060 | all physically runnable auto-KV k values measured at B=1/4/16/64 |
| KV-cache representation | auto versus FP8 KV throughput, latency and capacity | 2080 Ti / H100 / H200 / RTX 4060, subject to per-plan coverage | AR, n-gram k=2 and Suffix k=8 FP8 cells done |
| Open-loop service quality | TTFT/TPOT SLO, attainment, goodput, sustainable offered rate, queue stability | 2080 Ti, RTX 3090, H100/H200 and RTX 4060 | 9-rate calibration and 0.05 req/s AR SLO anchor complete; main AR, GPU n-gram k=2, and Suffix k=8 sweeps complete |
| Prompt-length / KV pressure | 1.5K-token prompts, TTFT/TPOT, KV use, waiting and stability | 2080 Ti and RTX 4060 | deterministic 32-request, 1,542-token padded trace prepared; runs pending |
| Model precision and scale boundary | AWQ versus FP16/BF16; 8B versus 32B feasibility/performance | 2080 Ti, RTX 3090, H100, H200; RTX 4060 only at AWQ 8B | AWQ 8B measured; larger/FP16 target models are outside 8-GiB capacity |

## Audited result sources

| Hardware | Source and revision | Evidence present | Comparable scope / boundary |
| --- | --- | --- | --- |
| RTX 4060 | Current branch `feat/cqh-4060`; Docker image `csci5540-4060:local4060` | Local raw outputs under ignored `docker/4060/results/`; tracked plans and draft tables | Physical 8-GiB AWQ card, measured with 0.86 GPU memory utilization and eager mode; GPU/display/runtime overhead reduces available KV compared with an 8-GiB cap on a datacenter card |
| RTX 2080 Ti | `C:\Users\Administrator\Desktop\Qwen3-8B AWQ and FP16 results with full card v3\out` | Detailed report, environment files, 69-row AWQ full-card CSV, low-load and 1.5K stress CSVs, FP16 AR summary and figures | AWQ method sweep and separate FP16 AR baseline; full-card B=1/4/16/64/256, plus low-load and long-prompt comparisons |
| RTX 3090 | GitHub `origin/qwen3-4b-target` at `3574ad1` (inherited experiment summaries and repetition 5) | Five main-run CSV summaries, plans and per-repetition reports; two 3090 GPUs each ran a separate plan | Qwen3-8B-AWQ repetitions 1–4 and a separate Qwen3-4B repetition 5; report model targets separately and preserve schedule/repetition variation |
| H100 | GitHub `origin/h100_zhw` at `9b15013` | H100 report, 445-row merged CSV (425 valid, 20 capacity-excluded), statistics and provenance | AWQ 8B, BF16 8B, BF16 32B; full-card, FP8-KV, memory ceilings and calibration |
| H200 | GitHub `origin/feat_zxl` at `4e0a4f7` | 13 complete report groups under `reports/h200/`, including raw cell JSON, plans, speedup and step-time summaries | AWQ/BF16 8B and BF16 32B; full-card, FP8-KV, 22/8-GiB ceilings and calibration |
| RTX 4090D | GitHub `origin/feat_zxl` at `4e0a4f7` | Plans and experiment instructions in `docs/4090D_PLAN.md` | No 4090D measured result tables are present in the fetched branch; do not plot as measured data |
| B300 | GitHub `origin/feat_zxl` at `4e0a4f7` | Plans and experiment instructions in `docs/B300_PLAN.md` | No B300 measured result tables are present in the fetched branch; do not plot as measured data |

## Cross-card rules

1. Use Qwen3-8B-AWQ and InstructCoder `ic_main_n800` as the primary shared anchor. Keep Qwen3-4B, BF16/FP16, and 32B results in separate sections instead of combining their raw throughput.
2. Compare absolute tokens/s only for matching workload/model/output cap and a clearly stated resource ceiling. Also report speedup against each card's own AR result so the method effect is separated from raw card speed.
3. Report realized KV tokens, maximum KV use, and preemptions beside throughput. An 8-GiB memory cap on a datacenter card is not identical to an 8-GiB physical desktop GPU with display/runtime reservations.
4. Compare FP8 and auto KV only within the same card and method. For cross-card FP8 comparisons, document attention backend differences because they can change with KV dtype.
5. Derive each card's SLO from its own calibration trace. Compare SLO-relative goodput and attainment together with raw TTFT/TPOT; a card-specific SLO is not a shared absolute-latency SLA.
6. Treat failed starts, timed-out cells, and unmeasured plans as separate outcomes. Never impute a missing 4090D/B300 result from its plan or from another GPU.

## Normalized closed-loop source table

`reports/cross_hardware/awq8b_microbench.csv` is generated by `bench/build_cross_hardware_tables.py`. It currently contains 285 measured rows from the RTX 2080 Ti, RTX 3090, H100, H200, and RTX 4060: method/k, concurrency, tokens/s, same-card speedup vs AR, p50 TPOT, engine-step time, tokens/step, peak KV use, preemptions, errors, and source file. `reports/cross_hardware/awq8b_best_by_concurrency.csv` summarizes each card's best measured SD configuration against its AR baseline at each concurrency. The 4060 rows include both auto and FP8 KV; other cards' KV modes remain explicitly labeled. Resource mode is retained per row so physical desktop capacity is not conflated with datacenter full-card capacity.

`reports/cross_hardware/model_regime_microbench.csv` adds the non-anchor precision and model-size results without mixing them into the AWQ 8B ranking: the RTX 2080 Ti FP16 AR-only concurrency sweep, valid H100 AWQ/BF16 8B and BF16 32B closed-loop cells, and H200 AWQ/BF16 8B and BF16 32B cells across the available full-card, FP8-KV, and memory-ceiling plans. It carries source paths and keeps precision, target size, KV mode, and resource ceiling as explicit columns. These are separate regimes, not directly rankable against the 4060 AWQ 8B measurements.

### Preliminary common-concurrency result (AWQ, auto KV)

The table below reads the normalized source table at the four concurrency points available on every measured card. Each value is that card's best measured SD throughput divided by its own AR throughput at the same concurrency. It compares the method benefit within each card; it does not imply equal absolute performance or equal memory capacity. RTX 2080 Ti / RTX 3090 / H100 / H200 use their recorded full-card resource modes, while RTX 4060 is a physical 8-GiB desktop card with display/runtime memory reserved.

| Card | B=1 | B=4 | B=16 | B=64 |
| --- | --- | --- | --- | --- |
| RTX 2080 Ti | 1.26× EAGLE-3 k2 | 1.16× EAGLE-3 k2 | 1.16× EAGLE-3 k2 | 1.24× EAGLE-3 k2 |
| RTX 3090 | 1.87× EAGLE-3 k3 | 1.70× EAGLE-3 k3 | 1.46× EAGLE-3 k3 | 0.80× EAGLE-3 k3 |
| H100 | 2.39× DFlash k16 | 1.74× EAGLE-3 k4 | 1.44× EAGLE-3 k2 | 1.34× Suffix k16 |
| H200 | 2.45× DFlash k16 | 1.74× EAGLE-3 k4 | 1.43× EAGLE-3 k2 | 1.32× Suffix k16 |
| RTX 4060 | 1.54× GPU n-gram k4 | 1.49× GPU n-gram k4 | 1.78× Suffix k8 | 2.89× Suffix k16* |

`*` The 4060 B=64 Suffix k16 cell reported seven KV preemptions; its higher throughput is therefore a capacity-stressed result, not a clean no-preemption win. The 4060's best method changes with concurrency, and the learned draft methods that dominate some datacenter-card cells did not fit the 4060's physical memory in the recorded smoke runs. The final report will add B=256 where the 4060 experiment completes and will interpret this table together with latency, KV pressure, and open-loop SLO results rather than treating speedup alone as a ranking.

### Preliminary matched-trace AR low-load comparison

The completed RTX 4060 AR cells and the local RTX 2080 Ti report use the same InstructCoder main trace, `max_tokens=1024`, `max_model_len=2048`, and `max_num_seqs=4`. Raw latency is shown below at their shared offered rates. The cards used different GPU memory budgets (4060 physical 8-GiB card, 2080 Ti 18-GiB budget), so this is a measured system comparison, not an equal-memory-capacity test. Their primary SLO thresholds are also card-specific; do not compare the goodput columns as though they shared one SLA.

| Rate (req/s) | Card | TTFT p50 (s) | TPOT p50 (ms) | Goodput under that card's primary SLO (req/s) | Queue status |
| ---: | --- | ---: | ---: | ---: | --- |
| 0.1 | RTX 4060 | 0.104 | 24.8 | 0.064 | stable |
| 0.1 | RTX 2080 Ti | 0.219 | 83.3 | 0.000 | stable |
| 0.25 | RTX 4060 | 0.093 | 25.0 | 0.121 | stable |
| 0.25 | RTX 2080 Ti | 23.468 | 84.2 | 0.000 | unstable |
| 0.5 | RTX 4060 | 14.507 | 24.4 | 0.115 | unstable |
| 0.5 | RTX 2080 Ti | 146.435 | 82.4 | 0.000 | unstable |

These rows show that the 4060 AR run has lower measured TTFT/TPOT at the shared rates, while both systems develop queue instability under higher offered load. The 4060's `.25` AR cell has sub-90% SLO attainment even though the queue detector did not label it unstable. This is an early descriptive result; the method-level comparison still needs the running 4060 n-gram and Suffix cells, and the final interpretation will include those as well as the long-prompt stress and B=256 results.

The RTX 4060 GPU n-gram k=2 low-load sweep is complete. Suffix k=8 has also completed the shared 0.05, 0.1 and 0.25 req/s cells; its 0.5 req/s cell is still running. The completed Suffix cells are exported in `reports/rtx4060/lowload_2080_comparable_cells.csv`; add their matched-card rows to the table after the final rate is verified.

| Rate | Card | TTFT p50 (s) | TPOT p50 (ms) | Goodput under card-specific primary SLO (req/s) | Queue status |
| ---: | --- | ---: | ---: | ---: | --- |
| 0.1 | RTX 4060 | 0.216 | 17.7 | 0.064 | stable |
| 0.1 | RTX 2080 Ti | 0.252 | 62.0 | 0.000 | stable |
| 0.25 | RTX 4060 | 0.128 | 18.8 | 0.128 | stable; 82.6% SLO attainment |
| 0.25 | RTX 2080 Ti | 12.747 | 62.8 | 0.000 | unstable |
| 0.5 | RTX 4060 | 2.799 | 18.2 | 0.196 | stable; 47.2% SLO attainment |
| 0.5 | RTX 2080 Ti | 92.494 | 61.9 | 0.000 | unstable |

At `.25` and `.5`, the 4060 queue detector labels the queue stable while SLO attainment falls below 0.9; the report therefore treats SLO attainment and queue stability as distinct outcomes. The 2080 Ti's SLO is stricter and card-specific, so its zero goodput is not a direct shared-SLA comparison. Raw latency uses the same trace and output cap. The Suffix rows will be added after its four-rate run completes.

## RTX 4060 remaining cells

| Plan | Status | Completion evidence |
| --- | --- | --- |
| Auto-KV fixed-concurrency anchor and k extension | Complete | 12 + 12 successful result cells |
| FP8-KV first-k comparison | Complete | 12 successful result cells |
| Disjoint-trace open-loop calibration | Complete | `docker/4060/results/calib/run_log.json`; AR/ngram2/Suffix8 × 9 rates |
| Unsaturated AR SLO anchor | Complete | `docker/4060/results/calib_lightload/calibration.json`; primary TTFT 1.403 s / TPOT 37.1 ms |
| Main-trace open-loop comparison | Complete | 9 rates × 3 methods; 900 requests total, all request files present, zero request errors |
| RTX 2080 Ti low-load comparison | Suffix final rate running | `docker/4060/results/lowload_2080_comparable/run_log.json`; AR and GPU n-gram k=2 have all four rates complete; Suffix k=8 has 0.05/0.1/0.25 complete (30 requests each, zero errors), with 0.5 req/s active |
| RTX 2080 Ti 1.5K prompt stress | Trace prepared; plan added | `plans/rtx4060/kvstress_1536.json`, `/data/traces/ic_stress_1536_n32` |
| Shared B=256 high-concurrency extension | Plan added | `plans/rtx4060/microbench_auto_b256.json` |

The report is not final until all feasible 4060 plans above have completed, failures have been checked against their logs, the H100/H200/3090/2080-Ti data have been merged by compatible workload, and every reported plot/table can be regenerated from the saved source rows.
