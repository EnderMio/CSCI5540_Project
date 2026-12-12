# RTX 2080 Ti Validation of Speculative Decoding under KV-Cache Growth

**Author:** Sicheng Leng  
**Project:** CSCI 5540 Group 5  
**Hardware under test:** one NVIDIA GeForce RTX 2080 Ti (22 GiB)  
**Models:** Qwen3-8B-AWQ (speculative-decoding study) and Qwen3-8B FP16 (AR hardware baseline)
**Date:** 2026-11-14

## Abstract

This report evaluates speculative decoding with Qwen3-8B-AWQ and establishes a separate Qwen3-8B FP16 autoregressive baseline on one RTX 2080 Ti. The AWQ study combines a controlled low-load comparison, a longer-context stress comparison, and a full-card auto-KV fixed-concurrency scan covering AR, n-gram, draft, EAGLE-3, Suffix, and DFlash. The FP16 study covers smoke validation and AR concurrency scaling from 1 through 256. Successful runs contain no request-level errors; DFlash k=16 at concurrency 256 is reported separately because 116 requests reached the 900-second client timeout. Suffix provides the clearest AWQ serving benefit, while the FP16 baseline reaches a throughput plateau of approximately 703--708 tokens/s at concurrency 64 and above.

## 1. Research question and scope

The experiment asks when speculative decoding provides a practical serving benefit on limited GPU memory. The RTX 2080 Ti validation covers all methods that were available and runnable in the project environment:

- **AR:** standard autoregressive decoding.
- **GPU n-gram, k=2/4/8:** n-gram proposal at the tested k values.
- **Draft model, k=2/4/8:** draft-model speculative decoding.
- **EAGLE-3, k=2/4/8:** EAGLE-3 speculative decoding.
- **Suffix, k=8/16:** suffix-based speculative decoding.
- **DFlash, k=8/16:** DFlash full-card runs; k=16 at concurrency 256 is runtime-limited.

Qwen3-8B FP16 is evaluated separately as an AR hardware baseline. FP16 speculative-decoding methods were not run in this contribution; whether an FP16 SD sweep is required remains a group decision. The FP16 cells use the same main InstructCoder trace, `max_tokens=1024`, `max_model_len=2048`, a 20 GiB GPU budget, and eager execution.

The report covers one completed run per cell. It is intended as a hardware validation and method-comparison pilot, not as a repeated statistical benchmark.

## 2. Workload and measurement protocol

The request trace was generated from the pinned InstructCoder validation data using the shared Qwen3 tokenizer and seed 5540. The main trace contains 800 requests with input-token p10/p50/p90/max of 80.9/128.0/216.1/508. The fair low-load comparison uses rates 0.1, 0.25, and 0.5 requests/s with `max_num_seqs=4`, eager execution, an 18 GiB GPU budget, `max_model_len=2048`, and `max_tokens=1024`.

The longer-context stress trace was created by padding the same 32 selected requests to approximately 1.5K input tokens (p10/p50/p90/max = 1538/1542/1551/1552). The stress comparison uses rates 0.25 and 0.5 requests/s, `max_num_seqs=8`, eager execution, an 18 GiB GPU budget, `max_model_len=2048`, and `max_tokens=256`.

The earlier rate-based comparisons use the primary SLO:

- TTFT <= 0.505 s
- TPOT <= 21.1 ms

The later AWQ online rerun was recalibrated under its compiled-mode server settings; its primary SLO is TTFT 0.407 s and TPOT 19.0 ms. The two SLO definitions are kept separate because they belong to different server configurations.

Measurements include TTFT, TPOT, end-to-end latency, goodput, SLO attainment, KV-cache utilization, queueing, waiting slope, preemptions, request errors, and speculative acceptance.

## 3. Fair low-load results

All requests completed without request-level errors. The table reports the primary-SLO metrics.

| Method | Rate | Goodput | SLO attainment | TTFT P50 | TPOT P50 | Mean accept length |
|---|---:|---:|---:|---:|---:|---:|
| AR | 0.10 | 0 | 0.000 | 0.219 s | 83.3 ms | -- |
| AR | 0.25 | 0 | 0.000 | 23.468 s | 84.2 ms | -- |
| AR | 0.50 | 0 | 0.000 | 146.435 s | 82.4 ms | -- |
| n-gram k=2 | 0.10 | 0 | 0.000 | 0.252 s | 62.0 ms | 1.275 |
| n-gram k=2 | 0.25 | 0 | 0.000 | 12.747 s | 62.8 ms | 1.288 |
| n-gram k=2 | 0.50 | 0 | 0.000 | 92.494 s | 61.9 ms | 1.311 |
| Suffix k=8 | 0.10 | 0 | 0.000 | 0.176 s | 54.8 ms | 1.657 |
| Suffix k=8 | 0.25 | 0.135 | 0.870 | 0.163 s | 10.7 ms | 6.440 |
| Suffix k=8 | 0.50 | 0.219 | 0.528 | 0.179 s | 10.2 ms | 5.829 |

Suffix is the only method with positive primary-SLO goodput in this controlled comparison. AR and n-gram requests completed successfully, but their TPOT values exceeded the fixed SLO threshold.

![Fair low-load goodput](fair_lowload_goodput.png)

![Fair low-load SLO attainment](fair_lowload_slo_attainment.png)

![Fair low-load TTFT](fair_lowload_ttft_p50.png)

![Fair low-load TPOT](fair_lowload_tpot_p50.png)

## 4. 1.5K-token stress results

The longer trace increased KV utilization but did not create near-capacity pressure. No method produced a preemption, and all requests completed without errors.

| Method | Rate | TTFT P50 | TPOT P50 | KV max | Waiting slope | Acceptance rate | Mean accept length | Stable |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| AR | 0.25 | 0.955 s | 109.4 ms | 15.7% | 0.003 | -- | -- | Yes |
| n-gram k=2 | 0.25 | 0.942 s | 87.4 ms | 15.4% | 0.000 | 11.0% | 1.22 | Yes |
| Suffix k=8 | 0.25 | 0.904 s | 74.9 ms | 13.8% | 0.000 | 32.2% | 1.58 | Yes |
| AR | 0.50 | 22.868 s | 109.1 ms | 16.1% | 0.274 | -- | -- | No |
| n-gram k=2 | 0.50 | 14.686 s | 95.3 ms | 15.9% | 0.212 | 10.7% | 1.21 | No |
| Suffix k=8 | 0.50 | 0.962 s | 34.5 ms | 15.8% | 0.014 | 78.8% | 4.49 | Yes |

At 0.5 requests/s, Suffix remains stable while AR and n-gram accumulate substantial waiting. Suffix also has the highest acceptance rate and accepted-token length. KV peaks are similar across methods, so the observed advantage is associated with decoding efficiency rather than a large reduction in KV occupancy.

![1.5K stress TTFT](kvstress_1536_ttft.png)

![1.5K stress TPOT](kvstress_1536_tpot.png)

![1.5K stress KV usage](kvstress_1536_kv.png)

![1.5K stress waiting slope](kvstress_1536_waiting.png)

## 5. Findings

1. **Suffix provides the clearest serving benefit.** It lowered TPOT substantially in both workload regimes and remained stable at the highest tested stress rate.
2. **n-gram speculation is modest on this workload.** It reduced TPOT relative to AR, but its acceptance rate stayed near 11% in the 1.5K-token stress run and it became unstable at 0.5 requests/s.
3. **KV occupancy is not the sole explanation for the ranking.** All three methods reached similar KV utilization in the stress run; Suffix benefited from a higher accepted-token length.
4. **Long prompts expose a TTFT/SLO tradeoff.** The fixed SLO was calibrated on a shorter AR workload. At 1.5K input tokens, TTFT alone exceeded the 0.505 s threshold for most requests, so zero goodput does not mean that requests failed.
5. **The 2080 Ti validation is successful but moderate-pressure.** The stress run reached approximately 16% KV utilization without preemption. It demonstrates behavior under growing KV occupancy, but not near-capacity KV contention.

## 6. Limitations and interpretation

- Each cell was run once; no confidence intervals or repeatability estimates are reported.
- The 1.5K-token trace is padded from real requests. Padding is useful for controlled stress, but it is not identical to a naturally occurring long-context workload.
- The full-card fixed-concurrency scan uses a separate protocol from the rate-based and 1.5K stress comparisons; these result groups should not be merged into one strict ranking table.
- The full-card scan contains one run per cell. DFlash k=16 at concurrency 256 is reported as a runtime timeout limitation and excluded from the successful export.
- No preemption occurred in the earlier low-load and 1.5K-token stress comparisons. The separate full-card auto-KV scan did produce preemptions at high concurrency; those are reported in Section 8.
- The figures and CSV files in this submission are generated from the raw run outputs and preserve the single-run nature of the measurements.

## 7. Reproducibility assets

The accompanying output directory contains:

- `fair_lowload_combined.csv`: nine fair low-load cells.
- `kvstress_1536_combined.csv`: six 1.5K-token stress cells.
- `kvstress_slos.json`: calibrated SLO values used for summaries.
- PNG figures for both experiment groups.
- `full_auto_success/full_auto_success_microbench_combined.csv`: 69 successful full-card rows.
- `full_auto_figures/`: fixed-concurrency throughput, KV, preemption, acceptance, step-time, and runtime-limitation figures.
- This Markdown report and the PDF version.

**Author:** Sicheng Leng

## 8. Full-card auto-KV fixed-concurrency scan

The formal fixed-concurrency scan used the Qwen3-8B-AWQ target with full-card allocation (`gpu_util=0.90`), `kv_cache_dtype=auto`, `max_model_len=8192`, `max_num_seqs=256`, and concurrency levels 1, 4, 16, 64, and 256. Successful configurations are included in `full_auto_success/full_auto_success_microbench_combined.csv`.

The successful method and k configurations are:

- n-gram GPU: k=2, 4, 8
- draft model: k=2, 4, 8
- EAGLE-3: k=2, 4, 8
- Suffix: k=8, 16
- DFlash: k=8

DFlash k=16 was attempted under the same scan. Its cells at concurrency 1, 4, 16, and 64 completed without request errors. At concurrency 256, 116 of 256 requests reached the 900-second client timeout. The server showed no out-of-memory event, KV preemption, or KV saturation (`kv_usage_max` about 30%); the failure reflects long queueing and near-zero speculative acceptance on this hardware/workload. The c=256 row is therefore excluded from the successful CSV and formal ranking, while the original logs remain under `runs/local_2080ti_awq_full_auto_overnight/dflash_k16_full/conc256/`.

The draft k=8 and Suffix k=8 retries used the same full-card auto-KV settings with one additional runtime setting, `--max-num-batched-tokens 4096`. This expanded the vLLM compilation shape range and allowed all five fixed-concurrency cells to complete. These two configurations remain compiled-mode results; they are not eager fallbacks.

The combined export contains 69 successful microbenchmark rows from the full-card probe, overnight scan, and successful retries, including the five-cell draft k=2 retry. Each row in this export reports zero request errors. At high concurrency, KV saturation and preemption are treated as measured capacity behavior rather than discarded failures. For example, draft k=8 reached 100% KV usage and 93 preemptions at concurrency 256, while Suffix k=8 reached 90.6% KV usage without preemption.

The following table gives the highest tested concurrency point that is present in the successful export. It is a compact view of the latest full-card measurements; the complete five-concurrency data remain in the CSV and figures.

| Method | k | Tokens/s at c=256 | Peak KV | Preemptions | Mean accepted length |
|---|---:|---:|---:|---:|---:|
| AR | -- | 1301.54 | 100.0% | 34 | -- |
| n-gram GPU | 2 | 951.02 | 96.2% | 0 | 1.29 |
| n-gram GPU | 4 | 552.16 | 76.6% | 0 | 1.32 |
| n-gram GPU | 8 | 323.04 | 61.1% | 0 | 1.30 |
| draft | 4 | 765.80 | 100.0% | 100 | 3.36 |
| draft | 2 | 863.56 | 100.0% | 116 | 2.44 |
| draft | 8 | 559.68 | 100.0% | 93 | 4.27 |
| EAGLE-3 | 2 | 1299.94 | 100.0% | 51 | 1.94 |
| EAGLE-3 | 4 | 804.00 | 100.0% | 15 | 2.19 |
| EAGLE-3 | 8 | 469.30 | 81.9% | 0 | 2.23 |
| Suffix | 8 | 1008.82 | 90.6% | 0 | 5.33 |
| Suffix | 16 | 1016.34 | 73.3% | 0 | 7.91 |
| DFlash | 8 | 201.14 | 51.7% | 0 | 1.00 |

AR and EAGLE-3 k=2 have similar throughput at this point, with EAGLE-3 k=2 reaching 1299.94 tokens/s at concurrency 256. Suffix has the strongest accepted-token lengths and stable scaling among the successful speculative configurations without preemption, but it is not the raw-throughput leader at this point. Every high-concurrency result must be read together with KV usage and preemptions: AR, draft, and EAGLE-3 k=2 reach full KV utilization and show preemptions at concurrency 256.

The submission deliberately includes only successful configurations and their raw summary exports. Runtime-limited configurations are excluded from the result tables and figures rather than interpreted as algorithmic performance results.

### Full-card figures

The following figures are generated from `full_auto_success/full_auto_success_microbench_combined.csv` by `members/Sicheng/scripts/plot_full_auto.py`. They use the latest full-card auto-KV results and keep the single-run nature of each cell.

![Full-card throughput](full_auto_figures/full_auto_throughput.png)

![Full-card KV usage](full_auto_figures/full_auto_kv_usage.png)

![Full-card preemptions](full_auto_figures/full_auto_preemptions.png)

![Full-card acceptance length](full_auto_figures/full_auto_acceptance_length.png)

![Full-card step time](full_auto_figures/full_auto_step_time.png)

The full-card plots add two conclusions to the earlier low-load and KV-stress figures. First, Suffix k=8 and k=16 combine high accepted-token lengths with stable scaling and no preemption in the successful high-concurrency cells. EAGLE-3 k=2 has the highest raw speculative throughput at concurrency 256 (1299.94 tokens/s), but it also records 51 preemptions; therefore it should not be described as an unqualified win over Suffix. Second, draft k=2 reaches 100% KV usage and 116 preemptions at concurrency 256, while draft k=8 reaches 100% KV usage and 93 preemptions. DFlash k=16 is clean through concurrency 64; its concurrency-256 cell is mentioned as a runtime limitation and is excluded from the formal ranking because 116 requests exceeded the 900-second client timeout.

## 9. Qwen3-8B FP16 autoregressive baseline

The FP16 experiment is a separate hardware baseline rather than a second speculative-decoding sweep. It uses the full-precision Qwen3-8B model, the shared `ic_main_n800` trace, `max_tokens=1024`, `max_model_len=2048`, a 20 GiB GPU budget, `max_num_seqs=4` for the low-concurrency run and `max_num_seqs=32/64` for the higher-concurrency runs, with `--enforce-eager`. The service loaded successfully and the smoke test completed 8/8 requests without errors. An FP16 speculative-decoding sweep is not included here; the group should decide separately whether it is required.

| Client concurrency | Tokens/s | Peak KV usage | TPOT P50 | Errors | Preemptions |
|---:|---:|---:|---:|---:|---:|
| 1 | 15.76 | 2.6% | -- | 0 | 0 |
| 4 | 61.36 | 8.7% | 64.9 ms | 0 | 0 |
| 8 | 127.64 | 14.9% | 61.4 ms | 0 | 0 |
| 16 | 247.88 | 27.2% | 64.7 ms | 0 | 0 |
| 32 | 456.08 | 56.3% | 69.5 ms | 0 | 0 |
| 64 | 702.58 | 95.0% | 95.2 ms | 0 | 0 |
| 128 | 706.52 | 92.5% | -- | 0 | 0 |
| 256 | 707.80 | 92.1% | -- | 0 | 0 |

The FP16 server reported 15.27 GiB of model weights, 4.40 GiB of available KV memory, and 32,048 KV-cache tokens at the final high-concurrency configuration. Throughput rises with concurrency up to approximately 64 and then plateaus near 708 tokens/s. The 128 and 256 client-concurrency tests therefore measure queueing above the useful throughput point rather than additional compute scaling. No request error, out-of-memory event, or KV preemption occurred.

The FP16 and AWQ results are comparable at the level of model precision, GPU memory consumption, KV capacity, and qualitative saturation behavior. They are not a direct speedup table because the AWQ method study reports rate-based goodput/SLO metrics and speculative-method results, while the FP16 baseline reports fixed-concurrency AR tokens/s. A strict AWQ-versus-FP16 speed comparison would require rerunning the AWQ AR baseline with the same fixed-concurrency microbenchmark protocol.

![FP16 AR throughput](fp16_ar_throughput.png)

![FP16 AR KV usage](fp16_ar_kv_usage.png)

![FP16 AR TPOT](fp16_ar_tpot_p50.png)

![FP16 AR request errors](fp16_ar_errors.png)

The FP16 source summaries are consolidated in `fp16_ar_concurrency_summary.csv`. The raw run directories remain under `runs/local_2080ti_fp16_smoke_v2`, `runs/local_2080ti_fp16_lowconcurrency`, `runs/local_2080ti_fp16_highconcurrency`, and `runs/local_2080ti_fp16_veryhighconcurrency`.

## 10. Final scope statement

The completed 2080 Ti contribution consists of one AWQ full-card auto-KV scan plus the earlier AWQ low-load/KV-stress comparisons, and an FP16 AR capacity baseline. Other AWQ memory settings and repeated trials are outside this single-run contribution. FP16 speculative-decoding methods were not run; whether they are required remains a group decision. This report does not claim that every possible AWQ/FP16 configuration or repeat has been completed.

## 11. AWQ online rerun

After the earlier pilot runs, the AWQ rate-based experiment was rerun under the shared measurement protocol. The purpose was to make the 2080 Ti online-load results directly comparable with the other hardware submissions.

The rerun used Qwen3-8B-AWQ with an 18 GiB GPU memory ceiling, `kv_cache_dtype=auto`, `max_model_len=2048`, `max_num_seqs=8`, `max_tokens=1024`, compiled vLLM execution with CUDA graphs, and `--max-num-batched-tokens 4096`. Prefix caching remained disabled because that is the repository default. The shared `traces/ic_main_n800` trace was replayed at 0.25, 0.5, 0.75, 1.0, 1.5, and 2.0 requests/s. Each rate used 90 seconds of arrivals and at least 30 requests; summaries excluded the first 10 seconds and the last 5 seconds of scheduled arrivals. The primary SLO was recalibrated on this same server configuration using `traces/ic_calib_n1000`: TTFT 0.407 s and TPOT 19.0 ms.

The tested methods were AR, GPU n-gram k=2, EAGLE-3 k=2, draft-model k=2, and Suffix k=8. EAGLE-3 used `AngelSlim--Qwen3-8B_eagle3`; the draft model used `Qwen--Qwen3-0.6B`. Suffix was run twice, once with its normal request cache and once with `suffix_decoding_max_cached_requests=0`. Every method had a separate warmup server; warmup was used only to verify service startup and was excluded from formal metrics.

All 32 server entries completed successfully: 8 warmup/formal entries for the four non-Suffix methods and 24 per-rate warmup/formal entries for the two Suffix variants. All 36 formal rate cells completed with zero request errors and zero unfinished requests. The CSV contains one row per formal cell; values below are primary-SLO goodput in requests/s, with `*` marking `unstable=true`.

| Method | 0.25 | 0.5 | 0.75 | 1.0 | 1.5 | 2.0 |
|---|---:|---:|---:|---:|---:|---:|
| AR | 0.155 | 0.415 | 0.482 | 0.292* | 0.112* | 0.092* |
| GPU n-gram k=2 | 0.155 | 0.369 | 0.325 | 0.153* | 0.062* | 0.053* |
| EAGLE-3 k=2 | 0.155 | 0.415 | 0.542 | 0.407* | 0.161* | 0.092* |
| Draft model k=2 | 0 | 0 | 0* | 0* | 0* | 0* |
| Suffix k=8, normal cache | 0.081 | 0.196 | 0.133* | 0.038* | 0.037* | 0.026* |
| Suffix k=8, cache disabled | 0.061 | 0.150 | 0.072* | 0.038* | 0.025* | 0.013* |

The rate-2 EAGLE-3 cell was unstable, so the conditional 3 requests/s extension was not run. The online rerun therefore completed exactly the required grid. At low rates, EAGLE-3 has the best observed goodput at 0.75 requests/s, while Suffix has lower goodput under this short-input trace and the no-cache variant is consistently weaker than the normal-cache variant. The rate-based results should be interpreted together with the earlier fixed-concurrency scan: they measure arrival-rate stability and SLO goodput, not the same quantity as tokens/s at fixed client concurrency.

The rerun artifacts are self-contained in the output directory: `awq_online_2080ti_compile4096_cells.csv`, `online_summaries/`, `online_goodput_rps.png`, `online_slo_attainment.png`, `online_ttft_p50.png`, `online_kv_usage_max.png`, the actual online and calibration plans, the recalibrated SLO JSON, checkpoint/specification metadata, the run log, and the command/script record. The raw vLLM logs and per-request files remain under `runs/local_2080ti_awq_online_rerun` (a link to the completed run directory is retained for reproducibility).
