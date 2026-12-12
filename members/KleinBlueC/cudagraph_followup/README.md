# CUDA Graph comparison: EAGLE-3 vs AR

## Setup and pairing

- RTX 4060 8 GB; Qwen3-8B-AWQ target; AngelSlim Qwen3-8B EAGLE-3 drafter; vLLM 0.32.0; InstructCoder.
- Three warmup batches on the measured prompt cohort; each output is capped at 48 tokens. L0 uses five repeats; L1 uses three.
- Graph mode is `FULL_DECODE_ONLY`; the no-graph control uses the same eager compile backend with `cudagraph_mode=NONE`. FlashInfer sampler is disabled in both.
- B2 capture shapes: `[2,6]`. B8 AR: `[8,24]`. B8 EAGLE-3: `[8,24,72]`. The 72 shape is required for the full K=8 verifier; the earlier `[8,24]` B8 EAGLE-3 capture was incomplete and was replaced by the five-repeat L0, three-repeat L1, L2 and L4 runs in this report.
- Prompts and output lengths match between each graph/control pair. At B8K8 EAGLE-3, two of eight prompts have different greedy token IDs (first difference at token positions 24 and 21), although both modes produce exactly 48 tokens for every prompt and each mode is stable across its own repeats. Treat their latency as matched-work comparisons, not bit-identical output trajectories.

## L0: end-to-end throughput

Mean over five repeats, tokens/s:

| Condition | FULL graph | No graph | Graph / no graph |
|---|---:|---:|---:|
| B2 AR | 90.17 | 71.34 | 1.264× |
| B2 EAGLE-3 K2 | 120.44 | 97.09 | 1.241× |
| B8 AR | 268.86 | 222.65 | 1.208× |
| B8 EAGLE-3 K8 | 111.37 | 115.35 | 0.965× |

The B2/B8 conclusion is unchanged: EAGLE-3 is faster than AR at B2K2 (1.34× with graphs; 1.36× without) and slower at B8K8 (0.41× with graphs; 0.52× without). Graphs improve AR and B2K2 EAGLE-3 throughput, but not B8K8 EAGLE-3. The negative B8K8 result is not caused by a CUDA Graph-only regression; batching benefits AR more and makes the relative EAGLE-3 gap larger.

## L1: phase hooks and acceptance

Acceptance from three profile repeats:

| EAGLE-3 point | FULL graph | No graph |
|---|---:|---:|
| B2K2 | 58.89% | 58.89% |
| B8K8 | 14.82% | 15.37% |

Across the three repeats, phase-hook means for B8K8 were 2.026 s target verification and 1.314 s drafting with graphs, versus 1.469 s and 1.992 s without graphs. These phase sums are diagnostic, not a strict graph/control timing comparison: the graph-compatible hook synchronizes and times `execute_model`, while the no-graph hook times `model.forward`. L0 uninstrumented throughput is the source for performance claims. The hook results still show low B8K8 acceptance and substantial work in both phases.

## L2: layer mapping

Nsight Systems used `--cuda-graph-trace=node`; graph launches and graph-node kernel events are present in all four graph cases and absent in the controls. `originalGraphNodeId` maps about 97.2% of target-layer graph kernel duration to layer ranges. Draft mapping is incomplete (about 35% at B2K2 and 37% at B8K8), and the final target layer is only partially represented. Do not interpret draft or final-layer rows as complete per-layer costs.

Target-layer activity remains broadly distributed in graph mode. For fully represented target layers 0–34, graph-node normalized-share CV is 1.1–1.6% across these four cases; no-graph NVTX-projected CV is 7.3–11.9%. Because these use different attribution methods (graph nodes versus projected NVTX ranges), the CVs should not be treated as a direct graph-induced change in layer balance. They agree on the practical conclusion: no individual target layer explains the B8K8 slowdown.

## L3: exact kernel-name sums

Graph-node target/draft kernel time per output token (graph / no graph): B2 AR 7.256 / 13.939 ms; B2 EAGLE-3 4.451 / 7.892 ms; B8 AR 1.890 / 3.464 ms; B8 EAGLE-3 3.530 / 3.853 ms. These are Nsight-trace sums, not wall time. The graph/no-graph measurement methods and profiler overhead make these sums unsuitable for claiming CUDA Graph speedup; use L0 for that. At B8K8, graph and no-graph EAGLE-3 layer-kernel sums are relatively close despite the L0 throughput being slightly lower with graphs.

## L4: selected NCU launch

For the matched B8 Marlin launch, graph/no-graph duration is 307.65/307.42 µs for EAGLE-3 and 155.65/155.49 µs for AR. DRAM throughput is 17.60/17.63% of peak for EAGLE-3 and 33.39/33.45% for AR. This selected launch is effectively unchanged by graph mode; its longer EAGLE-3 duration is an algorithm/work-shape difference, not a graph effect. A single launch does not classify the full workload as compute-bound or memory-bound.

## Files

- `L0_paired_graph_vs_no_graph.csv`
- `L1_phase_graph_vs_no_graph.csv`
- `L2_graph_node_layer_comparison.csv`
- `L2_target_layer_distribution.csv`
- `L2_layer_time_per_output_token.csv`
- `L3_exact_kernel_name_geometry.csv`
- `L4_ncu_graph_vs_no_graph.csv`

Raw reports: `output/cudagraph/FULL_L0`, `FULL_L1`, `FULL_L2`, and `COMPILED_NO_GRAPH_L2`.
