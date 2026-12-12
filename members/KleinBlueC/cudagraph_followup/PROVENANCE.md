# Where these files come from

Copied unchanged on 13 Dec 2026 from the 4060 paper's Overleaf archive (`SD_Paper.zip`, sha256 prefix
`06ae86d0a7a4abad`, sent by Yuanzhe Shi):

- `*.csv` and `README.md` in this folder: `SD_Paper/data/source/CUDA_Graph/`, the CUDA-graph follow-up cohort on the
  RTX 4060 (`FULL_DECODE_ONLY` graphs against an eager no-graph control, same prompts; L0–L4). `README.md` is the
  authors' own description. Upstream these were written to `output/cudagraph/analysis/FULL_graph/` by
  `../rtx4060_profiling/experiments/hierarchical_profile/analysis/cudagraph/compare_full_graph_runs.py`; the raw
  profiler output stays with the authors.
- `transcribed/`: `SD_Paper/data/source/L1_acceptance/acceptance_by_draft_position_transcribed.csv`,
  `SD_Paper/data/source/cuda_graph_robustness_transcribed.csv` and `SD_Paper/data/source/PPT_transcriptions_README.txt`.
  These are rounded values transcribed from the final 4060 presentation (slides 28–29 and 31), because no matching
  computed table was kept. Figure 4b of the group report is drawn from the acceptance file.

`report/reproduce.py` reads `L0_paired_graph_vs_no_graph.csv`, `L3_exact_kernel_name_geometry.csv` and
`transcribed/acceptance_by_draft_position_transcribed.csv`.
