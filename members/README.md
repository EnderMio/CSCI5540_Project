# Members' folders

One folder per member, named by GitHub account. Each holds that member's own experiments:

- `docs/`: one report per experiment (setup, predictions written before the run, results, the code commit it ran on);
- `plans/`: the JSON plans that were run, each fully specifying one job;
- `summaries/`: one small CSV per run;
- anything else of your own (analysis notebooks, figures, slides).

Rules:

- Do not delete or edit files in another member's folder. If something should move, ask its owner.
- Records are not rewritten after the run. Corrections go into a new dated note that points to the old one.
- Shared material (the proposal, the working plan, group decisions) stays in the top-level `docs/`.

## Hetailang

[H100 experiment index](Hetailang/README.md), [results report](Hetailang/docs/H100_RESULTS_20261107.md),
and [complete per-cell table](Hetailang/summaries/h100_overall_20261107/cells.csv).
Branch: `h100_zhw`. Qwen3-8B-AWQ, Qwen3-8B BF16 and Qwen3-32B BF16 on one H100,
aligned with the H200 reports at `4e0a4f7`. The 7 Nov aggregate contains 425 valid cells and
20 physical-memory exclusions; it incorporates the separate AWQ 8-GiB retest.
Raw request logs remain on the experiment host; the index explains access and reproduction.

## EnderMio

`agreement/outputs_ic_main_n800.jsonl.gz` (13 Dec 2026) holds the greedy outputs behind the output-agreement numbers of
the final report, exported from the raw logs by `scripts/export_agreement_outputs.py`.

Reports and plans moved here from `docs/`, `plans/` and `summaries/` on 2026-10-29 with `git mv` (history preserved). Paths written inside these reports use the old layout: read `docs/X` as `members/EnderMio/docs/X`, `plans/X` as `members/EnderMio/plans/X`, and `summaries/X` as `members/EnderMio/summaries/X`. All of these runs used the shared code at or before commit `656438b`; the plans are in that commit's plan format (target Qwen3-4B).

## KleinBlueC

[`rtx4060_profiling/`](KleinBlueC/rtx4060_profiling/README.md): the RTX 4060 hierarchical profiling study (Qwen3-8B-AWQ;
AR, EAGLE-3 and GPU n-gram; L0 end-to-end matrix to L4 Nsight Compute) behind Section 4.4 and Figure 4 of the final
report. Imported on 13 Dec 2026, unchanged, from
[KleinBlueC/speculative-decoding-profiling-exercise](https://github.com/KleinBlueC/speculative-decoding-profiling-exercise)
at commit `1b5eeba5346285710a9769976ad5297399d1f732` (9 Dec 2026). Its `.gitignore` is the original one, so files under
`experiments/hierarchical_profile/results/` outside `L0_end_to_end/` need `git add -f`. The earlier 4060 serving
study (branch `feat/cqh-4060`) stays where it was merged: `docs/RTX4060_*.md`, `reports/rtx4060/`, `plans/rtx4060/`.

[`cudagraph_followup/`](KleinBlueC/cudagraph_followup/PROVENANCE.md): the CUDA-graph follow-up cohort and the
per-position acceptance transcribed from the 4060 presentation, copied on 13 Dec 2026 from the 4060 paper's Overleaf
data package (`SD_Paper.zip`, `data/source/`).

## s2316829

RTX 2080 Ti runs and report, uploaded through the GitHub web page. Moved here from the top level on 13 Dec 2026 with
`git mv` (contents unchanged): `2080ti_v1/` is the 8 Nov upload (`out 3/`, branch `2080ti_lsc`), `2080ti_v2/` the
14 Nov upload (top-level files, branch `2080ti_lsc_v2`). Each upload's `SUBMISSION_MANIFEST.md` lists its files.

