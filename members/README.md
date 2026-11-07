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

Reports and plans moved here from `docs/`, `plans/` and `summaries/` on 2026-10-29 with `git mv` (history preserved). Paths written inside these reports use the old layout: read `docs/X` as `members/EnderMio/docs/X`, `plans/X` as `members/EnderMio/plans/X`, and `summaries/X` as `members/EnderMio/summaries/X`. All of these runs used the shared code at or before commit `656438b`; the plans are in that commit's plan format (target Qwen3-4B).
