# RTX 4060 pause checkpoint

The RTX 4060 experiment was paused on 2026-11-07 at the user's request. The active Docker benchmark container was stopped, and the `docker ps` check showed no running containers. The remaining 1878 MiB reported by host `nvidia-smi` had no listed compute process and is system/display occupancy, not this experiment.

## Saved calibration progress

- Calibration AR completed all nine rates: 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, and 6 req/s.
- GPU n-gram k2 completed 0.25, 0.5, 0.75, 1, 1.5, 2, and 3 req/s.
- GPU n-gram k2 rate 4 req/s was interrupted. The partial metrics stream is preserved at `docker/4060/results/checkpoints/2026-11-07-pause/ngram_gpu_k2_rate4.partial/`; it is not a completed measurement. The copied `run_log.json`, plan, server metadata, and log are beside it.
- GPU n-gram rates 4 and 6, the Suffix calibration, calibration SLO computation, and online main experiment remain to run.

## Completed, reproducible measurements

The smoke feasibility runs, auto-KV closed-loop baselines and k sweep, and FP8-KV closed-loop first-k baselines are saved under the ignored local directory `docker/4060/results/`. The latest living summary table is [RTX4060_RESULTS_DRAFT.md](RTX4060_RESULTS_DRAFT.md); completed closed-loop rows are populated, and calibration/main cells remain pending. Microbenchmark summary CSVs, speedup/step-time reports, and curves are in `reports/rtx4060/`.

The Docker runtime used for these runs was `csci5540-4060:local4060` (`sha256:a8b8c68909986a2de87a9796012c158387bdc9664725aa58c855449f635eb8f0`), built from local base image `tensorrt_llm/devel:latest` (`sha256:f7e1e001bedb3eb9a26399e7ea5e28732f13e74e7c17a271007783e7165a479f`). Runtime packages were PyTorch 2.13.0+cu130, vLLM 0.32.0, Transformers 5.19.0, and Python 3.12. The GPU was an RTX 4060 with 8188 MiB total and driver 610.88 as seen inside the container.

## Resume

Run from the repository root in WSL when the user resumes. The plan and completed cells are checkpointed in `docker/4060/results/calib/`; the interrupted rate 4 cell will be rerun and completed cells will be skipped:

```bash
docker compose --env-file docker/4060/.env -f docker/4060/compose.yaml run --rm bench python bench/run_cells.py --plan plans/rtx4060/calib.json --models /models --out /results/calib --resume
```

After calibration finishes, run `bench/calibrate.py`, select 4–5 common main rates around the measured transitions (preserving the shared rate points 1/2/4 req/s where useful), run `main_auto.json`, and execute `scripts/report_rtx4060.sh` to refresh the result tables and plots.
