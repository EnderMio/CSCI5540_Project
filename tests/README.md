# Tests

GPU-free checks of the benchmark harness: the summarizers, the plan generator, the vLLM argument construction, and the
report scripts run end to end against `tests/fake_server.py`. They need only `numpy` and `aiohttp`, which the staged
runtime already has, so they also run on a GPU node before a job.

```
python -m unittest discover -s tests -t tests          # all of them, about 15 s
python -m unittest discover -s tests -t tests -v       # one line per test
python tests/test_microbench.py                        # one file
python -m unittest discover -s tests -t tests -k tau   # by name
```

| File | Covers |
| --- | --- |
| `test_server.py` | the `speculative_config` of every SD method, the memory resolution, the vLLM command line, and the regexes that read the KV capacity out of a server log |
| `test_lifecycle.py` | orphaned process groups, interrupted startup, occupied ports, failed requests, memory-release failures and unsafe resume records |
| `test_progress.py` | the progress lines `run_cells` prints: the plan's time left and ETA, the per-cell heartbeat from `/metrics`, and that `run_client` keeps the client's output while it beats |
| `test_retest_h200.py` | staged recovery order, unchanged full-card settings, tuned m8 budgets and separate eager diagnostics |
| `test_microbench.py` | `tau_obs` and the step time, including a method that proposes a draft only on some steps |
| `test_metrics.py` | per-request latencies, the /metrics series, window deltas, goodput and the instability flag |
| `test_speedup.py` | which servers a reference is compared with, and where S crosses 1 |
| `test_agreement.py` | reading open-loop and closed-loop output cells, and comparing two sets of outputs |
| `test_steptime.py` | that the fit recovers the step-time terms and each server's drafting cost, and that B* is where the modelled S is 1 |
| `test_score.py` | answer extraction per dataset, the HumanEval harness, and joining outputs to references through the trace |
| `test_workload.py` | every dataset loader, the local file readers, and the calib/main split |
| `test_plans.py` | the committed `plans/b300/*.json` against the generator, and that every server in them yields a command |
| `test_plans_4090d.py` | the same for `plans/4090d/*.json`, plus the orderings a session cut short relies on (AR and every method's first k first, each warm-up right before its server) and the names shared with the B300 plans |
| `test_plans_h200.py` | the same for `plans/h200/*.json`, the server names and memory ceilings shared with the B300 plans of the same target, and that `scripts/run_h200.sh` pins every model and builds every trace the plans name |
| `test_cli.py` | `speedup`, `steptime`, `score`, `agreement`, `metrics`, `calibrate`, `compare` and `run_cells` (including `--resume`) as a job runs them |
| `test_fake_server.py` | the fake server's own accounting, and the client and microbenchmark against it |

Two tests need `pyarrow` (a real SPEED-Bench parquet file) and skip without it; the same two cases also run against a
stub, so the loader is covered either way.

What these cannot cover is anything that needs a real engine: that vLLM streams one chunk per engine step (the
assumption `tau_obs` rests on), that `dtype=auto` loads the AWQ weights in FP16, whether the 8 GiB emulation fits a
drafter, and whether the `/metrics` names and the offload flags match the installed vLLM. `docs/B300_PLAN.md` lists
those as the first things a GPU job checks.
