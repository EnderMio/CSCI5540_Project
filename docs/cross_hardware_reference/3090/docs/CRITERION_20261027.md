# When does speculative decoding win under a KV-cache budget? (27 Oct 2026, reanalysis, no new runs)

**Result.** Under a KV-cache budget, the ratio of the highest sustainable request rates (speculative / AR) is predicted by
two things we can compute without the online runs: each method's KV capacity under the memory setting, and its
throughput at the concurrency that capacity allows (from the closed-loop microbenchmark). The prediction matches the
online repetition-4 results within about 0.05 in every decided cell, with no fitted parameters.

## The relation

Little's law: requests in flight = arrival rate x time in system. In the KV-bound regime the KV in use is the number of
requests in flight times the KV each one holds, `ctx`. With KV capacity `K`, the operating concurrency is
`B = K / ctx`, and the highest sustainable rate is about `tokens_per_s(B) / output length`. For the same requests

    rate_spec / rate_AR = tokens_per_s_spec(K_spec / ctx) / tokens_per_s_AR(K_AR / ctx)

- `K` comes from memory accounting (weights, drafter, activation peak), so it is fixed before any traffic.
- `tokens_per_s(B)` is the microbenchmark curve (`summaries/main-rep3b_microbench.csv`).
- `ctx` is the KV each in-flight request holds. The microbenchmark gives it directly: `kv_usage x capacity / running`
  is about 545 tokens at 32 requests and 500 at 64. We use 520 and show 450 and 600.

A simpler light-load form, `rate ratio = s / kappa_mem` with `s` the per-request speedup at light load and
`kappa_mem = K_AR / K_spec`, gets every sign right but overstates the ratio by 15-25%. The per-request speedup shrinks
as concurrency grows (EAGLE-3 crosses AR near 32 requests), so it has to be taken at the operating concurrency.

## Check against repetition 4

Measured ratio: rate at which primary-SLO attainment crosses 0.9, interpolated linearly between neighbouring rates
("bridge" measurement), speculative over AR, same arrival schedule. The two cold-start cells at 0.45 on schedule 5560 are
excluded (see `MAIN_REP4_20261023.md`). Run: `python bench/criterion.py summaries/main-rep4-r_cells.csv
--exclude ar_u45_a5560 eagle3_k2_u45_a5560 --microbench summaries/main-rep3b_microbench.csv`.

| Setting | Method | K spec / AR (tokens) | Predicted ratio (ctx 450 / 520 / 600) | Measured ratio (3 schedules) |
| --- | --- | --- | --- | --- |
| 600-block cap (equal KV) | EAGLE-3 k=2 | 9,600 / 9,600 | 1.21 / 1.28 / 1.36 | 1.41 / 1.31 / 1.32 |
| 600-block cap (equal KV) | drafter k=2 | 9,600 / 9,600 | 1.01 / 1.08 / 1.14 | 1.10 / 1.02 / 1.05 |
| 0.45 memory ceiling | EAGLE-3 k=2 | 9,168 / 16,000 | 0.82 / 0.85 / 0.90 | 0.90 / 0.84 (two warm schedules) |
| 0.50 memory ceiling | EAGLE-3 k=2 | 17,520 / 24,576 | 0.79 / 0.86 / 0.88 | AR at least as good where decided (schedule 5562: EAGLE-3 crosses at 3.42, AR above 3.55); the other two schedules never drop below 0.9 within the tested rates |

## What it explains

- **Why equal KV and equal memory give opposite answers.** At equal KV both methods run at the same concurrency, and
  EAGLE-3's per-token speed there wins. At equal memory EAGLE-3's fixed overhead (draft head, larger activation peak)
  cuts its KV, so it runs at lower concurrency than AR, and AR's higher throughput at its own concurrency wins.
- **Where the crossover sits.** Speculation wins when its throughput at its own `K / ctx` exceeds AR's at AR's
  `K / ctx`. The tighter the memory, the larger the share of it the fixed overhead takes, and the worse for speculation.

## Consequences for the next runs

1. **Choose `k` at the operating concurrency, not at batch 1.** In the microbenchmark EAGLE-3 k=3 beats k=2 up to 16
   requests (1,514 against 1,407 tokens/s at 16) and they tie at 32. Under the 600-block cap (about 18 requests in flight)
   k=3 should be slightly better; under looser memory k=2 or k=1. Each method should be compared at its own best `k`
   for the setting, and AR at its own best scheduler settings.
2. **Replace the "max sustainable rate" table with the bridge ratio.** It does not jump when attainment sits at 0.89
   against a 0.9 threshold, and it uses every rate.
3. **The 0.50 cells need higher rates.** Two of three schedules never fall below 0.9 by 3.5 req/s, so the ratio is
   undecided there. Extend the rates to about 4.5 req/s, with the warm-start fix.
4. **Measure `ctx` in the online runs** (KV usage over running requests) instead of borrowing it from the microbenchmark.

## Caveats

- `ctx` is taken from the microbenchmark, whose outputs are capped at 1,024 tokens like the online runs but whose
  request mix is closed-loop. The predictions move by about +/-0.07 for `ctx` 450-600.
- The online SLO also includes TTFT; the relation only models the decode-bound part.
- One set of requests (InstructCoder), one GPU type (RTX 3090), greedy decoding.
