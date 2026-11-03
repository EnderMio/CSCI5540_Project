"""Write the RTX 4090D plans (plans/4090d/*.json). The 4090D is the Ada rung of the hardware ladder: 24 GB like the 3090
and the B300's m22 emulation, about 1.0 TB/s, FP8 KV supported. Its 8 GiB emulation runs on the same architecture as
the RTX 4060, so the two separate capacity from bandwidth without an architecture change.

The card is rented for a few hours at a time, so the plans follow scripts/make_b300_plans.py (targets, methods, draft
lengths, KV dtypes, server names) with what a short budget forces:
  - one plan per (target, memory, KV dtype), run in the priority order of ORDER; scripts/run_4090d.sh resumes a plan
    where the last session stopped (bench/run_cells.py --resume);
  - every Qwen3-8B-AWQ plan before any Qwen3-8B (BF16) one: the AWQ part needs 10.5 GB of downloads, Qwen3-8B another
    16.4 GB, which can come later (scripts/run_4090d.sh models all);
  - inside a plan, AR first, then every method at its first k, then the remaining k, so a plan cut short still has
    every method against AR;
  - the full k sweep only at the default KV dtype on the full card; FP8 KV and the 8 GiB emulation take each method's
    first k;
  - B in {1, 4, 16, 64}: on 24 GB, B = 256 cannot hold its KV for either target and only adds a long drain;
  - each measured server follows a start-only warm-up with the same settings (no cells): the first start of a
    configuration on a machine reports about 0.6 GiB less KV (EnderMio's 3090 smoke, 29 Oct), which on 24 GB moves the
    KV-limited B. The warm-up writes vLLM's compile cache; it does not measure anything.
  - no prefix caching or CPU offload: they need multi-turn traces (docs/B300_PLAN.md).

  smoke_<target>.json                every SD method and FP8 KV start and generate (for AWQ also the 8 GiB emulation)
  tierA_<target>_<memory>_<kv>.json  closed-loop B sweep against AR at the same memory and KV dtype
  calib_qwen3-8b-awq.json            open-loop load calibration (SLOs and the online grid); last of the AWQ part

Traces (built by scripts/run_4090d.sh traces): ic_pilot_n64 (smoke), ic_main_n800 (Tier A), ic_calib_n1000 (calib).

Usage: python scripts/make_4090d_plans.py [--out plans/4090d] [--skip suffix,dflash]
"""
import argparse
import json
from pathlib import Path

TARGETS = ['qwen3-8b-awq', 'qwen3-8b']
# draft lengths per method as in the B300 plans; the order is the order the methods run in (public heads first,
# SuffixDecoding last since it needs arctic-inference built into the runtime)
K = dict(eagle3=[2, 4, 8], ngram_gpu=[2, 4, 8], draft=[2, 4, 8], dflash=[8, 16], suffix=[8, 16])
CONCURRENCY = [1, 4, 16, 64]
MEMORY = dict(full=dict(gpu_util=0.90, max_model_len=8192), m8=dict(gpu_mem_gib=8, max_model_len=4096))
# (target, memory, KV dtype, every k or the first only)
SWEEPS = [('qwen3-8b-awq', 'full', 'auto', True), ('qwen3-8b-awq', 'full', 'fp8', False), ('qwen3-8b-awq', 'm8', 'auto', False),
          ('qwen3-8b', 'full', 'auto', True), ('qwen3-8b', 'full', 'fp8', False)]
# the AWQ part, then the BF16 part; most important first within each
ORDER = ['smoke_qwen3-8b-awq', 'tierA_qwen3-8b-awq_full_auto', 'tierA_qwen3-8b-awq_full_fp8', 'tierA_qwen3-8b-awq_m8_auto',
         'calib_qwen3-8b-awq', 'smoke_qwen3-8b', 'tierA_qwen3-8b_full_auto', 'tierA_qwen3-8b_full_fp8']


def by_priority(methods, every_k):
    """(method, k) pairs: every method at its first k, then the second k of each, and so on."""
    depth = max(len(K[m]) for m in methods) if every_k else 1
    return [(m, K[m][i]) for i in range(depth) for m in methods if i < len(K[m])]


def smoke(t, methods):
    servers = [dict(name=f'{t}_ar', target=t, method='ar')]
    servers += [dict(name=f'{t}_{m}_k{k}', target=t, method=m, k=k) for m, k in by_priority(methods, False)]
    servers.append(dict(name=f'{t}_ar_fp8', target=t, method='ar', kv_cache_dtype='fp8'))
    if t == 'qwen3-8b-awq':  # FP8 KV with a drafter, and the 8 GiB emulation, which only the 4-bit weights fit
        servers.append(dict(name=f'{t}_eagle3_k2_fp8', target=t, method='eagle3', k=2, kv_cache_dtype='fp8'))
        servers.append(dict(name=f'{t}_ar_m8', target=t, method='ar', **MEMORY['m8']))
        servers += [dict(name=f'{t}_{m}_k{k}_m8', target=t, method=m, k=k, **MEMORY['m8']) for m, k in by_priority(methods, False)]
    for s in servers:
        s['rates'] = [2]
    return dict(purpose=f'Feasibility on one RTX 4090D (not a measurement): {t} with every SD method starts and generates on '
                        'the full card, and FP8 KV starts' + (', as does the 8 GiB emulation' if t == 'qwen3-8b-awq' else '')
                        + '. Check server.log for each failure, then regenerate the plans with --skip for methods that '
                        'cannot start.',
                trace='traces/ic_pilot_n64', max_tokens=256, limit=16, server_defaults=dict(MEMORY['full']), servers=servers)


def tier_a(target, setting, kv, methods, every_k):
    sfx = f'_{setting}' + ('_fp8' if kv == 'fp8' else '')
    cfgs = [dict(name=f'ar{sfx}', method='ar')] + [dict(name=f'{m}_k{k}{sfx}', method=m, k=k) for m, k in by_priority(methods, every_k)]
    servers = []
    for c in cfgs:
        servers.append(dict(c, name=c['name'] + '_warmup', kv_cache_dtype=kv))
        servers.append(dict(c, kv_cache_dtype=kv, concurrency=CONCURRENCY))
    return dict(purpose=f'Tier A closed loop on one RTX 4090D: {target}, memory {setting} {MEMORY[setting]}, KV {kv}. AR, then '
                        'every SD method at its first k' + (', then the other k' if every_k else '') + ', at the same KV '
                        'dtype; each measured server follows a start-only warm-up (*_warmup). B is truncated by KV in effect '
                        '(check kv_usage_max / preemptions per cell).',
                trace='traces/ic_main_n800', max_tokens=1024, bench_s=60, bench_warmup_s=10,
                server_defaults={'target': target, **MEMORY[setting]}, servers=servers)


def calib(methods):
    rates = [1, 2, 4, 8, 12, 16]
    servers = [dict(name='ar', method='ar', rates=rates)] + \
              [dict(name=f'{m}_k{k}', method=m, k=k, rates=rates) for m, k in [('eagle3', 2), ('draft', 2)] if m in methods]
    return dict(purpose='Load calibration on one RTX 4090D, qwen3-8b-awq, full card: AR light-load medians fix the SLOs, and '
                        'each method\'s saturation places the online grid.',
                # rate x duration_s at the top rate is 960 requests; the calib half of InstructCoder's valid.json has
                # only 2832 rows, so the B300's ic_calib_n3000 cannot be built from it
                trace='traces/ic_calib_n1000', max_tokens=1024, duration_s=60, min_requests=30,
                server_defaults=dict(target='qwen3-8b-awq', **MEMORY['full']), servers=servers)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='plans/4090d')
    ap.add_argument('--skip', default='', help='comma-separated SD methods to leave out (those the smoke shows cannot start)')
    a = ap.parse_args()
    skip = {m for m in a.skip.split(',') if m}
    assert skip <= set(K), f'unknown methods: {sorted(skip - set(K))}'
    methods = [m for m in K if m not in skip]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plans = {f'smoke_{t}': smoke(t, methods) for t in TARGETS}
    for t, setting, kv, every_k in SWEEPS:
        plans[f'tierA_{t}_{setting}_{kv}'] = tier_a(t, setting, kv, methods, every_k)
    plans['calib_qwen3-8b-awq'] = calib(methods)
    for name in ORDER:
        p = plans[name]
        (out / f'{name}.json').write_text(json.dumps(p, indent=1) + '\n')
        measured = sum(1 for s in p['servers'] if not s['name'].endswith('_warmup'))
        print(f"{name}: {len(p['servers'])} servers ({measured} measured)")


if __name__ == '__main__':
    main()
