"""Write the H200 plans (plans/h200/*.json). The H200 is the Hopper rung of the hardware ladder: 141 GB HBM3e at about
4.8 TB/s, FP8 KV supported, and with the B300 the only card that holds Qwen3-32B in BF16. Its memory ceilings match the
B300's emulations (8, 22 and 80 GiB), so at the same ceiling the two separate Hopper at 4.8 TB/s from Blackwell Ultra at
about 8 TB/s, and the 22 GiB ceiling sits next to the real 24 GB 4090D (Ada, about 1.0 TB/s).

The card is one GPU on a host with direct internet access (US), run in sessions of any length, so the plans follow
scripts/make_4090d_plans.py (server names, warm-ups, priority order, resume) with the B300's targets and grid:
  - one plan per (target, memory, KV dtype), run in ORDER; scripts/run_h200.sh resumes a plan where the last session
    stopped (bench/run_cells.py --resume);
  - ORDER: every target's smoke and full-card sweep first (the anchor each card shares), then FP8 KV, then the memory
    emulations, then the load calibrations;
  - inside a plan, AR first, then every method at its first k, then the remaining k, so a plan cut short still has
    every method against AR;
  - the full k sweep only at the default KV dtype on the full card; FP8 KV and the emulations take each method's
    first k;
  - B in {1, 4, 16, 64, 256} on the full card, as on the B300; {1, 4, 16, 64} under a ceiling, where B = 256 cannot
    hold its KV (Qwen3-32B keeps about 15 GiB of KV at 80 GiB) and only adds a long drain, as on the 4090D;
  - each measured server follows a start-only warm-up with the same settings (no cells): the first start of a
    configuration on a machine reports about 0.6 GiB less KV (EnderMio's 3090 smoke, 29 Oct), which at 8 or 22 GiB
    moves the KV-limited B. The warm-up writes vLLM's compile cache; it does not measure anything.
  - no prefix caching or CPU offload: they need multi-turn traces (docs/B300_PLAN.md).

  smoke_<target>.json                every SD method starts and generates on the full card, FP8 KV starts, and the
                                     tightest emulation for that target starts with every method (AWQ 8 GiB, BF16 22 GiB,
                                     32B 80 GiB)
  tierA_<target>_<memory>_<kv>.json  closed-loop B sweep against AR at the same memory and KV dtype
  calib_<target>.json                open-loop load calibration (SLOs and the online grid)

Traces (built by scripts/run_h200.sh traces): ic_pilot_n64 (smoke), ic_main_n800 (Tier A), ic_calib_n2400 (calib).

Usage: python scripts/make_h200_plans.py [--out plans/h200] [--skip suffix,dflash]
"""
import argparse
import json
from pathlib import Path

TARGETS = ['qwen3-8b-awq', 'qwen3-8b', 'qwen3-32b']
# draft lengths per method as in the B300 plans; the order is the order the methods run in (public heads first,
# SuffixDecoding last since it needs arctic-inference built into the runtime)
K = dict(eagle3=[2, 4, 8], ngram_gpu=[2, 4, 8], draft=[2, 4, 8], dflash=[8, 16], suffix=[8, 16])
NO_DFLASH = {'qwen3-32b'}  # no public DFlash head registered in bench/server.py
# (target, memory, KV dtype) -> methods proven unable to start there on the H200 (vLLM 0.32), left out of the Tier A
# plans explicitly rather than given a larger budget under the same name (docs/H200_RETEST.md). The smoke plans keep
# probing them: recording such failures is what they are for.
#   full fp8: AWQ runs FP16 activations, FA3 accepts FP8 KV only with BF16 output, and the DFlash drafter's attention
#             does not follow --attention-backend FLASHINFER, so it still reaches FA3 and fails.
#   m8:       with CUDA graphs a drafter leaves no KV at 8 GiB (retest: EAGLE3 -1.25, draft -1.08, DFlash -3.08 GiB
#             available); AR, ngram and suffix fit once the warm-up has written the compile cache.
INFEASIBLE = {('qwen3-8b-awq', 'full', 'fp8'): {'dflash'},
              ('qwen3-8b-awq', 'm8', 'auto'): {'eagle3', 'draft', 'dflash'}}
# the ceilings are the B300's emulations; the 8 GiB one needs the shorter context there too
MEMORY = dict(full=dict(gpu_util=0.90, max_model_len=8192),
              m8=dict(gpu_mem_gib=8, max_model_len=4096, max_num_seqs=64,
                      extra_args=['--max-num-batched-tokens', '2048']),
              m22=dict(gpu_mem_gib=22, max_model_len=8192), m80=dict(gpu_mem_gib=80, max_model_len=8192))
CONCURRENCY = dict(full=[1, 4, 16, 64, 256], m80=[1, 4, 16, 64], m22=[1, 4, 16, 64], m8=[1, 4, 16, 64])
# per target, the emulation most likely not to fit a drafter: the smoke starts every method there
SMOKE_MEMORY = {'qwen3-8b-awq': 'm8', 'qwen3-8b': 'm22', 'qwen3-32b': 'm80'}
# (target, memory, KV dtype, every k or the first only)
SWEEPS = [('qwen3-8b-awq', 'full', 'auto', True), ('qwen3-8b', 'full', 'auto', True), ('qwen3-32b', 'full', 'auto', True),
          ('qwen3-8b-awq', 'full', 'fp8', False), ('qwen3-8b', 'full', 'fp8', False), ('qwen3-32b', 'full', 'fp8', False),
          ('qwen3-8b-awq', 'm22', 'auto', False), ('qwen3-8b-awq', 'm8', 'auto', False), ('qwen3-8b', 'm22', 'auto', False),
          ('qwen3-32b', 'm80', 'auto', False)]
# the calib half of InstructCoder's valid.json has 2832 rows, so the top rate x duration_s stays at or below that
CALIB_RATES = {'qwen3-8b-awq': [1, 2, 4, 8, 16, 24, 32, 40], 'qwen3-8b': [1, 2, 4, 8, 16, 24, 32, 40],
               'qwen3-32b': [1, 2, 4, 8, 12, 16, 24]}
ORDER = ['smoke_qwen3-8b-awq', 'tierA_qwen3-8b-awq_full_auto', 'smoke_qwen3-8b', 'tierA_qwen3-8b_full_auto',
         'smoke_qwen3-32b', 'tierA_qwen3-32b_full_auto',
         'tierA_qwen3-8b-awq_full_fp8', 'tierA_qwen3-8b_full_fp8', 'tierA_qwen3-32b_full_fp8',
         'tierA_qwen3-8b-awq_m22_auto', 'tierA_qwen3-8b-awq_m8_auto', 'tierA_qwen3-8b_m22_auto', 'tierA_qwen3-32b_m80_auto',
         'calib_qwen3-8b-awq', 'calib_qwen3-8b', 'calib_qwen3-32b']


def target_methods(target, methods, setting='full', kv='auto'):
    return [m for m in methods
            if not (m == 'dflash' and target in NO_DFLASH) and m not in INFEASIBLE.get((target, setting, kv), ())]


def by_priority(methods, every_k):
    """(method, k) pairs: every method at its first k, then the second k of each, and so on."""
    depth = max(len(K[m]) for m in methods) if every_k else 1
    return [(m, K[m][i]) for i in range(depth) for m in methods if i < len(K[m])]


def attention_options(target, kv):
    # H200 + AWQ uses FP16 activations. FA3's FP8 path requires BF16 output and fails
    # profiling in vLLM 0.32. Keep the activation dtype and select FlashInfer for FP8 KV.
    return {'extra_args': ['--attention-backend', 'FLASHINFER']} if target == 'qwen3-8b-awq' and kv == 'fp8' else {}


def smoke(t, methods):
    ms = target_methods(t, methods)
    em = SMOKE_MEMORY[t]
    servers = [dict(name=f'{t}_ar', target=t, method='ar')]
    servers += [dict(name=f'{t}_{m}_k{k}', target=t, method=m, k=k) for m, k in by_priority(ms, False)]
    servers.append(dict(name=f'{t}_ar_fp8', target=t, method='ar', kv_cache_dtype='fp8', **attention_options(t, 'fp8')))
    if 'eagle3' in ms:
        servers.append(dict(name=f'{t}_eagle3_k2_fp8', target=t, method='eagle3', k=2, kv_cache_dtype='fp8',
                            **attention_options(t, 'fp8')))
    servers.append(dict(name=f'{t}_ar_{em}', target=t, method='ar', **MEMORY[em]))
    servers += [dict(name=f'{t}_{m}_k{k}_{em}', target=t, method=m, k=k, **MEMORY[em]) for m, k in by_priority(ms, False)]
    for s in servers:
        s['rates'] = [2]
    return dict(purpose=f'Feasibility on one H200 (not a measurement): {t} with every SD method starts and generates on the '
                        f'full card, FP8 KV starts, and every method starts at {MEMORY[em]["gpu_mem_gib"]} GiB. Check '
                        'server.log for each failure, then regenerate the plans with --skip for methods that cannot start.',
                trace='traces/ic_pilot_n64', max_tokens=256, limit=16, server_defaults=dict(MEMORY['full']),
                stop_on_baseline_failure=True, servers=servers)


def tier_a(target, setting, kv, methods, every_k):
    sfx = f'_{setting}' + ('_fp8' if kv == 'fp8' else '')
    cfgs = [dict(name=f'ar{sfx}', method='ar')] + \
           [dict(name=f'{m}_k{k}{sfx}', method=m, k=k) for m, k in by_priority(target_methods(target, methods, setting, kv), every_k)]
    servers = []
    for c in cfgs:
        servers.append(dict(c, name=c['name'] + '_warmup', kv_cache_dtype=kv))
        servers.append(dict(c, kv_cache_dtype=kv, concurrency=CONCURRENCY[setting]))
    return dict(purpose=f'Tier A closed loop on one H200: {target}, memory {setting} {MEMORY[setting]}, KV {kv}. AR, then '
                        'every SD method at its first k' + (', then the other k' if every_k else '') + ', at the same KV '
                        'dtype; each measured server follows a start-only warm-up (*_warmup). B is truncated by KV in effect '
                        '(check kv_usage_max / preemptions per cell).',
                trace='traces/ic_main_n800', max_tokens=1024, bench_s=60, bench_warmup_s=10,
                server_defaults={'target': target, **MEMORY[setting], **attention_options(target, kv)}, servers=servers)


def calib(target, methods):
    rates = CALIB_RATES[target]
    ms = target_methods(target, methods)
    servers = [dict(name='ar', method='ar', rates=rates)] + \
              [dict(name=f'{m}_k{k}', method=m, k=k, rates=rates) for m, k in [('eagle3', 2), ('draft', 2), ('dflash', 8)]
               if m in ms]
    return dict(purpose=f'Load calibration on one H200, {target}, full card: AR light-load medians fix the SLOs, and each '
                        'method\'s saturation places the online grid.',
                trace='traces/ic_calib_n2400', max_tokens=1024, duration_s=60, min_requests=30,
                server_defaults=dict(target=target, **MEMORY['full']), servers=servers)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='plans/h200')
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
    for t in TARGETS:
        plans[f'calib_{t}'] = calib(t, methods)
    for name in ORDER:
        p = plans[name]
        (out / f'{name}.json').write_text(json.dumps(p, indent=1) + '\n')
        measured = sum(1 for s in p['servers'] if not s['name'].endswith('_warmup'))
        print(f"{name}: {len(p['servers'])} servers ({measured} measured)")


if __name__ == '__main__':
    main()
