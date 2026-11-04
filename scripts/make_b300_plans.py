"""Write the B300 plans (plans/b300/*.json). The B300 takes the H200's role in the proposal: the largest card, the only one
that runs Qwen3-32B, and the one on which the KV pool is capped to smaller cards' budgets (capacity vs bandwidth).

  smoke.json         every target x every SD method starts and generates; KV options (FP8, prefix caching, CPU offload)
                     and the 8 GiB emulation start. Run first; later plans assume what it shows.
  tierA_<target>_<memory>.json
                     closed-loop B sweep (offline throughput, tau / c / S, B*) for every SD method and k, FP16/BF16 vs
                     FP8 KV. One plan per GPU; the memory settings are the full card and emulated smaller cards.
  calib_<target>.json
                     open-loop load calibration on the calib half, to place the online rate grid and the SLOs.

Usage: python scripts/make_b300_plans.py [--out plans/b300]
"""
import argparse
import json
from pathlib import Path

TARGETS = ['qwen3-8b-awq', 'qwen3-8b', 'qwen3-32b']
# memory settings per target: full card, and the budgets of cards that target runs on in the proposal (table 2).
# A setting may also carry server options the budget forces, such as the shorter context the 8 GiB emulation needs.
# m126 is what the real H200 gets at gpu_util 0.90 (0.90 x 140.4 GiB), so it lines up with plans/h200 at 32B.
MEMORY = {
    'qwen3-8b-awq': {'full': dict(gpu_util=0.90), 'm8': dict(gpu_mem_gib=8, max_model_len=4096),
                     'm22': dict(gpu_mem_gib=22)},
    'qwen3-8b': {'full': dict(gpu_util=0.90), 'm22': dict(gpu_mem_gib=22), 'm80': dict(gpu_mem_gib=80)},
    'qwen3-32b': {'full': dict(gpu_util=0.90), 'm80': dict(gpu_mem_gib=80), 'm126': dict(gpu_mem_gib=126)},
}
# draft lengths per method (proposal: k in {2, 4, 8}, {8, 16} for DFlash); SuffixDecoding's k is its maximum draft length
K = dict(ngram_gpu=[2, 4, 8], suffix=[8, 16], draft=[2, 4, 8], eagle3=[2, 4, 8], dflash=[8, 16])
NO_DFLASH = {'qwen3-32b'}  # no public DFlash head registered in bench/server.py
CONCURRENCY = [1, 4, 16, 64, 256]


def methods(target):
    return [m for m in K if not (m == 'dflash' and target in NO_DFLASH)]


def smoke():
    servers = []
    for t in TARGETS:
        servers.append(dict(name=f'{t}_ar', target=t, method='ar'))
        servers += [dict(name=f'{t}_{m}_k{K[m][0]}', target=t, method=m, k=K[m][0]) for m in methods(t)]
    t = 'qwen3-8b'
    servers += [dict(name=f'{t}_ar_fp8', target=t, method='ar', kv_cache_dtype='fp8'),
                dict(name=f'{t}_eagle3_k2_fp8', target=t, method='eagle3', k=2, kv_cache_dtype='fp8'),
                dict(name=f'{t}_ar_prefix', target=t, method='ar', prefix_caching=True),
                dict(name=f'{t}_ar_offload', target=t, method='ar', prefix_caching=True, kv_offload_gib=64),
                dict(name=f'{t}_eagle3_k2_offload', target=t, method='eagle3', k=2, prefix_caching=True, kv_offload_gib=64)]
    t = 'qwen3-8b-awq'
    servers += [dict(name=f'{t}_{m}_m8', target=t, method=m, k=2, **MEMORY[t]['m8'])
                for m in ('ar', 'ngram_gpu', 'eagle3', 'draft')]
    for s in servers:
        s['rates'] = [0.5]
    return dict(purpose='Feasibility on B300 (not a measurement): every target x SD method starts and generates; FP8 KV, '
                        'prefix caching, CPU offload and the 8 GiB emulation start. Check server.log for each failure.',
                trace='traces/ic_pilot_n64', max_tokens=256, limit=16, server_defaults=dict(gpu_util=0.90), servers=servers)


def tier_a(target, setting, mem, trace):
    servers = []
    for kv in ('auto', 'fp8'):
        sfx = f'_{setting}' + ('_fp8' if kv == 'fp8' else '')
        servers.append(dict(name=f'ar{sfx}', method='ar', kv_cache_dtype=kv, concurrency=CONCURRENCY))
        for m in methods(target):
            servers += [dict(name=f'{m}_k{k}{sfx}', method=m, k=k, kv_cache_dtype=kv, concurrency=CONCURRENCY) for k in K[m]]
    return dict(purpose=f'Tier A closed loop on B300: {target}, memory {setting} {mem}. Every SD method and k against AR at the '
                        'same KV dtype; B is truncated by KV in effect (check kv_usage_max / preemptions per cell).',
                trace=trace, max_tokens=1024, bench_s=60, bench_warmup_s=10,
                server_defaults={'target': target, 'max_model_len': 8192, **mem}, servers=servers)


def calib(target, trace):
    rates = [1, 2, 4, 8, 12, 16, 24, 32, 48]
    servers = [dict(name='ar', method='ar', rates=rates), dict(name='eagle3_k2', method='eagle3', k=2, rates=rates),
               dict(name='draft_k2', method='draft', k=2, rates=rates)]
    if target not in NO_DFLASH:
        servers.append(dict(name='dflash_k8', method='dflash', k=8, rates=rates))
    return dict(purpose=f'Load calibration on B300, {target}, full card: AR light-load medians fix the SLOs, and each method\'s '
                        'saturation places the main online grid.',
                trace=trace, max_tokens=1024, duration_s=60, min_requests=30,
                server_defaults=dict(target=target, gpu_util=0.90, max_model_len=8192), servers=servers)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='plans/b300')
    ap.add_argument('--trace', default='traces/ic_main_n800', help='trace for the closed-loop sweep')
    ap.add_argument('--calib-trace', default='traces/ic_calib_n3000', help='must hold rate x duration_s requests at the top rate')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plans = {'smoke': smoke()}
    for t in TARGETS:
        for setting, mem in MEMORY[t].items():
            plans[f'tierA_{t}_{setting}'] = tier_a(t, setting, mem, a.trace)
        plans[f'calib_{t}'] = calib(t, a.calib_trace)
    for name, p in plans.items():
        (out / f'{name}.json').write_text(json.dumps(p, indent=1) + '\n')
        print(f"{name}: {len(p['servers'])} servers")


if __name__ == '__main__':
    main()
