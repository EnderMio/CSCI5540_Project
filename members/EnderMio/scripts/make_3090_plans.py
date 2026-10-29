"""Write the RTX 3090 plans of the hardware ladder (members/EnderMio/plans/3090/*.json), following
scripts/make_b300_plans.py (targets, methods, draft lengths, concurrency, KV dtypes) so the cells line up with the B300's
22 GiB emulation. Differences, all forced by the card or by what the 3090 runs showed:
  - the full card only (24 GB; the B300 emulates it as m22);
  - no SuffixDecoding (the runtime has no arctic-inference);
  - each measured server is preceded by a throwaway start with the same settings, because the first start of a
    configuration on a node reports about 0.6 GiB less KV (members/EnderMio/docs/SMOKE_MERGED_20261029.md), which on a
    24 GB card moves the KV-limited concurrency;
  - one plan per (target, KV dtype), so a job's two GPUs run the BF16/FP16 and FP8 KV halves of one target in parallel.

  smoke8b.json                 every 8B target x method starts and generates (DFlash included: its vLLM support is unknown)
  tierA_<target>_full_<kv>.json  closed-loop B sweep, every method and k against AR at the same KV dtype

Usage: python members/EnderMio/scripts/make_3090_plans.py [--out members/EnderMio/plans/3090]
"""
import argparse
import json
from pathlib import Path

TARGETS = ['qwen3-8b-awq', 'qwen3-8b']
K = dict(ngram_gpu=[2, 4, 8], draft=[2, 4, 8], eagle3=[2, 4, 8], dflash=[8, 16])
CONCURRENCY = [1, 4, 16, 64, 256]
MEM = dict(gpu_util=0.90)


def smoke():
    servers = []
    for t in TARGETS:
        servers.append(dict(name=f'{t}_ar', target=t, method='ar'))
        servers += [dict(name=f'{t}_{m}_k{K[m][0]}', target=t, method=m, k=K[m][0]) for m in K]
        servers.append(dict(name=f'{t}_ar_fp8', target=t, method='ar', kv_cache_dtype='fp8'))
    for s in servers:
        s['rates'] = [0.5]
    return dict(purpose='Feasibility on one RTX 3090 (not a measurement): every 8B target x SD method starts and generates at '
                        'the full card; FP8 KV starts. Check server.log for each failure.',
                trace='traces/ic_pilot_n64', max_tokens=256, limit=16, server_defaults=dict(**MEM, max_model_len=8192), servers=servers)


def tier_a(target, kv, methods):
    servers = []
    sfx = '_full' + ('_fp8' if kv == 'fp8' else '')
    cfgs = [dict(name=f'ar{sfx}', method='ar')] + [dict(name=f'{m}_k{k}{sfx}', method=m, k=k) for m in methods for k in K[m]]
    for c in cfgs:
        servers.append(dict(c, name=c['name'] + '_warmup', kv_cache_dtype=kv, concurrency=[1]))
        servers.append(dict(c, kv_cache_dtype=kv, concurrency=CONCURRENCY))
    return dict(purpose=f'Tier A closed loop on one RTX 3090: {target}, full card (gpu_util 0.90), KV {kv}. Every SD method and k '
                        'against AR at the same KV dtype; each measured server follows a throwaway warm-up start (*_warmup). '
                        'B is truncated by KV in effect (check kv_usage_max / preemptions per cell).',
                trace='traces/ic_main_n800', max_tokens=1024, bench_s=60, bench_warmup_s=10,
                server_defaults={'target': target, 'max_model_len': 8192, **MEM}, servers=servers)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='members/EnderMio/plans/3090')
    ap.add_argument('--no-dflash', action='store_true', help='leave DFlash out of the Tier A plans (if the smoke shows it does not start)')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    methods = [m for m in K if not (a.no_dflash and m == 'dflash')]
    plans = {'smoke8b': smoke()}
    for t in TARGETS:
        for kv in ('auto', 'fp8'):
            plans[f'tierA_{t}_full_{kv}'] = tier_a(t, kv, methods)
    for name, p in plans.items():
        (out / f'{name}.json').write_text(json.dumps(p, indent=1) + '\n')
        print(f"{name}: {len(p['servers'])} servers")


if __name__ == '__main__':
    main()
