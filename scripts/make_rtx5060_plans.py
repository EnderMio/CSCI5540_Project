"""Generate conservative 8 GiB RTX 5060 plans; feasibility is established by smoke, not assumed."""
import argparse
import json
from pathlib import Path

K = {'ar': [0], 'ngram_gpu': [2, 4, 8], 'suffix': [8, 16],
     'draft': [2, 4, 8], 'eagle3': [2, 4, 8], 'dflash': [8, 16]}
DEFAULTS = dict(target='qwen3-8b-awq', gpu_util=0.86, max_model_len=4096,
                max_num_seqs=8, dtype='auto', kv_cache_dtype='auto', prefix_caching=False,
                extra_args=['--max-num-batched-tokens', '512', '--enforce-eager'])
BATCHES = [1, 4, 16, 64, 256]
RATES = [0.05, 0.1, 0.2, 0.4, 0.8]


def configs(methods, full=True):
    for method in methods:
        for k in K[method] if full else K[method][:1]:
            for cache in ([0, 10000] if method == 'suffix' else [None]):
                c = dict(name=method, method=method)
                if k:
                    c.update(name=f'{method}_k{k}', k=k)
                if cache is not None:
                    c.update(name=c['name'] + ('_cache_on' if cache else '_cache_off'),
                             spec_extra={'suffix_decoding_max_cached_requests': cache})
                yield c


def make_plans(methods=None, rates=None):
    methods, rates = methods or list(K), rates or RATES
    common = dict(server_defaults=DEFAULTS.copy(), sampling={'temperature': 0.0}, max_tokens=1024)
    smoke = []
    for kv in ['auto', 'fp8']:
        for c in configs(methods, full=False):
            smoke.append(dict(c, name=c['name'] + '_' + kv, kv_cache_dtype=kv, rates=[0.25]))
    plans = {'smoke': dict(common, purpose='Feasibility only: inspect every failure on this physical card.',
                          trace='traces/rtx5060/pilot', max_tokens=256, limit=8, servers=smoke)}
    for kv in ['auto', 'fp8']:
        servers = []
        for repeat in range(1, 4):
            for b in BATCHES:
                for c in configs(methods):
                    c = dict(c, name=f'{c["name"]}_{kv}_b{b}_r{repeat}', kv_cache_dtype=kv,
                             trace=f'traces/rtx5060/main_r{repeat}')
                    servers.extend([dict(c, name=c['name'] + '_warmup'), dict(c, concurrency=[b])])
        plans['offline_' + kv] = dict(common, purpose='One fresh server per B/config/repeat; B is offered concurrency, '
                                     'not actual engine batch size (max_num_seqs=8).',
                                     trace='traces/rtx5060/main_r1', trace_cycle=False,
                                     bench_s=60, bench_warmup_s=10, servers=servers)
    calib = [dict(c, name=f'{c["name"]}_rate{rate:g}', rates=[rate])
             for rate in rates for c in configs(methods, full=False)]
    plans['calibration'] = dict(common, purpose='Provisional load grid; choose final rates from actual 5060 saturation.',
                              trace='traces/rtx5060/calib', duration_s=60, min_requests=30, servers=calib)
    online = [dict(c, name=f'{c["name"]}_rate{rate:g}_r{rep}', rates=[rate],
                   trace=f'traces/rtx5060/main_r{rep}')
              for rep in range(1, 4) for rate in rates for c in configs(methods, full=False)]
    plans['online'] = dict(common, purpose='Run only after calibration and explicit rate selection; one server per cell.',
                          trace='traces/rtx5060/main_r1', duration_s=120, min_requests=30, servers=online)
    return plans


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', default='plans/rtx5060')
    ap.add_argument('--methods', default=','.join(K), help='retain AR and only methods that pass local smoke')
    ap.add_argument('--rates', default=','.join(map(str, RATES)))
    a = ap.parse_args()
    methods = a.methods.split(',')
    if len(set(methods)) != len(methods) or 'ar' not in methods or set(methods) - K.keys():
        ap.error('methods must be unique known methods and must include ar')
    rates = [float(x) for x in a.rates.split(',')]
    if any(not 0 < r <= 2000 / 120 for r in rates) or len(set(rates)) != len(rates):
        ap.error('rates must be unique, positive and fit the 2000-request online trace')
    methods = ['ar'] + [m for m in methods if m != 'ar']
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, plan in make_plans(methods, rates).items():
        (out / f'{name}.json').write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8')
        print(name, sum(bool(s.get('rates') or s.get('concurrency')) for s in plan['servers']), 'cells')


if __name__ == '__main__':
    main()
