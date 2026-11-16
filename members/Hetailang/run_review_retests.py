#!/usr/bin/env python3
"""Controlled H100 follow-ups to the November 8 shared-results review.

diagnostic: AWQ DFlash compiled/eager and a BF16 control at B=16.
dtype: AWQ with BF16 activations and unquantized Qwen3-8B with FP16 at B=16.
dtype-matrix: all four quantized/unquantized x FP16/BF16 DFlash controls at B=16.
suffix: fresh server per B, cache on/off, unique main-split prompts, paired AR.
Raw historical runs are untouched. Use --prepare-only before a GPU allocation.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import run_comparison_experiments as common

ROOT = common.ROOT


def make_plan(phase, trace, repeats=1, batches=(64, 256), targets=('qwen3-8b',)):
    plan = dict(purpose='H100 controlled review retest; fresh server per cell, unique requests.',
                trace=str(trace), trace_cycle=False, max_tokens=1024, bench_s=60, bench_warmup_s=10,
                stop_on_baseline_failure=True,
                server_defaults=dict(gpu_util=0.9, max_model_len=8192, max_num_seqs=256,
                                     dtype='auto', kv_cache_dtype='auto', prefix_caching=False,
                                     startup_timeout=1800), servers=[])
    if phase in ('diagnostic', 'dtype', 'dtype-matrix'):
        configs = [
            dict(name='awq_dflash_compiled', target='qwen3-8b-awq', method='dflash', k=8),
            dict(name='awq_dflash_eager', target='qwen3-8b-awq', method='dflash', k=8,
                 extra_args=['--enforce-eager']),
            dict(name='bf16_dflash_compiled', target='qwen3-8b', method='dflash', k=8),
            dict(name='awq_ar_compiled', target='qwen3-8b-awq', method='ar'),
            dict(name='bf16_ar_compiled', target='qwen3-8b', method='ar'),
        ]
        if phase in ('dtype', 'dtype-matrix'):
            configs = [
                dict(name='awq_bf16_dflash_compiled', target='qwen3-8b-awq', method='dflash', k=8,
                     dtype='bfloat16'),
                dict(name='unquantized_fp16_dflash_compiled', target='qwen3-8b', method='dflash', k=8,
                     dtype='float16'),
            ]
            if phase == 'dtype-matrix':
                configs.insert(0, dict(name='awq_fp16_dflash_compiled', target='qwen3-8b-awq', method='dflash',
                                       k=8, dtype='float16'))
                configs.append(dict(name='unquantized_bf16_dflash_compiled', target='qwen3-8b', method='dflash',
                                    k=8, dtype='bfloat16'))
        for rep in range(1, repeats + 1):
            for c in configs:
                plan['servers'].append(dict(c, name=f"{c['name']}_r{rep}", concurrency=[16]))
    else:
        for target in targets:
            for rep in range(1, repeats + 1):
                # Rotate order across repetitions to reduce run-order bias.
                configs = [dict(method='ar'),
                           dict(method='suffix', k=16, spec_extra={'suffix_decoding_max_cached_requests': 10000}),
                           dict(method='suffix', k=16, spec_extra={'suffix_decoding_max_cached_requests': 0})]
                shift = (rep - 1) % len(configs)
                for batch in batches:
                    for c in configs[shift:] + configs[:shift]:
                        cache = c.get('spec_extra', {}).get('suffix_decoding_max_cached_requests')
                        mode = 'ar' if cache is None else 'suffix_k16_cache_on' if cache else 'suffix_k16_cache_off'
                        plan['servers'].append(dict(c, target=target, concurrency=[batch],
                                                    name=f'{target}_{mode}_b{batch}_r{rep}'))
    return plan


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit_trace(trace):
    path = trace / 'requests.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    seen, unique = set(), []
    for r in rows:
        key = json.dumps(r['messages'], sort_keys=True, ensure_ascii=False)
        if key not in seen:
            seen.add(key)
            unique.append(r)
    path.write_text(''.join(json.dumps(r) + '\n' for r in unique))
    meta = common.read(trace / 'meta.json')
    meta.update(n=len(unique), sampled_before_dedup=len(rows), removed_duplicate_prompts=len(rows)-len(unique),
                requests_sha256=sha(path), replay='shared sequential unique stream; exhaustion invalidates cell')
    common.save(trace / 'meta.json', meta)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--phase', choices=['diagnostic', 'dtype', 'dtype-matrix', 'suffix'], required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--models', type=Path, default=ROOT / 'work/h100/models')
    ap.add_argument('--data', type=Path, default=ROOT / 'work/h100/data/instructcoder/valid.json')
    ap.add_argument('--cache-root', type=Path, default=ROOT / 'work/h100/review_runtime_cache')
    ap.add_argument('--repeats', type=int, default=1)
    ap.add_argument('--batches', type=int, nargs='+', default=[64, 256])
    ap.add_argument('--targets', nargs='+', choices=['qwen3-8b', 'qwen3-8b-awq', 'qwen3-32b'], default=['qwen3-8b'])
    ap.add_argument('--port', type=int, default=8010)
    ap.add_argument('--prepare-only', action='store_true')
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args()
    if a.repeats < 1 or any(b < 1 or b > 256 for b in a.batches):
        ap.error('repeats must be positive and batches must be in [1, 256]')
    a.out, a.models, a.data, a.cache_root = (p.resolve() for p in (a.out, a.models, a.data, a.cache_root))
    plan = make_plan(a.phase, a.out / 'trace', a.repeats, a.batches, a.targets)
    references = {f'tierA_{target}_full_auto': dict(plan, servers=[s for s in plan['servers'] if s['target'] == target])
                  for target in sorted({s['target'] for s in plan['servers']})}
    identity = common.input_identity(references, a.models, a.data)
    identity.update(plan=plan, review_runner_sha256=sha(__file__))
    if a.out.exists():
        if not a.resume:
            ap.error('output exists; choose a new directory or explicitly --resume matching inputs')
        common.common.check_resume(common.read(a.out / 'identity.json'), identity)
        for relative, digest in common.read(a.out / 'source_sha256.json').items():
            if sha(a.out / relative) != digest:
                raise RuntimeError(f'Snapshot changed: {relative}')
        if sha(a.out / 'trace/requests.jsonl') != common.read(a.out / 'trace/meta.json')['requests_sha256']:
            raise RuntimeError('Trace changed')
    else:
        a.out.mkdir(parents=True)
        common.save(a.out / 'identity.json', identity)
        for p in (ROOT / 'bench').glob('*.py'):
            dest = a.out / 'source/bench' / p.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
        shutil.copy2(__file__, a.out / 'source/run_review_retests.py')
        shutil.copy2(a.models / 'REVISIONS.txt', a.out / 'model_revisions.txt')
        common.save(a.out / 'source_sha256.json', {
            str(p.relative_to(a.out)): sha(p) for p in sorted((a.out / 'source').rglob('*.py'))})
        common.runtime.environment(a.cache_root)
        build = [sys.executable, str(a.out / 'source/bench/workload.py'), '--dataset', 'instructcoder',
                 '--data', str(a.data), '--tokenizer', str(a.models / 'Qwen--Qwen3-8B-AWQ'),
                 '--seed', '5540', '--part', 'main', '--n', '2800', '--out', str(a.out / 'trace')]
        if common.lifecycle.run_foreground(build, cwd=ROOT, log_path=a.out / 'trace_build.log'):
            return 1
        audit_trace(a.out / 'trace')
        common.save(a.out / 'plan.json', plan)
    if a.prepare_only:
        print(f'Prepared {len(plan["servers"])} fresh-server cells: {a.out}', flush=True)
        return 0
    common.runtime.environment(a.cache_root)
    os.environ['PYTHONUNBUFFERED'] = '1'
    probe = [sys.executable, str(ROOT / 'members/Hetailang/run_lifecycle_smoke.py'), '--preflight-only',
             '--out', str(a.out), '--cache-root', str(a.cache_root)]
    if common.lifecycle.run_foreground(probe, cwd=ROOT, log_path=a.out / 'preflight.log'):
        return 1
    command = [sys.executable, str(a.out / 'source/bench/run_cells.py'), '--plan', str(a.out / 'plan.json'),
               '--models', str(a.models), '--out', str(a.out / 'runs'), '--port', str(a.port),
               '--strict', '--fail-fast', '--heartbeat', '20']
    if a.resume:
        command.append('--resume')
    common.save(a.out / 'command.json', command)
    return common.lifecycle.run_foreground(command, cwd=ROOT, log_path=a.out / 'progress.log')


if __name__ == '__main__':
    with common.lifecycle.shutdown_signals():
        raise SystemExit(main())
