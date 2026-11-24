"""Export the completed 2026-11-16/18 RTX 5060 runs without raw prompts/responses.

Requires the seven historical run directories and traces in --repo.
Outputs deterministic JSON, exact executed plans, raw-file hashes and historical
source versions where the publication differs from the frozen runtime.
Standard-library only; no GPU, model loading or dependency installation.
"""
import hashlib
import json
import statistics
from collections import Counter, defaultdict
import argparse
import zipfile
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[3])
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()
repo = args.repo.resolve()
root = repo / 'results/rtx5060'
out = args.out.resolve()
out.mkdir(parents=True, exist_ok=True)
source_hashes = {}


def read_json(path):
    data = path.read_bytes()
    source_hashes[path.relative_to(repo).as_posix()] = hashlib.sha256(data).hexdigest()
    return json.loads(data)


def write_json(name, value):
    path = out / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8', newline='\n')


cells = []
sources = {
    'initial_offline_auto': root / 'campaign_20261116/offline_auto',
    'initial_offline_fp8_ar': root / 'campaign_20261116/offline_fp8',
    'initial_calibration': root / 'campaign_20261116/calibration',
    'online_auto': root / 'continuation_20261117/auto/online',
    'repaired_offline_fp8': root / 'continuation_20261117/fp8/offline_fp8',
    'repaired_calibration_fp8': root / 'continuation_20261117/fp8/calibration_fp8',
    'online_fp8': root / 'continuation_20261117/fp8/online',
}
issues, audited, grouped, agreement = [], {}, [], []
trace_ids, trace_sources = {}, {}
texts = {'auto': {}, 'fp8': {}}
for stage, directory in sources.items():
    plan = read_json(directory / 'plan.json')
    log = read_json(directory / 'run_log.json')
    summary = read_json(directory / 'summary.json')
    configs = {s['name']: s for s in plan['servers']}
    totals = Counter()
    capacities = defaultdict(set)
    if not summary['complete'] or len(log) != len(configs) or {e['name'] for e in log} != set(configs):
        issues.append(f'{stage}: incomplete plan')
    for entry in log:
        cfg = configs[entry['name']]
        trace = cfg.get('trace', plan['trace'])
        if trace not in trace_ids:
            data = (repo / trace / 'requests.jsonl').read_bytes()
            source_hashes[f'{trace}/requests.jsonl'] = hashlib.sha256(data).hexdigest()
            rows = [json.loads(line) for line in data.splitlines()]
            trace_ids[trace] = {r['id'] for r in rows}
            trace_sources[trace] = {r['source_id'] for r in rows}
            if len(trace_ids[trace]) != len(rows) or len(trace_sources[trace]) != len(rows):
                issues.append(f'duplicate trace IDs: {trace}')
        if not entry.get('healthy') or not entry.get('cleanup_ok') or entry.get('failure'):
            issues.append(f'{stage}: unhealthy {entry["name"]}')
        cap = entry.get('capacity', {}).get('kv_cache_tokens')
        if cap:
            capacities[cfg['method']].add(int(cap.replace(',', '')))
        for cell in entry.get('cells', []):
            totals['measured_cells'] += 1
            is_online = 'rate' in cell
            suffix = f'rate{cell["rate"]:g}' if is_online else f'conc{cell["concurrency"]}'
            path = directory / entry['name'] / suffix / 'requests.jsonl'
            ids = set()
            n, output, finishes = 0, {}, Counter()
            request_hasher = hashlib.sha256()
            with path.open('rb') as stream:
                for line in stream:
                    request_hasher.update(line)
                    r = json.loads(line)
                    finishes[str(r.get('finish_reason'))] += 1
                    n += 1
                    if r['id'] in ids or r['id'] not in trace_ids[trace]:
                        issues.append(f'{stage}/{entry["name"]}: repeated/unknown id {r["id"]}')
                    ids.add(r['id'])
                    totals['requests'] += 1
                    totals['errors'] += bool(r['error'])
                    totals['empty_output'] += not bool(r.get('text'))
                    totals['finish_' + str(r.get('finish_reason'))] += 1
                    totals['completion_tokens'] += r.get('completion_tokens') or 0
                    if stage.startswith('online_') and not r['error'] and r['finish_reason'] in ('stop', 'length'):
                        output[r['id']] = r['text']
            source_hashes[path.relative_to(repo).as_posix()] = request_hasher.hexdigest()
            resolved = {**plan.get('server_defaults', {}), **cfg}
            record = dict(stage=stage, name=entry['name'], trace=trace, method=cfg['method'],
                          k=cfg.get('k'), kv=resolved.get('kv_cache_dtype', 'auto'),
                          spec_extra=cfg.get('spec_extra', {}), requests=n, finish_reasons=dict(finishes),
                          capacity=entry.get('capacity', {}), source=path.parent.relative_to(repo).as_posix(),
                          rate=cell.get('rate'), concurrency=cell.get('concurrency'))
            if not is_online:
                record['metrics'] = read_json(path.parent / 'summary.json')
                if record['metrics'].get('trace_cycle') or record['metrics'].get('trace_exhausted_workers'):
                    issues.append(f'{stage}/{entry["name"]}: noncycling invariant failed')
            cells.append(record)
            if n != cell['validation']['n'] or (is_online and n != cell['n_requests']):
                issues.append(f'{stage}/{entry["name"]}: request count mismatch')
            if cell['returncode'] or not cell.get('validation', {}).get('ok'):
                issues.append(f'{stage}/{entry["name"]}: validation failed')
            if stage.startswith('online_'):
                phase = stage.removeprefix('online_')
                texts[phase][(trace, cell['rate'], entry['name'].split('_rate')[0])] = output
    audited[stage] = dict(totals, warmup_servers=sum(not e.get('cells') for e in log), summary=summary,
                          kv_tokens={k: sorted(v) for k,v in capacities.items()})
    print(stage, json.dumps(dict(totals)))
calib = trace_sources['traces/rtx5060/calib']
for trace, ids in trace_sources.items():
    if 'main_' in trace and ids & calib:
        issues.append(f'calibration/main overlap in {trace}')
for phase in ('auto', 'fp8'):
    analysis = read_json(root / f'continuation_20261117/{phase}/analysis.json')
    write_json(f'analysis_{phase}.json', analysis)
    groups = defaultdict(list)
    for row in analysis['cells']:
        groups[(row['name'].split('_rate')[0], row['rate'])].append(row['scores']['primary'])
    for (method, rate), rows in sorted(groups.items(), key=lambda item: (item[0][1], item[0][0])):
        avg = lambda k: statistics.mean(r[k] for r in rows)
        grouped.append(dict(phase=phase, method=method, rate=rate, repeats=len(rows),
                            goodput_rps=avg('goodput_rps'), slo_attainment=avg('slo_attainment'),
                            ttft_p95_s=avg('ttft_p95'), tpot_p50_ms=1000*avg('tpot_p50'),
                            unstable_runs=sum(r['unstable'] for r in rows),
                            goodput_range=[min(r['goodput_rps'] for r in rows), max(r['goodput_rps'] for r in rows)],
                            preemptions=sum(r.get('preemptions') or 0 for r in rows)))
    agreement_groups = defaultdict(list)
    for a in analysis['agreement']:
        if a['result']:
            method = 'AR_load_control' if a['kind'] == 'AR_load_control' else a['name'].split('_rate')[0]
            agreement_groups[method].append(a['result'])
    for method, rows in agreement_groups.items():
        n = sum(r['n'] for r in rows)
        agreement.append(dict(phase=phase, method=method, comparisons=sum(r['n'] for r in rows),
                              exact_match=sum(r['n']*r['exact'] for r in rows)/n,
                              note='Pooled matched output comparisons; prompts can recur across rates.'))
cross = defaultdict(lambda: [0, 0])
for key, a in texts['auto'].items():
    b = texts['fp8'][key]
    shared = set(a) & set(b)
    cross[key[2]][0] += len(shared)
    cross[key[2]][1] += sum(a[i] == b[i] for i in shared)
cross_kv = {method: dict(comparisons=n, exact_match=matched/n) for method,(n,matched) in cross.items()}
provenance = {}
for phase in ('auto', 'fp8'):
    p = root / f'continuation_20261117/{phase}/provenance.json'
    meta = read_json(p)
    provenance[phase] = dict(image_id=meta['image_id'], provenance_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
result = dict(schema_version=1, campaign_date='2026-11-16/18', issues=issues,
              audit=audited, online=grouped, agreement=agreement, cross_kv_agreement=cross_kv,
              provenance=provenance, primary_slo=analysis['slos']['primary'],
              notes=['All metrics grouped as arithmetic means of three repeats; per-run p95 averaged, not pooled.',
                     'Repaired FP8 image also changes CUDA system dependencies; this is not a perfectly isolated KV-only ablation.',
                     'Agreement is not task accuracy. InstructCoder has no correctness scoring here.'])
write_json('audit.json', result)

# Publish measurements separately from startup-only warmups and historical FP8 AR.
write_json('cells.json', cells)
offline = defaultdict(list)
for cell in cells:
    if cell['concurrency'] is not None:
        variant = cell['name'].split('_b')[0]
        offline[(cell['stage'], variant, cell['concurrency'])].append(cell)
offline_groups = []
for (stage, variant, concurrency), rows in sorted(offline.items()):
    values = [r['metrics']['tokens_per_s'] for r in rows]
    offline_groups.append(dict(stage=stage, variant=variant, concurrency=concurrency, repeats=len(rows),
                               tokens_per_s_mean=statistics.mean(values), tokens_per_s_range=[min(values), max(values)],
                               running_mean=statistics.mean(r['metrics']['running_mean'] for r in rows),
                               preemptions=sum(r['metrics'].get('preemptions') or 0 for r in rows),
                               kv_usage_max=max(r['metrics']['kv_usage_max'] for r in rows)))
write_json('offline_groups.json', offline_groups)

# Retain exact executed plans and provenance, with hashes of the private raw evidence.
runs = {}
publication_path = Path('members/Hetailang/rtx5060')
for phase, relative in [('initial', 'campaign_20261116'), ('auto', 'continuation_20261117/auto'),
                        ('fp8', 'continuation_20261117/fp8')]:
    directory = root / relative
    provenance_path = directory / 'provenance.json'
    meta = read_json(provenance_path)
    archive_path = directory / 'source-snapshot.zip'
    source_hashes[archive_path.relative_to(repo).as_posix()] = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    mapping = {}
    with zipfile.ZipFile(archive_path) as archive:
        for original, sha in meta['file_sha256'].items():
            data = archive.read(original)
            if hashlib.sha256(data).hexdigest() != sha:
                raise ValueError(f'Snapshot hash mismatch: {phase}/{original}')
            current = repo / original
            if current.is_file() and hashlib.sha256(current.read_bytes()).hexdigest() == sha:
                target = original
            else:
                target = f'historical_sources/{sha}{Path(original).suffix}'
                destination = out / target
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(data)
                target = (publication_path / target).as_posix()
            mapping[original] = dict(sha256=sha, published_path=target)
    runs[phase] = dict(source_directory=directory.relative_to(repo).as_posix(),
                       recorded_at=meta['recorded_at'], base_commit=meta['git_head']['output'],
                       dirty_worktree=True, image_id=meta['image_id'], source_files=mapping)
    for filename in ('preflight.json', 'input-verification.json', 'selection.json'):
        write_json(f'provenance/{phase}_{filename}', read_json(directory / filename))
    status = read_json(directory / 'campaign-status.json')
    runs[phase]['status'] = status['status']
    runs[phase]['finished_at'] = status.get('finished_at', status.get('updated_at'))
write_json('provenance/runs.json', runs)
for stage, directory in sources.items():
    plan = read_json(directory / 'plan.json')
    if 'calibration_review' in plan:
        plan['calibration_review'] = 'members/Hetailang/rtx5060/calibration_review.json'
    write_json(f'plans/{stage}.json', plan)
write_json('calibration_review.json', read_json(root / 'continuation_20261117/calibration-review.json'))
write_json('provenance/evidence_sha256.json', dict(sorted(source_hashes.items())))
if issues:
    raise SystemExit(f'Audit failed: {issues}')
print(json.dumps(dict(measured_cells=len(cells), requests=sum(c['requests'] for c in cells), issues=issues)))
