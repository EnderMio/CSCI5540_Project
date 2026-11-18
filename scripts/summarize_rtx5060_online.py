"""Summarize repeated online cells with calibration-fixed SLOs and matched-trace agreement.

Agreement is a diagnostic, not task accuracy. InstructCoder is speed-only here.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'bench'))
import metrics
from agreement import compare


def outputs(path):
    result = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if not row['error'] and row['finish_reason'] in ('stop', 'length'):
            result.setdefault(row['id'], row['text'])
    return result


def summarize(run, review):
    plan = json.loads((run / 'plan.json').read_text())
    configs = {c['name']: c for c in plan['servers']}
    cells, texts, references = [], {}, {}
    for entry in json.loads((run / 'run_log.json').read_text()):
        cfg = configs[entry['name']]
        trace = cfg.get('trace', plan['trace'])
        for cell in entry.get('cells', []):
            if not cell.get('validation', {}).get('ok') or cell['returncode']:
                continue
            rate = cell['rate']
            path = run / entry['name'] / f'rate{rate:g}'
            tag = (trace, rate, entry['name'])
            scores = {name: metrics.summarize(path, *limits, 10, 5) for name, limits in review['slos'].items()}
            cells.append(dict(name=entry['name'], trace=trace, rate=rate, method=cfg['method'], scores=scores))
            texts[tag] = outputs(path / 'requests.jsonl')
            if cfg['method'] == 'ar':
                references[(trace, rate)] = tag
    agreement = []
    for (trace, rate, name), values in texts.items():
        ref = references.get((trace, rate))
        if ref is not None and name != ref[2]:
            agreement.append(dict(name=name, reference=ref[2], trace=trace, rate=rate,
                                  kind='same_trace_same_rate', result=compare(texts[ref], values)))
    for trace in sorted({t for t, r in references}):
        rates = sorted(r for t, r in references if t == trace)
        ref = references[(trace, rates[0])]
        for rate in rates[1:]:
            other = references[(trace, rate)]
            agreement.append(dict(name=other[2], reference=ref[2], trace=trace, rate=rate,
                                  kind='AR_load_control', result=compare(texts[ref], texts[other])))
    return dict(slos=review['slos'], cells=cells, agreement=agreement,
                quality_note='Greedy agreement only; no task-accuracy claim for InstructCoder.',
                summary=json.loads((run / 'summary.json').read_text()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.run, json.loads(args.review.read_text()))
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(measured_cells=len(result['cells']), agreement_pairs=len(result['agreement']),
                          summary=result['summary'])))


if __name__ == '__main__':
    main()
