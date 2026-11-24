"""Verify pinned model, tokenizer and dataset bytes before any RTX 5060 experiment."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify(models, data, manifest):
    models, data = Path(models), Path(data)
    checks, errors = [], []

    def check(path, expected_hash, expected_bytes=None):
        item = {'path': str(path), 'expected_sha256': expected_hash}
        try:
            item['bytes'] = path.stat().st_size
            with path.open('rb') as stream:
                actual = hashlib.file_digest(stream, 'sha256').hexdigest()
            item.update(sha256=actual, passed=actual == expected_hash and
                        (expected_bytes is None or item['bytes'] == expected_bytes))
        except OSError as exc:
            item.update(passed=False, error=str(exc))
        if not item['passed']:
            errors.append(f'Input mismatch or missing: {path}')
        checks.append(item)

    revisions = {}
    try:
        revisions = dict(line.split() for line in (models / 'REVISIONS.txt').read_text().splitlines() if line.strip())
    except (OSError, ValueError) as exc:
        errors.append(f'Cannot verify revision record: {exc}')
    for model in manifest['models']:
        if revisions.get(model['repo']) != model['revision']:
            errors.append(f'Revision mismatch: {model["repo"]}')
        directory = models / model['repo'].replace('/', '--')
        for f in model.get('files', [model.get('file')]):
            check(directory / f['path'], f['sha256'], f['bytes'])
        for required in ['config.json']:
            if not (directory / required).is_file():
                errors.append(f'Missing model configuration: {directory / required}')
        if list(directory.rglob('*.aria2')):
            errors.append(f'Unfinished downloads: {directory}')
    dataset = manifest['dataset']
    if revisions.get(dataset['repo']) != dataset['revision']:
        errors.append(f'Revision mismatch: {dataset["repo"]}')
    check(data, dataset['sha256'], dataset['bytes'])
    try:
        if len(json.loads(data.read_text())) != dataset['rows']:
            errors.append('Dataset row count mismatch')
    except (OSError, ValueError) as exc:
        errors.append(f'Cannot read dataset: {exc}')
    tokenizer = manifest['tokenizer']
    for repo in [tokenizer['source_repo'], tokenizer['cross_check_repo']]:
        for name, key in [('tokenizer.json', 'tokenizer_json_sha256'),
                          ('tokenizer_config.json', 'tokenizer_config_sha256')]:
            check(models / repo.replace('/', '--') / name, tokenizer[key])
    return dict(checked_at=datetime.now(timezone.utc).isoformat(), passed=not errors,
                checks=checks, revisions=revisions, errors=errors)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--models', default='/models')
    ap.add_argument('--data', default='/data/instructcoder/valid.json')
    ap.add_argument('--manifest', default=str(ROOT / 'plans/rtx5060/input_manifest.json'))
    ap.add_argument('--out', default=str(ROOT / 'results/rtx5060/input-verification.json'))
    a = ap.parse_args()
    result = verify(a.models, a.data, json.loads(Path(a.manifest).read_text()))
    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
