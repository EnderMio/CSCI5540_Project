#!/usr/bin/env bash
# Download pinned RTX 4060 inputs outside Git. Resumable; aria2 uses parallel range requests where available.
# Usage: HF_ROOT=/path/to/huggingface bash scripts/stage_rtx4060_inputs.sh
set -euo pipefail

HF_ROOT=${HF_ROOT:?set HF_ROOT to a persistent local staging directory}
MODEL_ROOT=$HF_ROOT/models
DATA_ROOT=$HF_ROOT/data
HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_ENDPOINT

command -v curl >/dev/null || { echo 'curl is required' >&2; exit 1; }
DOWNLOAD_TOOL=aria2c
if ! command -v aria2c >/dev/null; then
  command -v wget >/dev/null || { echo 'Install aria2 or wget to download model files' >&2; exit 1; }
  DOWNLOAD_TOOL=wget
  echo 'warning: aria2c not found; wget fallback uses one connection per file (apt install aria2 for faster downloads)' >&2
fi

python3 - "$MODEL_ROOT" "$DATA_ROOT" "$DOWNLOAD_TOOL" <<'PY'
import json, os, subprocess, sys
from pathlib import Path
from urllib.parse import quote

MODELS = {
    'Qwen/Qwen3-8B-AWQ': '4da05a8edb55c6046cce958586c33b61da07bb79',
    'Qwen/Qwen3-0.6B': 'c1899de289a04d12100db370d81485cdf75e47ca',
    'AngelSlim/Qwen3-8B_eagle3': '9629dfce7a4a10564dd48d3e5485c3976095653c',
    'z-lab/Qwen3-8B-DFlash-b16': '9b41424b7109f9c5413454f481b09a82b85333f4',
}
DATASET = ('likaixin/InstructCoder', '6a778a720284d6520b56bd03d5c3070930d41071',
           {'valid.json': 7299209})
models, data, tool = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
endpoint = os.environ['HF_ENDPOINT'].rstrip('/')
token = os.environ.get('HF_TOKEN')
auth = [f'Authorization: Bearer {token}'] if token else []
threads = os.environ.get('HFD_THREADS', '16')
jobs = os.environ.get('HFD_JOBS', '5')


def listing(repo, rev, dataset=False):
    kind = 'datasets/' if dataset else 'models/'
    cmd = ['curl', '-fsSL', '--retry', '3', '--retry-all-errors', '--retry-delay', '2',
           '--connect-timeout', '15', '-m', '60',
           f'{endpoint}/api/{kind}{repo}/revision/{rev}?blobs=true']
    for header in auth:
        cmd += ['-H', header]
    meta = json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)
    assert meta['sha'] == rev, f'{repo}: asked for {rev}, got {meta["sha"]}'
    return {item['rfilename']: item['size'] for item in meta['siblings']}


def size(path):
    return path.stat().st_size if path.is_file() else -1


def fetch(repo, rev, files, dest, dataset=False):
    for name, expected in files.items():
        if size(dest / name) > expected:
            (dest / name).unlink()
    todo = {name: n for name, n in files.items()
            if size(dest / name) != n or (dest / f'{name}.aria2').exists()}
    print(f'{repo}: {len(files) - len(todo)}/{len(files)} files present, {len(todo)} to download '
          f'({sum(todo.values()) / 1e9:.2f} GB)', flush=True)
    if todo and tool == 'aria2c':
        dest.mkdir(parents=True, exist_ok=True)
        base = f'{endpoint}/datasets/{repo}/resolve/{rev}' if dataset else f'{endpoint}/{repo}/resolve/{rev}'
        lines = []
        for name in todo:
            lines += [f'{base}/{quote(name)}', f' dir={dest / Path(name).parent}',
                      f' out={Path(name).name}', *(f' header={h}' for h in auth)]
        url_file = dest / '.aria2_urls.txt'
        url_file.write_text('\n'.join(lines) + '\n')
        subprocess.run([
            'aria2c', '--console-log-level=error', '--show-console-readout=true',
            '--summary-interval=30', '--file-allocation=none', '--auto-file-renaming=false',
            '-c', '-x', threads, '-s', threads, '-k', '1M', '-j', jobs,
            '--max-tries=10', '--retry-wait=5', '--timeout=60', '-i', str(url_file),
        ], check=True)
    elif todo:
        base = f'{endpoint}/datasets/{repo}/resolve/{rev}' if dataset else f'{endpoint}/{repo}/resolve/{rev}'
        for name in todo:
            path = dest / name
            path.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(['wget', '-q', '--show-progress', '--progress=bar:force:noscroll',
                            '-c', '--tries=10', '--timeout=60',
                            *(f'--header={h}' for h in auth), '-O', str(path),
                            f'{base}/{quote(name)}'], check=True)
    return [name for name, expected in files.items() if size(dest / name) != expected]


bad = {}
for repo, rev in MODELS.items():
    print(f'== {repo} {rev}', flush=True)
    files = listing(repo, rev)
    bad[repo] = fetch(repo, rev, files, models / repo.replace('/', '--'))
repo, rev, files = DATASET
print(f'== {repo} {rev}', flush=True)
bad[repo] = fetch(repo, rev, files, data / 'instructcoder', dataset=True)

bad = {repo: files for repo, files in bad.items() if files}
if bad:
    sys.exit(f'incomplete (rerun this script to resume): {bad}')
models.mkdir(parents=True, exist_ok=True)
revisions = models / 'REVISIONS.txt'
revisions.write_text(''.join(f'{repo} {rev}\n' for repo, rev in [*MODELS.items(), DATASET[:2]]))
PY

find "$MODEL_ROOT" "$DATA_ROOT" -type f -print0 | sort -z | xargs -0 sha256sum > "$HF_ROOT/rtx4060-inputs.sha256"
printf 'All pinned RTX 4060 inputs are present under %s; manifest: %s\n' \
  "$HF_ROOT" "$HF_ROOT/rtx4060-inputs.sha256"
