#!/usr/bin/env python3
"""Download the pinned models and InstructCoder data for the H100 experiments.

Run with the project's .venv; huggingface_hub is already installed with vLLM.
Interrupted downloads resume when the same command is run again. No GPU is needed.
The revisions match feat_zxl at SOURCE_COMMIT, including all model repository files.
Files use the environment's standard Hugging Face Hub cache. The project work
directory contains only manifests and links to the verified, pinned snapshots.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import sys
import tempfile
import time
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
SOURCE_COMMIT = '334ba582883240dd49591356dab7de79c233e675'
AWQ_MODELS = {
    'Qwen/Qwen3-8B-AWQ': '4da05a8edb55c6046cce958586c33b61da07bb79',
    'Qwen/Qwen3-0.6B': 'c1899de289a04d12100db370d81485cdf75e47ca',
    'AngelSlim/Qwen3-8B_eagle3': '9629dfce7a4a10564dd48d3e5485c3976095653c',
    'z-lab/Qwen3-8B-DFlash-b16': '9b41424b7109f9c5413454f481b09a82b85333f4',
}
EXTRA_MODELS = {
    'Qwen/Qwen3-8B': 'b968826d9c46dd6066d109eabc6255188de91218',
    'Qwen/Qwen3-32B': '9216db5781bf21249d130ec9da846c4624c16137',
    'AngelSlim/Qwen3-32B_eagle3': '74789e1a6a4b705a71d040315d911b58fb2a80ef',
}
DATASET = 'likaixin/InstructCoder'
DATA_REVISION = '6a778a720284d6520b56bd03d5c3070930d41071'


def assets(scope):
    models = AWQ_MODELS | (EXTRA_MODELS if scope == 'all' else {})
    return [(repo, rev, 'model', f'models/{repo.replace("/", "--")}', None)
            for repo, rev in models.items()] + [
        (DATASET, DATA_REVISION, 'dataset', 'data/instructcoder', ['valid.json'])]


def token_for_endpoint(endpoint):
    parsed = urlsplit(endpoint)
    if (parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.password
            or parsed.path not in ('', '/') or parsed.query or parsed.fragment):
        raise ValueError('--endpoint must be an HTTPS origin, e.g. https://huggingface.co')
    # All repos are public. Do not forward a saved login or HF_TOKEN to a mirror.
    return (os.environ.get('HF_TOKEN') or False) if parsed.hostname == 'huggingface.co' else False


def expected_files(info, revision, selected):
    if info.sha != revision:
        raise ValueError(f'Requested revision {revision}, received {info.sha}')
    result = {}
    for entry in info.siblings or []:
        if selected is not None and entry.rfilename not in selected:
            continue
        name = PurePosixPath(entry.rfilename)
        if name.is_absolute() or '..' in name.parts or '\\' in entry.rfilename:
            raise ValueError(f'Invalid repository path: {entry.rfilename}')
        if entry.size is None or not (entry.lfs or entry.blob_id):
            raise ValueError(f'Missing size/hash metadata: {entry.rfilename}')
        result[entry.rfilename] = dict(
            size=entry.size, hash_type='sha256' if entry.lfs else 'git-sha1',
            hash=entry.lfs.sha256 if entry.lfs else entry.blob_id)
    if not result or (selected is not None and set(result) != set(selected)):
        raise ValueError('The pinned repository is missing required files')
    return result


def verify_file(path, expected):
    """Check upstream LFS SHA-256 or Git blob SHA-1, and return a local SHA-256."""
    if not path.is_file() or path.stat().st_size != expected['size']:
        raise ValueError(f'Missing file or wrong size: {path}')
    sha256, git = hashlib.sha256(), hashlib.sha1()
    git.update(f'blob {expected["size"]}\0'.encode())
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            sha256.update(chunk)
            git.update(chunk)
    actual = sha256.hexdigest() if expected['hash_type'] == 'sha256' else git.hexdigest()
    if actual != expected['hash']:
        raise ValueError(f'Checksum mismatch: {path}')
    return sha256.hexdigest()


def retry(action, attempts):
    for attempt in range(1, attempts + 1):
        try:
            return action()
        except Exception as exc:
            if attempt == attempts:
                raise
            print(f'Attempt {attempt}/{attempts} failed ({type(exc).__name__}); retrying.', flush=True)
            time.sleep(min(2 ** attempt, 10))


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(text)
    temporary.replace(path)


def save_records(work, records):
    atomic_text(work / 'assets-manifest.json', json.dumps(
        dict(source_commit=SOURCE_COMMIT, repositories=records), indent=2) + '\n')
    # Compatible with run_h200.sh's model-completeness manifest; add only after verification.
    atomic_text(work / 'models/REVISIONS.txt', ''.join(
        f'{repo} {record["revision"]}\n' for repo, record in sorted(records.items())))


def configure_environment(a):
    if a.no_proxy:
        for name in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy'):
            os.environ.pop(name, None)
    os.environ['HF_ENDPOINT'] = a.endpoint
    os.environ.setdefault('HF_HUB_ETAG_TIMEOUT', '60')
    os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '120')
    # HTTP range downloads retain .incomplete files and avoid a second Xet chunk cache.
    os.environ.setdefault('HF_HUB_DISABLE_XET', '1')


def default_cache_dir():
    # Let the installed Hub library resolve HF_HUB_CACHE / HF_HOME / XDG defaults.
    from huggingface_hub.constants import HF_HUB_CACHE
    return Path(HF_HUB_CACHE).expanduser().resolve()


def asset_links(work, relative, selected):
    return [work / relative / name for name in selected] if selected else [work / relative]


def check_link_destination(path):
    if path.exists() and not path.is_symlink():
        raise FileExistsError(f'{path} already contains ordinary files; choose a different --work-dir '
                              'or move the old download aside before switching to the shared cache')


def link_snapshot(path, target):
    check_link_destination(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.download-link-', dir=path.parent) as temporary:
        link = Path(temporary) / 'link'
        link.symlink_to(target, target_is_directory=target.is_dir())
        link.replace(path)


def download(a, work, token):
    configure_environment(a)
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    # Check before any download; never replace an earlier local download with a link.
    for _, _, _, relative, selected in assets(a.scope):
        for path in asset_links(work, relative, selected):
            check_link_destination(path)
    api = HfApi(endpoint=a.endpoint, token=token)
    manifest = work / 'assets-manifest.json'
    records = json.loads(manifest.read_text())['repositories'] if manifest.exists() else {}
    failures = []
    for repo, revision, repo_type, relative, selected in assets(a.scope):
        print(f'\n== {repo} @ {revision}', flush=True)
        # An interruption or failure must not leave a success marker for this attempt.
        records.pop(repo, None)
        save_records(work, records)
        try:
            info = retry(lambda: api.repo_info(repo, revision=revision, repo_type=repo_type,
                                              files_metadata=True, timeout=60), a.retries)
            expected = expected_files(info, revision, selected)
            total = sum(entry['size'] for entry in expected.values())
            print(f'{len(expected)} files, {total / 1e9:.2f} GB -> Hub cache {a.cache_dir}', flush=True)
            kwargs = dict(repo_id=repo, revision=revision, repo_type=repo_type,
                          cache_dir=a.cache_dir, endpoint=a.endpoint, token=token, etag_timeout=60)
            snapshot = Path(retry(lambda: snapshot_download(
                **kwargs, allow_patterns=selected, max_workers=a.workers), a.retries))
            verified = {}
            for name, entry in expected.items():
                print(f'Verifying {repo}/{name}', flush=True)
                try:
                    digest = verify_file(snapshot / name, entry)
                except ValueError:
                    # Repair only the damaged file, even if Hub metadata marks it complete.
                    retry(lambda: hf_hub_download(**kwargs, filename=name, force_download=True), a.retries)
                    digest = verify_file(snapshot / name, entry)
                verified[name] = dict(entry, sha256=digest)
            if selected:
                for name in selected:
                    link_snapshot(work / relative / name, snapshot / name)
            else:
                link_snapshot(work / relative, snapshot)
            records[repo] = dict(revision=revision, repo_type=repo_type, path=relative,
                                 snapshot=str(snapshot), files=verified)
            save_records(work, records)
            print(f'OK: {repo}', flush=True)
        except Exception as exc:
            message = str(exc).replace(token, '<redacted>') if token else str(exc)
            print(f'FAILED: {repo}: {message}', file=sys.stderr, flush=True)
            failures.append(repo)
    if failures:
        print('Incomplete: ' + ', '.join(failures) + '\nRerun the same command to resume.', file=sys.stderr)
        return 1
    print(f'\nAll selected assets verified.\nHub cache: {a.cache_dir}\nModel links: {work / "models"}\n'
          f'Data: {work / "data/instructcoder/valid.json"}\nManifest: {manifest}')
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                    epilog='Examples (from the project root):\n'
                                    '  .venv/bin/python members/Hetailang/download_assets.py --dry-run\n'
                                    '  .venv/bin/python members/Hetailang/download_assets.py\n'
                                    '  .venv/bin/python members/Hetailang/download_assets.py all\n'
                                    '  .venv/bin/python members/Hetailang/download_assets.py --cache-dir /local/disk/hf/hub\n'
                                    'Use the same --work-dir when resuming or extending to all.\n'
                                    'Proxy settings are honored unless --no-proxy is set.\n'
                                    'HF_TOKEN is optional on the official endpoint.\n'
                                    'Only raw assets are downloaded; request traces are built separately.')
    parser.add_argument('scope', choices=['awq', 'all'], nargs='?', default='awq',
                        help='awq: first-stage models/data (~10.5 GB); all: add BF16 8B and 32B (~94 GB total)')
    parser.add_argument('--work-dir', type=Path, default=Path(os.environ.get('H100_WORK', ROOT / 'work/h100')),
                        help='manifests and snapshot links only (default: project/work/h100; H100_WORK overrides it)')
    parser.add_argument('--cache-dir', type=Path,
                        help='Hub cache override; defaults to the current HF_HUB_CACHE / HF_HOME setting')
    parser.add_argument('--endpoint', default=os.environ.get('HF_ENDPOINT', 'https://huggingface.co').rstrip('/'),
                        help='Hugging Face endpoint; mirrors use anonymous requests')
    parser.add_argument('--no-proxy', action='store_true', help='ignore proxy environment variables for this process')
    parser.add_argument('--workers', type=int, default=4, help='parallel file downloads (default: 4)')
    parser.add_argument('--retries', type=int, default=3, help='attempts per network operation (default: 3)')
    parser.add_argument('--dry-run', action='store_true', help='print pinned assets without network access or file writes')
    a = parser.parse_args(argv)
    if a.workers < 1 or a.retries < 1:
        parser.error('--workers and --retries must be positive')
    try:
        token = token_for_endpoint(a.endpoint)
    except ValueError as exc:
        parser.error(str(exc))
    configure_environment(a)  # Hub constants read environment variables at import time.
    a.cache_dir = a.cache_dir.expanduser().resolve() if a.cache_dir else default_cache_dir()
    work = a.work_dir.expanduser().resolve()
    print(f'Hub cache: {a.cache_dir}\nWork directory (links/manifests): {work}\n'
          f'Endpoint: {a.endpoint}\nSelection: {a.scope}', flush=True)
    if a.dry_run:
        for repo, revision, repo_type, relative, selected in assets(a.scope):
            snapshot = a.cache_dir / f'{repo_type}s--{repo.replace("/", "--")}' / 'snapshots' / revision
            print(f'{repo_type}: {repo} @ {revision}\n  cache: {snapshot} ({selected or "all files"})\n'
                  f'  project links: {work / relative}')
        return 0
    work.mkdir(parents=True, exist_ok=True)
    with (work / '.download.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f'Another downloader is using {work}')
        return download(a, work, token)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print('\nInterrupted. Rerun the same command to resume.', file=sys.stderr)
        sys.exit(130)
