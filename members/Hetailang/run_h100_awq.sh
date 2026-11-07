#!/usr/bin/env bash
# ACP startup command: bash /path/to/project/members/Hetailang/run_h100_awq.sh
# Suggested allocation: 1 full H100 80GB, 16 CPU cores, 64 GiB RAM, 6-hour limit.
# Runs in the foreground so ACP receives logs, exit status and cancellation signals.
# Dependencies/models/data must already be installed or staged; no downloads here.
#
# Optional environment: H100_PYTHON=/path/to/venv/bin/python
# Optional arguments: --models DIR --data FILE --out DIR --cache-root LOCAL_DIR
# Default: the 70-cell Tier A sweep only. --stage smoke runs six short checks only.
# --prepare-only builds inputs without GPU execution; --resume resumes that --out.
# Run with --help for details. No job is submitted by this script.
set -euo pipefail
h100_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
h100_python="${H100_PYTHON:-$h100_root/.venv/bin/python}"
if ! command -v "$h100_python" >/dev/null 2>&1; then
    echo "Python not found: $h100_python. Set H100_PYTHON to the prepared environment." >&2
    exit 2
fi
cd "$h100_root"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
exec "$h100_python" "$h100_root/members/Hetailang/run_awq_experiments.py" "$@"
