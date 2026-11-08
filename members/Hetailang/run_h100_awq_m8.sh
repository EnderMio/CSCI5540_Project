#!/usr/bin/env bash
# ACP entry for the 12 AWQ / 8 GiB cells only. Results use a separate directory.
# Keep compilation caches between starts; retry each KV-failed warm-up at most once.
set -euo pipefail
h100_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
h100_python="${H100_PYTHON:-$h100_root/.venv/bin/python}"
if ! command -v "$h100_python" >/dev/null 2>&1; then
    echo "Python not found: $h100_python. Set H100_PYTHON to the prepared environment." >&2
    exit 2
fi
cd "$h100_root"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
exec "$h100_python" "$h100_root/members/Hetailang/run_awq_m8_retest.py" "$@"
