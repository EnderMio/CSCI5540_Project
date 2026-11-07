#!/usr/bin/env bash
# ACP foreground entry: default runs the groups missing from the AWQ anchor.
# --list / --prepare-only require no GPU. --resume --out DIR continues a job.
# Use --group full|fp8|memory|calib for separate allocations; never overlap them
# on the same GPU. 32B groups require the full H100 and enough host RAM to load
# the weights (128 GiB host RAM is a practical allocation target).
set -euo pipefail
h100_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
h100_python="${H100_PYTHON:-$h100_root/.venv/bin/python}"
if ! command -v "$h100_python" >/dev/null 2>&1; then
    echo "Python not found: $h100_python. Set H100_PYTHON to the prepared environment." >&2
    exit 2
fi
cd "$h100_root"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
exec "$h100_python" "$h100_root/members/Hetailang/run_comparison_experiments.py" "$@"
