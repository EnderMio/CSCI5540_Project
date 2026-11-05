#!/bin/bash
# Fresh output by default; see --help for staged execution, resume and explicit orphan cleanup.
set -euo pipefail
cd "$(dirname "$0")/.."
exec bash scripts/run_h200.sh retest "$@"
