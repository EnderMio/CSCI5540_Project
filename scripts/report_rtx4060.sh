#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root, usually inside the experiment container:
#   RESULT_ROOT=/results REPORT_ROOT=/workspace/reports/rtx4060 bash scripts/report_rtx4060.sh
RESULT_ROOT=${RESULT_ROOT:-docker/4060/results}
REPORT_ROOT=${REPORT_ROOT:-reports/rtx4060}
mkdir -p "$REPORT_ROOT"

for required in awq_smoke_all awq_smoke_fp8 microbench_auto microbench_auto_ksweep microbench_fp8 \
  calib calib_lightload main_auto lowload_2080_comparable kvstress_1536 microbench_auto_b256; do
  if [[ ! -f "$RESULT_ROOT/$required/run_log.json" ]]; then
    echo "Missing completed or checkpointed result directory: $RESULT_ROOT/$required" >&2
    exit 2
  fi
done

python bench/check_plan_results.py --allow-unhealthy \
  "$RESULT_ROOT/awq_smoke_all" "$RESULT_ROOT/awq_smoke_fp8"
python bench/check_plan_results.py \
  "$RESULT_ROOT/microbench_auto" "$RESULT_ROOT/microbench_auto_ksweep" \
  "$RESULT_ROOT/microbench_fp8" "$RESULT_ROOT/calib" "$RESULT_ROOT/calib_lightload" \
  "$RESULT_ROOT/main_auto" "$RESULT_ROOT/lowload_2080_comparable" \
  "$RESULT_ROOT/kvstress_1536" "$RESULT_ROOT/microbench_auto_b256"

python bench/calibrate.py "$RESULT_ROOT/calib" --out "$REPORT_ROOT/calibration_scan.md"
python bench/calibrate.py "$RESULT_ROOT/calib_lightload" --out "$REPORT_ROOT/calibration.md"
python bench/export_summaries.py \
  --calib "$RESULT_ROOT/calib_lightload/calibration.json" --out "$REPORT_ROOT" \
  "$RESULT_ROOT/awq_smoke_all" "$RESULT_ROOT/awq_smoke_fp8" \
  "$RESULT_ROOT/microbench_auto" "$RESULT_ROOT/microbench_auto_ksweep" \
  "$RESULT_ROOT/microbench_fp8" "$RESULT_ROOT/microbench_auto_b256" \
  "$RESULT_ROOT/calib" "$RESULT_ROOT/calib_lightload" "$RESULT_ROOT/main_auto" \
  "$RESULT_ROOT/lowload_2080_comparable" "$RESULT_ROOT/kvstress_1536"

python bench/speedup.py "$RESULT_ROOT/microbench_auto" "$RESULT_ROOT/microbench_auto_ksweep" \
  --ref ar_auto --tau obs --out "$REPORT_ROOT/speedup_auto.md"
python bench/steptime.py "$RESULT_ROOT/microbench_auto" "$RESULT_ROOT/microbench_auto_ksweep" \
  --ref ar_auto --out "$REPORT_ROOT/steptime_auto.md"
python bench/speedup.py "$RESULT_ROOT/microbench_auto_b256" \
  --ref ar_auto_b256 --tau obs --out "$REPORT_ROOT/speedup_auto_b256.md"
# B=256 supplies one concurrency point per method, fewer than the eight parameters
# in the multi-regime step-time model. Report observed step_ms in the exported CSV;
# do not fit an underdetermined model for this single-concurrency extension.
python bench/speedup.py "$RESULT_ROOT/microbench_fp8" --ref ar_fp8 --tau obs \
  --out "$REPORT_ROOT/speedup_fp8.md"
python bench/steptime.py "$RESULT_ROOT/microbench_fp8" --ref ar_fp8 \
  --out "$REPORT_ROOT/steptime_fp8.md"
python bench/compare.py "$RESULT_ROOT/main_auto" --calib "$RESULT_ROOT/calib_lightload/calibration.json" \
  --setting primary --out "$REPORT_ROOT/main_auto_primary.md"

# Replace the original one-shot AR/Suffix B=16/64 cells with the completed
# three-restart saturation retests before drawing the per-card figures.
RESULT_ROOT="$RESULT_ROOT" python bench/merge_4060_replicates.py

python bench/plot_4060.py --microbench \
  "$REPORT_ROOT/microbench_auto_microbench.csv" \
  "$REPORT_ROOT/microbench_auto_ksweep_microbench.csv" \
  "$REPORT_ROOT/microbench_auto_b256_microbench.csv" \
  "$REPORT_ROOT/microbench_fp8_microbench.csv" \
  --out-dir "$REPORT_ROOT/figures/microbench"
python bench/plot_4060.py --online "$REPORT_ROOT/calib_cells.csv" \
  --out-dir "$REPORT_ROOT/figures/calibration"
python bench/plot_4060.py --online "$REPORT_ROOT/main_auto_cells.csv" \
  --out-dir "$REPORT_ROOT/figures/main_auto"
python bench/plot_4060.py --online "$REPORT_ROOT/lowload_2080_comparable_cells.csv" \
  --out-dir "$REPORT_ROOT/figures/lowload_2080_comparable"
python bench/plot_4060.py --online "$REPORT_ROOT/kvstress_1536_cells.csv" \
  --out-dir "$REPORT_ROOT/figures/kvstress_1536"
python bench/write_4060_draft.py --results "$RESULT_ROOT" \
  --out docs/RTX4060_RESULTS.md
python bench/finalize_4060_results.py --path docs/RTX4060_RESULTS.md
python bench/build_cross_hardware_tables.py --root /workspace
RESULT_ROOT="$RESULT_ROOT" python bench/merge_4060_replicates.py
python bench/build_openloop_cross_hardware.py --root /workspace
python bench/build_cross_hardware_regimes.py --root /workspace
RESULT_ROOT="$RESULT_ROOT" python bench/merge_4060_replicates.py
python scripts/generate_cross_hardware_figures.py

{
  echo "Recorded at (UTC): $(date -u +%FT%TZ)"
  echo
  echo "Runtime package versions:"
  python -c 'import torch, vllm, transformers; print("torch", torch.__version__, "CUDA", torch.version.cuda); print("vLLM", vllm.__version__); print("Transformers", transformers.__version__)'
  echo
  echo "GPU and driver:"
  nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv
  echo
  echo "Docker image reference: ${IMAGE_REFERENCE:-csci5540-4060:local4060}"
  echo "Docker image ID: ${IMAGE_ID:-record with docker image inspect on the host}"
} > "$REPORT_ROOT/environment.txt"

echo "RTX 4060 analysis outputs written under $REPORT_ROOT"
