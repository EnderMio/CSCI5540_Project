#!/bin/bash
# Runs inside a GPU job; works offline (models, runtime and data are staged in $CACHE beforehand).
#   $CACHE    cache holding $RUNTIME/runtime and models/ (staged, verified against models/MANIFEST.sha256)
#   $INBOX    per-job directory holding code.tar; results/ in it is returned
#   RUNTIME   staged runtime directory name (required: it must match the GPU architecture)
#   TOKENIZER model directory used to build traces (all Qwen3 targets share one tokenizer; default Qwen3-8B)
# Usage: node_job.sh PLAN_JSON[,PLAN_JSON...] TRACE_ARGS...   (one plan per GPU, run in parallel; TRACE_ARGS go to
#        bench/workload.py when a trace is absent)
set -euo pipefail
PLAN=$1; shift
RUNTIME=${RUNTIME:?set RUNTIME to the staged runtime directory}
RT=$CACHE/$RUNTIME/runtime
export XDG_CACHE_HOME=$CACHE/xdg VLLM_CACHE_ROOT=$CACHE/vllm-cache HF_HOME=$CACHE/hf \
       TRITON_CACHE_DIR=$CACHE/triton TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor FLASHINFER_WORKSPACE_BASE=$CACHE/flashinfer \
       HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
ulimit -n "$(ulimit -Hn)"
cd "$INBOX"
tar -xf code.tar
mkdir -p results
{
  echo "host $(hostname) job ${SLURM_JOB_ID:-none} start $(date -Is)"
  nvidia-smi --query-gpu=index,name,driver_version,memory.used,memory.total --format=csv
  nvidia-smi --query-gpu=index,compute_cap,pcie.link.gen.max,pcie.link.width.max,clocks.max.memory --format=csv
  "$RT/bin/python" -c 'import sys, torch, vllm; print(sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "vllm", vllm.__version__, torch.cuda.get_device_name(0))'
  echo "runtime $RUNTIME VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-unset}"; "$RT/bin/python" -m pip list 2>/dev/null | grep -i flashinfer
} > results/environment.txt 2>&1
# Full SHA-256 check runs once after staging (marker file); later jobs only confirm every manifest file is present.
if [ -e "$CACHE/models/MANIFEST_OK" ]; then
  (cd "$CACHE/models" && awk '{print $2}' MANIFEST.sha256 | xargs ls -l > /dev/null) > results/models_verify.txt 2>&1 && echo "models present (hashed at staging)" >> results/models_verify.txt
else
  (cd "$CACHE/models" && sha256sum -c --quiet MANIFEST.sha256 && touch MANIFEST_OK) > results/models_verify.txt 2>&1 && echo "models hashed OK" >> results/models_verify.txt
fi
IFS=',' read -r -a PLANS <<< "$PLAN"
for P in "${PLANS[@]}"; do
  TRACE=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["trace"])' "$P")
  if [ ! -e "$TRACE/requests.jsonl" ]; then
    "$RT/bin/python" bench/workload.py --tokenizer "${TOKENIZER:-$CACHE/models/Qwen--Qwen3-8B}" --out "$TRACE" "$@" > results/workload.log 2>&1
  fi
  mkdir -p results/traces && cp -r "$TRACE" results/traces/
done
# A Tier A plan is 24-28 servers, about 4-5 h; servers still unstarted at the deadline are skipped (run_cells.py
# prints them), so raise RUN_SECONDS or split the plan rather than losing its tail.
DEADLINE=$(( $(date +%s) + ${RUN_SECONDS:-14400} ))
echo "run deadline $(date -d "@$DEADLINE" +%FT%T 2>/dev/null || date -r "$DEADLINE" +%FT%T) (RUN_SECONDS=${RUN_SECONDS:-14400})" >> results/environment.txt
# GPUs granted by Slurm (physical ids may not be 0..n-1); plan i runs on the i-th granted GPU
IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:-0}"
echo "granted GPUs: ${GPUS[*]}" >> results/environment.txt
for i in "${!PLANS[@]}"; do
  OUT=results/run; [ ${#PLANS[@]} -gt 1 ] && OUT=results/run_$i
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} "$RT/bin/python" bench/run_cells.py --plan "${PLANS[$i]}" --models "$CACHE/models" --out "$OUT" \
    --port $((8000 + i)) --deadline "$DEADLINE" > results/run_cells_$i.log 2>&1 &
done
wait
echo "end $(date -Is)" >> results/environment.txt
