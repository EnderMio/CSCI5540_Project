#!/bin/bash
# The RTX 4090D runs on a rented single-GPU host (AutoDL or similar) with internet access, a few hours per session.
# Every step is idempotent, and `run` resumes where the last session stopped, so a session can end at any point.
#
#   scripts/run_4090d.sh setup          Python 3.12 env with vLLM (pinned), plus arctic-inference for SuffixDecoding
#   scripts/run_4090d.sh models         models and the InstructCoder file at pinned revisions (HF_ENDPOINT, default hf-mirror)
#   scripts/run_4090d.sh traces         traces/ic_pilot_n64, ic_main_n800, ic_calib_n1000 (seed 5540, as on the other cards)
#   scripts/run_4090d.sh run [PLAN..]   plans/4090d in priority order (default: all of them), until RUN_HOURS have passed
#   scripts/run_4090d.sh status [PLAN]  progress per plan; with a plan name, every server's start and KV capacity
#   scripts/run_4090d.sh report         bench/speedup.py and bench/steptime.py for each Tier A plan with results
#   scripts/run_4090d.sh pack           results/4090d and the trace metadata in one tarball to download
#   scripts/run_4090d.sh disk           what this project occupies on the data disk, and what landed on the system disk
#
# Environment:
#   WORK       data-disk directory for the env, models, data and caches (default /root/autodl-tmp/csci5540). On AutoDL
#              the data disk is /root/autodl-tmp (50 GB); everything else under / is the 30 GB system disk. Clone the
#              repository under /root/autodl-tmp too: traces/ and results/ live in it.
#   PY         Python of the runtime (default $WORK/env/bin/python)
#   RUN_HOURS  hours during which `run` starts new servers (default 3). A server already running finishes its cells,
#              which takes up to about 15 min, so set it to the session length minus a quarter of an hour.
#   HF_ENDPOINT  Hugging Face endpoint for `models` (default https://hf-mirror.com)
# Run `run` inside tmux or with nohup so a dropped SSH connection does not stop it:
#   tmux new -s bench 'RUN_HOURS=3.5 scripts/run_4090d.sh run 2>&1 | tee -a run_4090d.log'
set -euo pipefail
cd "$(dirname "$0")/.."
WORK=${WORK:-$( [ -d /root/autodl-tmp ] && echo /root/autodl-tmp/csci5540 || echo "$HOME/csci5540" )}
PY=${PY:-$WORK/env/bin/python}
MODELS=$WORK/models
DATA=$WORK/data/instructcoder/valid.json
RES=results/4090d
VLLM_VERSION=0.32.0  # the version of the 3090 and B300 runtimes (torch 2.13.0+cu130)
mkdir -p "$WORK"
if [ -d /root/autodl-tmp ]; then
  case "$PWD/" in /root/autodl-tmp/*) ;; *) echo "warning: $PWD is on the system disk; traces/ and results/ will be written there" >&2 ;; esac
fi

die() { echo "error: $*" >&2; exit 1; }
need_py() { [ -x "$PY" ] || die "no Python at $PY; run setup first (or set PY)"; }

caches() {
  export XDG_CACHE_HOME=$WORK/cache/xdg VLLM_CACHE_ROOT=$WORK/cache/vllm HF_HOME=$WORK/cache/hf \
         TRITON_CACHE_DIR=$WORK/cache/triton TORCHINDUCTOR_CACHE_DIR=$WORK/cache/inductor \
         FLASHINFER_WORKSPACE_BASE=$WORK/cache/flashinfer VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
}

check_driver() {
  command -v nvidia-smi > /dev/null && nvidia-smi -L > /dev/null 2>&1 || return 1
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  local cuda
  cuda=$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9][0-9.]*\).*/\1/p' | head -1)
  # vLLM 0.32.0's PyPI wheel is built against torch 2.13.0+cu130, which needs a driver for CUDA 13.0 or newer. On AutoDL
  # pick a host whose maximum CUDA version is 13.0 or higher.
  [ "${cuda%%.*}" -ge 13 ] 2> /dev/null || die "the driver supports CUDA ${cuda:-?}; vLLM $VLLM_VERSION needs 13.0 or newer"
}

setup() {
  # setup, models and traces need no GPU, so they can run with the instance started without one (AutoDL's no-GPU mode)
  local gpu=1
  check_driver || { gpu=0; echo "no GPU visible: installing without the driver check (run checks it)"; }
  if [ ! -x "$PY" ]; then
    if command -v conda > /dev/null; then
      # the env and conda's package cache on the data disk (the cache defaults to /root/miniconda3/pkgs, system disk)
      CONDA_PKGS_DIRS=$WORK/cache/conda-pkgs conda create -y -q -p "$WORK/env" python=3.12
    else
      python3 -c 'import sys; assert sys.version_info >= (3, 11), sys.version' || die "need conda or Python >= 3.11"
      python3 -m venv "$WORK/env"
    fi
  fi
  # pip unpacks the wheels (several GB for torch and the CUDA libraries) and builds arctic-inference in TMPDIR, which
  # defaults to /tmp on the system disk
  export TMPDIR=$WORK/tmp
  mkdir -p "$TMPDIR"
  "$PY" -m pip install -q --no-cache-dir -U pip
  "$PY" -m pip install -q --no-cache-dir "vllm==$VLLM_VERSION" aiohttp numpy pyarrow
  # SuffixDecoding; 0.3.0 is an sdist and is built here. Without it the suffix servers fail to start, and the plans are
  # regenerated with --skip suffix.
  "$PY" -m pip install -q --no-cache-dir arctic-inference==0.3.0 || echo "warning: arctic-inference did not install; suffix servers will fail" >&2
  "$PY" -c 'import sys, torch, vllm; print(sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "vllm", vllm.__version__)'
  [ $gpu = 0 ] || "$PY" -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
  rm -rf "$TMPDIR"
}

models() {
  need_py
  caches
  export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
  # revisions pinned on 3 Nov 2026; models are stored as <org>--<name>, which bench/server.py expects
  "$PY" - "$MODELS" "$(dirname "$DATA")" <<'EOF'
import sys
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download
REPOS = {'Qwen/Qwen3-8B-AWQ': '4da05a8edb55c6046cce958586c33b61da07bb79',
         'Qwen/Qwen3-8B': 'b968826d9c46dd6066d109eabc6255188de91218',
         'Qwen/Qwen3-0.6B': 'c1899de289a04d12100db370d81485cdf75e47ca',
         'AngelSlim/Qwen3-8B_eagle3': '9629dfce7a4a10564dd48d3e5485c3976095653c',
         'z-lab/Qwen3-8B-DFlash-b16': '9b41424b7109f9c5413454f481b09a82b85333f4'}
DATASET = ('likaixin/InstructCoder', '6a778a720284d6520b56bd03d5c3070930d41071')
models, data = Path(sys.argv[1]), Path(sys.argv[2])
for repo, rev in REPOS.items():
    print(repo, rev, flush=True)
    snapshot_download(repo, revision=rev, local_dir=models / repo.replace('/', '--'))
hf_hub_download(DATASET[0], 'valid.json', repo_type='dataset', revision=DATASET[1], local_dir=data)
(models / 'REVISIONS.txt').write_text(''.join(f'{r} {v}\n' for r, v in [*REPOS.items(), DATASET]))
EOF
  du -sh "$MODELS"/*--* "$DATA"
}

traces() {
  need_py
  caches
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  [ -e "$DATA" ] || die "no $DATA; run models first"
  build() {
    local name=$1; shift
    [ -e "traces/$name/requests.jsonl" ] && { echo "traces/$name exists"; return; }
    "$PY" bench/workload.py --dataset instructcoder --data "$DATA" --tokenizer "$MODELS/Qwen--Qwen3-8B" --seed 5540 \
      --out "traces/$name" "$@" > /dev/null
    echo "traces/$name built"
  }
  build ic_pilot_n64 --n 64
  build ic_main_n800 --n 800 --part main
  build ic_calib_n1000 --n 1000 --part calib
}

stop_servers() {  # a vLLM server runs in its own session, so an interrupted run can leave one holding the GPU and port
  pkill -INT -f vllm.entrypoints.openai.api_server 2> /dev/null && sleep 10 || true
  pkill -KILL -f vllm.entrypoints.openai.api_server 2> /dev/null || true
}

run() {
  need_py
  check_driver || die "no GPU visible"
  caches
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
  ulimit -n "$(ulimit -Hn)" 2> /dev/null || true
  local plans=("$@")
  [ ${#plans[@]} -gt 0 ] || read -r -a plans <<< "$("$PY" -c 'import sys; sys.path.insert(0, "scripts"); import make_4090d_plans as m; print(" ".join(m.ORDER))')"
  local deadline
  deadline=$(( $(date +%s) + $(awk -v h="${RUN_HOURS:-3}" 'BEGIN { printf "%d", h * 3600 }') ))
  mkdir -p "$RES"
  stop_servers
  trap stop_servers EXIT
  {  # a failed probe is logged, never fatal
    echo "== session $(hostname) $(date +%FT%T) deadline $(date -d "@$deadline" +%FT%T 2> /dev/null || date -r "$deadline" +%FT%T) (RUN_HOURS=${RUN_HOURS:-3}) code $(git rev-parse --short HEAD 2> /dev/null || echo none)"
    nvidia-smi --query-gpu=index,name,driver_version,memory.used,memory.total,compute_cap,pcie.link.gen.max,pcie.link.width.max,clocks.max.memory --format=csv || true
    "$PY" -c 'import sys, torch, vllm; print(sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "vllm", vllm.__version__)' || true
  } >> "$RES/environment.txt" 2>&1
  for P in "${plans[@]}"; do
    P=$(basename "$P" .json)
    local plan=plans/4090d/$P.json out=$RES/$P
    [ -e "$plan" ] || die "no $plan"
    if [ -e "$out/DONE" ]; then echo "$P: done earlier"; continue; fi
    if [ "$(date +%s)" -ge "$deadline" ]; then echo "$P: not started, RUN_HOURS reached"; continue; fi
    local trace
    trace=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["trace"])' "$plan")
    [ -e "$trace/requests.jsonl" ] || die "no $trace; run traces first"
    mkdir -p "$out"
    echo "$P: running ($(date +%T))"
    "$PY" bench/run_cells.py --plan "$plan" --models "$MODELS" --out "$out" --resume --deadline "$deadline" >> "$out.log" 2>&1 \
      || echo "$P: bench/run_cells.py failed, see $out.log"
    # every server was attempted and some started: the plan is done even if a method could not start (status lists
    # them; delete DONE to retry). If none started, something is wrong with the host, so the next session retries all.
    if tail -1 "$out.log" | "$PY" -c 'import json, sys; s = json.loads(sys.stdin.read()); sys.exit(s["skipped_at_deadline"] or not s["ran"])'; then
      touch "$out/DONE"
    fi
    echo "$P: $(tail -1 "$out.log")"
  done
  status
}

status() {
  need_py
  "$PY" - "$RES" "${1:-}" <<'EOF'
import json, sys
from pathlib import Path
res, one = Path(sys.argv[1]), sys.argv[2]
sys.path.insert(0, 'scripts')
import make_4090d_plans as m
for name in ([one] if one else m.ORDER):
    plan = json.loads(Path(f'plans/4090d/{name}.json').read_text())
    log_path = res / name / 'run_log.json'
    log = {e['name']: e for e in json.loads(log_path.read_text())} if log_path.exists() else {}
    measured = [s['name'] for s in plan['servers'] if not s['name'].endswith('_warmup')]
    ok = [n for n in measured if log.get(n, {}).get('healthy') and all(c['returncode'] == 0 for c in log[n]['cells'])]
    bad = [n for n in measured if n in log and not log[n].get('skipped') and not log[n].get('healthy')]
    state = 'DONE' if (res / name / 'DONE').exists() else ('started' if log else 'not started')
    print(f'{name:32s} {state:12s} {len(ok):2d}/{len(measured)} measured servers' + (f'  did not start: {", ".join(bad)}' if bad else ''))
    if one:
        for s in plan['servers']:
            e = log.get(s['name'])
            cap = (e or {}).get('capacity', {})
            what = 'not run' if not e else e.get('skipped') or ('started' if e['healthy'] else 'DID NOT START')
            print(f"  {s['name']:40s} {what:14s} KV tokens {cap.get('kv_cache_tokens', '-'):>9s}  KV GiB {cap.get('available_kv_gib', '-')}")
EOF
}

report() {
  need_py
  for d in "$RES"/tierA_*/; do
    [ -e "$d/run_log.json" ] || continue
    local name setting kv ref
    name=$(basename "$d")
    kv=${name##*_}; setting=${name%_*}; setting=${setting##*_}
    ref=ar_$setting$([ "$kv" = fp8 ] && echo _fp8)
    echo "== $name (ref $ref)"
    "$PY" bench/speedup.py "$d" --ref "$ref" | tee "$d/speedup.txt" || true
    "$PY" bench/steptime.py "$d" --ref "$ref" > "$d/steptime.txt" 2>&1 || echo "steptime: see $d/steptime.txt"
  done
}

pack() {
  local tarball
  tarball=results_4090d_$(date +%Y%m%d_%H%M).tar.gz
  tar -czf "$tarball" "$RES" traces/*/meta.json
  ls -lh "$tarball"
}

disk() {
  df -h / "$WORK" 2> /dev/null
  echo "-- this project (should all be on the data disk)"
  du -sh "$WORK"/* traces results 2> /dev/null || true
  echo "-- system-disk places that grow by default (AutoDL's cleanup page lists the same)"
  du -sh /root/.cache /root/miniconda3/pkgs /tmp 2> /dev/null || true
}

cmd=${1:-}; [ $# -gt 0 ] && shift
case "$cmd" in
  setup | models | traces | run | status | report | pack | disk) "$cmd" "$@" ;;
  *) sed -n '2,23p' "$0"; exit 1 ;;
esac
