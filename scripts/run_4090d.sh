#!/bin/bash
# The RTX 4090D runs on a rented single-GPU host (AutoDL or similar) with internet access, a few hours per session.
# Every step is idempotent, and `run` resumes where the last session stopped, so a session can end at any point.
#
#   scripts/run_4090d.sh setup          Python 3.12 env with vLLM (pinned), plus arctic-inference for SuffixDecoding
#   scripts/run_4090d.sh models [all]   Qwen3-8B-AWQ, the three drafters and the InstructCoder file (10.5 GB) at pinned
#                                       revisions; `all` adds Qwen3-8B (BF16, 16.4 GB) for the qwen3-8b plans
#   scripts/run_4090d.sh traces         traces/ic_pilot_n64, ic_main_n800, ic_calib_n1000 (seed 5540, as on the other cards)
#   scripts/run_4090d.sh run [PLAN..]   plans/4090d in priority order (default: all of them, the AWQ part first), until
#                                       RUN_HOURS have passed; a plan whose models are not downloaded yet is skipped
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
#   PIP_INDEX_URL  package index for `setup` (default https://mirrors.aliyun.com/pypi/simple/; if slow, try
#              https://pypi.tuna.tsinghua.edu.cn/simple/ or https://mirrors.ustc.edu.cn/pypi/simple/)
#   HF_ENDPOINT  Hugging Face endpoint for `models` (default https://hf-mirror.com)
#   HFD_THREADS, HFD_JOBS  aria2c connections per file (default 4) and files at once (default 5), as in hfd.sh
#   HF_TOKEN   sent with every `models` request when set; public repos need none, so leave it unset with a mirror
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
  # the installers unpack the wheels (several GB for torch and the CUDA libraries) and build arctic-inference in TMPDIR,
  # which defaults to /tmp on the system disk; the import checks below write their caches under $WORK/cache, not ~/.cache
  caches
  export TMPDIR=$WORK/tmp PIP_INDEX_URL=${PIP_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple/}
  mkdir -p "$TMPDIR"
  "$PY" -m pip install -q --no-cache-dir -U pip uv
  # uv downloads the wheels in parallel, much faster than pip here. It goes into the env ($PY) on the data disk, and
  # --no-cache keeps it from caching the wheels in ~/.cache/uv on the system disk.
  "$PY" -m uv pip install --python "$PY" --no-cache --index-url "$PIP_INDEX_URL" "vllm==$VLLM_VERSION" aiohttp numpy pyarrow
  # SuffixDecoding; 0.3.0 is an sdist and is built here (pip, as before). Without it the suffix servers fail to start,
  # and the plans are regenerated with --skip suffix.
  "$PY" -m pip install -q --no-cache-dir arctic-inference==0.3.0 || echo "warning: arctic-inference did not install; suffix servers will fail" >&2
  "$PY" -c 'import sys, torch, vllm; print(sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "vllm", vllm.__version__)'
  [ $gpu = 0 ] || "$PY" -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
  rm -rf "$TMPDIR"
}

models() {
  # After hfd.sh (hf-mirror): list the files at the pinned revision, then download them with aria2c, several connections
  # per file and several files at once, continuing partial files (-c); with wget -c when aria2c is missing. Needs only
  # curl and python3, not the runtime, so it can run before setup (AutoDL's no-GPU mode). Ctrl-C and rerun to resume.
  local which=${1:-}
  [ -z "$which" ] || [ "$which" = all ] || die "usage: scripts/run_4090d.sh models [all]"
  command -v curl > /dev/null || die "curl not found"
  local tool=aria2c
  if ! command -v aria2c > /dev/null; then
    command -v wget > /dev/null || die "neither aria2c nor wget found; apt-get install -y aria2"
    tool=wget
    echo "warning: aria2c not found, so wget downloads one file at a time over one connection (apt-get install -y aria2)" >&2
  fi
  export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
  # revisions pinned on 3 Nov 2026; models are stored as <org>--<name>, which bench/server.py expects
  python3 - "$MODELS" "$(dirname "$DATA")" "$tool" "$which" <<'EOF'
import json, os, subprocess, sys
from pathlib import Path
from urllib.parse import quote

MODELS = {'Qwen/Qwen3-8B-AWQ': '4da05a8edb55c6046cce958586c33b61da07bb79',
          'Qwen/Qwen3-8B': 'b968826d9c46dd6066d109eabc6255188de91218',
          'Qwen/Qwen3-0.6B': 'c1899de289a04d12100db370d81485cdf75e47ca',
          'AngelSlim/Qwen3-8B_eagle3': '9629dfce7a4a10564dd48d3e5485c3976095653c',
          'z-lab/Qwen3-8B-DFlash-b16': '9b41424b7109f9c5413454f481b09a82b85333f4'}
if sys.argv[4] != 'all':  # Qwen3-8B (BF16, 16.4 GB) only serves the qwen3-8b plans, which run after the AWQ part
    del MODELS['Qwen/Qwen3-8B']
# hf-mirror redirects dataset metadata requests to huggingface.co, so the one file needed is listed here with its size
DATASET = ('likaixin/InstructCoder', '6a778a720284d6520b56bd03d5c3070930d41071', {'valid.json': 7299209})
models, data, tool = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
endpoint = os.environ['HF_ENDPOINT'].rstrip('/')
token = os.environ.get('HF_TOKEN')
auth = [f'Authorization: Bearer {token}'] if token else []
if token and 'huggingface.co' not in endpoint:
    print(f'warning: HF_TOKEN is sent to {endpoint}; public repos need no token', flush=True)
threads, jobs = os.environ.get('HFD_THREADS', '4'), os.environ.get('HFD_JOBS', '5')


def listing(repo, rev):
    """{path: size} of a model at a revision (curl follows the mirror's redirects; urllib on Python < 3.11 does not)."""
    cmd = ['curl', '-fsSL', '--retry', '3', '-m', '60', f'{endpoint}/api/models/{repo}/revision/{rev}?blobs=true']
    for h in auth:
        cmd += ['-H', h]
    meta = json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)
    assert meta['sha'] == rev, f"{repo}: asked for {rev}, got {meta['sha']}"
    return {s['rfilename']: s['size'] for s in meta['siblings']}


def size(path):
    return path.stat().st_size if path.is_file() else -1


def fetch(name, url, files, dest):
    """Download what is missing or partial; return the files whose size is still wrong."""
    for f, n in files.items():
        if size(dest / f) > n:  # longer than the real file (an error page, another revision): start it over
            (dest / f).unlink()
    todo = {f: n for f, n in files.items() if size(dest / f) != n or (dest / f'{f}.aria2').exists()}
    print(f'{name}: {len(files) - len(todo)}/{len(files)} files present, {len(todo)} to download '
          f'({sum(todo.values()) / 1e9:.2f} GB)', flush=True)
    if todo and tool == 'aria2c':
        dest.mkdir(parents=True, exist_ok=True)
        lines = []
        for f in todo:
            lines += [f'{url}/{quote(f)}', f' dir={dest / Path(f).parent}', f' out={Path(f).name}', *(f' header={h}' for h in auth)]
        (dest / '.aria2_urls.txt').write_text('\n'.join(lines) + '\n')
        # --console-log-level=error drops aria2c's per-file notices, not its progress readout; the summary every 30 s
        # (speed, ETA) also reaches a log when the output goes through tee
        subprocess.run(['aria2c', '--console-log-level=error', '--show-console-readout=true', '--summary-interval=30',
                        '--file-allocation=none', '--auto-file-renaming=false',
                        '-c', '-x', threads, '-s', threads, '-k', '1M', '-j', jobs, '--max-tries=10', '--retry-wait=5',
                        '--timeout=60', '-i', str(dest / '.aria2_urls.txt')])
    elif todo:
        for f in todo:
            (dest / f).parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(['wget', '-q', '--show-progress', '--progress=bar:force:noscroll', '-c', '--tries=10', '--timeout=60',
                            *(f'--header={h}' for h in auth), '-O', str(dest / f), f'{url}/{quote(f)}'])
    return [f for f, n in files.items() if size(dest / f) != n]


bad = {}
for repo, rev in MODELS.items():
    print(f'== {repo} {rev}', flush=True)
    bad[repo] = fetch(repo, f'{endpoint}/{repo}/resolve/{rev}', listing(repo, rev), models / repo.replace('/', '--'))
repo, rev, files = DATASET
print(f'== {repo} {rev}', flush=True)
bad[repo] = fetch(repo, f'{endpoint}/datasets/{repo}/resolve/{rev}', files, data)
# REVISIONS.txt lists every repo whose files are all present; `run` skips a plan whose models are not in it
revisions = models / 'REVISIONS.txt'
listed = dict(line.split() for line in revisions.read_text().splitlines() if line.strip()) if revisions.exists() else {}
listed = {r: v for r, v in listed.items() if not bad.get(r)}  # incomplete now, whatever an earlier run listed
listed.update((r, v) for r, v in [*MODELS.items(), DATASET[:2]] if not bad[r])
models.mkdir(parents=True, exist_ok=True)
revisions.write_text(''.join(f'{r} {v}\n' for r, v in listed.items()))
bad = {r: fs for r, fs in bad.items() if fs}
if bad:
    sys.exit(f'incomplete (rerun `scripts/run_4090d.sh models` to resume): {bad}')
print('all files present at their expected sizes')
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
    # Qwen3-8B, Qwen3-8B-AWQ and Qwen3-0.6B ship byte-identical tokenizer files, so the traces match the other cards'
    "$PY" bench/workload.py --dataset instructcoder --data "$DATA" --tokenizer "$MODELS/Qwen--Qwen3-8B-AWQ" --seed 5540 \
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
    local missing
    missing=$("$PY" - "$plan" "$MODELS" <<'EOF'
import json, sys
from pathlib import Path
sys.path.insert(0, 'bench')
import server
plan, models = json.load(open(sys.argv[1])), Path(sys.argv[2])
revisions = models / 'REVISIONS.txt'
present = set(revisions.read_text().split()[::2]) if revisions.exists() else set()
need = set()
for s in plan['servers']:
    cfg = {**plan.get('server_defaults', {}), **s}
    t = server.TARGETS[cfg.get('target', 'qwen3-8b')]
    need |= {t['path'], server.DRAFT if s['method'] == 'draft' else t.get(s['method'])}
print(' '.join(sorted(n.replace('--', '/', 1) for n in need if n and n.replace('--', '/', 1) not in present)))
EOF
)
    if [ -n "$missing" ]; then echo "$P: skipped, not downloaded: $missing (scripts/run_4090d.sh models [all])"; continue; fi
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
  *) sed -n '2,29p' "$0"; exit 1 ;;
esac
