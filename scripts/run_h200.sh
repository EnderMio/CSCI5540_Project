#!/bin/bash
# The H200 runs on a single-GPU host in the US with direct access to PyPI and huggingface.co. Sessions can be of any
# length: every step is idempotent, and `run` resumes where the last session stopped.
#
#   scripts/run_h200.sh setup          Python 3.12 env with vLLM (pinned), plus arctic-inference for SuffixDecoding
#   scripts/run_h200.sh models [all]   Qwen3-8B-AWQ, the three 8B drafters and the InstructCoder file (10.5 GB) at pinned
#                                      revisions; `all` adds Qwen3-8B (16.4 GB), Qwen3-32B (65.5 GB) and its EAGLE-3 head
#                                      (1.5 GB) for the BF16 and 32B plans, about 94 GB in all
#   scripts/run_h200.sh traces         traces/ic_pilot_n64, ic_main_n800, ic_calib_n2400 (seed 5540, as on the other cards)
#   scripts/run_h200.sh run [PLAN..]   plans/h200 in priority order (default: all of them), until RUN_HOURS have passed;
#                                      a plan whose models are not downloaded yet is skipped
#   scripts/run_h200.sh status [PLAN]  progress per plan; with a plan name, every server's start and KV capacity
#   scripts/run_h200.sh report         speedup/steptime per Tier A plan and calibrate per calib plan, with each plan's
#                                      cell summaries and KV capacity, in reports/h200 (REPORTS) and a small tarball
#   scripts/run_h200.sh pack           results/h200 and the trace metadata in one tarball to download
#   scripts/run_h200.sh disk           free space and what this project occupies
#   scripts/run_h200.sh retest [STAGE] fresh staged recovery (see scripts/retest_h200.sh --help)
#
# Environment:
#   WORK       directory for the env, models, data and caches (default work/ in this repository, git-ignored, so
#              everything stays in the directory the repository was cloned into). It needs about 125 GB free: 94 GB of
#              models, 8.5 GB of env, a few GB of compile caches. Clone onto the largest local disk (NVMe or an attached
#              cloud disk, not a network mount: the 32B target loads 65 GB per server start).
#   PY         Python of the runtime (default $WORK/env/bin/python)
#   RUN_HOURS  hours during which `run` starts new servers (default 24). A server already running finishes its cells,
#              which takes up to about 20 min, so on a rented host set it to the session length minus 20 minutes.
#   PIP_INDEX_URL  package index for `setup` (default https://pypi.org/simple)
#   HF_ENDPOINT  Hugging Face endpoint for `models` (default https://huggingface.co)
#   HFD_THREADS, HFD_JOBS  aria2c connections per file (default 4) and files at once (default 5), as in hfd.sh
#   HF_TOKEN   sent with every `models` request when set; the repos are public, but a token raises huggingface.co's
#              rate limit for anonymous downloads
# Run `run` inside tmux or with nohup so a dropped SSH connection does not stop it:
#   tmux new -s bench 'scripts/run_h200.sh run 2>&1 | tee -a run_h200.log'
set -euo pipefail
cd "$(dirname "$0")/.."
WORK=${WORK:-$PWD/work}  # $PWD is the repository root after the cd above
PY=${PY:-$WORK/env/bin/python}
MODELS=$WORK/models
DATA=$WORK/data/instructcoder/valid.json
RES=${RES:-results/h200}
VLLM_VERSION=0.32.0  # the version of the 3090, 4090D and B300 runtimes (torch 2.13.0+cu130)
mkdir -p "$WORK"

die() { echo "error: $*" >&2; exit 1; }

# A FUSE or network mount (ossfs, s3fs, NFS, ...) breaks git, the env and the caches (no read-while-write, no atomic
# rename) and reads the weights over the network at every server start, so WORK and the repository belong on local
# block storage (system disk, an attached cloud disk, NVMe). Copy the `pack` tarballs to object storage instead.
for d in "$WORK" "$PWD"; do
  fs=$(findmnt -no FSTYPE -T "$d" 2> /dev/null || true)
  case "$fs" in
    fuse* | nfs* | cifs | smb* | 9p) echo "warning: $d is on a $fs mount; put WORK and the repository on a local disk (lsblk -f; df -hT)" >&2 ;;
  esac
done
need_py() { [ -x "$PY" ] || die "no Python at $PY; run setup first (or set PY)"; }

caches() {
  export XDG_CACHE_HOME=$WORK/cache/xdg VLLM_CACHE_ROOT=$WORK/cache/vllm HF_HOME=$WORK/cache/hf \
         TRITON_CACHE_DIR=$WORK/cache/triton TORCHINDUCTOR_CACHE_DIR=$WORK/cache/inductor \
         FLASHINFER_WORKSPACE_BASE=$WORK/cache/flashinfer CUDA_CACHE_PATH=$WORK/cache/nv UV_CACHE_DIR=$WORK/cache/uv \
         VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
}

check_driver() {
  command -v nvidia-smi > /dev/null && nvidia-smi -L > /dev/null 2>&1 || return 1
  nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader
  local cuda cap
  cuda=$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9][0-9.]*\).*/\1/p' | head -1)
  # vLLM 0.32.0's PyPI wheel is built against torch 2.13.0+cu130, which needs a driver for CUDA 13.0 or newer (580+)
  [ "${cuda%%.*}" -ge 13 ] 2> /dev/null || echo "warning: driver advertises CUDA ${cuda:-?}; CUDA 13 needs a compatible driver or configured forward-compat libraries; run checks actual CUDA execution" >&2
  cap=$(nvidia-smi -i 0 --query-gpu=compute_cap --format=csv,noheader | tr -d ' ')
  [ "$cap" = 9.0 ] || echo "warning: GPU 0 has compute capability $cap, not Hopper's 9.0; the plans assume an H200" >&2
  [ "$(nvidia-smi -L | wc -l)" -eq 1 ] || echo "warning: more than one GPU visible; the servers use GPU ${CUDA_VISIBLE_DEVICES:-0}" >&2
}

free_gb() { df -Pk "$1" | awk 'NR == 2 { printf "%d", $4 / 1e6 }'; }

setup() {
  # setup, models and traces need no GPU, so they can run before the GPU is attached
  local gpu=1
  check_driver || { gpu=0; echo "no GPU visible: installing without the driver check (run checks it)"; }
  # every cache under $WORK, including uv's while it fetches Python 3.12 (otherwise ~/.cache/uv)
  caches
  if [ ! -x "$PY" ]; then
    if command -v conda > /dev/null; then
      CONDA_PKGS_DIRS=$WORK/cache/conda-pkgs conda create -y -q -p "$WORK/env" python=3.12
    elif command -v uv > /dev/null; then  # uv fetches a Python 3.12 build itself when the host has none
      UV_PYTHON_INSTALL_DIR=$WORK/python uv venv --seed --python 3.12 "$WORK/env"
    else
      python3 -c 'import sys; assert sys.version_info >= (3, 11), sys.version' \
        || die "need conda, uv (https://docs.astral.sh/uv/) or Python >= 3.11"
      python3 -m venv "$WORK/env" || die "python3 -m venv failed; on Ubuntu, apt-get install -y python3-venv (or install uv)"
    fi
  fi
  # the installers unpack the wheels (several GB for torch and the CUDA libraries) and build arctic-inference in TMPDIR
  export TMPDIR=$WORK/tmp PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.org/simple}
  mkdir -p "$TMPDIR"
  "$PY" -m pip install -q --no-cache-dir -U pip uv
  "$PY" -m uv pip install --python "$PY" --no-cache --index-url "$PIP_INDEX_URL" "vllm==$VLLM_VERSION" aiohttp numpy pyarrow
  # SuffixDecoding; 0.3.0 is an sdist and is built here. Without it the suffix servers fail to start, and the plans are
  # regenerated with --skip suffix.
  "$PY" -m pip install -q --no-cache-dir arctic-inference==0.3.0 || echo "warning: arctic-inference did not install; suffix servers will fail" >&2
  "$PY" -c 'import sys, torch, vllm; print(sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "vllm", vllm.__version__)'
  [ $gpu = 0 ] || "$PY" -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))'
  rm -rf "$TMPDIR"
}

models() {
  # After hfd.sh: list the files at the pinned revision, then download them with aria2c, several connections per file
  # and several files at once, continuing partial files (-c); with wget -c when aria2c is missing. Needs only curl and
  # python3, not the runtime, so it can run before setup. Ctrl-C and rerun to resume.
  local which=${1:-}
  [ -z "$which" ] || [ "$which" = all ] || die "usage: scripts/run_h200.sh models [all]"
  command -v curl > /dev/null || die "curl not found"
  local tool=aria2c need
  if ! command -v aria2c > /dev/null; then
    command -v wget > /dev/null || die "neither aria2c nor wget found; apt-get install -y aria2"
    tool=wget
    echo "warning: aria2c not found, so wget downloads one file at a time over one connection (apt-get install -y aria2)" >&2
  fi
  need=$([ "$which" = all ] && echo 95 || echo 11)
  [ "$(free_gb "$WORK")" -ge "$need" ] || echo "warning: $(free_gb "$WORK") GB free under $WORK; this download needs up to $need GB" >&2
  export HF_ENDPOINT=${HF_ENDPOINT:-https://huggingface.co}
  # revisions pinned on 3 Nov 2026 (the 32B pair on 4 Nov); models are stored as <org>--<name>, which bench/server.py expects
  python3 - "$MODELS" "$(dirname "$DATA")" "$tool" "$which" <<'EOF'
import json, os, subprocess, sys
from pathlib import Path
from urllib.parse import quote

MODELS = {'Qwen/Qwen3-8B-AWQ': '4da05a8edb55c6046cce958586c33b61da07bb79',
          'Qwen/Qwen3-0.6B': 'c1899de289a04d12100db370d81485cdf75e47ca',
          'AngelSlim/Qwen3-8B_eagle3': '9629dfce7a4a10564dd48d3e5485c3976095653c',
          'z-lab/Qwen3-8B-DFlash-b16': '9b41424b7109f9c5413454f481b09a82b85333f4'}
if sys.argv[4] == 'all':  # the qwen3-8b and qwen3-32b plans
    MODELS.update({'Qwen/Qwen3-8B': 'b968826d9c46dd6066d109eabc6255188de91218',
                   'Qwen/Qwen3-32B': '9216db5781bf21249d130ec9da846c4624c16137',
                   'AngelSlim/Qwen3-32B_eagle3': '74789e1a6a4b705a71d040315d911b58fb2a80ef'})
# the one dataset file needed, with its size (as on the 4090D, where the mirror cannot list datasets)
DATASET = ('likaixin/InstructCoder', '6a778a720284d6520b56bd03d5c3070930d41071', {'valid.json': 7299209})
models, data, tool = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
endpoint = os.environ['HF_ENDPOINT'].rstrip('/')
token = os.environ.get('HF_TOKEN')
auth = [f'Authorization: Bearer {token}'] if token else []
if token and 'huggingface.co' not in endpoint:
    print(f'warning: HF_TOKEN is sent to {endpoint}; public repos need no token', flush=True)
threads, jobs = os.environ.get('HFD_THREADS', '4'), os.environ.get('HFD_JOBS', '5')


def listing(repo, rev):
    """{path: size} of a model at a revision (curl follows redirects; urllib on Python < 3.11 does not)."""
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
    sys.exit(f'incomplete (rerun `scripts/run_h200.sh models` to resume): {bad}')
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
    echo "== traces/$name ($*): bench/workload.py with $PY"
    # every Qwen3 target ships byte-identical tokenizer files, so the traces match the other cards'. The progress goes to
    # stderr; stdout (the meta JSON, also in traces/$name/meta.json) is dropped.
    "$PY" bench/workload.py --dataset instructcoder --data "$DATA" --tokenizer "$MODELS/Qwen--Qwen3-8B-AWQ" --seed 5540 \
      --out "traces/$name" "$@" > /dev/null
    echo "traces/$name built"
  }
  build ic_pilot_n64 --n 64
  build ic_main_n800 --n 800 --part main
  build ic_calib_n2400 --n 2400 --part calib
}

stop_runner() {
  if [ -n "${active_runner:-}" ]; then
    kill -TERM "$active_runner" 2>/dev/null || true
    wait "$active_runner" 2>/dev/null || true
  fi
}

retest() {
  need_py
  caches
  export WORK HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
  exec "$PY" scripts/retest_h200.py "$@"
}

run() {
  need_py
  check_driver || die "no GPU visible"
  caches
  # This process exits before any server starts, releasing its CUDA context.
  "$PY" -c 'import torch; x=torch.ones((32,32),device="cuda",dtype=torch.bfloat16); y=x@x; torch.cuda.synchronize(); assert bool((y==32).all())'
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
  ulimit -n "$(ulimit -Hn)" 2> /dev/null || true
  local plans=("$@")
  [ ${#plans[@]} -gt 0 ] || read -r -a plans <<< "$("$PY" -c 'import sys; sys.path.insert(0, "scripts"); import make_h200_plans as m; print(" ".join(m.ORDER))')"
  local deadline
  deadline=$(( $(date +%s) + $(awk -v h="${RUN_HOURS:-24}" 'BEGIN { printf "%d", h * 3600 }') ))
  mkdir -p "$RES"
  local active_runner=
  trap stop_runner EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  {  # a failed probe is logged, never fatal; the power limit tells the H200 NVL (PCIe, 600 W) from the SXM (700 W)
    echo "== session $(hostname) $(date +%FT%T) deadline $(date -d "@$deadline" +%FT%T 2> /dev/null || date -r "$deadline" +%FT%T) (RUN_HOURS=${RUN_HOURS:-24}) code $(git rev-parse --short HEAD 2> /dev/null || echo none)"
    nvidia-smi --query-gpu=index,name,driver_version,memory.used,memory.total,compute_cap,power.limit,power.max_limit,pcie.link.gen.max,pcie.link.width.max,clocks.max.sm,clocks.max.memory --format=csv || true
    "$PY" -c 'import sys, torch, vllm; print(sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "vllm", vllm.__version__)' || true
  } >> "$RES/environment.txt" 2>&1
  local n_plans=${#plans[@]} i_plan=0 t_run
  t_run=$(date +%s)
  echo "== $n_plans plans: ${plans[*]}"
  for P in "${plans[@]}"; do
    i_plan=$((i_plan + 1))
    P=$(basename "$P" .json)
    local plan=plans/h200/$P.json out=$RES/$P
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
    if [ -n "$missing" ]; then echo "$P: skipped, not in $MODELS/REVISIONS.txt: $missing (scripts/run_h200.sh models [all], with the same WORK)"; continue; fi
    # DONE is informational. The runner validates fingerprints and request outcomes before resuming.
    if [ "$(date +%s)" -ge "$deadline" ]; then echo "$P: not started, RUN_HOURS reached"; continue; fi
    local trace
    trace=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["trace"])' "$plan")
    [ -e "$trace/requests.jsonl" ] || die "no $trace; run traces first"
    mkdir -p "$out"
    rm -f "$out/DONE"
    echo "== [plan $i_plan/$n_plans] $P: running ($(date +%T), $(( ($(date +%s) - t_run) / 60 )) min into this session)"
    # stdout (a JSON line per server, the summary last) goes to $out.log, which the DONE check below reads; the progress
    # on stderr (each server's start, KV capacity and cells) goes to the terminal and to $out/progress.log
    "$PY" bench/run_cells.py --plan "$plan" --models "$MODELS" --out "$out" --resume --strict --deadline "$deadline" \
        >> "$out.log" 2> >(tee -a "$out/progress.log" >&2) &
    active_runner=$!
    local rc=0
    wait "$active_runner" || rc=$?
    active_runner=
    if [ "$rc" -ne 0 ]; then
      echo "$P: incomplete or failed; stopping before later plans. See $out/run_log.json and progress.log" >&2
      return "$rc"
    fi
    touch "$out/DONE"
    echo "== [plan $i_plan/$n_plans] $P: done ($(date +%T)): $(tail -1 "$out.log")"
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
sys.path.insert(0, 'bench')
from run_cells import passed
import make_h200_plans as m
for name in ([one] if one else m.ORDER):
    plan = json.loads(Path(f'plans/h200/{name}.json').read_text())
    log_path = res / name / 'run_log.json'
    log = {e['name']: e for e in json.loads(log_path.read_text())} if log_path.exists() else {}
    measured = [s['name'] for s in plan['servers'] if not s['name'].endswith('_warmup')]
    ok = [n for n in measured if passed(log.get(n, {}))]
    bad = [n for n in measured if n in log and not log[n].get('skipped') and not log[n].get('healthy')]
    state = 'PASS' if len(ok) == len(measured) else ('incomplete' if log else 'not started')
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
  # Everything a write-up needs, apart from the raw cells, in one small folder ($REPORTS, default reports/h200), plus a
  # tarball of it: a few hundred KB instead of the GBs of requests.jsonl/metrics.jsonl that `pack` carries.
  need_py
  local out=${REPORTS:-reports/h200}
  mkdir -p "$out"
  local d name setting kv ref dest
  for d in "$RES"/tierA_*/ "$RES"/calib_*/; do
    [ -e "$d/run_log.json" ] || continue
    name=$(basename "$d")
    dest=$out/$name
    mkdir -p "$dest"
    cp "$d/plan.json" "$dest/plan.json"
    [ -e "$d/summary.json" ] && cp "$d/summary.json" "$dest/run_summary.json"
    case "$name" in
      tierA_*)
        kv=${name##*_}; setting=${name%_*}; setting=${setting##*_}
        # (an `$(... && echo _fp8)` substitution returns 1 for auto KV, which set -e turns into a silent exit)
        if [ "$kv" = fp8 ]; then ref=ar_${setting}_fp8; else ref=ar_$setting; fi
        echo "== $name (ref $ref)"
        "$PY" bench/speedup.py "$d" --ref "$ref" --out "$dest/speedup.md" || echo "speedup failed for $name"
        "$PY" bench/steptime.py "$d" --ref "$ref" --out "$dest/steptime.md" > "$dest/steptime.log" 2>&1 \
          && rm -f "$dest/steptime.log" || echo "steptime failed for $name: see $dest/steptime.log"
        ;;
      calib_*)
        echo "== $name"
        "$PY" bench/calibrate.py "$d" --out "$dest/calibration.md" > /dev/null 2> "$dest/calibration.log" \
          && rm -f "$dest/calibration.log" && cp "$d/calibration.json" "$dest/calibration.json" \
          || echo "calibrate failed for $name: see $dest/calibration.log"
        ;;
    esac
    # per-server KV capacity and outcome, and every closed-loop cell's summary (what the plots are drawn from)
    "$PY" - "$d" "$dest/cells.json" <<'EOF'
import json, sys
from pathlib import Path
sys.path.insert(0, 'bench')
from run_cells import passed
run, dest = Path(sys.argv[1]), Path(sys.argv[2])
cells = {}
for f in sorted(run.glob('*/conc*/summary.json')):  # attempts/<server>/conc* sit one level deeper and are left out
    cells.setdefault(f.parent.parent.name, {})[int(f.parent.name[4:])] = json.loads(f.read_text())
servers = {}
for e in json.loads((run / 'run_log.json').read_text()):
    servers[e['name']] = dict(passed=passed(e), healthy=e.get('healthy'), skipped=e.get('skipped'),
                              capacity=e.get('capacity', {}), failure=(e.get('failure') or {}).get('detail'),
                              cells={str(b): s for b, s in sorted(cells.get(e['name'], {}).items())})
dest.write_text(json.dumps(servers, indent=1))
EOF
  done
  status > "$out/status.txt"
  [ -e "$RES/environment.txt" ] && cp "$RES/environment.txt" "$out/environment.txt"
  local tarball
  tarball=reports_h200_$(date +%Y%m%d_%H%M).tar.gz
  tar -czf "$tarball" "$out"
  echo "reports in $out ($(du -sh "$out" | cut -f1)); to download: $tarball ($(du -h "$tarball" | cut -f1))"
}

pack() {
  local tarball
  tarball=results_h200_$(date +%Y%m%d_%H%M).tar.gz
  tar -czf "$tarball" "$RES" traces/*/meta.json
  ls -lh "$tarball"
}

disk() {
  df -h "$WORK" . 2> /dev/null
  echo "-- this project"
  du -sh "$WORK"/* traces results 2> /dev/null || true
  echo "-- places outside WORK that grow by default"
  du -sh "$HOME/.cache" /tmp 2> /dev/null || true
}

cmd=${1:-}; [ $# -gt 0 ] && shift
case "$cmd" in
  setup | models | traces | run | status | report | pack | disk | retest) "$cmd" "$@" ;;
  *) sed -n '2,30p' "$0"; exit 1 ;;
esac
