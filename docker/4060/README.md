# RTX 4060 first-wave experiment

The complete first-wave results and cross-hardware comparison are in [`docs/RTX4060_RESULTS.md`](../../docs/RTX4060_RESULTS.md)
and [`docs/CROSS_HARDWARE_SPECULATIVE_DECODING_REPORT.md`](../../docs/CROSS_HARDWARE_SPECULATIVE_DECODING_REPORT.md). The measured Docker
image digest and runtime versions are recorded in `reports/rtx4060/environment.txt`.

This pins the container's intended stack to the project's reported runtime versions: vLLM 0.32.0, PyTorch 2.13.0,
CUDA 13.0, Python 3.12. The image uses `uv` with the same configurable PyPI mirror as the 4090D/H200 setup; set
`PIP_INDEX_URL` in `.env` when another mirror is needed. The host NVIDIA driver must support CUDA 13 containers, and
Docker Desktop must expose the GPU.

## Inputs and persistent output

Keep model weights and datasets outside Git. The staging script uses pinned Hugging Face revisions and creates the
expected layout. On the host, with `curl`, `aria2c` (recommended) or `wget`, and access to the Hugging Face mirror,
run `HF_ROOT=/absolute/path/to/huggingface bash scripts/stage_rtx4060_inputs.sh`. The aria2 default is 16 connections
per file; override it with `HFD_THREADS` if the network requires a lower value. It downloads about 7.7 GB of
target/draft/head weights plus the dataset and writes a SHA-256 manifest. The checked model revisions are recorded in
the script; InstructCoder revision matches `docs/DATA.md`.

Set `MODEL_DIR=$HF_ROOT/models` and `DATA_DIR=$HF_ROOT/data` in `.env`. The model directory contains:

- `Qwen--Qwen3-8B-AWQ/`
- `Qwen--Qwen3-0.6B/`
- `AngelSlim--Qwen3-8B_eagle3/`
- `z-lab--Qwen3-8B-DFlash-b16/`

The data directory contains pinned InstructCoder data. Build the traces from the repository root through the container:

```bash
docker compose --env-file docker/4060/.env -f docker/4060/compose.yaml run --rm bench python bench/workload.py --dataset instructcoder --data /data/instructcoder/valid.json --tokenizer /models/Qwen--Qwen3-8B-AWQ --n 64 --seed 5540 --out /data/traces/ic_pilot_n64
docker compose --env-file docker/4060/.env -f docker/4060/compose.yaml run --rm bench python bench/workload.py --dataset instructcoder --data /data/instructcoder/valid.json --tokenizer /models/Qwen--Qwen3-8B-AWQ --part calib --n 1000 --seed 5540 --out /data/traces/ic_calib_n1000
docker compose --env-file docker/4060/.env -f docker/4060/compose.yaml run --rm bench python bench/workload.py --dataset instructcoder --data /data/instructcoder/valid.json --tokenizer /models/Qwen--Qwen3-8B-AWQ --part main --n 800 --seed 5540 --out /data/traces/ic_main_n800
```

The data mount is writable because trace generation writes deterministic JSONL and metadata files there. The pilot
checks startup and a small request sample; calibration fixes SLOs and the online rate grid; main is used for final
measurements.

Copy `.env.example` to `.env` and set `MODEL_DIR` and `DATA_DIR` to absolute paths visible to Docker Desktop. Then:

```bash
docker compose --env-file docker/4060/.env -f docker/4060/compose.yaml build
docker compose --env-file docker/4060/.env -f docker/4060/compose.yaml run --rm bench nvidia-smi
docker compose --env-file docker/4060/.env -f docker/4060/compose.yaml run --rm bench python -c 'import torch,vllm; print(torch.__version__, torch.cuda.is_available(), vllm.__version__); print(torch.cuda.get_device_name(0))'
```

The supplied compose service keeps a container alive after checking the runtime. For a one-off command, override its
command as above. Do not run two benchmark containers concurrently on the same 8 GiB card.

## Experimental controls

The first wave uses Qwen3-8B-AWQ, greedy decoding, the same traces and output cap across methods,
`gpu_util=0.86`, `max_model_len=4096`, `max_num_seqs=8`, `--max-num-batched-tokens 512`, `--enforce-eager`, and KV
`auto`. These conservative settings prioritize a completed run on the physical 8 GiB card with desktop memory in use;
the plans preserve the actual KV allocation and GPU memory use from each server start. The smoke plans probe AR, GPU
n-gram, SuffixDecoding, EAGLE-3, Qwen3-0.6B draft, and DFlash. AR, GPU n-gram, and SuffixDecoding proceed to the
performance runs; learned drafters remain feasibility results when their weights leave no usable KV cache.
`microbench_auto.json` and `microbench_auto_ksweep.json` together match the 4090D full-auto concurrency and k sweep
for the methods that fit: B={1,4,16,64}, n-gram k={2,4,8}, and Suffix k={8,16}. `microbench_auto_b256.json` adds the
shared B=256 saturation point. `microbench_fp8.json` is the same-card FP8-KV comparison at first k. SuffixDecoding
requires pinned `arctic-inference==0.3.0`.

Calibration uses a separate trace and a nine-point rate grid to establish SLOs and locate the saturation range. A
dedicated AR light-load run at 0.05 req/s defines the primary SLO. The main comparison uses nine rates
(0.05/0.1/0.15/0.2/0.25/0.3/0.35/0.5/1 req/s), each with the same 60-second measurement duration and main trace for
all runnable methods. `lowload_2080_comparable.json` replays four shared low-load rates; `kvstress_1536.json` compares
long prompts at 0.25/0.5 req/s. Start-only warm-ups precede measured servers, following the 4090D branch's
finding that a cold configuration can report lower KV capacity. A failed startup is recorded as does-not-fit; do not
silently switch models or memory settings. Only one model-serving benchmark should use the GPU at a time: the active
AWQ server reserves most of the 8 GiB, so parallel server processes would contend for memory and invalidate throughput
and latency measurements. CPU-side report generation can run while a GPU cell is active.

The plan choices follow the fetched `feat_zxl` branch: its 4090D plan uses 8 GiB emulation as the Ada comparison
point for the 4060, and its H200 8 GiB report found that learned draft servers did not fit, while n-gram k=2 and
SuffixDecoding k=8 could be measured. The real 4060 has display memory in use, so this experiment records its
physical allocation rather than claiming an exact 8 GiB emulation.

Run plans from the repository root inside the container, for example:

```bash
python bench/run_cells.py --plan plans/rtx4060/smoke.json --models /models --out /results/awq_smoke_all --resume
python bench/run_cells.py --plan plans/rtx4060/smoke_fp8.json --models /models --out /results/awq_smoke_fp8 --resume
python bench/run_cells.py --plan plans/rtx4060/microbench_auto.json --models /models --out /results/microbench_auto --resume
python bench/run_cells.py --plan plans/rtx4060/microbench_auto_ksweep.json --models /models --out /results/microbench_auto_ksweep --resume
python bench/run_cells.py --plan plans/rtx4060/microbench_fp8.json --models /models --out /results/microbench_fp8 --resume
python bench/run_cells.py --plan plans/rtx4060/calib.json --models /models --out /results/calib --resume
python bench/run_cells.py --plan plans/rtx4060/calib_lightload.json --models /models --out /results/calib_lightload --resume
python bench/run_cells.py --plan plans/rtx4060/main_auto.json --models /models --out /results/main_auto --resume
python bench/run_cells.py --plan plans/rtx4060/lowload_2080_comparable.json --models /models --out /results/lowload_2080_comparable --resume
python bench/run_cells.py --plan plans/rtx4060/kvstress_1536.json --models /models --out /results/kvstress_1536 --resume
python bench/run_cells.py --plan plans/rtx4060/microbench_auto_b256.json --models /models --out /results/microbench_auto_b256 --resume
bash scripts/report_rtx4060.sh
```

Use `--resume` to continue an interrupted plan from its saved cells. Preserve the exact plans, container image digest,
`reports/rtx4060/environment.txt`, run logs, and summary CSVs with the final report.
