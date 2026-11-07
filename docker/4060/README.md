# RTX 4060 first-pass experiment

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

The initial feasibility pass uses Qwen3-8B-AWQ, greedy decoding, the same trace and output cap across methods,
`gpu_util=0.85`, `max_model_len=4096`, `max_num_seqs=64`, `--max-num-batched-tokens 2048`, and KV `auto`. The lower
utilization leaves room for the display server on the physical 8 GiB card; record the actual KV allocation and GPU
memory use from each start. The smoke plan probes AR, GPU n-gram, SuffixDecoding, EAGLE-3, and Qwen3-0.6B draft for
compatibility. The main comparison prioritizes AR, GPU n-gram k=2, and SuffixDecoding k=8, the methods that the
remote 8 GiB emulation results show are practical at this memory tier. SuffixDecoding requires the pinned
`arctic-inference==0.3.0` runtime dependency. Learned drafters stay in smoke so the physical 4060 can confirm whether
they fit with its observed display-memory overhead. FP8 KV remains a separate factorial condition. Calibration and
main plans use a start-only warm-up before each measured server, following the 4090D branch's finding that a cold
configuration can report lower KV capacity. A failed startup is recorded as does-not-fit; do not silently switch
models or memory settings.

The plan choices follow the fetched `feat_zxl` branch: its 4090D plan uses 8 GiB emulation as the Ada comparison
point for the 4060, and its H200 8 GiB report found that learned draft servers did not fit, while n-gram k=2 and
SuffixDecoding k=8 could be measured. The real 4060 has display memory in use, so this experiment records its
physical allocation rather than claiming an exact 8 GiB emulation.

Run plans from the repository root inside the container, for example:

```bash
python bench/run_cells.py --plan plans/rtx4060/smoke.json --models /models --out /results/smoke
python bench/run_cells.py --plan plans/rtx4060/microbench_auto.json --models /models --out /results/microbench_auto
python bench/run_cells.py --plan plans/rtx4060/calib.json --models /models --out /results/calib
python bench/run_cells.py --plan plans/rtx4060/main_auto.json --models /models --out /results/main_auto
```

The online plan's rates are provisional and must be tightened around the transition observed in calibration. Preserve
the exact plans, container image digest, `results/environment.txt`, run logs, and summary CSVs with the final report.
