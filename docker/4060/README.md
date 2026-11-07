# RTX 4060 first-pass experiment

This pins the container's intended stack to the project's reported runtime versions: vLLM 0.32.0, PyTorch 2.13.0,
CUDA 13.0, Python 3.12. The image build must be verified against the available package indexes before treating it as a
reproducible runtime. The host NVIDIA driver must support CUDA 13 containers, and Docker Desktop must expose the GPU.

## Inputs and persistent output

Keep model weights and datasets outside Git. Prepare a local `models/` directory containing at least:

- `Qwen--Qwen3-8B-AWQ/`
- `Qwen--Qwen3-0.6B/`
- `AngelSlim--Qwen3-8B_eagle3/`
- `Qwen--Qwen3-8B/` (tokenizer files, if the AWQ directory does not include the complete tokenizer)

Prepare the project's pinned InstructCoder data and traces under a local data directory. Recommended inputs are the
existing `ic_pilot_n64`, `ic_calib_n600`, and `ic_main_n800` traces documented in `docs/DATA.md`. The pilot checks
startup only; calibration fixes SLOs and the online rate grid; main is used for final measurements.

Copy `.env.example` to `.env` and set `MODEL_DIR` and `DATA_DIR` to absolute paths visible to Docker Desktop. Then:

```bash
docker compose --env-file docker/4060/.env -f docker/4060/compose.yaml build
docker compose --env-file docker/4060/.env -f docker/4060/compose.yaml run --rm bench nvidia-smi
docker compose --env-file docker/4060/.env -f docker/4060/compose.yaml run --rm bench python -c 'import torch,vllm; print(torch.__version__, torch.cuda.is_available(), vllm.__version__); print(torch.cuda.get_device_name(0))'
```

The supplied compose service keeps a container alive after checking the runtime. For a one-off command, override its
command as above. Do not run two benchmark containers concurrently on the same 8 GiB card.

## Experimental controls

The first pass uses Qwen3-8B-AWQ, greedy decoding, the same trace and output cap across methods, full-card memory
(`gpu_util=0.90`), `max_model_len=4096`, and KV `auto`. It includes AR, GPU n-gram, EAGLE-3, and Qwen3-0.6B draft.
FP8 KV is a separate factorial condition (all methods, including AR). Each plan uses throwaway warm-up starts before
measurement and records the actual KV allocation from vLLM logs. If a method cannot start with the recorded display
memory usage, report it as unsupported/does-not-fit; do not silently switch models or memory settings.

Run plans from the repository root inside the container, for example:

```bash
python bench/run_cells.py --plan plans/rtx4060/smoke.json --models /models --out /results/smoke
python bench/run_cells.py --plan plans/rtx4060/microbench_auto.json --models /models --out /results/microbench_auto
python bench/run_cells.py --plan plans/rtx4060/calib.json --models /models --out /results/calib
python bench/run_cells.py --plan plans/rtx4060/main_auto.json --models /models --out /results/main_auto
```

The online plan's rates are provisional and must be tightened around the transition observed in calibration. Preserve
the exact plans, container image digest, `results/environment.txt`, run logs, and summary CSVs with the final report.
