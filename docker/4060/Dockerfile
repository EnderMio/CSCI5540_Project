# Reproducible single-GPU environment for the RTX 4060 experiment.
# The project reports vLLM 0.32.0 / PyTorch 2.13.0+cu130 for its staged runtime.
# Override these build args only when deliberately creating a new experiment runtime.
FROM nvidia/cuda:13.0.0-cudnn-runtime-ubuntu24.04

ARG DEBIAN_FRONTEND=noninteractive
ARG PYTHON_VERSION=3.12
ARG TORCH_VERSION=2.13.0
ARG VLLM_VERSION=0.32.0

RUN apt-get update && apt-get install -y --no-install-recommends \
      python${PYTHON_VERSION} python${PYTHON_VERSION}-venv python3-pip git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN python${PYTHON_VERSION} -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH \
    VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1 \
    TOKENIZERS_PARALLELISM=false \
    HF_HUB_DISABLE_TELEMETRY=1 \
    PYTHONUNBUFFERED=1

RUN python -m pip install --no-cache-dir --upgrade pip setuptools wheel \
 && python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu130 \
      torch==${TORCH_VERSION} \
 && python -m pip install --no-cache-dir vllm==${VLLM_VERSION} \
      numpy aiohttp transformers huggingface_hub pyarrow

WORKDIR /workspace
COPY bench /workspace/bench
COPY tests /workspace/tests
COPY plans /workspace/plans
COPY docker/4060/README.md /opt/experiment/README.md
LABEL org.opencontainers.image.title="CSCI5540 RTX 4060 speculative decoding experiment" \
      org.opencontainers.image.version="vllm-${VLLM_VERSION}-torch-${TORCH_VERSION}-cu130"

CMD ["bash"]
