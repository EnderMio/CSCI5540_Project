# Reproducible single-GPU environment for the RTX 4060 experiment.
# The project reports vLLM 0.32.0 / PyTorch 2.13.0+cu130 for its staged runtime.
# Override these build args only when deliberately creating a new experiment runtime.
ARG BASE_IMAGE=nvidia/cuda:13.0.0-cudnn-runtime-ubuntu24.04
FROM ${BASE_IMAGE}

ARG DEBIAN_FRONTEND=noninteractive
ARG PYTHON_VERSION=3.12
ARG TORCH_VERSION=2.13.0
ARG VLLM_VERSION=0.32.0
ARG PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
ARG http_proxy
ARG https_proxy
ARG no_proxy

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

ENV PIP_INDEX_URL=${PIP_INDEX_URL}
RUN python -m pip install --no-cache-dir --upgrade pip uv setuptools wheel
# Match the project's 4090D/H200 setup: uv resolves and downloads the pinned CUDA 13 vLLM stack in parallel.
RUN uv pip install --python /opt/venv/bin/python --no-cache --index-url "${PIP_INDEX_URL}" \
      "torch==${TORCH_VERSION}" "vllm==${VLLM_VERSION}" \
      numpy aiohttp transformers huggingface_hub pyarrow
# arctic-inference is published as an sdist. Its isolated build environment would
# download a second, multi-gigabyte CUDA-enabled torch even though vLLM already
# installed the pinned runtime torch above. Install its pinned build requirements
# into the runtime environment, then build against that existing torch.
RUN uv pip install --python /opt/venv/bin/python --no-cache --index-url "${PIP_INDEX_URL}" \
      "setuptools==80.10.2" "wheel==0.45.1" "ninja==1.13.2" "cmake==3.31.6" \
      "nanobind==2.9.2" "grpcio-tools==1.84.0" \
    && python -m pip install --no-cache-dir --no-build-isolation arctic-inference==0.3.0

WORKDIR /workspace
COPY bench /workspace/bench
COPY tests /workspace/tests
COPY plans /workspace/plans
COPY docker/4060/README.md /opt/experiment/README.md
LABEL org.opencontainers.image.title="CSCI5540 RTX 4060 speculative decoding experiment" \
      org.opencontainers.image.version="vllm-${VLLM_VERSION}-torch-${TORCH_VERSION}-cu130"

CMD ["bash"]
