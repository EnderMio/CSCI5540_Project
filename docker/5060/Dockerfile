# Reproducible single-GPU environment for the RTX 5060 experiment.
# The project reports vLLM 0.32.0 / PyTorch 2.13.0+cu130 for its staged runtime.
# Override these build args only when deliberately creating a new experiment runtime.
ARG BASE_IMAGE=nvidia/cuda:13.0.0-cudnn-runtime-ubuntu24.04@sha256:f2c12914cf4751e61073843724275aa35d4817e01dbdc87eac03905971628c6e
FROM ${BASE_IMAGE}

ARG DEBIAN_FRONTEND=noninteractive
ARG PYTHON_VERSION=3.12
ARG TORCH_VERSION=2.13.0
ARG VLLM_VERSION=0.32.0
ARG PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
ARG http_proxy
ARG https_proxy
ARG no_proxy

RUN if [ -f /etc/apt/sources.list.d/ubuntu.sources ]; then \
      sed -i 's|http://archive.ubuntu.com|https://archive.ubuntu.com|g; s|http://security.ubuntu.com|https://security.ubuntu.com|g' /etc/apt/sources.list.d/ubuntu.sources; \
    fi \
    && apt-get -o Acquire::Retries=3 update && apt-get install -y --no-install-recommends \
      python${PYTHON_VERSION} python${PYTHON_VERSION}-venv python${PYTHON_VERSION}-dev python3-pip git ca-certificates build-essential \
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

# Install the wheels reported by `vllm download-kernels --dry-run`. Calling that
# CLI during a GPU-less Docker build fails while vLLM infers the device type.
# Match the installed Python package exactly and retain kernels in the image.
RUN --mount=type=cache,target=/root/.cache/pip \
    FLASHINFER_VERSION="$(python -c "import importlib.metadata; print(importlib.metadata.version('flashinfer-python'))")" \
    && python -m pip install --retries 10 --no-deps --index-url https://flashinfer.ai/whl \
      "flashinfer-cubin==${FLASHINFER_VERSION}"
RUN --mount=type=cache,target=/root/.cache/pip \
    FLASHINFER_VERSION="$(python -c "import importlib.metadata; print(importlib.metadata.version('flashinfer-python'))")" \
    && python -m pip install --retries 10 --index-url https://flashinfer.ai/whl/cu130 \
      "flashinfer-jit-cache==${FLASHINFER_VERSION}+cu130" \
    && python -m pip check

WORKDIR /workspace
COPY bench /workspace/bench
COPY tests /workspace/tests
COPY plans /workspace/plans
COPY scripts /workspace/scripts
COPY docker/5060/README.md /opt/experiment/README.md
LABEL org.opencontainers.image.title="CSCI5540 RTX 5060 speculative decoding experiment" \
      org.opencontainers.image.version="vllm-${VLLM_VERSION}-torch-${TORCH_VERSION}-cu130"

CMD ["bash"]
