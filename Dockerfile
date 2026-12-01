# Golden Dockerfile for Video/Image Diffusion (Wan 2.2, LTX-2, FLUX) on TPU v6e-8 & v7x-8
# Pins libtpu==0.0.50 to avoid b/581347912 eager regression in 0.0.51.

FROM python:3.12-slim

WORKDIR /workspace/torchtpu-video-kit

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    ffmpeg \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Pin Golden Stack (torch_tpu + libtpu 0.0.50 + vllm-omni + diffusers + peft)
COPY requirements.lock.txt .
RUN pip install --no-cache-dir -r requirements.lock.txt

# Optional: Install vllm-torchtpu from main (includes #1452, #1938, #2004 Wan 2.2 / diffusion fixes)
ARG VLLM_TORCHTPU_REF=main
RUN pip install --no-cache-dir --no-deps \
    "git+https://github.com/vllm-project/vllm-tpu.git@${VLLM_TORCHTPU_REF}" || true

COPY src/ ./src/
COPY scripts/ ./scripts/

# Tier-3 XLA Compilation Cache & VAE Slicing defaults (b/553287756, b/570096192)
ENV TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT=/mnt/xla-cache/torchtpu \
    XLA_PERSISTENT_CACHE_ENABLE=1 \
    VLLM_OMNI_ENABLE_VAE_SLICING=1 \
    LIBTPU_VERSION=0.0.50 \
    PYTHONUNBUFFERED=1

EXPOSE 8000
ENTRYPOINT ["bash"]
