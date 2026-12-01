#!/usr/bin/env bash
set -euo pipefail

# Zero-Recompile Wan 2.2 T2V/I2V Serving on TPU v6e-8 / v7x-8
export TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT="${TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT:-/mnt/xla-cache/torchtpu}"
export XLA_PERSISTENT_CACHE_ENABLE=1
export VLLM_OMNI_ENABLE_VAE_SLICING=1

MODEL_ID="${MODEL_ID:-Wan-AI/Wan2.2-T2V-14B-Diffusers}"
TP_SIZE="${TP_SIZE:-8}"
PORT="${PORT:-8000}"

echo "Starting Zero-Recompile Wan 2.2 server (${MODEL_ID}, TP=${TP_SIZE}) with Tier-3 XLA cache at ${TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT}"

python3 -m vllm_omni.entrypoints.openai.api_server \
  --model "${MODEL_ID}" \
  --tensor-parallel-size "${TP_SIZE}" \
  --enable-vae-slicing \
  --enable-vae-tiling \
  --port "${PORT}"
