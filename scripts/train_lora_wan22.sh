#!/usr/bin/env bash
set -euo pipefail

# Safe Wan 2.2 / FLUX DiT LoRA Fine-Tuning on TorchTPU
# Uses forward-only torch.compile(backend="tpu") + eager backward to bypass b/581281496 (0-grad bug).
export TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT="${TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT:-/mnt/xla-cache/torchtpu}"
export XLA_PERSISTENT_CACHE_ENABLE=1

python3 - << 'EOF'
from src.patches import apply_torchtpu_diffusion_patches
from src.safe_lora_trainer import LoRATrainConfig

report = apply_torchtpu_diffusion_patches()
cfg = LoRATrainConfig()
cfg.validate_safety()
print("Safe LoRA Config validated:", cfg)
print("Patches applied:", report.applied_patches)
EOF
