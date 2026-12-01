# TorchTPU Video Studio (`torchtpu-video-kit`)

Turnkey **Zero-Recompile Serving** & **Safe LoRA Fine-Tuning** kit for Video and Image Diffusion (**Wan 2.2 T2V/I2V**, **LTX-2**, **FLUX**) on Cloud TPU **v6e-8** and **v7x-8**.

---

## Why This Exists (Customer Blockers Solved)

1. **Dynamic-Shape XLA Recompilations (`b/571181604`, `b/581518261`)**: Arbitrary user I2V image resolutions or frame counts trigger 3–8 minute HLO recompilations. `ZeroRecompileShapeBucketer` snaps inputs to canonical 16px-aligned 480p/720p/1024px buckets with lossless uncropping and `.clone()` on sliced timestep views.
2. **Silent Zero-Gradient Bug in DiT LoRA Training (`b/581281496`)**: Combining `gradient_checkpointing` with full-step `torch.compile(backend="tpu")` silently produces `0.0` gradients on LoRA weights. `SafeDiTLoRATrainer` compiles **forward-only** (`torch.compile(model, backend="tpu")`), runs loss & `.backward()` eager, and enforces a Step-1 `SilentZeroGradientError` fail-fast guard.
3. **`libtpu 0.0.51` Eager Regression (`b/581347912`)**: The Golden `Dockerfile` + `requirements.lock.txt` pin `libtpu==0.0.50` alongside `vllm-torchtpu` main and `vllm-omni`.
4. **High-Resolution VAE Decode HBM OOM (`b/570096192`) & 3D RoPE Fallbacks**: `src/patches.py` enables `--enable-vae-slicing` / `--enable-vae-tiling` and provides real-valued 3D RoPE (`rotate_half_real_rope`) avoiding `torch.view_as_complex` CPU fallbacks.
5. **Cold-Start Spot Recompiles (`b/553287756`)**: `AotWarmupRunner` pre-warms all canonical buckets at startup and configures `TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT`.

---

## Project Structure

- [`Dockerfile`](./Dockerfile) & [`requirements.lock.txt`](./requirements.lock.txt) — Golden container pinning `libtpu==0.0.50`, `vllm-omni`, `vllm-torchtpu`, `diffusers`, `peft`.
- [`src/shape_bucketer.py`](./src/shape_bucketer.py) — `ZeroRecompileShapeBucketer`, canonical 480p/720p/FLUX buckets, `PadPlan`, timestep `.clone()`, and `uncrop_output_frames`.
- [`src/aot_warmup.py`](./src/aot_warmup.py) — `AotWarmupRunner` & Tier-3 XLA compilation cache setup.
- [`src/patches.py`](./src/patches.py) — Idempotent TorchTPU diffusion patches (`vae_slicing`, `vae_tiling`, `rotate_half_real_rope`, `libtpu` version guard).
- [`src/safe_lora_trainer.py`](./src/safe_lora_trainer.py) — `SafeDiTLoRATrainer` (forward-only `torch.compile(backend="tpu")` + eager backward + Step-1 `SilentZeroGradientError` guard).
- [`scripts/serve_wan22.sh`](./scripts/serve_wan22.sh) & [`scripts/train_lora_wan22.sh`](./scripts/train_lora_wan22.sh) — Ready-to-run TPU v6e-8 / v7x-8 launch scripts.
- [`tests/test_video_kit.py`](./tests/test_video_kit.py) — Unit tests for bucketing, AOT warmup, patches, and safe LoRA gradient guards.

---

## Quick Start (Local Unit Tests)

```bash
PYTHONPATH=. python3 -m unittest discover -s tests -p "test_*.py" -v
```

---

## Live Cloud TPU `v6e-1` Hardware Verification Example & Results

Verified on a Trillium **`v6e-1`** TPU VM (`europe-west4-a`) using `us-docker.pkg.dev/ml-oss-artifacts-published/torch-tpu-public-release-container/torch-tpu:latest`:

```bash
sudo docker run --rm --privileged --net=host \
  -e PYTHONPATH=/workspace/torchtpu-video-kit \
  -v ~/torchtpu-video-kit:/workspace/torchtpu-video-kit \
  -w /workspace/torchtpu-video-kit \
  us-docker.pkg.dev/ml-oss-artifacts-published/torch-tpu-public-release-container/torch-tpu:latest \
  python3 scripts/verify_tpu_hardware.py
```

Observed output on `v6e-1`:
```text
Setting libtpu version to: 0.0.50
PyTorch: 2.14.0+cpu | Accelerator available: True | Device count: 1
PatchReport: PatchReport(applied_patches=['env_vae_slicing_default', 'real_3d_rope_ready'], libtpu_version_detected='0.0.50', warnings=[])
Real 3D RoPE on TPU OK: torch.Size([1, 16, 64]) torch.bfloat16
Snap 700x400x40 -> bucket: 480p_16_9_49f
Step 1 (0.832s): StepMetrics(step=1, loss=1.328125, lora_grad_norm=0.017954, nonzero_lora_params=2, total_lora_params=2)
Step 2 (0.004s): StepMetrics(step=2, loss=1.296875, lora_grad_norm=0.017901, nonzero_lora_params=2, total_lora_params=2)
Step 3 (0.003s): StepMetrics(step=3, loss=1.3125, lora_grad_norm=0.01858, nonzero_lora_params=2, total_lora_params=2)
ALL_TPU_HARDWARE_CHECKS_PASSED
```
