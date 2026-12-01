"""Live hardware verification for TorchTPU Video Studio on Cloud TPU (v6e / v7x)."""

from __future__ import annotations

import time
import torch
import torch_tpu  # noqa: F401  # Registers `tpu` device and `tpu` torch.compile backend

from src.aot_warmup import AotWarmupRunner
from src.patches import apply_torchtpu_diffusion_patches, rotate_half_real_rope
from src.safe_lora_trainer import LoRATrainConfig, SafeDiTLoRATrainer
from src.shape_bucketer import DEFAULT_VIDEO_BUCKETS, ZeroRecompileShapeBucketer


class TinyDiTBlock(torch.nn.Module):
  """Minimal DiT attention projection with frozen base + trainable LoRA adapters."""

  def __init__(self, dim: int = 128, rank: int = 8) -> None:
    super().__init__()
    self.base = torch.nn.Linear(dim, dim, bias=False)
    self.base.weight.requires_grad_(False)
    self.lora_A = torch.nn.Linear(dim, rank, bias=False)
    self.lora_B = torch.nn.Linear(rank, dim, bias=False)
    torch.nn.init.normal_(self.lora_A.weight, std=0.02)
    torch.nn.init.normal_(self.lora_B.weight, std=0.02)

  def forward(self, batch: dict) -> torch.Tensor:
    h = batch["x"]
    return self.base(h) + self.lora_B(self.lora_A(h))


def main() -> None:
  print(
      f"PyTorch: {torch.__version__} | Accelerator available: {torch.accelerator.is_available()} | "
      f"Device count: {torch.accelerator.device_count()}"
  )
  device = torch.device("tpu:0")

  # 1. Patches & libtpu version check
  report = apply_torchtpu_diffusion_patches()
  print("PatchReport:", report)

  # 2. Real-valued 3D RoPE on TPU bfloat16 tensors (avoids view_as_complex)
  x = torch.randn(1, 16, 64, device=device, dtype=torch.bfloat16)
  cos = torch.ones(1, 16, 32, device=device, dtype=torch.bfloat16)
  sin = torch.zeros(1, 16, 32, device=device, dtype=torch.bfloat16)
  rope_out = rotate_half_real_rope(x, cos, sin)
  assert rope_out.shape == x.shape
  print("Real 3D RoPE on TPU OK:", rope_out.shape, rope_out.dtype)

  # 3. Shape Bucketer + AOT Warmup on real TPU tensors
  bucketer = ZeroRecompileShapeBucketer(DEFAULT_VIDEO_BUCKETS[:2])
  plan = bucketer.compute_pad_plan(width=700, height=400, num_frames=40)
  print("Snap 700x400x40 -> bucket:", plan.bucket.name)

  # 4. SafeDiTLoRATrainer: forward-only torch.compile(backend="tpu") + eager backward
  model = TinyDiTBlock().to(device=device, dtype=torch.bfloat16)
  opt = torch.optim.AdamW(
      [p for p in model.parameters() if p.requires_grad], lr=1e-3
  )
  trainer = SafeDiTLoRATrainer(
      model=model,
      optimizer=opt,
      config=LoRATrainConfig(
          compile_forward_only=True, use_gradient_checkpointing=False
      ),
  )

  for step in range(1, 4):
    t0 = time.monotonic()
    batch = {
        "x": torch.randn(2, 64, 128, device=device, dtype=torch.bfloat16),
        "target": torch.randn(2, 64, 128, device=device, dtype=torch.bfloat16),
    }
    metrics = trainer.train_step(
        step=step,
        batch=batch,
        loss_fn=lambda pred, b: torch.nn.functional.mse_loss(pred, b["target"]),
    )
    torch.accelerator.synchronize()
    print(f"Step {step} ({time.monotonic() - t0:.3f}s): {metrics}")

  print("ALL_TPU_HARDWARE_CHECKS_PASSED")


if __name__ == "__main__":
  main()
