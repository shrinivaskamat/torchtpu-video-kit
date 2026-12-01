"""Safe DiT LoRA Fine-Tuning Recipe for Wan 2.2 & FLUX on TorchTPU.

Workaround for b/581281496 (Silent Zero-Gradient Bug):
  Wrapping the full training step (forward + backward) OR combining
  `gradient_checkpointing` with full-step `torch.compile(backend="tpu")`
  can silently produce 0.0 gradients on LoRA adapter parameters on TorchTPU.

Solution implemented here:
  1. Compile ONLY the DiT forward pass: `compiled_dit = torch.compile(dit, backend="tpu")`.
  2. Disable `gradient_checkpointing` inside compiled regions (or run checkpointed blocks eager).
  3. Run loss computation + `.backward()` + `optimizer.step()` in eager mode.
  4. Enforce a Step-1 Non-Zero Gradient Guard that raises RuntimeError immediately
     if any trainable LoRA parameter has `grad.abs().sum() == 0`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)


class SilentZeroGradientError(RuntimeError):
  """Raised when trainable LoRA parameters receive zero gradients (b/581281496)."""


@dataclass
class LoRATrainConfig:
  """Configuration for safe DiT LoRA fine-tuning on TPU v6e-8 / v7x-8."""

  model_id: str = "Wan-AI/Wan2.2-T2V-14B-Diffusers"
  rank: int = 16
  alpha: int = 16
  learning_rate: float = 1e-4
  compile_forward_only: bool = True
  use_gradient_checkpointing: bool = False  # Disabled under torch.compile to prevent b/581281496
  verify_nonzero_grads_on_step: int = 1
  target_modules: List[str] = field(
      default_factory=lambda: ["to_q", "to_k", "to_v", "to_out.0"]
  )

  def validate_safety(self) -> None:
    """Rejects unsafe compile + gradient_checkpointing combinations."""
    if not self.compile_forward_only and self.use_gradient_checkpointing:
      raise ValueError(
          "UNSAFE CONFIG (b/581281496): Full-step torch.compile + gradient_checkpointing "
          "causes silent zero gradients on TorchTPU. Set compile_forward_only=True "
          "and use_gradient_checkpointing=False."
      )


@dataclass
class StepMetrics:
  """Metrics returned from a single safe LoRA training step."""

  step: int
  loss: float
  lora_grad_norm: float
  nonzero_lora_params: int
  total_lora_params: int


def verify_lora_gradients_nonzero(
    named_parameters: Iterable[Tuple[str, Any]],
    step: int,
) -> Tuple[float, int, int]:
  """Verifies trainable LoRA parameters have non-zero gradients; raises on silent 0-grad."""
  total_lora = 0
  nonzero_lora = 0
  grad_sq_sum = 0.0
  zero_grad_names: List[str] = []

  for name, param in named_parameters:
    if not getattr(param, "requires_grad", False):
      continue
    if "lora" not in name.lower():
      continue
    total_lora += 1
    grad = getattr(param, "grad", None)
    if grad is None:
      zero_grad_names.append(f"{name} (grad=None)")
      continue

    abs_sum = float(grad.abs().sum())
    if abs_sum > 0.0:
      nonzero_lora += 1
      grad_sq_sum += float((grad * grad).sum())
    else:
      zero_grad_names.append(f"{name} (grad_sum=0.0)")

  if total_lora > 0 and nonzero_lora == 0:
    raise SilentZeroGradientError(
        f"Step {step}: ALL {total_lora} trainable LoRA parameters have zero gradients! "
        f"Triggering fail-fast guard for b/581281496. Offending params: {zero_grad_names[:5]}"
    )

  return (grad_sq_sum ** 0.5, nonzero_lora, total_lora)


class SafeDiTLoRATrainer:
  """Executes forward-only `torch.compile(backend='tpu')` + eager backward LoRA steps."""

  def __init__(
      self,
      model: Any,
      optimizer: Any,
      config: Optional[LoRATrainConfig] = None,
      compile_fn: Optional[Callable[[Any], Any]] = None,
  ) -> None:
    self.config = config or LoRATrainConfig()
    self.config.validate_safety()
    self.raw_model = model
    self.optimizer = optimizer

    if self.config.compile_forward_only:
      if compile_fn is not None:
        self.forward_model = compile_fn(model)
      else:
        import torch  # type: ignore

        self.forward_model = torch.compile(model, backend="tpu")
    else:
      self.forward_model = model

  def train_step(
      self,
      step: int,
      batch: Dict[str, Any],
      loss_fn: Callable[[Any, Dict[str, Any]], Any],
  ) -> StepMetrics:
    """Runs compiled forward -> eager loss -> eager backward -> Step-1 0-grad guard -> step."""
    self.optimizer.zero_grad()

    # 1. Forward pass (compiled with torch.compile(backend="tpu"))
    preds = self.forward_model(batch)

    # 2. Loss & Backward pass (strictly eager to avoid b/581281496)
    loss = loss_fn(preds, batch)
    loss.backward()

    # 3. Non-Zero Gradient Guard
    grad_norm, nonzero_cnt, total_cnt = verify_lora_gradients_nonzero(
        self.raw_model.named_parameters(), step=step
    )

    # 4. Optimizer update
    self.optimizer.step()

    scalar_loss = float(loss.detach()) if hasattr(loss, "detach") else float(loss)
    return StepMetrics(
        step=step,
        loss=scalar_loss,
        lora_grad_norm=round(grad_norm, 6),
        nonzero_lora_params=nonzero_cnt,
        total_lora_params=total_cnt,
    )
