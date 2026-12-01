"""Unit tests for TorchTPU Video Studio (torchtpu-video-kit)."""

from __future__ import annotations

import os
import unittest

from src.aot_warmup import AotWarmupRunner, configure_xla_compilation_cache
from src.patches import apply_torchtpu_diffusion_patches, check_libtpu_version
from src.safe_lora_trainer import (
    LoRATrainConfig,
    SafeDiTLoRATrainer,
    SilentZeroGradientError,
)
from src.shape_bucketer import (
    DEFAULT_IMAGE_BUCKETS,
    DEFAULT_VIDEO_BUCKETS,
    ZeroRecompileShapeBucketer,
)


class _FakeScalar:
  """Minimal scalar/tensor stub so tests run without PyTorch installed."""

  def __init__(self, value: float) -> None:
    self.value = value

  def abs(self) -> "_FakeScalar":
    return _FakeScalar(abs(self.value))

  def sum(self) -> float:
    return self.value

  def __mul__(self, other: "_FakeScalar") -> "_FakeScalar":
    return _FakeScalar(self.value * other.value)

  def __float__(self) -> float:
    return float(self.value)


class _FakeParam:

  def __init__(self, requires_grad: bool, grad_val: float | None) -> None:
    self.requires_grad = requires_grad
    self.grad = _FakeScalar(grad_val) if grad_val is not None else None


class _FakeLoss:

  def __init__(self, val: float, on_backward) -> None:
    self.val = val
    self._on_backward = on_backward

  def backward(self) -> None:
    self._on_backward()

  def __float__(self) -> float:
    return self.val


class _FakeOptimizer:

  def __init__(self) -> None:
    self.zero_grad_calls = 0
    self.step_calls = 0

  def zero_grad(self) -> None:
    self.zero_grad_calls += 1

  def step(self) -> None:
    self.step_calls += 1


class _FakeDiTModel:

  def __init__(self, simulate_zero_grad: bool = False) -> None:
    self.simulate_zero_grad = simulate_zero_grad
    self.params = [
        ("blocks.0.attn.to_q.lora_A.weight", _FakeParam(True, None)),
        ("blocks.0.attn.to_q.base_layer.weight", _FakeParam(False, None)),
    ]

  def __call__(self, batch):
    return batch

  def named_parameters(self):
    return self.params

  def populate_grads(self) -> None:
    grad_val = 0.0 if self.simulate_zero_grad else 0.42
    self.params[0][1].grad = _FakeScalar(grad_val)


class _FakeDiffusersPipe:

  def __init__(self) -> None:
    self.vae_slicing = False
    self.vae_tiling = False

  def enable_vae_slicing(self) -> None:
    self.vae_slicing = True

  def enable_vae_tiling(self) -> None:
    self.vae_tiling = True


class TorchTpuVideoKitTest(unittest.TestCase):

  def test_shape_bucketer_snaps_arbitrary_i2v_resolution_to_canonical_bucket(self) -> None:
    bucketer = ZeroRecompileShapeBucketer(DEFAULT_VIDEO_BUCKETS)
    # Arbitrary 1000x560 landscape input with 45 frames -> snaps to 720p_16_9_49f (1280x720, 49f)
    plan = bucketer.compute_pad_plan(width=1000, height=560, num_frames=45)
    self.assertEqual(plan.bucket.name, "720p_16_9_49f")
    self.assertEqual(plan.resized_width % 16, 0)
    self.assertEqual(plan.resized_height % 16, 0)
    self.assertGreaterEqual(plan.pad_right, 0)
    self.assertGreaterEqual(plan.pad_bottom, 0)
    self.assertEqual(plan.pad_frames, 4)

    # Portrait 500x900 input -> snaps to portrait 9:16 bucket
    portrait_plan = bucketer.compute_pad_plan(width=500, height=900, num_frames=60)
    self.assertEqual(portrait_plan.bucket.name, "720p_9_16_81f")

  def test_flux_image_bucketer(self) -> None:
    bucketer = ZeroRecompileShapeBucketer(DEFAULT_IMAGE_BUCKETS)
    plan = bucketer.compute_pad_plan(width=1024, height=1024, num_frames=1, model_family="flux")
    self.assertEqual(plan.bucket.name, "flux_1024_square")
    self.assertEqual(plan.pad_right, 0)
    self.assertEqual(plan.pad_bottom, 0)

  def test_aot_warmup_and_tier3_xla_cache_config(self) -> None:
    cache_dir = configure_xla_compilation_cache("/tmp/test-xla-cache")
    self.assertEqual(cache_dir, "/tmp/test-xla-cache")
    self.assertEqual(os.environ.get("TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT"), "/tmp/test-xla-cache")

    warmed = []
    runner = AotWarmupRunner(buckets=DEFAULT_VIDEO_BUCKETS[:2], cache_root="/tmp/test-xla-cache")
    res = runner.run_warmup(lambda b: warmed.append(b.name))
    self.assertEqual(res.buckets_warmed, ["480p_16_9_49f", "480p_16_9_81f"])
    self.assertEqual(len(warmed), 2)

  def test_patches_enable_vae_slicing_and_detect_libtpu_regression(self) -> None:
    pipe = _FakeDiffusersPipe()
    report = apply_torchtpu_diffusion_patches(pipe=pipe)
    self.assertTrue(pipe.vae_slicing)
    self.assertTrue(pipe.vae_tiling)
    self.assertIn("vae_slicing", report.applied_patches)
    self.assertEqual(check_libtpu_version("0.0.51"), "0.0.51")

  def test_safe_lora_trainer_rejects_unsafe_compile_plus_checkpointing(self) -> None:
    unsafe_cfg = LoRATrainConfig(
        compile_forward_only=False, use_gradient_checkpointing=True
    )
    with self.assertRaises(ValueError):
      unsafe_cfg.validate_safety()

  def test_safe_lora_trainer_succeeds_with_nonzero_grads_and_aborts_on_zero_grads(self) -> None:
    # 1. Healthy non-zero gradient step
    model_ok = _FakeDiTModel(simulate_zero_grad=False)
    opt_ok = _FakeOptimizer()
    trainer_ok = SafeDiTLoRATrainer(
        model=model_ok,
        optimizer=opt_ok,
        config=LoRATrainConfig(compile_forward_only=True, use_gradient_checkpointing=False),
        compile_fn=lambda m: m,  # Simulate torch.compile(m, backend="tpu")
    )
    metrics = trainer_ok.train_step(
        step=1,
        batch={"x": 1},
        loss_fn=lambda _p, _b: _FakeLoss(0.25, model_ok.populate_grads),
    )
    self.assertEqual(metrics.nonzero_lora_params, 1)
    self.assertGreater(metrics.lora_grad_norm, 0.0)
    self.assertEqual(opt_ok.step_calls, 1)

    # 2. Silent zero-gradient bug (b/581281496) triggers SilentZeroGradientError
    model_bad = _FakeDiTModel(simulate_zero_grad=True)
    opt_bad = _FakeOptimizer()
    trainer_bad = SafeDiTLoRATrainer(
        model=model_bad,
        optimizer=opt_bad,
        config=LoRATrainConfig(compile_forward_only=True, use_gradient_checkpointing=False),
        compile_fn=lambda m: m,
    )
    with self.assertRaises(SilentZeroGradientError):
      trainer_bad.train_step(
          step=1,
          batch={"x": 1},
          loss_fn=lambda _p, _b: _FakeLoss(0.25, model_bad.populate_grads),
      )
    self.assertEqual(opt_bad.step_calls, 0)


if __name__ == "__main__":
  unittest.main()
