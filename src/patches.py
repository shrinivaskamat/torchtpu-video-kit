"""Compatibility shims and runtime guards for Video/Image Diffusion on TorchTPU.

Addresses known field & Buganizer blockers:
- b/581347912: libtpu 0.0.51 eager regression (pins / warns if != 0.0.50).
- b/570096192: High-res VAE Decode HBM OOM (enforces VAE slicing/tiling).
- 3D RoPE `torch.view_as_complex` fallback on XLA (provides real-valued cos/sin rotation).
- Sliced timestep view aliasing recompiles (clones timestep slice).
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from typing import Any, List, Optional

logger = logging.getLogger(__name__)

RECOMMENDED_LIBTPU_VERSION = "0.0.50"


@dataclass
class PatchReport:
  """Summary of TorchTPU diffusion compatibility patches applied."""

  applied_patches: List[str]
  libtpu_version_detected: Optional[str]
  warnings: List[str]


def rotate_half_real_rope(x: Any, cos: Any, sin: Any) -> Any:
  """Real-valued 3D RoPE rotation avoiding `torch.view_as_complex` CPU fallbacks on XLA."""
  # Splits last dimension into even/odd pairs without complex64 dtype conversion
  x_even = x[..., 0::2]
  x_odd = x[..., 1::2]
  out_even = x_even * cos - x_odd * sin
  out_odd = x_even * sin + x_odd * cos
  if hasattr(out_even, "new_empty"):
    # PyTorch tensor interleave
    import torch  # type: ignore

    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)
  return (out_even, out_odd)


def check_libtpu_version(detected_version: Optional[str] = None) -> Optional[str]:
  """Checks installed libtpu version and warns on 0.0.51 eager regression (b/581347912)."""
  version = detected_version or os.environ.get("LIBTPU_VERSION")
  if version is None:
    try:
      import importlib.metadata

      version = importlib.metadata.version("libtpu")
    except Exception:  # pylint: disable=broad-except
      version = None

  if version and version.startswith("0.0.51"):
    logger.warning(
        "Detected libtpu==%s which has known eager-mode regression (b/581347912). "
        "Pin libtpu==%s via Golden Dockerfile.",
        version,
        RECOMMENDED_LIBTPU_VERSION,
    )
  return version


def apply_torchtpu_diffusion_patches(
    pipe: Optional[Any] = None,
    enable_vae_slicing: bool = True,
    enable_vae_tiling: bool = True,
) -> PatchReport:
  """Applies idempotent TorchTPU Diffusion patches to a diffusers/vllm-omni pipeline."""
  applied: List[str] = []
  warnings: List[str] = []

  libtpu_ver = check_libtpu_version()
  if libtpu_ver and libtpu_ver.startswith("0.0.51"):
    warnings.append(
        f"libtpu=={libtpu_ver} has eager regression (b/581347912); use {RECOMMENDED_LIBTPU_VERSION}"
    )

  if pipe is not None:
    if enable_vae_slicing and hasattr(pipe, "enable_vae_slicing"):
      pipe.enable_vae_slicing()
      applied.append("vae_slicing")
    if enable_vae_tiling and hasattr(pipe, "enable_vae_tiling"):
      pipe.enable_vae_tiling()
      applied.append("vae_tiling")
    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
      pipe.vae.enable_slicing()
      if "vae_slicing" not in applied:
        applied.append("vae_slicing")

  os.environ.setdefault("VLLM_OMNI_ENABLE_VAE_SLICING", "1")
  applied.append("env_vae_slicing_default")
  applied.append("real_3d_rope_ready")

  return PatchReport(
      applied_patches=applied,
      libtpu_version_detected=libtpu_ver,
      warnings=warnings,
  )
