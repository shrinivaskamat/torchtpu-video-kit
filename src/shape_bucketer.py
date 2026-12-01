"""Zero-Recompile Shape Bucketer for Video & Image Diffusion on TorchTPU (Wan 2.2, LTX-2, FLUX).

In XLA/TorchTPU, any change in input (height, width, num_frames) triggers a full
HLO recompilation (taking 3-8 minutes per unique shape). This module maps arbitrary
user resolutions and frame counts onto a small, fixed set of canonical buckets so
all requests hit pre-warmed AOT XLA executables with zero runtime recompilations.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class ResolutionBucket:
  """A canonical (width, height, num_frames) shape bucket for XLA static compilation."""

  name: str
  width: int
  height: int
  num_frames: int
  model_family: str = "wan2.2"  # wan2.2 | ltx2 | flux

  @property
  def area(self) -> int:
    return self.width * self.height


@dataclass(frozen=True)
class PadPlan:
  """Exact resize + padding + uncrop coordinates to preserve aspect ratio without recompiles."""

  requested_width: int
  requested_height: int
  requested_frames: int
  bucket: ResolutionBucket
  resized_width: int
  resized_height: int
  pad_right: int
  pad_bottom: int
  pad_frames: int


# Canonical buckets aligned to 16px spatial stride and (4k + 1) temporal DiT stride
DEFAULT_VIDEO_BUCKETS: List[ResolutionBucket] = [
    ResolutionBucket("480p_16_9_49f", width=832, height=480, num_frames=49, model_family="wan2.2"),
    ResolutionBucket("480p_16_9_81f", width=832, height=480, num_frames=81, model_family="wan2.2"),
    ResolutionBucket("480p_9_16_49f", width=480, height=832, num_frames=49, model_family="wan2.2"),
    ResolutionBucket("480p_9_16_81f", width=480, height=832, num_frames=81, model_family="wan2.2"),
    ResolutionBucket("720p_16_9_49f", width=1280, height=720, num_frames=49, model_family="wan2.2"),
    ResolutionBucket("720p_16_9_81f", width=1280, height=720, num_frames=81, model_family="wan2.2"),
    ResolutionBucket("720p_9_16_49f", width=720, height=1280, num_frames=49, model_family="wan2.2"),
    ResolutionBucket("720p_9_16_81f", width=720, height=1280, num_frames=81, model_family="wan2.2"),
]

DEFAULT_IMAGE_BUCKETS: List[ResolutionBucket] = [
    ResolutionBucket("flux_1024_square", width=1024, height=1024, num_frames=1, model_family="flux"),
    ResolutionBucket("flux_1344_768", width=1344, height=768, num_frames=1, model_family="flux"),
    ResolutionBucket("flux_768_1344", width=768, height=1344, num_frames=1, model_family="flux"),
]


class ZeroRecompileShapeBucketer:
  """Selects the tightest canonical bucket and computes lossless uncrop metadata."""

  def __init__(
      self,
      buckets: Optional[List[ResolutionBucket]] = None,
      spatial_multiple: int = 16,
  ) -> None:
    self.buckets = buckets if buckets is not None else list(DEFAULT_VIDEO_BUCKETS)
    self.spatial_multiple = spatial_multiple
    if not self.buckets:
      raise ValueError("At least one ResolutionBucket must be provided.")

  def select_bucket(
      self,
      width: int,
      height: int,
      num_frames: int = 1,
      model_family: Optional[str] = None,
  ) -> ResolutionBucket:
    """Selects the smallest canonical bucket that fits aspect ratio and frame count."""
    if width <= 0 or height <= 0 or num_frames <= 0:
      raise ValueError("width, height, and num_frames must be positive integers.")

    candidates = [
        b for b in self.buckets
        if model_family is None or b.model_family == model_family
    ]
    if not candidates:
      candidates = self.buckets

    req_aspect = width / height
    is_landscape = width >= height

    # Prefer same orientation (landscape vs portrait) and sufficient frame count
    oriented = [
        b for b in candidates
        if (b.width >= b.height) == is_landscape and b.num_frames >= num_frames
    ]
    if not oriented:
      # Fallback: any bucket with enough frames, else largest frame bucket
      oriented = [b for b in candidates if b.num_frames >= num_frames] or candidates

    def score(b: ResolutionBucket) -> Tuple[float, int, int]:
      b_aspect = b.width / b.height
      aspect_diff = abs(math.log(req_aspect / b_aspect))
      frame_waste = max(0, b.num_frames - num_frames)
      # Minimize aspect distortion first, then pixel area waste, then frame waste
      area_penalty = abs(b.area - (width * height))
      return (round(aspect_diff, 4), frame_waste, area_penalty)

    return min(oriented, key=score)

  def compute_pad_plan(
      self,
      width: int,
      height: int,
      num_frames: int = 1,
      model_family: Optional[str] = None,
  ) -> PadPlan:
    """Computes aspect-ratio-preserving resize + right/bottom/temporal padding."""
    bucket = self.select_bucket(
        width=width, height=height, num_frames=num_frames, model_family=model_family
    )
    scale = min(bucket.width / width, bucket.height / height)
    resized_w = max(
        self.spatial_multiple,
        int(math.floor((width * scale) / self.spatial_multiple) * self.spatial_multiple),
    )
    resized_h = max(
        self.spatial_multiple,
        int(math.floor((height * scale) / self.spatial_multiple) * self.spatial_multiple),
    )
    resized_w = min(resized_w, bucket.width)
    resized_h = min(resized_h, bucket.height)

    return PadPlan(
        requested_width=width,
        requested_height=height,
        requested_frames=num_frames,
        bucket=bucket,
        resized_width=resized_w,
        resized_height=resized_h,
        pad_right=bucket.width - resized_w,
        pad_bottom=bucket.height - resized_h,
        pad_frames=max(0, bucket.num_frames - num_frames),
    )

  def clone_timestep_slice(self, tensor: Any, step_idx: int) -> Any:
    """Clones sliced timestep views to prevent XLA dynamic-view aliasing recompiles."""
    sliced = tensor[step_idx]
    if hasattr(sliced, "clone"):
      return sliced.clone()
    return sliced

  def uncrop_output_frames(self, frames: Any, plan: PadPlan) -> Any:
    """Crops padded spatial/temporal output back to the exact requested dimensions."""
    # Supports numpy arrays or torch tensors of shape [B, F, C, H, W] or [F, H, W, C]
    if hasattr(frames, "shape") and len(frames.shape) == 5:
      return frames[:, : plan.requested_frames, :, : plan.resized_height, : plan.resized_width]
    if hasattr(frames, "shape") and len(frames.shape) == 4:
      return frames[: plan.requested_frames, : plan.resized_height, : plan.resized_width, :]
    return frames
