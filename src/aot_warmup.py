"""AOT Warmup Runner & Tier-3 XLA Compilation Cache Manager for TorchTPU Diffusion."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os
import time
from typing import Callable, Dict, List, Optional

from src.shape_bucketer import DEFAULT_VIDEO_BUCKETS, ResolutionBucket

logger = logging.getLogger(__name__)


@dataclass
class WarmupResult:
  """Summary of Ahead-Of-Time (AOT) XLA warmup across canonical shape buckets."""

  buckets_warmed: List[str] = field(default_factory=list)
  compile_times_sec: Dict[str, float] = field(default_factory=dict)
  cache_dir: str = ""

  @property
  def total_warmup_sec(self) -> float:
    return round(sum(self.compile_times_sec.values()), 2)


def configure_xla_compilation_cache(
    cache_root: Optional[str] = None,
) -> str:
  """Configures Tier-3 XLA compilation cache env vars so Spot/pod restarts skip cold compiles."""
  resolved = cache_root or os.environ.get(
      "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT", "/mnt/xla-cache/torchtpu"
  )
  os.environ["TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT"] = resolved
  os.environ.setdefault("XLA_PERSISTENT_CACHE_ENABLE", "1")
  logger.info("Configured Tier-3 XLA Compilation Cache at %s", resolved)
  return resolved


class AotWarmupRunner:
  """Pre-compiles all canonical resolution/frame buckets at container startup."""

  def __init__(
      self,
      buckets: Optional[List[ResolutionBucket]] = None,
      cache_root: Optional[str] = None,
  ) -> None:
    self.buckets = buckets if buckets is not None else list(DEFAULT_VIDEO_BUCKETS)
    self.cache_dir = configure_xla_compilation_cache(cache_root)

  def run_warmup(
      self,
      infer_fn: Callable[[ResolutionBucket], None],
  ) -> WarmupResult:
    """Executes a 1-step dummy forward pass for each canonical bucket."""
    result = WarmupResult(cache_dir=self.cache_dir)
    for bucket in self.buckets:
      t0 = time.monotonic()
      logger.info(
          "AOT warming bucket %s (%dx%d, %d frames)...",
          bucket.name,
          bucket.width,
          bucket.height,
          bucket.num_frames,
      )
      infer_fn(bucket)
      elapsed = round(time.monotonic() - t0, 3)
      result.buckets_warmed.append(bucket.name)
      result.compile_times_sec[bucket.name] = elapsed
    return result
