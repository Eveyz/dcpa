"""Cross-platform device abstraction layer for DCPA (Apple Silicon M3 Pro + Google Colab CUDA).

Implements Iron Law #1:
  1. Single source of truth for device selection, AMP autocast, synchronization, RNG state
     checkpointing, and 4-tier hardware micro-batch / gradient-accumulation sharding.
  2. Deterministic unit tests (`tests/test_sanity.py`) force pure `cpu` + `float32` whenever
     CUDA is unavailable, eliminating Apple MPS floating-point rounding nondeterminism.
  3. Smoke & lifecycle scripts (`smoke_overfit_64.py`, `tests/test_trainer_lifecycle.py`) auto-pick
     `cuda -> mps -> cpu`, set `PYTORCH_ENABLE_MPS_FALLBACK=1` on MPS, and ONLY enable bfloat16
     autocast when `device.type == "cuda"` (safe pure float32 fallback on MPS/CPU).
  4. Cross-platform RNG state save/restore never fails when moving checkpoints between Mac and Colab.
  5. Four-tier hardware auto-sharding contract:
       - H100 / A100 80GB (VRAM >= 75 GB)      -> micro_batch_bytes=131072, grad_accum_steps=1
       - A100 40GB        (38 <= VRAM < 75 GB) -> micro_batch_bytes=65536,  grad_accum_steps=2
       - L4 / RTX 4090    (20 <= VRAM < 38 GB) -> micro_batch_bytes=32768,  grad_accum_steps=4
       - Apple MPS / CPU  (local debug)        -> default target_tokens_bytes_per_step=8192
"""

from __future__ import annotations

import contextlib
import math
import os
import platform
import random
from dataclasses import asdict, dataclass
from typing import Any, ContextManager, Optional

# Must be configured BEFORE importing torch so PyTorch's C++ MPS dispatcher reads it on macOS.
if platform.system() == "Darwin":
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch


DEFAULT_BLACKWELL_96G_STEP_BYTES: int = 262_144
DEFAULT_PROD_STEP_BYTES: int = 131_072
DEFAULT_LOCAL_STEP_BYTES: int = 8_192


@dataclass(frozen=True)
class HardwareProfile:
    """Resolved execution hardware tier and micro-batch / accumulation contract."""

    device_type: str  # "cuda" | "mps" | "cpu"
    device_name: str
    vram_gb: float
    tier: str
    micro_batch_bytes: int
    grad_accum_steps: int
    target_tokens_bytes_per_step: int
    use_bf16: bool
    device_index: Optional[int] = None

    @property
    def device(self) -> torch.device:
        if self.device_type == "cuda" and self.device_index is not None:
            return torch.device("cuda", int(self.device_index))
        return torch.device(self.device_type)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GPUProfileSpec:
    """Named GPU execution profile (auto-detected or explicitly chosen via `--gpu-profile`)."""

    name: str
    tier: str
    micro_batch_bytes: int
    target_tokens_bytes_per_step: int
    bcg_ckpt_watermark_gb: float
    bcg_cudagraphs: bool
    bcg_tbptt_replay: bool
    min_recommended_vram_gb: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Canonical named GPU profiles tuned for DCPA-Turbo (with A1 Stream Carry enabled by default).
# All standard profiles lock target_tokens_bytes_per_step=131_072 so resuming mid-run across
# T4 -> L4 -> A100 -> H100 -> G4 preserves the exact step byte budget & LR schedule.
GPU_PROFILES: dict[str, GPUProfileSpec] = {
    "t4": GPUProfileSpec(
        name="t4",
        tier="cuda_compact",
        micro_batch_bytes=16_384,
        target_tokens_bytes_per_step=DEFAULT_PROD_STEP_BYTES,
        bcg_ckpt_watermark_gb=0.0,
        bcg_cudagraphs=False,
        bcg_tbptt_replay=True,
        min_recommended_vram_gb=12.0,
    ),
    "l4": GPUProfileSpec(
        name="l4",
        tier="l4_or_4090",
        micro_batch_bytes=65_536,
        target_tokens_bytes_per_step=DEFAULT_PROD_STEP_BYTES,
        bcg_ckpt_watermark_gb=14.0,
        bcg_cudagraphs=True,
        bcg_tbptt_replay=False,
        min_recommended_vram_gb=20.0,
    ),
    "rtx_5090": GPUProfileSpec(
        name="rtx_5090",
        tier="rtx_5090_32g",
        micro_batch_bytes=65_536,
        target_tokens_bytes_per_step=DEFAULT_PROD_STEP_BYTES,
        bcg_ckpt_watermark_gb=20.8,
        bcg_cudagraphs=True,
        bcg_tbptt_replay=False,
        min_recommended_vram_gb=28.0,
    ),
    "a100_40g": GPUProfileSpec(
        name="a100_40g",
        tier="a100_40g",
        micro_batch_bytes=65_536,
        target_tokens_bytes_per_step=DEFAULT_PROD_STEP_BYTES,
        bcg_ckpt_watermark_gb=26.0,
        bcg_cudagraphs=True,
        bcg_tbptt_replay=False,
        min_recommended_vram_gb=36.0,
    ),
    "a100_80g": GPUProfileSpec(
        name="a100_80g",
        tier="h100_or_a100_80g",
        micro_batch_bytes=131_072,
        target_tokens_bytes_per_step=DEFAULT_PROD_STEP_BYTES,
        bcg_ckpt_watermark_gb=58.0,
        bcg_cudagraphs=True,
        bcg_tbptt_replay=False,
        min_recommended_vram_gb=72.0,
    ),
    "h100": GPUProfileSpec(
        name="h100",
        tier="h100_or_a100_80g",
        micro_batch_bytes=131_072,
        target_tokens_bytes_per_step=DEFAULT_PROD_STEP_BYTES,
        bcg_ckpt_watermark_gb=58.0,
        bcg_cudagraphs=True,
        bcg_tbptt_replay=False,
        min_recommended_vram_gb=72.0,
    ),
    "g4": GPUProfileSpec(
        name="g4",
        tier="blackwell_or_h200_96g",
        micro_batch_bytes=131_072,
        target_tokens_bytes_per_step=DEFAULT_PROD_STEP_BYTES,
        bcg_ckpt_watermark_gb=72.0,
        bcg_cudagraphs=True,
        bcg_tbptt_replay=False,
        min_recommended_vram_gb=88.0,
    ),
    "g4_256k": GPUProfileSpec(
        name="g4_256k",
        tier="blackwell_or_h200_96g",
        micro_batch_bytes=DEFAULT_BLACKWELL_96G_STEP_BYTES,
        target_tokens_bytes_per_step=DEFAULT_BLACKWELL_96G_STEP_BYTES,
        bcg_ckpt_watermark_gb=72.0,
        bcg_cudagraphs=True,
        bcg_tbptt_replay=False,
        min_recommended_vram_gb=88.0,
    ),
    "local": GPUProfileSpec(
        name="local",
        tier="cpu_local",
        micro_batch_bytes=DEFAULT_LOCAL_STEP_BYTES,
        target_tokens_bytes_per_step=DEFAULT_LOCAL_STEP_BYTES,
        bcg_ckpt_watermark_gb=0.0,
        bcg_cudagraphs=False,
        bcg_tbptt_replay=False,
        min_recommended_vram_gb=0.0,
    ),
}

GPU_PROFILE_ALIASES: dict[str, str] = {
    "t4": "t4",
    "t4_16g": "t4",
    "tesla_t4": "t4",
    "cuda_compact": "t4",
    "l4": "l4",
    "l4_24g": "l4",
    "nvidia_l4": "l4",
    "4090": "l4",
    "rtx4090": "l4",
    "rtx_4090": "l4",
    "l4_or_4090": "l4",
    "5090": "rtx_5090",
    "rtx5090": "rtx_5090",
    "rtx_5090": "rtx_5090",
    "rtx_5090_32g": "rtx_5090",
    "a100_40": "a100_40g",
    "a100_40g": "a100_40g",
    "l40": "a100_40g",
    "l40s": "a100_40g",
    "a6000": "a100_40g",
    "a100": "a100_80g",
    "a100_80": "a100_80g",
    "a100_80g": "a100_80g",
    "h100_or_a100_80g": "a100_80g",
    "h100": "h100",
    "h100_80g": "h100",
    "h100_sxm": "h100",
    "g4": "g4",
    "g4_96g": "g4",
    "blackwell": "g4",
    "blackwell_96g": "g4",
    "rtx_pro_6000": "g4",
    "pro6000": "g4",
    "h200": "g4",
    "blackwell_or_h200_96g": "g4",
    "g4_256k": "g4_256k",
    "blackwell_256k": "g4_256k",
    "h200_256k": "g4_256k",
    "dgx_spark": "g4",
    "spark": "g4",
    "gb10": "g4",
    "local": "local",
    "cpu": "local",
    "mps": "local",
    "mac": "local",
}


def resolve_gpu_profile(
    gpu_profile: Optional[str],
    detected: HardwareProfile,
    *,
    stream_carry: bool = True,
) -> tuple[GPUProfileSpec, bool]:
    """Resolve a `--gpu-profile` name (or `"auto"`) into `(GPUProfileSpec, is_explicit)`.

    When `"auto"` (or `None`), maps the live detected GPU cleanly so switching between
    T4 / L4 / A100 / H100 / G4 adapts automatically without editing configs; when an explicit
    name is given (e.g. `l4`, `g4`, `g4_256k`, `a100`, `h100`, `t4`), returns that exact preset.
    """
    raw = (gpu_profile or "auto").strip().lower().replace("-", "_").replace(" ", "_")
    if raw and raw != "auto":
        canon = GPU_PROFILE_ALIASES.get(raw)
        if canon is None:
            valid = ", ".join(["auto", *sorted(GPU_PROFILES.keys())])
            raise ValueError(f"Unknown --gpu-profile={gpu_profile!r}. Supported values: {valid}")
        return GPU_PROFILES[canon], True

    if detected.device_type != "cuda":
        base = GPU_PROFILES["local"]
        return (
            GPUProfileSpec(
                name=base.name,
                tier=detected.tier,
                micro_batch_bytes=detected.micro_batch_bytes,
                target_tokens_bytes_per_step=detected.target_tokens_bytes_per_step,
                bcg_ckpt_watermark_gb=0.0,
                bcg_cudagraphs=False,
                bcg_tbptt_replay=False,
                min_recommended_vram_gb=0.0,
            ),
            False,
        )

    vram = float(detected.vram_gb)
    dname = str(detected.device_name or "").lower()
    if vram >= 88.0:
        return GPU_PROFILES["g4"], False
    if vram >= 75.0:
        return (GPU_PROFILES["h100"] if "h100" in dname else GPU_PROFILES["a100_80g"]), False
    if vram >= 38.0:
        return GPU_PROFILES["a100_40g"], False
    if vram >= 30.0:
        return GPU_PROFILES["rtx_5090"], False
    if vram >= 20.0:
        if stream_carry:
            return GPU_PROFILES["l4"], False
        # Without A1 stream-carry, full 4096B doc batches need more activation headroom on 22-24GB cards.
        return (
            GPUProfileSpec(
                name="l4",
                tier="l4_or_4090",
                micro_batch_bytes=32_768,
                target_tokens_bytes_per_step=DEFAULT_PROD_STEP_BYTES,
                bcg_ckpt_watermark_gb=12.0,
                bcg_cudagraphs=True,
                bcg_tbptt_replay=False,
                min_recommended_vram_gb=20.0,
            ),
            False,
        )
    return GPU_PROFILES["t4"], False


def is_cuda_available() -> bool:
    return bool(torch.cuda.is_available())


def is_mps_available() -> bool:
    return bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())


def configure_mps_fallback(device: torch.device) -> None:
    """Enable CPU fallback for unsupported MPS ops when executing on Apple Silicon GPU."""
    if device.type == "mps":
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"


def _resolve_cuda_device(explicit_index: Optional[int] = None) -> torch.device:
    if explicit_index is not None:
        return torch.device("cuda", int(explicit_index))
    world_sz = int(os.environ.get("WORLD_SIZE", "1") or "1")
    if world_sz > 1 and "LOCAL_RANK" in os.environ:
        return torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    return torch.device("cuda")


def get_device(preferred: str = "auto", deterministic: bool = False) -> torch.device:
    """Resolve compute device safely across CUDA (incl. `cuda:N` / `LOCAL_RANK`), Apple MPS, and CPU.

    Args:
      preferred: `"auto"`, `"cuda"`, `"cuda:<idx>"`, `"mps"`, or `"cpu"`.
      deterministic: When True, never select MPS; use `"cuda"` if available (and requested/auto),
        otherwise force pure `"cpu"` to guarantee exact float32 reproducibility.
    """
    pref = preferred.strip().lower()
    cuda_idx: Optional[int] = None
    if pref.startswith("cuda:"):
        try:
            cuda_idx = int(pref.split(":", 1)[1])
        except ValueError as exc:
            raise ValueError(f"Unsupported CUDA device string: {preferred!r}") from exc
        pref_base = "cuda"
    else:
        pref_base = pref

    if pref_base not in ("auto", "cuda", "mps", "cpu"):
        raise ValueError(f"Unsupported device preference: {preferred!r}")

    if deterministic:
        if pref_base in ("auto", "cuda") and is_cuda_available():
            return _resolve_cuda_device(cuda_idx)
        return torch.device("cpu")

    if pref_base == "auto":
        if is_cuda_available():
            dev = _resolve_cuda_device(None)
        elif is_mps_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    elif pref_base == "cuda":
        if not is_cuda_available():
            raise RuntimeError("CUDA device explicitly requested, but torch.cuda.is_available() is False.")
        dev = _resolve_cuda_device(cuda_idx)
    elif pref_base == "mps":
        if not is_mps_available():
            raise RuntimeError("MPS device explicitly requested, but torch.backends.mps.is_available() is False.")
        dev = torch.device("mps")
    else:
        dev = torch.device("cpu")

    configure_mps_fallback(dev)
    return dev


def get_deterministic_test_device() -> torch.device:
    """Device for deterministic unit tests (`tests/test_sanity.py`): CUDA if present, else pure CPU."""
    return get_device(preferred="auto", deterministic=True)


def _cuda_supports_native_bf16(device: torch.device) -> bool:
    """Return True only for native CUDA BF16 hardware (SM >= 8.0, excluding Turing T4 software emulation)."""
    if device.type != "cuda" or not is_cuda_available():
        return False
    try:
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        major, _ = torch.cuda.get_device_capability(dev_idx)
        if major < 8:
            return False
    except Exception:
        pass
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())


def is_bf16_enabled(device: torch.device, enabled: bool = True) -> bool:
    """Only enable bfloat16 autocast on CUDA devices supporting native bf16; pure float32 on T4/MPS/CPU."""
    if not enabled:
        return False
    return _cuda_supports_native_bf16(device)


def resolve_amp_dtype(
    device: torch.device,
    *,
    bf16: bool = True,
    fp16_fallback: bool = False,
    amp_mode: str = "auto",
) -> Optional[torch.dtype]:
    """Resolve optimal AMP autocast dtype (`bfloat16`, `float16`, or `None` for FP32).

    - Non-CUDA devices (MPS / CPU): always returns `None` (pure FP32).
    - `amp_mode="auto"` on CUDA:
      - SM >= 8.0 (Ampere/Ada/Hopper/Blackwell): `torch.bfloat16` when `bf16=True`.
      - SM < 8.0 (Turing T4 / Volta V100): defaults to stable FP32 (`None`) since CarrierGraph runs inside
        `fp32_island`; pass `amp_mode="fp16"` or `fp16_fallback=True` to opt into FP16 + GradScaler.
    - Explicit overrides: `"bf16"`, `"fp16"`, or `"fp32"`/`"off"`/`"none"`.
    """
    if device.type != "cuda" or not is_cuda_available():
        return None
    mode = str(amp_mode or "auto").strip().lower()
    if mode in ("fp32", "off", "none", "false", "0"):
        return None
    if mode == "bf16":
        return torch.bfloat16 if _cuda_supports_native_bf16(device) else None
    if mode == "fp16":
        return torch.float16
    # "auto": native BF16 on SM >= 8.0, native FP16 fallback on Turing T4 / Volta V100
    if bf16 and _cuda_supports_native_bf16(device):
        return torch.bfloat16
    if fp16_fallback:
        return torch.float16
    return None


def amp_autocast(
    device: torch.device,
    dtype: Optional[torch.dtype] = torch.bfloat16,
    enabled: bool = True,
) -> ContextManager[Any]:
    """Cross-platform AMP autocast context manager.

    Strictly activates `torch.amp.autocast('cuda', ...)` only when `device.type == 'cuda'`.
    When `enabled=False` or `dtype is None` on CUDA, explicitly returns
    `torch.amp.autocast(device_type='cuda', enabled=False)` so nested float32 precision islands
    genuinely override an outer autocast block and `dtype=None` never silently falls back to unscaled FP16.
    Safely falls back to `contextlib.nullcontext()` (pure float32) on MPS and CPU.
    """
    if device.type != "cuda" or not is_cuda_available():
        return contextlib.nullcontext()
    if not enabled or dtype is None:
        return torch.amp.autocast(device_type="cuda", enabled=False)
    if dtype == torch.bfloat16 and not _cuda_supports_native_bf16(device):
        return contextlib.nullcontext()
    return torch.amp.autocast(device_type="cuda", dtype=dtype, enabled=True)


def fp32_island(device: torch.device) -> ContextManager[Any]:
    """Explicit float32 precision island context manager overriding outer CUDA (or CPU test) bfloat16 autocast."""
    if device.type == "cpu":
        return torch.amp.autocast(device_type="cpu", enabled=False)
    return amp_autocast(device, enabled=False)


def configure_cuda_tf32(device: torch.device, allow: bool = True) -> None:
    """Safely configure CUDA TF32 matmul/cuDNN flags without touching CUDA APIs on non-CUDA hosts."""
    if device.type == "cuda" and is_cuda_available():
        torch.backends.cuda.matmul.allow_tf32 = bool(allow)
        torch.backends.cudnn.allow_tf32 = bool(allow)


def reset_peak_memory_stats(device: torch.device) -> None:
    """Reset peak device memory tracking statistics safely across CUDA, MPS, and CPU."""
    if device.type == "cuda" and is_cuda_available():
        torch.cuda.reset_peak_memory_stats(device)


def get_allocated_memory_gb(device: torch.device) -> float:
    """Return currently allocated accelerator memory in GB (zero-sync host atomic read on CUDA)."""
    if device.type == "cuda" and is_cuda_available():
        return float(torch.cuda.memory_allocated(device)) / float(1024**3)
    return 0.0


def get_reserved_memory_gb(device: torch.device) -> float:
    """Return currently reserved accelerator memory in GB (includes PyTorch caching allocator pools)."""
    if device.type == "cuda" and is_cuda_available():
        return float(torch.cuda.memory_reserved(device)) / float(1024**3)
    return 0.0


def get_vram_free_and_total_gb(device: torch.device) -> tuple[float, float]:
    """Return live `(free_gb, total_gb)` from CUDA driver (accounts for CUDAGraph private pools & context)."""
    if device.type == "cuda" and is_cuda_available():
        try:
            free_b, total_b = torch.cuda.mem_get_info(device)
            return float(free_b) / float(1024**3), float(total_b) / float(1024**3)
        except Exception:
            return 0.0, 0.0
    return 0.0, 0.0


def is_vram_headroom_low(
    device: torch.device,
    min_free_gb: float = 3.5,
    min_free_frac: float = 0.15,
) -> bool:
    """Return True when live CUDA free VRAM falls below `max(min_free_gb, min_free_frac * total_gb)`.

    Guards activation checkpointing and CUDAGraph capture against OOM from memory invisible to
    `torch.cuda.memory_allocated` (such as multi-GiB CUDA Graph private pools and cuBLAS workspaces).
    """
    if device.type != "cuda" or not is_cuda_available():
        return False
    free_gb, total_gb = get_vram_free_and_total_gb(device)
    if total_gb <= 0.0:
        return False
    floor_gb = min(0.45 * total_gb, max(float(min_free_gb), float(min_free_frac) * total_gb))
    return free_gb < floor_gb


def pin_batch_if_cuda(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Pin CPU batch tensors into page-locked host memory when targeting a live CUDA device."""
    if device.type != "cuda" or not is_cuda_available():
        return batch
    pinned: dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor) and v.device.type == "cpu" and not v.is_pinned():
            try:
                pinned[k] = v.pin_memory()
            except Exception:
                pinned[k] = v
        else:
            pinned[k] = v
    return pinned


def to_device_async(tensor: Optional[torch.Tensor], device: torch.device) -> Optional[torch.Tensor]:
    """Move tensor to target device using non-blocking DMA when source is pinned CPU -> CUDA."""
    if tensor is None:
        return None
    if device.type == "cuda" and tensor.device.type == "cpu":
        return tensor.to(device, non_blocking=bool(tensor.is_pinned()))
    return tensor.to(device)


def get_peak_memory_gb(device: torch.device) -> float:
    """Return peak allocated accelerator memory in GB (or host process RSS GB on CPU/MPS fallback)."""
    if device.type == "cuda" and is_cuda_available():
        return float(torch.cuda.max_memory_allocated(device)) / float(1024**3)
    if device.type == "mps" and is_mps_available():
        if hasattr(torch, "mps") and hasattr(torch.mps, "driver_allocated_memory"):
            try:
                val = float(torch.mps.driver_allocated_memory()) / float(1024**3)
                if val > 0.0:
                    return val
            except Exception:
                pass
        if hasattr(torch, "mps") and hasattr(torch.mps, "current_allocated_memory"):
            try:
                val = float(torch.mps.current_allocated_memory()) / float(1024**3)
                if val > 0.0:
                    return val
            except Exception:
                pass
    try:
        import resource

        rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # macOS ru_maxrss is in bytes; Linux ru_maxrss is in KiB.
        if platform.system() == "Darwin":
            return rss / float(1024**3)
        return rss / float(1024**2)
    except Exception:
        return 0.0


def synchronize(device: torch.device) -> None:
    """Synchronize asynchronous device kernels safely across CUDA, MPS, and CPU."""
    if device.type == "cuda" and is_cuda_available():
        torch.cuda.synchronize(device)
    elif device.type == "mps" and is_mps_available():
        if hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
            torch.mps.synchronize()


def empty_cache(device: torch.device) -> None:
    """Release unused accelerator allocator cache safely across CUDA, MPS, and CPU (Iron Law #1)."""
    if device.type == "cuda" and is_cuda_available():
        torch.cuda.empty_cache()
    elif device.type == "mps" and is_mps_available():
        if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()


def select_hardware_tier(
    device_type: str,
    vram_gb: float,
    device_name: str = "",
    target_tokens_bytes_per_step: Optional[int] = None,
    bf16_supported: Optional[bool] = None,
) -> HardwareProfile:
    """Pure hardware tier classifier implementing the 4-tier auto-sharding contract.

    Separating classification from live CUDA queries keeps all 4 hardware tiers
    (H100/A100-80G, A100-40G, L4/4090, Apple MPS/CPU) 100% unit-testable on M3 Pro.
    """
    dtype_key = device_type.strip().lower()
    if dtype_key == "cuda":
        tier_default_target = DEFAULT_PROD_STEP_BYTES
        if vram_gb >= 88.0:
            tier = "blackwell_or_h200_96g"
            base_micro = DEFAULT_BLACKWELL_96G_STEP_BYTES
            base_accum = 1
            tier_default_target = DEFAULT_BLACKWELL_96G_STEP_BYTES
        elif vram_gb >= 75.0:
            tier = "h100_or_a100_80g"
            base_micro = 131_072
            base_accum = 1
        elif vram_gb >= 38.0:
            tier = "a100_40g"
            base_micro = 65_536
            base_accum = 2
        elif vram_gb >= 30.0:
            # RTX 5090 (32GB Blackwell sm_120): 64KB x 2 gives V=16 docs @ 4096B (0% bucket padding waste!)
            tier = "rtx_5090_32g"
            base_micro = 65_536
            base_accum = 2
        elif vram_gb >= 20.0:
            tier = "l4_or_4090"
            base_micro = 32_768
            base_accum = 4
        else:
            tier = "cuda_compact"
            base_micro = 16_384
            base_accum = 8

        target = tier_default_target if target_tokens_bytes_per_step is None else int(target_tokens_bytes_per_step)
        if target <= 0:
            raise ValueError(f"target_tokens_bytes_per_step must be > 0, got {target}")

        if target == tier_default_target:
            micro = base_micro
            accum = base_accum
        else:
            micro = min(base_micro, target)
            accum = max(1, math.ceil(target / micro))

        use_bf16 = True if bf16_supported is None else bool(bf16_supported)
        return HardwareProfile(
            device_type="cuda",
            device_name=device_name or "NVIDIA CUDA GPU",
            vram_gb=round(float(vram_gb), 2),
            tier=tier,
            micro_batch_bytes=micro,
            grad_accum_steps=accum,
            target_tokens_bytes_per_step=target,
            use_bf16=use_bf16,
        )

    # Local Apple MPS or CPU debug tier
    target = DEFAULT_LOCAL_STEP_BYTES if target_tokens_bytes_per_step is None else int(target_tokens_bytes_per_step)
    if target <= 0:
        raise ValueError(f"target_tokens_bytes_per_step must be > 0, got {target}")

    micro = min(target, DEFAULT_LOCAL_STEP_BYTES)
    accum = max(1, math.ceil(target / micro))
    tier = "apple_mps" if dtype_key == "mps" else "cpu_local"
    default_name = (
        f"Apple Silicon MPS ({platform.machine()})"
        if dtype_key == "mps"
        else f"CPU ({platform.processor() or platform.machine()})"
    )
    return HardwareProfile(
        device_type=dtype_key,
        device_name=device_name or default_name,
        vram_gb=round(float(vram_gb), 2),
        tier=tier,
        micro_batch_bytes=micro,
        grad_accum_steps=accum,
        target_tokens_bytes_per_step=target,
        use_bf16=False,
    )


def detect_hardware_profile(
    preferred: str = "auto",
    deterministic: bool = False,
    target_tokens_bytes_per_step: Optional[int] = None,
) -> HardwareProfile:
    """Inspect active hardware and return the matched `HardwareProfile`."""
    device = get_device(preferred=preferred, deterministic=deterministic)
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        vram_gb = float(props.total_memory) / float(1024**3)
        name = str(props.name)
        # Unified-memory Grace Blackwell (e.g. DGX Spark GB10) fallback if driver reports 0 VRAM
        if vram_gb < 1.0 and hasattr(os, "sysconf"):
            try:
                vram_gb = float(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / float(1024**3)
            except Exception:
                pass
        bf16_ok = _cuda_supports_native_bf16(device)
        prof = select_hardware_tier(
            device_type="cuda",
            vram_gb=vram_gb,
            device_name=name,
            target_tokens_bytes_per_step=target_tokens_bytes_per_step,
            bf16_supported=bf16_ok,
        )
        if device.index is not None:
            return HardwareProfile(
                device_type=prof.device_type,
                device_name=prof.device_name,
                vram_gb=prof.vram_gb,
                tier=prof.tier,
                micro_batch_bytes=prof.micro_batch_bytes,
                grad_accum_steps=prof.grad_accum_steps,
                target_tokens_bytes_per_step=prof.target_tokens_bytes_per_step,
                use_bf16=prof.use_bf16,
                device_index=int(device.index),
            )
        return prof
    return select_hardware_tier(
        device_type=device.type,
        vram_gb=0.0,
        target_tokens_bytes_per_step=target_tokens_bytes_per_step,
        bf16_supported=False,
    )


def resolve_micro_batch_plan(
    profile: HardwareProfile,
    seq_len: int,
    target_tokens_bytes_per_step: Optional[int] = None,
    micro_batch_bytes_override: Optional[int] = None,
) -> tuple[int, int, int]:
    """Convert byte-budget contract into `(micro_batch_size, grad_accum_steps, actual_bytes_per_step)`.

    Ensures `micro_batch_size >= 1` and `grad_accum_steps >= 1` for arbitrary sequence lengths.
    """
    if seq_len <= 0:
        raise ValueError(f"seq_len must be > 0, got {seq_len}")
    target = (
        profile.target_tokens_bytes_per_step
        if target_tokens_bytes_per_step is None
        else int(target_tokens_bytes_per_step)
    )
    micro_bytes_cap = (
        profile.micro_batch_bytes
        if micro_batch_bytes_override is None
        else int(micro_batch_bytes_override)
    )
    micro_bytes_cap = max(seq_len, min(micro_bytes_cap, max(target, seq_len)))
    micro_batch_size = max(1, micro_bytes_cap // seq_len)
    bytes_per_micro = micro_batch_size * seq_len
    grad_accum_steps = max(1, math.ceil(target / bytes_per_micro))
    actual_bytes = bytes_per_micro * grad_accum_steps
    return micro_batch_size, grad_accum_steps, actual_bytes


def capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, CPU Torch, and optional CUDA/MPS RNG states cleanly.

    Under multi-process `torchrun` (`WORLD_SIZE > 1`), strictly captures ONLY the active
    `LOCAL_RANK` CUDA device so Rank 0 never initializes extraneous CUDA driver contexts
    on peer GPUs (saving ~0.5-1.5 GB VRAM per peer GPU).
    """
    state: dict[str, Any] = {
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_cpu_rng_state": torch.random.get_rng_state().clone(),
        "cuda_rng_state_all": None,
        "mps_rng_state": None,
    }
    if is_cuda_available():
        world_sz = int(os.environ.get("WORLD_SIZE", "1") or "1")
        if world_sz > 1 and "LOCAL_RANK" in os.environ:
            local_rk = int(os.environ["LOCAL_RANK"])
            state["cuda_rng_state_all"] = [torch.cuda.get_rng_state(local_rk).clone()]
        else:
            cur_dev = torch.cuda.current_device()
            state["cuda_rng_state_all"] = [torch.cuda.get_rng_state(cur_dev).clone()]
    if is_mps_available() and hasattr(torch, "mps") and hasattr(torch.mps, "get_rng_state"):
        try:
            state["mps_rng_state"] = torch.mps.get_rng_state().clone()
        except Exception:
            state["mps_rng_state"] = None
    return state


def restore_rng_state(rng_state: Optional[dict[str, Any]]) -> None:
    """Restore RNG states across heterogeneous hardware (Mac <-> Colab <-> Multi-GPU) without errors."""
    if not rng_state:
        return

    py_state = rng_state.get("python_rng_state")
    if py_state is not None:
        random.setstate(py_state)

    np_state = rng_state.get("numpy_rng_state")
    if np_state is not None:
        np.random.set_state(np_state)

    cpu_state = rng_state.get("torch_cpu_rng_state")
    if cpu_state is not None:
        if isinstance(cpu_state, torch.Tensor):
            torch.random.set_rng_state(cpu_state.to(device="cpu", dtype=torch.uint8))

    cuda_states = rng_state.get("cuda_rng_state_all")
    if cuda_states is not None and is_cuda_available():
        try:
            normalized = [s.to(device="cpu", dtype=torch.uint8) for s in cuda_states]
            world_sz = int(os.environ.get("WORLD_SIZE", "1") or "1")
            if world_sz > 1 and "LOCAL_RANK" in os.environ and len(normalized) > 0:
                local_rk = int(os.environ["LOCAL_RANK"])
                src_idx = local_rk if local_rk < len(normalized) else 0
                torch.cuda.set_rng_state(normalized[src_idx], device=local_rk)
            else:
                if len(normalized) > 0:
                    cur_dev = torch.cuda.current_device()
                    torch.cuda.set_rng_state(normalized[0], device=cur_dev)
        except Exception:
            pass

    mps_state = rng_state.get("mps_rng_state")
    if mps_state is not None and is_mps_available():
        if hasattr(torch, "mps") and hasattr(torch.mps, "set_rng_state"):
            try:
                if isinstance(mps_state, torch.Tensor):
                    torch.mps.set_rng_state(mps_state.to(device="cpu", dtype=torch.uint8))
            except Exception:
                pass


def seed_everything(seed: int, device: Optional[torch.device] = None) -> random.Random:
    """Seed Python, NumPy, CPU Torch, and CUDA/MPS accelerators safely across platforms."""
    s = int(seed) & 0x7FFFFFFF
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if (device is None or device.type == "cuda") and is_cuda_available():
        torch.cuda.manual_seed_all(s)
    if (device is None or device.type == "mps") and is_mps_available():
        if hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
            try:
                torch.mps.manual_seed(s)
            except Exception:
                pass
    return random.Random(s)


def _record_stream_recursive(obj: Any, stream: Any) -> None:
    """Register `stream` on every CUDA tensor inside `obj` (tensor, dataclass, dict, sequence)."""
    if isinstance(obj, torch.Tensor):
        if obj.is_cuda:
            obj.record_stream(stream)
    elif isinstance(obj, dict):
        for v in obj.values():
            _record_stream_recursive(v, stream)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _record_stream_recursive(v, stream)
    elif hasattr(obj, "__dataclass_fields__"):
        for fname in obj.__dataclass_fields__:
            _record_stream_recursive(getattr(obj, fname), stream)


class AsyncBatchPrefetcher:
    """Overlaps CPU batch fetch + pinned H2D copy with GPU compute via a dedicated CUDA stream.

    On CPU / MPS (or when `enabled=False`), executes as a zero-overhead synchronous passthrough.
    Keeps pinned host tensors alive (`_inflight_cpu`) until `self._stream` completes H2D DMA so
    `CachingHostAllocator` never recycles pinned memory mid-transfer.
    All CUDA stream ownership stays strictly inside `utils/device.py` (Iron Law #1).
    """

    def __init__(self, device: torch.device, *, enabled: bool = True) -> None:
        self.device = device
        self.enabled = bool(enabled and device.type == "cuda" and is_cuda_available())
        self._stream = torch.cuda.Stream(device=device) if self.enabled else None
        self._pending: Any = None
        self._pending_cpu: Any = None
        self._inflight_cpu: Any = None

    def _move_to_device(self, batch: Any) -> Any:
        if hasattr(batch, "to") and callable(batch.to):
            try:
                return batch.to(device=self.device, non_blocking=self.enabled)
            except TypeError:
                return batch.to(self.device)
        return batch

    def prefetch(self, fetch_cpu_fn: Any) -> None:
        """Queue one CPU batch fetch + async H2D transfer on the dedicated copy stream."""
        if not self.enabled or self._stream is None or self._pending is not None:
            return
        if self._inflight_cpu is not None:
            # Ensure previous step's H2D DMA on `_stream` has physically completed before freeing host pinned pages
            self._stream.synchronize()
            self._inflight_cpu = None
        cpu_batch = fetch_cpu_fn()
        with torch.cuda.stream(self._stream):
            self._pending = self._move_to_device(cpu_batch)
        self._pending_cpu = cpu_batch

    def pop_or_fetch(self, fetch_cpu_fn: Any) -> Any:
        """Return the prefetched GPU batch (synchronizing compute stream onto copy stream), or fetch now."""
        if self.enabled and self._stream is not None and self._pending is not None:
            cur_stream = torch.cuda.current_stream(self.device)
            cur_stream.wait_stream(self._stream)
            batch = self._pending
            self._pending = None
            # Keep `cpu_batch` pinned pages alive until `_stream` is synchronized on next prefetch/reset
            self._inflight_cpu = self._pending_cpu
            self._pending_cpu = None
            _record_stream_recursive(batch, cur_stream)
            return batch
        return self._move_to_device(fetch_cpu_fn())

    def reset(self) -> None:
        """Drop any queued prefetched batch safely (e.g., across stage grid-shape transitions)."""
        if self.enabled and self._stream is not None and (self._pending_cpu is not None or self._inflight_cpu is not None):
            self._stream.synchronize()
        self._pending = None
        self._pending_cpu = None
        self._inflight_cpu = None


def describe_hardware_profile(profile: HardwareProfile) -> str:
    """Human-readable one-line hardware summary for Colab Cell 1 and training logs."""
    vram_str = f"{profile.vram_gb:.1f} GB VRAM" if profile.device_type == "cuda" else "Unified/Host RAM"
    amp_str = "bfloat16 autocast" if profile.use_bf16 else "float32"
    return (
        f"[Hardware] device={profile.device_type} ({profile.device_name}, {vram_str}) | "
        f"tier={profile.tier} | micro_batch_bytes={profile.micro_batch_bytes} | "
        f"grad_accum_steps={profile.grad_accum_steps} | "
        f"target_step_bytes={profile.target_tokens_bytes_per_step} | precision={amp_str}"
    )
