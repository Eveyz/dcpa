"""Triton Fused & In-Place GPU Kernels (Kernels 1-5) with Dual-Backend Safe Fallbacks.

All Triton imports, `@triton.jit` kernels, `@triton.autotune` configs, and CUDA dispatch
guards are intentionally isolated in this module so that:
  1. Core model modules (`model_flat.py`, `graph_carrier.py`, `cortical_moe.py`, `copy_ring.py`,
     `sgsc.py`, `pmd.py`, `hippocampus_flat.py`) stay 100% free of direct `torch.cuda` / `triton`
     references and satisfy all static AST red-line tests.
  2. On macOS (CPU / MPS, without Triton) or whenever autograd gradients are active
     (`torch.is_grad_enabled()`) or `torch.compile` is tracing (`torch.compiler.is_compiling()`),
     every public wrapper seamlessly falls back to bit-equivalent pure PyTorch implementations.
  3. On CUDA with Triton installed during inference (`torch.inference_mode()` / `torch.no_grad()`),
     all 5 fused kernel families activate automatically with explicit stride support, boundary
     masks for non-power-of-2 shapes (`d_s=192`, `D=768`, `d_k=24`, `K=10`), `tl.float32`
     accumulation, and autotuner `restore_value` protection on every in-place kernel.

Kernel Suite:
  - Kernel 1: `fused_rmsnorm`, `fused_rmsnorm_inplace`, `fused_add_rmsnorm`,
              `fused_residual_rmsnorm_inplace`
  - Kernel 2: `fused_concept_rope_2d`, `fused_holographic_rope`, `fused_gather_holographic_rope`
  - Kernel 3: `fused_swiglu_inplace_left`, `fused_masked_swiglu`,
              `fused_moe_unpermute_residual`
  - Kernel 4: `fused_window_graph_attn` (L1 + L4/L6), `fused_copy_ring_attn` (CopyRing)
  - Kernel 5: `fused_carrier_state_update` (ContractiveGraphCarrier slots/edges/occ/pin)
"""

from __future__ import annotations

import contextlib
import inspect
import math
import os
from typing import Iterator, Optional

import torch
import torch.nn.functional as F

from dcpa.ops.fp32 import fp32_island

try:
    import triton
    import triton.language as tl

    HAS_TRITON: bool = True
except ImportError:  # pragma: no cover - expected on macOS local dev without NVIDIA GPU
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


def _env_triton_fused_default() -> bool:
    val = os.environ.get("DCPA_TRITON_FUSED", "1").strip().lower()
    return val not in ("0", "false", "no", "off")


# Runtime toggle allowing cloud benchmark scripts or DCPA_TRITON_FUSED=0 to disable Triton dispatch
_TRITON_FUSED_ENABLED: bool = _env_triton_fused_default()
_TRITON_FUSED_EXPLICIT: bool = False


def is_triton_fused_enabled() -> bool:
    """Return True if Triton is installed and runtime fused kernel dispatch is enabled."""
    if not HAS_TRITON:
        return False
    if _TRITON_FUSED_EXPLICIT:
        return bool(_TRITON_FUSED_ENABLED)
    return bool(_TRITON_FUSED_ENABLED and _env_triton_fused_default())


def set_triton_fused_enabled(enabled: bool) -> None:
    """Globally enable or disable Triton fused kernel dispatch (useful for benchmarking/debugging)."""
    global _TRITON_FUSED_ENABLED, _TRITON_FUSED_EXPLICIT
    _TRITON_FUSED_ENABLED = bool(enabled)
    _TRITON_FUSED_EXPLICIT = True


@contextlib.contextmanager
def triton_fused_override(enabled: bool) -> Iterator[None]:
    """Context manager to temporarily enable or disable Triton fused kernel dispatch."""
    global _TRITON_FUSED_ENABLED, _TRITON_FUSED_EXPLICIT
    prev_en = _TRITON_FUSED_ENABLED
    prev_ex = _TRITON_FUSED_EXPLICIT
    _TRITON_FUSED_ENABLED = bool(enabled)
    _TRITON_FUSED_EXPLICIT = True
    try:
        yield
    finally:
        _TRITON_FUSED_ENABLED = prev_en
        _TRITON_FUSED_EXPLICIT = prev_ex


def _can_use_triton_inference(t: torch.Tensor) -> bool:
    """Return True iff Triton fused inference kernel may safely execute for `t`."""
    return (
        is_triton_fused_enabled()
        and t.is_cuda
        and (not torch.is_grad_enabled())
        and (not torch.compiler.is_compiling())
    )


def _can_mutate_inplace(t: torch.Tensor) -> bool:
    """Return True iff mutating `t` in-place cannot corrupt autograd or inference_mode invariants."""
    return (
        (not torch.is_grad_enabled())
        and (not torch.compiler.is_compiling())
        and (not t.requires_grad)
        and ((not t.is_inference()) or torch.is_inference_mode_enabled())
    )


def _has_unique_element_storage(t: torch.Tensor) -> bool:
    """Return True iff `t` has positive non-overlapping strides (zero internal broadcast/aliasing)."""
    if t.numel() <= 1:
        return True
    if t.is_contiguous():
        return True
    dims: list[tuple[int, int]] = []
    for sz, st in zip(t.shape, t.stride()):
        if sz > 1:
            if st <= 0:
                return False
            dims.append((int(sz), int(st)))
    dims.sort(key=lambda item: item[1])
    for i in range(len(dims) - 1):
        sz_i, st_i = dims[i]
        _, st_next = dims[i + 1]
        if st_next < sz_i * st_i:
            return False
    return True


def _tensors_share_storage(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return True iff `a` and `b` alias the same underlying storage buffer."""
    if a.numel() == 0 or b.numel() == 0 or a.device != b.device:
        return False
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


def _as_u8_mask(t: torch.Tensor) -> torch.Tensor:
    """Return a byte-addressed `uint8` tensor/view (avoiding Triton `*i1` bool pointer codegen bugs)."""
    if t.dtype == torch.bool:
        return t.view(torch.uint8)
    if t.dtype == torch.uint8:
        return t
    return (t != 0).view(torch.uint8)


def _is_safe_inplace_2d_or_contig(t: torch.Tensor) -> bool:
    """Ensure rows of `t` do not alias or broadcast (race-free row-parallel in-place writes)."""
    if not _can_mutate_inplace(t):
        return False
    if t.is_contiguous():
        return True
    if t.ndim == 2 and t.stride(1) == 1 and t.stride(0) >= t.shape[1]:
        return True
    return False


def _next_pow2_min(n: int, min_val: int = 16) -> int:
    val = max(int(min_val), 1)
    while val < n:
        val <<= 1
    return val


_CUDA_NATIVE_BF16_CACHE: dict[int, bool] = {}


def _use_ieee_dot_for_tensor(t: torch.Tensor) -> bool:
    """Use FP32 IEEE `tl.dot` for FP32 inputs and for BF16 on pre-Ampere GPUs (e.g. T4 SM75),
    where hardware BF16 Tensor Core MMA instructions do not exist."""
    if t.dtype == torch.float32:
        return True
    if t.dtype == torch.bfloat16 and t.is_cuda:
        dev_idx = int(t.device.index or 0)
        has_native_bf16 = _CUDA_NATIVE_BF16_CACHE.get(dev_idx)
        if has_native_bf16 is None:
            major, _ = torch.cuda.get_device_capability(t.device)
            has_native_bf16 = major >= 8
            _CUDA_NATIVE_BF16_CACHE[dev_idx] = has_native_bf16
        return not has_native_bf16
    return False


# ===========================================================================
# Triton JIT Kernels (defined strictly when Triton is importable)
# ===========================================================================

if HAS_TRITON:
    # Detect whether installed Triton supports `input_precision="ieee"` (Triton >= 3.0)
    # vs legacy `allow_tf32=False` (Triton 2.x) for exact IEEE-754 FP32 `tl.dot`.
    def _detect_triton_input_precision() -> bool:
        try:
            dot_fn = getattr(tl.dot, "fn", tl.dot)
            return "input_precision" in inspect.signature(dot_fn).parameters
        except Exception:
            return False

    _TRITON_HAS_INPUT_PRECISION: bool = _detect_triton_input_precision()

    if _TRITON_HAS_INPUT_PRECISION:

        @triton.jit
        def _tl_dot_safe(a, b, USE_IEEE_DOT: tl.constexpr):
            if USE_IEEE_DOT:
                return tl.dot(a.to(tl.float32), b.to(tl.float32), input_precision="ieee")
            else:
                return tl.dot(a, b)

    else:

        @triton.jit
        def _tl_dot_safe(a, b, USE_IEEE_DOT: tl.constexpr):
            if USE_IEEE_DOT:
                return tl.dot(a.to(tl.float32), b.to(tl.float32), allow_tf32=False)
            else:
                return tl.dot(a, b)

    @triton.jit
    def _tl_silu_f32(x):
        """Overflow-safe float32 SiLU: `x * sigmoid(x)` for all finite float32."""
        pos = x >= 0.0
        exp_neg = tl.exp(tl.where(pos, -x, 0.0))
        exp_pos = tl.exp(tl.where(pos, 0.0, x))
        return tl.where(pos, x / (1.0 + exp_neg), (x * exp_pos) / (1.0 + exp_pos))

    # -----------------------------------------------------------------------
    # Kernel 1: RMSNorm (Out-of-Place, In-Place, Add+RMSNorm, Residual+RMSNorm In-Place)
    # -----------------------------------------------------------------------

    _RMS_CONFIGS = [
        triton.Config({}, num_warps=2, num_stages=1),
        triton.Config({}, num_warps=4, num_stages=1),
        triton.Config({}, num_warps=8, num_stages=1),
        triton.Config({}, num_warps=4, num_stages=2),
    ]

    @triton.autotune(configs=_RMS_CONFIGS, key=["N"])
    @triton.jit
    def _rmsnorm_oop_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        stride_x_row,
        stride_y_row,
        N,
        inv_N,
        eps,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N

        x = tl.load(x_ptr + row * stride_x_row + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) * inv_N
        rstd = 1.0 / tl.sqrt(mean_sq + eps)
        y = x * rstd * w
        tl.store(y_ptr + row * stride_y_row + offs, y.to(y_ptr.dtype.element_ty), mask=mask)

    @triton.autotune(configs=_RMS_CONFIGS, key=["N"], restore_value=["x_ptr"])
    @triton.jit
    def _rmsnorm_inplace_kernel(
        x_ptr,
        w_ptr,
        stride_x_row,
        N,
        inv_N,
        eps,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N

        row_ptr = x_ptr + row * stride_x_row + offs
        x = tl.load(row_ptr, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) * inv_N
        rstd = 1.0 / tl.sqrt(mean_sq + eps)
        y = x * rstd * w
        tl.store(row_ptr, y.to(x_ptr.dtype.element_ty), mask=mask)

    @triton.autotune(configs=_RMS_CONFIGS, key=["N"])
    @triton.jit
    def _add_rmsnorm_oop_kernel(
        a_ptr,
        b_ptr,
        w_ptr,
        y_ptr,
        stride_a_row,
        stride_b_row,
        stride_y_row,
        N,
        inv_N,
        eps,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N

        a = tl.load(a_ptr + row * stride_a_row + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + row * stride_b_row + offs, mask=mask, other=0.0).to(tl.float32)
        # Match PyTorch `a + b` rounding in output dtype before float32 RMSNorm
        s = (a + b).to(y_ptr.dtype.element_ty).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(s * s, axis=0) * inv_N
        rstd = 1.0 / tl.sqrt(mean_sq + eps)
        y = s * rstd * w
        tl.store(y_ptr + row * stride_y_row + offs, y.to(y_ptr.dtype.element_ty), mask=mask)

    @triton.autotune(configs=_RMS_CONFIGS, key=["N"], restore_value=["dst_ptr"])
    @triton.jit
    def _residual_rmsnorm_inplace_kernel(
        src_ptr,
        dst_ptr,
        w_ptr,
        y_ptr,
        stride_src_row,
        stride_dst_row,
        stride_y_row,
        N,
        inv_N,
        eps,
        BLOCK_N: tl.constexpr,
    ):
        """Fuses `dst = src + dst` (in-place into `dst_ptr`) and `y = RMSNorm(dst, w, eps)`."""
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N

        a = tl.load(src_ptr + row * stride_src_row + offs, mask=mask, other=0.0).to(tl.float32)
        dst_row_ptr = dst_ptr + row * stride_dst_row + offs
        b = tl.load(dst_row_ptr, mask=mask, other=0.0).to(tl.float32)
        s_cast = (a + b).to(dst_ptr.dtype.element_ty)
        tl.store(dst_row_ptr, s_cast, mask=mask)

        s = s_cast.to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(s * s, axis=0) * inv_N
        rstd = 1.0 / tl.sqrt(mean_sq + eps)
        y = s * rstd * w
        tl.store(y_ptr + row * stride_y_row + offs, y.to(y_ptr.dtype.element_ty), mask=mask)

    # -----------------------------------------------------------------------
    # Kernel 2: 2D Concept-RoPE (In-Place / Out-of-Place) & Holographic RoPE (+ Gather)
    # -----------------------------------------------------------------------

    _ROPE_CONFIGS = [
        triton.Config({}, num_warps=1, num_stages=1),
        triton.Config({}, num_warps=2, num_stages=1),
        triton.Config({}, num_warps=4, num_stages=1),
    ]

    @triton.autotune(configs=_ROPE_CONFIGS, key=["H", "HALF"])
    @triton.jit
    def _concept_rope_2d_oop_kernel(
        x_ptr,
        pos_ptr,
        dep_ptr,
        out_ptr,
        stride_x_p,
        stride_x_s,
        stride_x_h,
        stride_pos_p,
        stride_pos_s,
        stride_dep_p,
        stride_dep_s,
        stride_out_p,
        stride_out_s,
        stride_out_h,
        S,
        H,
        HALF: tl.constexpr,
        POS_PAIRS: tl.constexpr,
        POS_LOG_SCALE,
        SCOPE_STEP,
        INVERSE: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
    ):
        pid = tl.program_id(0)
        p = (pid // S).to(tl.int64)
        s = (pid % S).to(tl.int64)

        c_pos = tl.load(pos_ptr + p * stride_pos_p + s * stride_pos_s).to(tl.float32)
        s_dep = tl.load(dep_ptr + p * stride_dep_p + s * stride_dep_s).to(tl.float32)
        if INVERSE:
            c_pos = -c_pos
            s_dep = -s_dep

        offs_pair = tl.arange(0, BLOCK_HALF)
        mask_pair = offs_pair < HALF
        is_pos = offs_pair < POS_PAIRS
        idx_f = offs_pair.to(tl.float32)
        pos_freq = tl.exp(POS_LOG_SCALE * idx_f)
        scope_freq = SCOPE_STEP * ((offs_pair - POS_PAIRS).to(tl.float32) + 1.0)
        angle = tl.where(is_pos, c_pos * pos_freq, s_dep * scope_freq)
        cos_a = tl.cos(angle)[None, :]
        sin_a = tl.sin(angle)[None, :]

        base_x = x_ptr + p * stride_x_p + s * stride_x_s
        base_o = out_ptr + p * stride_out_p + s * stride_out_s
        even_offs = (2 * offs_pair)[None, :]
        odd_offs = (2 * offs_pair + 1)[None, :]

        for h0 in range(0, H, BLOCK_H):
            offs_h = h0 + tl.arange(0, BLOCK_H)
            mask_2d = (offs_h[:, None] < H) & mask_pair[None, :]
            x_row = base_x + offs_h[:, None].to(tl.int64) * stride_x_h
            o_row = base_o + offs_h[:, None].to(tl.int64) * stride_out_h

            x_even = tl.load(x_row + even_offs, mask=mask_2d, other=0.0).to(tl.float32)
            x_odd = tl.load(x_row + odd_offs, mask=mask_2d, other=0.0).to(tl.float32)

            y_even = x_even * cos_a - x_odd * sin_a
            y_odd = x_even * sin_a + x_odd * cos_a

            tl.store(o_row + even_offs, y_even.to(out_ptr.dtype.element_ty), mask=mask_2d)
            tl.store(o_row + odd_offs, y_odd.to(out_ptr.dtype.element_ty), mask=mask_2d)

    @triton.autotune(configs=_ROPE_CONFIGS, key=["H", "HALF"], restore_value=["x_ptr"])
    @triton.jit
    def _concept_rope_2d_inplace_kernel(
        x_ptr,
        pos_ptr,
        dep_ptr,
        stride_x_p,
        stride_x_s,
        stride_x_h,
        stride_pos_p,
        stride_pos_s,
        stride_dep_p,
        stride_dep_s,
        S,
        H,
        HALF: tl.constexpr,
        POS_PAIRS: tl.constexpr,
        POS_LOG_SCALE,
        SCOPE_STEP,
        INVERSE: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
    ):
        pid = tl.program_id(0)
        p = (pid // S).to(tl.int64)
        s = (pid % S).to(tl.int64)

        c_pos = tl.load(pos_ptr + p * stride_pos_p + s * stride_pos_s).to(tl.float32)
        s_dep = tl.load(dep_ptr + p * stride_dep_p + s * stride_dep_s).to(tl.float32)
        if INVERSE:
            c_pos = -c_pos
            s_dep = -s_dep

        offs_pair = tl.arange(0, BLOCK_HALF)
        mask_pair = offs_pair < HALF
        is_pos = offs_pair < POS_PAIRS
        idx_f = offs_pair.to(tl.float32)
        pos_freq = tl.exp(POS_LOG_SCALE * idx_f)
        scope_freq = SCOPE_STEP * ((offs_pair - POS_PAIRS).to(tl.float32) + 1.0)
        angle = tl.where(is_pos, c_pos * pos_freq, s_dep * scope_freq)
        cos_a = tl.cos(angle)[None, :]
        sin_a = tl.sin(angle)[None, :]

        base_x = x_ptr + p * stride_x_p + s * stride_x_s
        even_offs = (2 * offs_pair)[None, :]
        odd_offs = (2 * offs_pair + 1)[None, :]

        for h0 in range(0, H, BLOCK_H):
            offs_h = h0 + tl.arange(0, BLOCK_H)
            mask_2d = (offs_h[:, None] < H) & mask_pair[None, :]
            x_row = base_x + offs_h[:, None].to(tl.int64) * stride_x_h

            x_even = tl.load(x_row + even_offs, mask=mask_2d, other=0.0).to(tl.float32)
            x_odd = tl.load(x_row + odd_offs, mask=mask_2d, other=0.0).to(tl.float32)

            y_even = x_even * cos_a - x_odd * sin_a
            y_odd = x_even * sin_a + x_odd * cos_a

            tl.store(x_row + even_offs, y_even.to(x_ptr.dtype.element_ty), mask=mask_2d)
            tl.store(x_row + odd_offs, y_odd.to(x_ptr.dtype.element_ty), mask=mask_2d)

    @triton.autotune(configs=_ROPE_CONFIGS, key=["HALF"])
    @triton.jit
    def _holo_rope_oop_kernel(
        x_ptr,
        pos_ptr,
        cos_tbl_ptr,
        sin_tbl_ptr,
        out_ptr,
        stride_x_row,
        stride_out_row,
        stride_tbl_row,
        HALF: tl.constexpr,
        MAX_POS: tl.constexpr,
        NUM_HARMONICS: tl.constexpr,
        HOLO_STEP,
        USE_TABLE: tl.constexpr,
        INVERSE: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs_pair = tl.arange(0, BLOCK_HALF)
        mask = offs_pair < HALF

        if USE_TABLE:
            idx = tl.load(pos_ptr + row).to(tl.int32)
            idx = tl.minimum(tl.maximum(idx, 0), MAX_POS).to(tl.int64)
            cos_a = tl.load(cos_tbl_ptr + idx * stride_tbl_row + offs_pair, mask=mask, other=1.0).to(tl.float32)
            sin_a = tl.load(sin_tbl_ptr + idx * stride_tbl_row + offs_pair, mask=mask, other=0.0).to(tl.float32)
            if INVERSE:
                sin_a = -sin_a
        else:
            pos_f = tl.load(pos_ptr + row).to(tl.float32)
            if INVERSE:
                pos_f = -pos_f
            harm = ((offs_pair % NUM_HARMONICS) + 1).to(tl.float32)
            angle = pos_f * (HOLO_STEP * harm)
            cos_a = tl.cos(angle)
            sin_a = tl.sin(angle)

        x_base = x_ptr + row * stride_x_row
        o_base = out_ptr + row * stride_out_row
        x_even = tl.load(x_base + 2 * offs_pair, mask=mask, other=0.0).to(tl.float32)
        x_odd = tl.load(x_base + 2 * offs_pair + 1, mask=mask, other=0.0).to(tl.float32)

        y_even = x_even * cos_a - x_odd * sin_a
        y_odd = x_even * sin_a + x_odd * cos_a
        tl.store(o_base + 2 * offs_pair, y_even.to(out_ptr.dtype.element_ty), mask=mask)
        tl.store(o_base + 2 * offs_pair + 1, y_odd.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.autotune(configs=_ROPE_CONFIGS, key=["HALF"], restore_value=["x_ptr"])
    @triton.jit
    def _holo_rope_inplace_kernel(
        x_ptr,
        pos_ptr,
        cos_tbl_ptr,
        sin_tbl_ptr,
        stride_x_row,
        stride_tbl_row,
        HALF: tl.constexpr,
        MAX_POS: tl.constexpr,
        NUM_HARMONICS: tl.constexpr,
        HOLO_STEP,
        USE_TABLE: tl.constexpr,
        INVERSE: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs_pair = tl.arange(0, BLOCK_HALF)
        mask = offs_pair < HALF

        if USE_TABLE:
            idx = tl.load(pos_ptr + row).to(tl.int32)
            idx = tl.minimum(tl.maximum(idx, 0), MAX_POS).to(tl.int64)
            cos_a = tl.load(cos_tbl_ptr + idx * stride_tbl_row + offs_pair, mask=mask, other=1.0).to(tl.float32)
            sin_a = tl.load(sin_tbl_ptr + idx * stride_tbl_row + offs_pair, mask=mask, other=0.0).to(tl.float32)
            if INVERSE:
                sin_a = -sin_a
        else:
            pos_f = tl.load(pos_ptr + row).to(tl.float32)
            if INVERSE:
                pos_f = -pos_f
            harm = ((offs_pair % NUM_HARMONICS) + 1).to(tl.float32)
            angle = pos_f * (HOLO_STEP * harm)
            cos_a = tl.cos(angle)
            sin_a = tl.sin(angle)

        x_base = x_ptr + row * stride_x_row
        x_even = tl.load(x_base + 2 * offs_pair, mask=mask, other=0.0).to(tl.float32)
        x_odd = tl.load(x_base + 2 * offs_pair + 1, mask=mask, other=0.0).to(tl.float32)

        y_even = x_even * cos_a - x_odd * sin_a
        y_odd = x_even * sin_a + x_odd * cos_a
        tl.store(x_base + 2 * offs_pair, y_even.to(x_ptr.dtype.element_ty), mask=mask)
        tl.store(x_base + 2 * offs_pair + 1, y_odd.to(x_ptr.dtype.element_ty), mask=mask)

    @triton.autotune(configs=_ROPE_CONFIGS, key=["HALF"])
    @triton.jit
    def _gather_holo_rope_kernel(
        seg_ptr,
        b2s_ptr,
        pos_ptr,
        cos_tbl_ptr,
        sin_tbl_ptr,
        out_ptr,
        stride_seg_p,
        stride_seg_s,
        stride_b2s_p,
        stride_b2s_t,
        stride_pos_p,
        stride_pos_t,
        stride_out_p,
        stride_out_t,
        stride_tbl_row,
        T,
        S,
        HALF: tl.constexpr,
        MAX_POS: tl.constexpr,
        INVERSE: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
    ):
        """Fuses `gather_seg_to_byte` (trash slot S -> 0) + `apply_holographic_rope` into 1 pass."""
        pid = tl.program_id(0)
        p = (pid // T).to(tl.int64)
        t = (pid % T).to(tl.int64)

        offs_pair = tl.arange(0, BLOCK_HALF)
        mask = offs_pair < HALF

        seg_idx = tl.load(b2s_ptr + p * stride_b2s_p + t * stride_b2s_t).to(tl.int64)
        valid_seg = (seg_idx >= 0) & (seg_idx < S)
        safe_seg = tl.where(valid_seg, seg_idx, 0)

        src_base = seg_ptr + p * stride_seg_p + safe_seg * stride_seg_s
        x_even = tl.load(src_base + 2 * offs_pair, mask=mask & valid_seg, other=0.0).to(tl.float32)
        x_odd = tl.load(src_base + 2 * offs_pair + 1, mask=mask & valid_seg, other=0.0).to(tl.float32)

        pos_idx = tl.load(pos_ptr + p * stride_pos_p + t * stride_pos_t).to(tl.int32)
        pos_idx = tl.minimum(tl.maximum(pos_idx, 0), MAX_POS).to(tl.int64)
        cos_a = tl.load(cos_tbl_ptr + pos_idx * stride_tbl_row + offs_pair, mask=mask, other=1.0).to(tl.float32)
        sin_a = tl.load(sin_tbl_ptr + pos_idx * stride_tbl_row + offs_pair, mask=mask, other=0.0).to(tl.float32)
        if INVERSE:
            sin_a = -sin_a

        y_even = tl.where(valid_seg, x_even * cos_a - x_odd * sin_a, 0.0)
        y_odd = tl.where(valid_seg, x_even * sin_a + x_odd * cos_a, 0.0)

        o_base = out_ptr + p * stride_out_p + t * stride_out_t
        tl.store(o_base + 2 * offs_pair, y_even.to(out_ptr.dtype.element_ty), mask=mask)
        tl.store(o_base + 2 * offs_pair + 1, y_odd.to(out_ptr.dtype.element_ty), mask=mask)

    # -----------------------------------------------------------------------
    # Kernel 3: MoE Fused SwiGLU (In-Place Left-Half & Masked Contiguous) + Atomic-Free Unpermute
    # -----------------------------------------------------------------------

    _ELEM_CONFIGS = [
        triton.Config({"BLOCK_H": 128}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_H": 256}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_H": 512}, num_warps=8, num_stages=2),
    ]

    @triton.autotune(configs=_ELEM_CONFIGS, key=["H"], restore_value=["gu_ptr"])
    @triton.jit
    def _swiglu_inplace_left_kernel(
        gu_ptr,
        stride_row,
        H,
        BLOCK_H: tl.constexpr,
    ):
        """Race-free row-local in-place SwiGLU: `gu[row, :H] = silu(gu[row, :H]) * gu[row, H:]`."""
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1).to(tl.int64)
        offs = blk * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = offs < H

        row_base = gu_ptr + row * stride_row
        g = tl.load(row_base + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(row_base + H + offs, mask=mask, other=0.0).to(tl.float32)
        out = _tl_silu_f32(g) * u
        tl.store(row_base + offs, out.to(gu_ptr.dtype.element_ty), mask=mask)

    @triton.autotune(configs=_ELEM_CONFIGS, key=["H"])
    @triton.jit
    def _masked_swiglu_kernel(
        gu_ptr,
        active_ptr,
        out_ptr,
        stride_gu_row,
        stride_out_row,
        H,
        HAS_MASK: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Fused masked SwiGLU `[M, 2H] -> [M, H]` contiguous; skips uninitialized inactive rows."""
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1).to(tl.int64)
        offs = blk * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = offs < H

        row_base = gu_ptr + row * stride_gu_row
        if HAS_MASK:
            is_act = tl.load(active_ptr + row) != 0
            g = tl.load(row_base + offs, mask=mask & is_act, other=0.0).to(tl.float32)
            u = tl.load(row_base + H + offs, mask=mask & is_act, other=0.0).to(tl.float32)
            out = tl.where(is_act, _tl_silu_f32(g) * u, 0.0)
        else:
            g = tl.load(row_base + offs, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(row_base + H + offs, mask=mask, other=0.0).to(tl.float32)
            out = _tl_silu_f32(g) * u
        tl.store(out_ptr + row * stride_out_row + offs, out.to(out_ptr.dtype.element_ty), mask=mask)

    _UNPERM_CONFIGS = [
        triton.Config({"BLOCK_D": 128}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_D": 256}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_D": 512}, num_warps=8, num_stages=2),
    ]

    @triton.autotune(configs=_UNPERM_CONFIGS, key=["D", "TOP_K"])
    @triton.jit
    def _moe_unpermute_residual_oop_kernel(
        x_ptr,
        y_shared_ptr,
        y_raw_ptr,
        inv_perm_ptr,
        g_base_ptr,
        sample_mask_ptr,
        out_ptr,
        stride_x_row,
        stride_ys_row,
        stride_yr_row,
        stride_out_row,
        D,
        TOP_K: tl.constexpr,
        HAS_MASK: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Atomic-free gather-unpermute + 3-way residual add (`x + y_shared + sum_k g_k * y_k`)."""
        n = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1).to(tl.int64)
        offs_d = blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        acc = tl.load(x_ptr + n * stride_x_row + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        ys = tl.load(y_shared_ptr + n * stride_ys_row + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        acc = acc + ys

        if HAS_MASK:
            tok_act = tl.load(sample_mask_ptr + n) != 0
            for k in tl.static_range(0, TOP_K):
                slot = n * TOP_K + k
                pos = tl.load(inv_perm_ptr + slot).to(tl.int64)
                g = tl.load(g_base_ptr + slot).to(tl.float32)
                yr = tl.load(y_raw_ptr + pos * stride_yr_row + offs_d, mask=mask_d & tok_act, other=0.0).to(tl.float32)
                acc = acc + tl.where(tok_act, g * yr, 0.0)
        else:
            for k in tl.static_range(0, TOP_K):
                slot = n * TOP_K + k
                pos = tl.load(inv_perm_ptr + slot).to(tl.int64)
                g = tl.load(g_base_ptr + slot).to(tl.float32)
                yr = tl.load(y_raw_ptr + pos * stride_yr_row + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                acc = acc + g * yr

        tl.store(out_ptr + n * stride_out_row + offs_d, acc.to(out_ptr.dtype.element_ty), mask=mask_d)

    @triton.autotune(configs=_UNPERM_CONFIGS, key=["D", "TOP_K"], restore_value=["x_ptr"])
    @triton.jit
    def _moe_unpermute_residual_inplace_kernel(
        x_ptr,
        y_shared_ptr,
        y_raw_ptr,
        inv_perm_ptr,
        g_base_ptr,
        sample_mask_ptr,
        stride_x_row,
        stride_ys_row,
        stride_yr_row,
        D,
        TOP_K: tl.constexpr,
        HAS_MASK: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Atomic-free in-place `x[n] += y_shared[n] + sum_k g_k * y_raw[inv_perm[n, k]]`."""
        n = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1).to(tl.int64)
        offs_d = blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        x_row_ptr = x_ptr + n * stride_x_row + offs_d
        acc = tl.load(x_row_ptr, mask=mask_d, other=0.0).to(tl.float32)
        ys = tl.load(y_shared_ptr + n * stride_ys_row + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        acc = acc + ys

        if HAS_MASK:
            tok_act = tl.load(sample_mask_ptr + n) != 0
            for k in tl.static_range(0, TOP_K):
                slot = n * TOP_K + k
                pos = tl.load(inv_perm_ptr + slot).to(tl.int64)
                g = tl.load(g_base_ptr + slot).to(tl.float32)
                yr = tl.load(y_raw_ptr + pos * stride_yr_row + offs_d, mask=mask_d & tok_act, other=0.0).to(tl.float32)
                acc = acc + tl.where(tok_act, g * yr, 0.0)
        else:
            for k in tl.static_range(0, TOP_K):
                slot = n * TOP_K + k
                pos = tl.load(inv_perm_ptr + slot).to(tl.int64)
                g = tl.load(g_base_ptr + slot).to(tl.float32)
                yr = tl.load(y_raw_ptr + pos * stride_yr_row + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                acc = acc + g * yr

        tl.store(x_row_ptr, acc.to(x_ptr.dtype.element_ty), mask=mask_d)

    # -----------------------------------------------------------------------
    # Kernel 4: Flash-Style Online Softmax Window (+ Graph K Slots + Sink) & CopyRing
    # -----------------------------------------------------------------------

    _ATTN_CONFIGS = [
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 32}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64}, num_warps=8, num_stages=2),
    ]

    @triton.autotune(configs=_ATTN_CONFIGS, key=["S", "D_HEAD", "K_GRAPH", "WINDOW_SIZE"])
    @triton.jit
    def _unified_window_graph_attn_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        doc_ptr,
        val_ptr,
        scores_g_ptr,
        vg_ptr,
        sink_ptr,
        out_ptr,
        stride_q_p,
        stride_q_s,
        stride_q_h,
        stride_k_p,
        stride_k_s,
        stride_k_h,
        stride_v_p,
        stride_v_s,
        stride_v_h,
        stride_doc_p,
        stride_doc_s,
        stride_val_p,
        stride_val_s,
        stride_sg_p,
        stride_sg_s,
        stride_sg_h,
        stride_sg_k,
        stride_vg_p,
        stride_vg_s,
        stride_vg_h,
        stride_vg_k,
        stride_o_p,
        stride_o_s,
        stride_o_h,
        S,
        H,
        scale,
        D_HEAD: tl.constexpr,
        BLOCK_D: tl.constexpr,
        WINDOW_SIZE: tl.constexpr,
        STRICT_PAST: tl.constexpr,
        K_GRAPH: tl.constexpr,
        HAS_SINK: tl.constexpr,
        USE_IEEE_DOT: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Flash-style online softmax over sliding window `W` ∪ optional `K` graph slots ∪ `b_sink`.

        Eliminates double-width `[P, Nc, H, 2W, Dh]` KV copies and unaligned 265-col softmax.
        """
        pid_m = tl.program_id(0)
        pid_ph = tl.program_id(1)
        pid_p = (pid_ph // H).to(tl.int64)
        pid_h = (pid_ph % H).to(tl.int64)

        q_start = pid_m * BLOCK_M
        offs_m = q_start + tl.arange(0, BLOCK_M)
        mask_m = offs_m < S
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D_HEAD

        q_ptrs = (
            q_ptr
            + pid_p * stride_q_p
            + offs_m[:, None].to(tl.int64) * stride_q_s
            + pid_h * stride_q_h
            + offs_d[None, :]
        )
        q = tl.load(q_ptrs, mask=mask_m[:, None] & mask_d[None, :], other=0.0)
        doc_q = tl.load(doc_ptr + pid_p * stride_doc_p + offs_m.to(tl.int64) * stride_doc_s, mask=mask_m, other=-1)
        val_q_raw = tl.load(val_ptr + pid_p * stride_val_p + offs_m.to(tl.int64) * stride_val_s, mask=mask_m, other=0)
        val_q = val_q_raw != 0
        not_val_q = val_q_raw == 0

        if HAS_SINK:
            b_s = tl.maximum(tl.load(sink_ptr + pid_h).to(tl.float32), -1.0e20)
            m_i = tl.full([BLOCK_M], b_s, dtype=tl.float32)
            l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
        else:
            m_i = tl.full([BLOCK_M], -1.0e20, dtype=tl.float32)
            l_i = tl.zeros([BLOCK_M], dtype=tl.float32)

        acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

        k_lo = tl.maximum(0, q_start - WINDOW_SIZE)
        q_end = tl.minimum(S, q_start + BLOCK_M)
        k_base = k_ptr + pid_p * stride_k_p + pid_h * stride_k_h
        v_base = v_ptr + pid_p * stride_v_p + pid_h * stride_v_h
        doc_base = doc_ptr + pid_p * stride_doc_p

        # Pass 1: Sliding local window tiles
        for k_start in range(k_lo, q_end, BLOCK_N):
            offs_n = k_start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < S

            k_tile = tl.load(
                k_base + offs_n[:, None].to(tl.int64) * stride_k_s + offs_d[None, :],
                mask=mask_n[:, None] & mask_d[None, :],
                other=0.0,
            )
            doc_k = tl.load(doc_base + offs_n.to(tl.int64) * stride_doc_s, mask=mask_n, other=-2)

            s_ij = _tl_dot_safe(q, tl.trans(k_tile), USE_IEEE_DOT).to(tl.float32) * scale

            diff = offs_m[:, None] - offs_n[None, :]
            in_bounds = mask_m[:, None] & mask_n[None, :]
            if STRICT_PAST:
                in_win = (diff >= 1) & (diff <= WINDOW_SIZE)
                valid_tile = (
                    in_bounds
                    & (doc_q[:, None] == doc_k[None, :])
                    & (doc_q[:, None] >= 0)
                    & val_q[:, None]
                    & in_win
                )
            else:
                in_win = (diff >= 0) & (diff < WINDOW_SIZE)
                same_doc = (doc_q[:, None] == doc_k[None, :]) & (doc_q[:, None] >= 0) & val_q[:, None]
                diag_fb = (diff == 0) & (not_val_q[:, None] | (doc_q[:, None] < 0))
                valid_tile = in_bounds & ((same_doc & in_win) | diag_fb)

            s_masked = tl.where(valid_tile, s_ij, -1.0e20)
            m_ij = tl.max(s_masked, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p_ij = tl.where(valid_tile, tl.exp(s_masked - m_new[:, None]), 0.0)

            v_tile = tl.load(
                v_base + offs_n[:, None].to(tl.int64) * stride_v_s + offs_d[None, :],
                mask=mask_n[:, None] & mask_d[None, :],
                other=0.0,
            )
            l_i = l_i * alpha + tl.sum(p_ij, axis=1)
            acc = acc * alpha[:, None] + _tl_dot_safe(p_ij.to(v_tile.dtype), v_tile, USE_IEEE_DOT).to(tl.float32)
            m_i = m_new

        # Pass 2: K Graph slots (K <= 12; exact per-slot online merge, zero tl.dot size restrictions)
        if K_GRAPH > 0:
            sg_base = scores_g_ptr + pid_p * stride_sg_p + offs_m.to(tl.int64) * stride_sg_s + pid_h * stride_sg_h
            vg_base = (
                vg_ptr
                + pid_p * stride_vg_p
                + offs_m[:, None].to(tl.int64) * stride_vg_s
                + pid_h * stride_vg_h
                + offs_d[None, :]
            )
            for kg in tl.static_range(0, K_GRAPH):
                sg = tl.maximum(
                    tl.load(sg_base + kg * stride_sg_k, mask=mask_m, other=-1.0e20).to(tl.float32),
                    -1.0e20,
                )
                vg = tl.load(vg_base + kg * stride_vg_k, mask=mask_m[:, None] & mask_d[None, :], other=0.0).to(
                    tl.float32
                )
                m_new = tl.maximum(m_i, sg)
                alpha = tl.exp(m_i - m_new)
                p_g = tl.where(mask_m, tl.exp(sg - m_new), 0.0)
                l_i = l_i * alpha + p_g
                acc = acc * alpha[:, None] + p_g[:, None] * vg
                m_i = m_new

        out = acc / tl.maximum(l_i, 1.0e-20)[:, None]
        o_ptrs = (
            out_ptr
            + pid_p * stride_o_p
            + offs_m[:, None].to(tl.int64) * stride_o_s
            + pid_h * stride_o_h
            + offs_d[None, :]
        )
        tl.store(o_ptrs, out.to(out_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_d[None, :])

    _COPY_RING_CONFIGS = [
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 16}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 32}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 64}, num_warps=4, num_stages=2),
    ]

    @triton.autotune(configs=_COPY_RING_CONFIGS, key=["S", "D_K", "D_S", "H", "WINDOW_SIZE"])
    @triton.jit
    def _copy_ring_attn_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        doc_ptr,
        sink_ptr,
        out_ptr,
        stride_q_p,
        stride_q_s,
        stride_q_h,
        stride_k_p,
        stride_k_s,
        stride_k_h,
        stride_v_p,
        stride_v_s,
        stride_doc_p,
        stride_doc_s,
        stride_o_p,
        stride_o_s,
        S,
        scale,
        inv_H,
        H: tl.constexpr,
        D_K: tl.constexpr,
        BLOCK_DK: tl.constexpr,
        D_S: tl.constexpr,
        BLOCK_DS: tl.constexpr,
        WINDOW_SIZE: tl.constexpr,
        USE_IEEE_DOT: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Fused mean-head HolographicCopyRing online softmax (`1 <= Δs <= W` + sink, zero 257-col matrix)."""
        pid_m = tl.program_id(0)
        pid_p = tl.program_id(1).to(tl.int64)

        q_start = pid_m * BLOCK_M
        offs_m = q_start + tl.arange(0, BLOCK_M)
        mask_m = offs_m < S
        offs_dk = tl.arange(0, BLOCK_DK)
        mask_dk = offs_dk < D_K
        offs_ds = tl.arange(0, BLOCK_DS)
        mask_ds = offs_ds < D_S

        doc_base = doc_ptr + pid_p * stride_doc_p
        doc_q = tl.load(doc_base + offs_m.to(tl.int64) * stride_doc_s, mask=mask_m, other=-1)

        k_lo = tl.maximum(0, q_start - WINDOW_SIZE)
        q_end = tl.minimum(S, q_start + BLOCK_M)
        v_base = v_ptr + pid_p * stride_v_p

        total_out = tl.zeros([BLOCK_M, BLOCK_DS], dtype=tl.float32)

        for h in range(0, H):
            q_tile = tl.load(
                q_ptr
                + pid_p * stride_q_p
                + offs_m[:, None].to(tl.int64) * stride_q_s
                + h * stride_q_h
                + offs_dk[None, :],
                mask=mask_m[:, None] & mask_dk[None, :],
                other=0.0,
            )
            b_s = tl.maximum(tl.load(sink_ptr + h).to(tl.float32), -1.0e20)
            m_i = tl.full([BLOCK_M], b_s, dtype=tl.float32)
            l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
            acc_h = tl.zeros([BLOCK_M, BLOCK_DS], dtype=tl.float32)

            k_h_base = k_ptr + pid_p * stride_k_p + h * stride_k_h
            for k_start in range(k_lo, q_end, BLOCK_N):
                offs_n = k_start + tl.arange(0, BLOCK_N)
                mask_n = offs_n < S

                k_tile = tl.load(
                    k_h_base + offs_n[:, None].to(tl.int64) * stride_k_s + offs_dk[None, :],
                    mask=mask_n[:, None] & mask_dk[None, :],
                    other=0.0,
                )
                doc_k = tl.load(doc_base + offs_n.to(tl.int64) * stride_doc_s, mask=mask_n, other=-2)

                s_ij = _tl_dot_safe(q_tile, tl.trans(k_tile), USE_IEEE_DOT).to(tl.float32) * scale
                diff = offs_m[:, None] - offs_n[None, :]
                valid_tile = (
                    mask_m[:, None]
                    & mask_n[None, :]
                    & (doc_q[:, None] == doc_k[None, :])
                    & (doc_q[:, None] >= 0)
                    & (diff >= 1)
                    & (diff <= WINDOW_SIZE)
                )

                s_masked = tl.where(valid_tile, s_ij, -1.0e20)
                m_ij = tl.max(s_masked, axis=1)
                m_new = tl.maximum(m_i, m_ij)
                alpha = tl.exp(m_i - m_new)
                p_ij = tl.where(valid_tile, tl.exp(s_masked - m_new[:, None]), 0.0)

                v_tile = tl.load(
                    v_base + offs_n[:, None].to(tl.int64) * stride_v_s + offs_ds[None, :],
                    mask=mask_n[:, None] & mask_ds[None, :],
                    other=0.0,
                )
                l_i = l_i * alpha + tl.sum(p_ij, axis=1)
                acc_h = acc_h * alpha[:, None] + _tl_dot_safe(
                    p_ij.to(v_tile.dtype), v_tile, USE_IEEE_DOT
                ).to(tl.float32)
                m_i = m_new

            total_out = total_out + acc_h / tl.maximum(l_i, 1.0e-20)[:, None]

        f_copy = total_out * inv_H
        o_ptrs = out_ptr + pid_p * stride_o_p + offs_m[:, None].to(tl.int64) * stride_o_s + offs_ds[None, :]
        tl.store(o_ptrs, f_copy.to(out_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_ds[None, :])

    # -----------------------------------------------------------------------
    # Kernel 5: ContractiveGraphCarrier Fused State Update (Slots/Occ/Pin + Edges)
    # -----------------------------------------------------------------------

    _CARRIER_CONFIGS = [
        triton.Config({}, num_warps=4, num_stages=1),
        triton.Config({}, num_warps=8, num_stages=1),
    ]

    @triton.autotune(configs=_CARRIER_CONFIGS, key=["K", "D"])
    @triton.jit
    def _carrier_slots_occ_oop_kernel(
        slots_pre_ptr,
        occ_pre_ptr,
        rho_tilde_ptr,
        u_in_ptr,
        s_merged_ptr,
        lam_ptr,
        k_star_ptr,
        k_cold_ptr,
        u_star_ptr,
        v_star_ptr,
        g_assim_ptr,
        sigma_full_ptr,
        rho_or_ptr,
        valid_ptr,
        pinned_pre_ptr,
        pin_trig_ptr,
        slots_out_ptr,
        occ_out_ptr,
        pinned_out_ptr,
        stride_sp_p,
        stride_sp_k,
        stride_so_p,
        stride_so_k,
        stride_op_p,
        stride_oo_p,
        stride_rt_p,
        stride_u_p,
        stride_sm_p,
        stride_lam_p,
        occ_min,
        occ_max,
        write_occ,
        eps,
        K: tl.constexpr,
        D: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_D: tl.constexpr,
        PIN_ENABLED: tl.constexpr,
        HAS_PIN_TRIG: tl.constexpr,
    ):
        """1 CTA per lane `p`: fuses Stage 1 + 2A + 2B + Slot-0 Pinning + valid-freeze for slots & occ."""
        p = tl.program_id(0).to(tl.int64)
        offs_k = tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        valid_p = tl.load(valid_ptr + p) != 0
        if PIN_ENABLED:
            pin_pre_raw = tl.load(pinned_pre_ptr + p)
            pinned_pre_p = pin_pre_raw != 0
            if HAS_PIN_TRIG:
                pin_trig_p = tl.load(pin_trig_ptr + p) != 0
                do_pin = valid_p & pin_trig_p & (pin_pre_raw == 0)
            else:
                do_pin = valid_p != valid_p
        else:
            pinned_pre_p = valid_p != valid_p
            do_pin = valid_p != valid_p

        k_star = tl.load(k_star_ptr + p).to(tl.int32)
        k_cold = tl.load(k_cold_ptr + p).to(tl.int32)
        u_star = tl.load(u_star_ptr + p).to(tl.int32)
        v_star = tl.load(v_star_ptr + p).to(tl.int32)
        ga = tl.load(g_assim_ptr + p).to(tl.float32)
        sf = tl.load(sigma_full_ptr + p).to(tl.float32)
        rho_or = tl.load(rho_or_ptr + p).to(tl.float32)

        occ_pre = tl.load(occ_pre_ptr + p * stride_op_p + offs_k, mask=mask_k, other=occ_min).to(tl.float32)
        rho_t = tl.load(rho_tilde_ptr + p * stride_rt_p + offs_k, mask=mask_k, other=occ_min).to(tl.float32)
        lam_v = tl.load(lam_ptr + p * stride_lam_p + offs_k, mask=mask_k, other=0.0).to(tl.float32)

        # Compute updated occupancy across all K slots
        rho_boost = tl.minimum(tl.maximum(rho_t + 0.35 * (occ_max - rho_t), occ_min), occ_max)
        occ_s1 = tl.where(offs_k == k_star, rho_boost, rho_t)
        occ_emp = tl.where(offs_k == k_cold, write_occ, rho_t)
        occ_mrg = tl.where(offs_k == u_star, rho_or, tl.where(offs_k == v_star, write_occ, rho_t))
        occ_s2 = (1.0 - sf) * occ_emp + sf * occ_mrg
        occ_upd = tl.minimum(tl.maximum(ga * occ_s1 + (1.0 - ga) * occ_s2, occ_min), occ_max)
        if PIN_ENABLED:
            pin_s0_k = pinned_pre_p & (offs_k == 0)
            occ_upd = tl.where(pin_s0_k, occ_pre, occ_upd)

        occ_sum = tl.maximum(tl.sum(tl.where(mask_k, occ_upd, 0.0), axis=0), eps)
        occ_w = tl.where(mask_k, occ_upd / occ_sum, 0.0)

        u_in = tl.load(u_in_ptr + p * stride_u_p + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        s_mrg = tl.load(s_merged_ptr + p * stride_sm_p + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        g_sum = tl.zeros([BLOCK_D], dtype=tl.float32)

        # Loop over K slots (K <= 16): runtime loop avoids 8x-16x SSA unrolling, zero cross-block race
        for k in range(0, K):
            k_i32 = k + (k_star * 0)
            s_pre = tl.load(
                slots_pre_ptr + p * stride_sp_p + k * stride_sp_k + offs_d, mask=mask_d, other=0.0
            ).to(tl.float32)
            lam_k = tl.sum(tl.where(offs_k == k_i32, lam_v, 0.0), axis=0)
            ow_k = tl.sum(tl.where(offs_k == k_i32, occ_w, 0.0), axis=0)

            s_s1 = tl.where(k_i32 == k_star, lam_k * s_pre + (1.0 - lam_k) * u_in, s_pre)
            s_emp = tl.where(k_i32 == k_cold, u_in, s_pre)
            s_m = tl.where(k_i32 == u_star, s_mrg, tl.where(k_i32 == v_star, u_in, s_pre))
            s_s2 = (1.0 - sf) * s_emp + sf * s_m
            s_upd = ga * s_s1 + (1.0 - ga) * s_s2
            if PIN_ENABLED:
                s_upd = tl.where(pinned_pre_p & (k_i32 == 0), s_pre, s_upd)

            g_sum = g_sum + ow_k * s_upd
            s_final = tl.where(valid_p, s_upd, s_pre)
            tl.store(
                slots_out_ptr + p * stride_so_p + k * stride_so_k + offs_d,
                s_final.to(slots_out_ptr.dtype.element_ty),
                mask=mask_d,
            )

        # Post-update Slot-0 pinning summary overwrite (exact match to graph_carrier.py:633-644)
        if PIN_ENABLED and HAS_PIN_TRIG:
            gs_norm = tl.sqrt(tl.sum(g_sum * g_sum, axis=0) + 0.01)
            g_proj = (0.92 * g_sum) / gs_norm
            tl.store(
                slots_out_ptr + p * stride_so_p + offs_d,
                g_proj.to(slots_out_ptr.dtype.element_ty),
                mask=mask_d & do_pin,
            )
            occ0_pin = tl.maximum(occ_upd, 0.85)
            occ_upd = tl.where(do_pin & (offs_k == 0), occ0_pin, occ_upd)

        occ_final = tl.where(valid_p, occ_upd, occ_pre)
        tl.store(occ_out_ptr + p * stride_oo_p + offs_k, occ_final.to(occ_out_ptr.dtype.element_ty), mask=mask_k)

        if PIN_ENABLED:
            pinned_next = pinned_pre_p | do_pin
            pinned_final = tl.where(valid_p, pinned_next, pinned_pre_p)
            tl.store(pinned_out_ptr + p, tl.where(pinned_final, 1, 0).to(tl.uint8))
        else:
            zero_pin = tl.where(valid_p, 0, 0).to(tl.uint8)
            tl.store(pinned_out_ptr + p, zero_pin)

    @triton.autotune(
        configs=_CARRIER_CONFIGS,
        key=["K", "D"],
        restore_value=["slots_ptr", "occ_ptr", "pinned_ptr"],
    )
    @triton.jit
    def _carrier_slots_occ_inplace_kernel(
        slots_ptr,
        occ_ptr,
        pinned_ptr,
        rho_tilde_ptr,
        u_in_ptr,
        s_merged_ptr,
        lam_ptr,
        k_star_ptr,
        k_cold_ptr,
        u_star_ptr,
        v_star_ptr,
        g_assim_ptr,
        sigma_full_ptr,
        rho_or_ptr,
        valid_ptr,
        pin_trig_ptr,
        stride_s_p,
        stride_s_k,
        stride_o_p,
        stride_rt_p,
        stride_u_p,
        stride_sm_p,
        stride_lam_p,
        occ_min,
        occ_max,
        write_occ,
        eps,
        K: tl.constexpr,
        D: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_D: tl.constexpr,
        PIN_ENABLED: tl.constexpr,
        HAS_PIN_TRIG: tl.constexpr,
    ):
        """In-place variant for G1 (`return_prior=False`): mutates `slots`, `occ`, `pinned` with zero alloc."""
        p = tl.program_id(0).to(tl.int64)
        offs_k = tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        valid_p = tl.load(valid_ptr + p) != 0
        if PIN_ENABLED:
            pin_pre_raw = tl.load(pinned_ptr + p)
            pinned_pre_p = pin_pre_raw != 0
            if HAS_PIN_TRIG:
                pin_trig_p = tl.load(pin_trig_ptr + p) != 0
                do_pin = valid_p & pin_trig_p & (pin_pre_raw == 0)
            else:
                do_pin = valid_p != valid_p
        else:
            pinned_pre_p = valid_p != valid_p
            do_pin = valid_p != valid_p

        k_star = tl.load(k_star_ptr + p).to(tl.int32)
        k_cold = tl.load(k_cold_ptr + p).to(tl.int32)
        u_star = tl.load(u_star_ptr + p).to(tl.int32)
        v_star = tl.load(v_star_ptr + p).to(tl.int32)
        ga = tl.load(g_assim_ptr + p).to(tl.float32)
        sf = tl.load(sigma_full_ptr + p).to(tl.float32)
        rho_or = tl.load(rho_or_ptr + p).to(tl.float32)

        occ_pre = tl.load(occ_ptr + p * stride_o_p + offs_k, mask=mask_k, other=occ_min).to(tl.float32)
        rho_t = tl.load(rho_tilde_ptr + p * stride_rt_p + offs_k, mask=mask_k, other=occ_min).to(tl.float32)
        lam_v = tl.load(lam_ptr + p * stride_lam_p + offs_k, mask=mask_k, other=0.0).to(tl.float32)

        rho_boost = tl.minimum(tl.maximum(rho_t + 0.35 * (occ_max - rho_t), occ_min), occ_max)
        occ_s1 = tl.where(offs_k == k_star, rho_boost, rho_t)
        occ_emp = tl.where(offs_k == k_cold, write_occ, rho_t)
        occ_mrg = tl.where(offs_k == u_star, rho_or, tl.where(offs_k == v_star, write_occ, rho_t))
        occ_s2 = (1.0 - sf) * occ_emp + sf * occ_mrg
        occ_upd = tl.minimum(tl.maximum(ga * occ_s1 + (1.0 - ga) * occ_s2, occ_min), occ_max)
        if PIN_ENABLED:
            pin_s0_k = pinned_pre_p & (offs_k == 0)
            occ_upd = tl.where(pin_s0_k, occ_pre, occ_upd)

        occ_sum = tl.maximum(tl.sum(tl.where(mask_k, occ_upd, 0.0), axis=0), eps)
        occ_w = tl.where(mask_k, occ_upd / occ_sum, 0.0)

        u_in = tl.load(u_in_ptr + p * stride_u_p + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        s_mrg = tl.load(s_merged_ptr + p * stride_sm_p + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        g_sum = tl.zeros([BLOCK_D], dtype=tl.float32)

        for k in range(0, K):
            k_i32 = k + (k_star * 0)
            s_row_ptr = slots_ptr + p * stride_s_p + k * stride_s_k + offs_d
            s_pre = tl.load(s_row_ptr, mask=mask_d, other=0.0).to(tl.float32)
            lam_k = tl.sum(tl.where(offs_k == k_i32, lam_v, 0.0), axis=0)
            ow_k = tl.sum(tl.where(offs_k == k_i32, occ_w, 0.0), axis=0)

            s_s1 = tl.where(k_i32 == k_star, lam_k * s_pre + (1.0 - lam_k) * u_in, s_pre)
            s_emp = tl.where(k_i32 == k_cold, u_in, s_pre)
            s_m = tl.where(k_i32 == u_star, s_mrg, tl.where(k_i32 == v_star, u_in, s_pre))
            s_s2 = (1.0 - sf) * s_emp + sf * s_m
            s_upd = ga * s_s1 + (1.0 - ga) * s_s2
            if PIN_ENABLED:
                s_upd = tl.where(pinned_pre_p & (k_i32 == 0), s_pre, s_upd)

            g_sum = g_sum + ow_k * s_upd
            tl.store(s_row_ptr, s_upd.to(slots_ptr.dtype.element_ty), mask=mask_d & valid_p)

        if PIN_ENABLED and HAS_PIN_TRIG:
            gs_norm = tl.sqrt(tl.sum(g_sum * g_sum, axis=0) + 0.01)
            g_proj = (0.92 * g_sum) / gs_norm
            tl.store(
                slots_ptr + p * stride_s_p + offs_d,
                g_proj.to(slots_ptr.dtype.element_ty),
                mask=mask_d & do_pin,
            )
            occ0_pin = tl.maximum(occ_upd, 0.85)
            occ_upd = tl.where(do_pin & (offs_k == 0), occ0_pin, occ_upd)

        tl.store(occ_ptr + p * stride_o_p + offs_k, occ_upd.to(occ_ptr.dtype.element_ty), mask=mask_k & valid_p)
        if PIN_ENABLED:
            pinned_next = pinned_pre_p | do_pin
            tl.store(pinned_ptr + p, tl.where(pinned_next, 1, 0).to(tl.uint8), mask=valid_p)

    _EDGE_CONFIGS = [
        triton.Config({}, num_warps=2, num_stages=1),
        triton.Config({}, num_warps=4, num_stages=1),
    ]

    @triton.autotune(configs=_EDGE_CONFIGS, key=["K"])
    @triton.jit
    def _carrier_edges_oop_kernel(
        edges_pre_ptr,
        e_out_cand_ptr,
        e_in_cand_ptr,
        k_star_ptr,
        k_cold_ptr,
        u_star_ptr,
        v_star_ptr,
        g_assim_ptr,
        sigma_full_ptr,
        eta_e_ptr,
        valid_ptr,
        edges_out_ptr,
        stride_ep_p,
        stride_ep_i,
        stride_ep_j,
        stride_eo_p,
        stride_eo_i,
        stride_eo_j,
        stride_ec_p,
        stride_ec_k,
        edge_decay,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """1 CTA per `(p, r)` holds the full `K x K` edge slice in registers (1 KB -> 0 race!)."""
        p = tl.program_id(0).to(tl.int64)
        r = tl.program_id(1).to(tl.int64)

        offs_i = tl.arange(0, BLOCK_K)[:, None]
        offs_j = tl.arange(0, BLOCK_K)[None, :]
        mask_2d = (offs_i < K) & (offs_j < K)
        offs_1d = tl.arange(0, BLOCK_K)
        mask_1d = offs_1d < K

        valid_p = tl.load(valid_ptr + p) != 0
        k_star = tl.load(k_star_ptr + p).to(tl.int32)
        k_cold = tl.load(k_cold_ptr + p).to(tl.int32)
        u_star = tl.load(u_star_ptr + p).to(tl.int32)
        v_star = tl.load(v_star_ptr + p).to(tl.int32)
        ga = tl.load(g_assim_ptr + p).to(tl.float32)
        sf = tl.load(sigma_full_ptr + p).to(tl.float32)
        eta_e = tl.load(eta_e_ptr).to(tl.float32)

        ep_ptrs = (
            edges_pre_ptr
            + p * stride_ep_p
            + offs_i.to(tl.int64) * stride_ep_i
            + offs_j.to(tl.int64) * stride_ep_j
            + r
        )
        e_pre = tl.load(ep_ptrs, mask=mask_2d, other=0.0).to(tl.float32)
        e_dec = e_pre * edge_decay

        e_out_j = tl.load(
            e_out_cand_ptr + p * stride_ec_p + offs_1d.to(tl.int64) * stride_ec_k + r, mask=mask_1d, other=0.0
        ).to(tl.float32)
        e_in_i = tl.load(
            e_in_cand_ptr + p * stride_ec_p + offs_1d.to(tl.int64) * stride_ec_k + r, mask=mask_1d, other=0.0
        ).to(tl.float32)

        off_diag = offs_i != offs_j

        # Stage 1 edges
        e_s1_row = tl.where(offs_i == k_star, (1.0 - eta_e) * e_dec + eta_e * e_out_j[None, :], e_dec)
        e_s1 = tl.where(offs_j == k_star, (1.0 - eta_e) * e_s1_row + eta_e * e_in_i[:, None], e_s1_row)
        e_s1 = tl.where(off_diag, e_s1, 0.0)

        # Stage 2A empty-write edges
        e_emp_row = tl.where(offs_i == k_cold, e_out_j[None, :], e_dec)
        e_emp = tl.where(offs_j == k_cold, e_in_i[:, None], e_emp_row)
        e_emp = tl.where(off_diag, e_emp, 0.0)

        # Stage 2B merge edges (row gather u*/v* -> scatter -> col gather u*/v* -> scatter)
        row_u = tl.sum(tl.where(offs_i == u_star, e_dec, 0.0), axis=0)
        row_v = tl.sum(tl.where(offs_i == v_star, e_dec, 0.0), axis=0)
        row_avg = 0.5 * (row_u + row_v)
        e_row = tl.where(offs_i == u_star, row_avg[None, :], tl.where(offs_i == v_star, e_out_j[None, :], e_dec))

        col_u = tl.sum(tl.where(offs_j == u_star, e_row, 0.0), axis=1)
        col_v = tl.sum(tl.where(offs_j == v_star, e_row, 0.0), axis=1)
        col_avg = 0.5 * (col_u + col_v)
        e_mrg = tl.where(offs_j == u_star, col_avg[:, None], tl.where(offs_j == v_star, e_in_i[:, None], e_row))
        e_mrg = tl.where(off_diag, e_mrg, 0.0)

        e_s2 = (1.0 - sf) * e_emp + sf * e_mrg
        e_upd = tl.minimum(tl.maximum(ga * e_s1 + (1.0 - ga) * e_s2, -0.9999), 0.9999)
        e_final = tl.where(valid_p, e_upd, e_pre)

        eo_ptrs = (
            edges_out_ptr
            + p * stride_eo_p
            + offs_i.to(tl.int64) * stride_eo_i
            + offs_j.to(tl.int64) * stride_eo_j
            + r
        )
        tl.store(eo_ptrs, e_final.to(edges_out_ptr.dtype.element_ty), mask=mask_2d)

    @triton.autotune(configs=_EDGE_CONFIGS, key=["K"], restore_value=["edges_ptr"])
    @triton.jit
    def _carrier_edges_inplace_kernel(
        edges_ptr,
        e_out_cand_ptr,
        e_in_cand_ptr,
        k_star_ptr,
        k_cold_ptr,
        u_star_ptr,
        v_star_ptr,
        g_assim_ptr,
        sigma_full_ptr,
        eta_e_ptr,
        valid_ptr,
        stride_e_p,
        stride_e_i,
        stride_e_j,
        stride_ec_p,
        stride_ec_k,
        edge_decay,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Race-free in-place edge update for G1: entire `K x K` slice held in registers per `(p, r)`."""
        p = tl.program_id(0).to(tl.int64)
        r = tl.program_id(1).to(tl.int64)

        valid_p = tl.load(valid_ptr + p) != 0

        offs_i = tl.arange(0, BLOCK_K)[:, None]
        offs_j = tl.arange(0, BLOCK_K)[None, :]
        mask_2d = (offs_i < K) & (offs_j < K)
        offs_1d = tl.arange(0, BLOCK_K)
        mask_1d = offs_1d < K

        k_star = tl.load(k_star_ptr + p).to(tl.int32)
        k_cold = tl.load(k_cold_ptr + p).to(tl.int32)
        u_star = tl.load(u_star_ptr + p).to(tl.int32)
        v_star = tl.load(v_star_ptr + p).to(tl.int32)
        ga = tl.load(g_assim_ptr + p).to(tl.float32)
        sf = tl.load(sigma_full_ptr + p).to(tl.float32)
        eta_e = tl.load(eta_e_ptr).to(tl.float32)

        e_ptrs = (
            edges_ptr
            + p * stride_e_p
            + offs_i.to(tl.int64) * stride_e_i
            + offs_j.to(tl.int64) * stride_e_j
            + r
        )
        e_pre = tl.load(e_ptrs, mask=mask_2d, other=0.0).to(tl.float32)
        e_dec = e_pre * edge_decay

        e_out_j = tl.load(
            e_out_cand_ptr + p * stride_ec_p + offs_1d.to(tl.int64) * stride_ec_k + r, mask=mask_1d, other=0.0
        ).to(tl.float32)
        e_in_i = tl.load(
            e_in_cand_ptr + p * stride_ec_p + offs_1d.to(tl.int64) * stride_ec_k + r, mask=mask_1d, other=0.0
        ).to(tl.float32)

        off_diag = offs_i != offs_j

        e_s1_row = tl.where(offs_i == k_star, (1.0 - eta_e) * e_dec + eta_e * e_out_j[None, :], e_dec)
        e_s1 = tl.where(offs_j == k_star, (1.0 - eta_e) * e_s1_row + eta_e * e_in_i[:, None], e_s1_row)
        e_s1 = tl.where(off_diag, e_s1, 0.0)

        e_emp_row = tl.where(offs_i == k_cold, e_out_j[None, :], e_dec)
        e_emp = tl.where(offs_j == k_cold, e_in_i[:, None], e_emp_row)
        e_emp = tl.where(off_diag, e_emp, 0.0)

        row_u = tl.sum(tl.where(offs_i == u_star, e_dec, 0.0), axis=0)
        row_v = tl.sum(tl.where(offs_i == v_star, e_dec, 0.0), axis=0)
        row_avg = 0.5 * (row_u + row_v)
        e_row = tl.where(offs_i == u_star, row_avg[None, :], tl.where(offs_i == v_star, e_out_j[None, :], e_dec))

        col_u = tl.sum(tl.where(offs_j == u_star, e_row, 0.0), axis=1)
        col_v = tl.sum(tl.where(offs_j == v_star, e_row, 0.0), axis=1)
        col_avg = 0.5 * (col_u + col_v)
        e_mrg = tl.where(offs_j == u_star, col_avg[:, None], tl.where(offs_j == v_star, e_in_i[:, None], e_row))
        e_mrg = tl.where(off_diag, e_mrg, 0.0)

        e_s2 = (1.0 - sf) * e_emp + sf * e_mrg
        e_upd = tl.minimum(tl.maximum(ga * e_s1 + (1.0 - ga) * e_s2, -0.9999), 0.9999)
        tl.store(e_ptrs, e_upd.to(edges_ptr.dtype.element_ty), mask=mask_2d & valid_p)


# ===========================================================================
# Dual-Backend Public Wrappers (CUDA+Triton Inference Fast Path <-> PyTorch Fallback)
# ===========================================================================


# ---------------------------------------------------------------------------
# Kernel 1 Wrappers: RMSNorm & Residual+RMSNorm
# ---------------------------------------------------------------------------


def _rmsnorm_pytorch(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    orig_dtype = x.dtype
    x_f32 = x.float()
    rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_f32 * rms * weight.float()).to(orig_dtype)


def fused_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Dual-backend RMSNorm: 1-pass Triton on CUDA inference, float32-protected PyTorch otherwise."""
    N = int(x.shape[-1])
    if (
        _can_use_triton_inference(x)
        and weight.is_cuda
        and weight.ndim == 1
        and weight.shape[0] == N
        and N <= 8192
        and x.numel() > 0
        and weight.is_contiguous()
    ):
        x_in = x if (x.is_contiguous() or (x.ndim == 2 and x.stride(1) == 1)) else x.contiguous()
        x_2d = x_in if x_in.ndim == 2 else x_in.view(-1, N)
        M = int(x_2d.shape[0])
        y_2d = torch.empty((M, N), device=x.device, dtype=x.dtype)
        block_n = triton.next_power_of_2(N)
        _rmsnorm_oop_kernel[(M,)](
            x_2d,
            weight,
            y_2d,
            x_2d.stride(0),
            y_2d.stride(0),
            N,
            1.0 / float(N),
            float(eps),
            BLOCK_N=block_n,
        )
        return y_2d.view(x.shape)
    return _rmsnorm_pytorch(x, weight, eps)


def fused_rmsnorm_inplace(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """In-place RMSNorm on inference (both CUDA+Triton and CPU/MPS); safe out-of-place when grad enabled."""
    N = int(x.shape[-1])
    if (
        _can_use_triton_inference(x)
        and weight.is_cuda
        and weight.ndim == 1
        and weight.shape[0] == N
        and N <= 8192
        and x.numel() > 0
        and weight.is_contiguous()
        and _is_safe_inplace_2d_or_contig(x)
        and (not _tensors_share_storage(x, weight))
    ):
        x_2d = x if x.ndim == 2 else x.view(-1, N)
        M = int(x_2d.shape[0])
        block_n = triton.next_power_of_2(N)
        _rmsnorm_inplace_kernel[(M,)](
            x_2d,
            weight,
            x_2d.stride(0),
            N,
            1.0 / float(N),
            float(eps),
            BLOCK_N=block_n,
        )
        return x
    out = _rmsnorm_pytorch(x, weight, eps)
    if _can_mutate_inplace(x) and _has_unique_element_storage(x) and (not _tensors_share_storage(x, weight)):
        x.copy_(out)
        return x
    return out


def fused_add_rmsnorm(a: torch.Tensor, b: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Fused `RMSNorm(a + b)` without materializing `a + b` in HBM (for SGSC `norm_f`/`norm_c`)."""
    N = int(a.shape[-1])
    if (
        _can_use_triton_inference(a)
        and b.is_cuda
        and weight.is_cuda
        and weight.ndim == 1
        and weight.shape[0] == N
        and a.shape == b.shape
        and a.dtype == b.dtype
        and N <= 8192
        and a.numel() > 0
        and weight.is_contiguous()
    ):
        a_in = a if (a.is_contiguous() or (a.ndim == 2 and a.stride(1) == 1)) else a.contiguous()
        b_in = b if (b.is_contiguous() or (b.ndim == 2 and b.stride(1) == 1)) else b.contiguous()
        a_2d = a_in if a_in.ndim == 2 else a_in.view(-1, N)
        b_2d = b_in if b_in.ndim == 2 else b_in.view(-1, N)
        M = int(a_2d.shape[0])
        y_2d = torch.empty((M, N), device=a.device, dtype=a.dtype)
        block_n = triton.next_power_of_2(N)
        _add_rmsnorm_oop_kernel[(M,)](
            a_2d,
            b_2d,
            weight,
            y_2d,
            a_2d.stride(0),
            b_2d.stride(0),
            y_2d.stride(0),
            N,
            1.0 / float(N),
            float(eps),
            BLOCK_N=block_n,
        )
        return y_2d.view(a.shape)
    return _rmsnorm_pytorch(a + b, weight, eps)


def fused_residual_rmsnorm_inplace(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    mutate_target: str = "delta",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused `sum_out = residual + delta` and `y_norm = RMSNorm(sum_out, weight, eps)`.

    Args:
      residual:      Residual stream tensor `[..., N]`.
      delta:         Sublayer residual delta `[..., N]` (typically freshly allocated `w_o(ctx)`).
      weight:        RMSNorm weight `[N]`.
      eps:           RMSNorm epsilon.
      mutate_target: `"delta"` (default, overwrites `delta` in-place so caller's `residual` is
                     strictly preserved!) or `"residual"` (overwrites `residual` in-place).
    """
    N = int(residual.shape[-1])
    no_alias = (not _tensors_share_storage(residual, delta)) and (not _tensors_share_storage(residual, weight)) and (
        not _tensors_share_storage(delta, weight)
    )
    if (
        _can_use_triton_inference(residual)
        and delta.is_cuda
        and weight.is_cuda
        and weight.ndim == 1
        and weight.shape[0] == N
        and residual.shape == delta.shape
        and residual.dtype == delta.dtype
        and N <= 8192
        and residual.numel() > 0
        and weight.is_contiguous()
        and no_alias
    ):
        if mutate_target == "residual" and _is_safe_inplace_2d_or_contig(residual):
            src = delta if (delta.is_contiguous() or (delta.ndim == 2 and delta.stride(1) == 1)) else delta.contiguous()
            dst = residual
        elif mutate_target == "delta" and _is_safe_inplace_2d_or_contig(delta):
            src = (
                residual
                if (residual.is_contiguous() or (residual.ndim == 2 and residual.stride(1) == 1))
                else residual.contiguous()
            )
            dst = delta
        else:
            src = None
            dst = None

        if src is not None and dst is not None:
            src_2d = src if src.ndim == 2 else src.view(-1, N)
            dst_2d = dst if dst.ndim == 2 else dst.view(-1, N)
            M = int(dst_2d.shape[0])
            y_2d = torch.empty((M, N), device=dst.device, dtype=dst.dtype)
            block_n = triton.next_power_of_2(N)
            _residual_rmsnorm_inplace_kernel[(M,)](
                src_2d,
                dst_2d,
                weight,
                y_2d,
                src_2d.stride(0),
                dst_2d.stride(0),
                y_2d.stride(0),
                N,
                1.0 / float(N),
                float(eps),
                BLOCK_N=block_n,
            )
            return dst, y_2d.view(dst.shape)

    sum_out = residual + delta
    y_norm = _rmsnorm_pytorch(sum_out, weight, eps)
    if no_alias and residual.shape == delta.shape and residual.dtype == delta.dtype:
        if mutate_target == "delta" and _can_mutate_inplace(delta) and _has_unique_element_storage(delta):
            delta.copy_(sum_out)
            return delta, y_norm
        if mutate_target == "residual" and _can_mutate_inplace(residual) and _has_unique_element_storage(residual):
            residual.copy_(sum_out)
            return residual, y_norm
    return sum_out, y_norm


# ---------------------------------------------------------------------------
# Kernel 2 Wrappers: 2D Concept-RoPE & Holographic RoPE (+ Gather)
# ---------------------------------------------------------------------------


def _can_layout_concept_rope(x: torch.Tensor, pos: torch.Tensor, dep: torch.Tensor) -> bool:
    """Check whether `(x, pos, dep)` maps cleanly to `[P, S, H, Dh]` with unit last stride on `x`."""
    if x.ndim not in (2, 3, 4) or x.stride(-1) != 1 or x.numel() == 0:
        return False
    Dh = int(x.shape[-1])
    if Dh % 2 != 0 or Dh > 512:
        return False
    return True


def fused_concept_rope_2d(
    x: torch.Tensor,
    concept_pos: torch.Tensor,
    scope_depth: torch.Tensor,
    theta_base: float = 10000.0,
    scope_period: float = 33.0,
    inverse: bool = False,
    inplace: bool = False,
) -> Optional[torch.Tensor]:
    """Execute Triton 2D Concept-RoPE on CUDA inference; returns `None` to signal PyTorch fallback."""
    if not (
        _can_use_triton_inference(x)
        and concept_pos.is_cuda
        and scope_depth.is_cuda
        and _can_layout_concept_rope(x, concept_pos, scope_depth)
    ):
        return None

    Dh = int(x.shape[-1])
    half = Dh // 2
    scope_pairs = max(1, half // 4)
    pos_pairs = half - scope_pairs
    pos_dim = max(pos_pairs * 2, 2)
    pos_log_scale = -2.0 * math.log(float(theta_base)) / float(pos_dim)
    scope_step = 2.0 * math.pi / float(scope_period)

    # Normalize into 4D view [P, S, H, Dh] and 2D views [P, S] for pos & dep without copying expanded tensors!
    if x.ndim == 4 and concept_pos.ndim == 2 and scope_depth.ndim == 2:
        P, S, H, _ = x.shape
        x4 = x
        pos2 = concept_pos.expand(P, S)
        dep2 = scope_depth.expand(P, S)
    elif x.ndim == 3 and concept_pos.ndim == 2 and scope_depth.ndim == 2:
        P, S, _ = x.shape
        H = 1
        x4 = x.unsqueeze(2)
        pos2 = concept_pos.expand(P, S)
        dep2 = scope_depth.expand(P, S)
    elif x.ndim == 3 and concept_pos.ndim == 1 and scope_depth.ndim == 1:
        P = 1
        S, H, _ = x.shape
        x4 = x.unsqueeze(0)
        pos2 = concept_pos.unsqueeze(0).expand(1, S)
        dep2 = scope_depth.unsqueeze(0).expand(1, S)
    elif x.ndim == 2 and concept_pos.ndim == 1 and scope_depth.ndim == 1:
        P = 1
        S = int(x.shape[0])
        H = 1
        x4 = x.view(1, S, 1, Dh)
        pos2 = concept_pos.unsqueeze(0)
        dep2 = scope_depth.unsqueeze(0)
    else:
        return None

    block_half = triton.next_power_of_2(half)
    block_h = min(16, triton.next_power_of_2(H))
    grid = (P * S,)

    if (
        inplace
        and _can_mutate_inplace(x)
        and _has_unique_element_storage(x)
        and (not _tensors_share_storage(x, concept_pos))
        and (not _tensors_share_storage(x, scope_depth))
    ):
        _concept_rope_2d_inplace_kernel[grid](
            x4,
            pos2,
            dep2,
            x4.stride(0),
            x4.stride(1),
            x4.stride(2),
            pos2.stride(0),
            pos2.stride(1),
            dep2.stride(0),
            dep2.stride(1),
            S,
            H,
            HALF=half,
            POS_PAIRS=pos_pairs,
            POS_LOG_SCALE=pos_log_scale,
            SCOPE_STEP=scope_step,
            INVERSE=bool(inverse),
            BLOCK_H=block_h,
            BLOCK_HALF=block_half,
        )
        return x

    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    out4 = out.view(P, S, H, Dh)
    _concept_rope_2d_oop_kernel[grid](
        x4,
        pos2,
        dep2,
        out4,
        x4.stride(0),
        x4.stride(1),
        x4.stride(2),
        pos2.stride(0),
        pos2.stride(1),
        dep2.stride(0),
        dep2.stride(1),
        out4.stride(0),
        out4.stride(1),
        out4.stride(2),
        S,
        H,
        HALF=half,
        POS_PAIRS=pos_pairs,
        POS_LOG_SCALE=pos_log_scale,
        SCOPE_STEP=scope_step,
        INVERSE=bool(inverse),
        BLOCK_H=block_h,
        BLOCK_HALF=block_half,
    )
    return out


def fused_holographic_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    *,
    period: float = 33.0,
    num_harmonics: int = 16,
    inverse: bool = False,
    max_pos: Optional[int] = None,
    cos_tbl: Optional[torch.Tensor] = None,
    sin_tbl: Optional[torch.Tensor] = None,
    inplace: bool = False,
) -> Optional[torch.Tensor]:
    """Execute Triton Holographic RoPE on CUDA inference; returns `None` for PyTorch fallback."""
    D = int(x.shape[-1])
    if not (
        _can_use_triton_inference(x)
        and positions.is_cuda
        and D % 2 == 0
        and D <= 4096
        and x.numel() > 0
        and positions.shape == x.shape[:-1]
    ):
        return None

    half = D // 2
    use_table = bool(max_pos is not None and cos_tbl is not None and sin_tbl is not None and not torch.is_floating_point(positions))
    if use_table:
        assert cos_tbl is not None and sin_tbl is not None and max_pos is not None
        if not (
            cos_tbl.is_cuda
            and sin_tbl.is_cuda
            and cos_tbl.ndim == 2
            and sin_tbl.shape == cos_tbl.shape
            and cos_tbl.stride(1) == 1
            and sin_tbl.stride(1) == 1
            and cos_tbl.stride(0) == sin_tbl.stride(0)
            and cos_tbl.shape[0] > int(max_pos)
            and cos_tbl.shape[1] >= half
        ):
            return None

    block_half = triton.next_power_of_2(half)
    pos_flat = positions.contiguous().view(-1)
    M = int(pos_flat.numel())
    dummy_tbl = cos_tbl if use_table else x
    dummy_sin = sin_tbl if use_table else x
    stride_tbl = int(cos_tbl.stride(0)) if (use_table and cos_tbl is not None) else 1
    max_pos_i = int(max_pos) if (use_table and max_pos is not None) else 0
    holo_step = 2.0 * math.pi / float(period)

    if inplace and _is_safe_inplace_2d_or_contig(x) and (not _tensors_share_storage(x, positions)):
        x_2d = x if x.ndim == 2 else x.view(M, D)
        _holo_rope_inplace_kernel[(M,)](
            x_2d,
            pos_flat,
            dummy_tbl,
            dummy_sin,
            x_2d.stride(0),
            stride_tbl,
            HALF=half,
            MAX_POS=max_pos_i,
            NUM_HARMONICS=int(num_harmonics),
            HOLO_STEP=holo_step,
            USE_TABLE=use_table,
            INVERSE=bool(inverse),
            BLOCK_HALF=block_half,
        )
        return x

    x_in = x if (x.is_contiguous() or (x.ndim == 2 and x.stride(1) == 1)) else x.contiguous()
    x_2d = x_in if x_in.ndim == 2 else x_in.view(M, D)
    out = torch.empty((M, D), device=x.device, dtype=x.dtype)
    _holo_rope_oop_kernel[(M,)](
        x_2d,
        pos_flat,
        dummy_tbl,
        dummy_sin,
        out,
        x_2d.stride(0),
        out.stride(0),
        stride_tbl,
        HALF=half,
        MAX_POS=max_pos_i,
        NUM_HARMONICS=int(num_harmonics),
        HOLO_STEP=holo_step,
        USE_TABLE=use_table,
        INVERSE=bool(inverse),
        BLOCK_HALF=block_half,
    )
    if inplace and _can_mutate_inplace(x) and _has_unique_element_storage(x) and (not _tensors_share_storage(x, positions)):
        x.copy_(out.view(x.shape))
        return x
    return out.view(x.shape)


def fused_gather_holographic_rope(
    seg_vals: torch.Tensor,
    byte_to_seg: torch.Tensor,
    positions: torch.Tensor,
    cos_tbl: torch.Tensor,
    sin_tbl: torch.Tensor,
    *,
    max_pos: int,
    inverse: bool = True,
) -> Optional[torch.Tensor]:
    """Fused `gather_seg_to_byte` (with S-trash zeroing) + `apply_holographic_rope` for PMDFlat."""
    if not (
        _can_use_triton_inference(seg_vals)
        and byte_to_seg.is_cuda
        and positions.is_cuda
        and cos_tbl.is_cuda
        and sin_tbl.is_cuda
        and seg_vals.ndim == 3
        and byte_to_seg.ndim == 2
        and positions.ndim == 2
        and cos_tbl.ndim == 2
        and sin_tbl.shape == cos_tbl.shape
        and seg_vals.stride(-1) == 1
        and cos_tbl.stride(1) == 1
        and sin_tbl.stride(1) == 1
        and cos_tbl.stride(0) == sin_tbl.stride(0)
        and seg_vals.numel() > 0
        and byte_to_seg.numel() > 0
    ):
        return None

    P, S, D = seg_vals.shape
    P_b, T = byte_to_seg.shape
    half = D // 2
    if (
        P_b != P
        or positions.shape != (P, T)
        or D % 2 != 0
        or D > 4096
        or int(max_pos) < 0
        or cos_tbl.shape[0] <= int(max_pos)
        or cos_tbl.shape[1] < half
    ):
        return None

    block_half = triton.next_power_of_2(half)
    out = torch.empty((P, T, D), device=seg_vals.device, dtype=seg_vals.dtype)
    _gather_holo_rope_kernel[(P * T,)](
        seg_vals,
        byte_to_seg,
        positions,
        cos_tbl,
        sin_tbl,
        out,
        seg_vals.stride(0),
        seg_vals.stride(1),
        byte_to_seg.stride(0),
        byte_to_seg.stride(1),
        positions.stride(0),
        positions.stride(1),
        out.stride(0),
        out.stride(1),
        cos_tbl.stride(0),
        T,
        S,
        HALF=half,
        MAX_POS=int(max_pos),
        INVERSE=bool(inverse),
        BLOCK_HALF=block_half,
    )
    return out


# ---------------------------------------------------------------------------
# Kernel 3 Wrappers: MoE SwiGLU & Atomic-Free Unpermute-Residual
# ---------------------------------------------------------------------------


def fused_swiglu_inplace_left(gu: torch.Tensor) -> torch.Tensor:
    """In-place row-local SwiGLU writing into left half `gu[:, :H]` on inference (CUDA & CPU/MPS).

    Returns a view `gu[:, :H]` (zero extra allocation on CUDA+Triton inference, exact left-half
    in-place semantics on CPU/MPS inference); returns safe out-of-place `silu(g) * u` when grad enabled.
    """
    H = int(gu.shape[-1]) // 2
    if (
        _can_use_triton_inference(gu)
        and gu.ndim == 2
        and gu.shape[1] == 2 * H
        and gu.numel() > 0
        and _is_safe_inplace_2d_or_contig(gu)
    ):
        M = int(gu.shape[0])
        grid = lambda meta: (M, triton.cdiv(H, meta["BLOCK_H"]))
        _swiglu_inplace_left_kernel[grid](gu, gu.stride(0), H)
        return gu[:, :H]
    g, u = gu.chunk(2, dim=-1)
    out = F.silu(g) * u
    if _can_mutate_inplace(gu) and gu.ndim == 2 and gu.shape[1] == 2 * H and _has_unique_element_storage(gu):
        left = gu[:, :H]
        left.copy_(out)
        return left
    return out


def fused_masked_swiglu(
    gu: torch.Tensor,
    active_row: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused masked SwiGLU `[M, 2H] -> [M, H]` contiguous (safe for `_grouped_mm` tail NaNs)."""
    H = int(gu.shape[-1]) // 2
    if (
        _can_use_triton_inference(gu)
        and gu.ndim == 2
        and gu.shape[1] == 2 * H
        and gu.numel() > 0
        and gu.stride(1) == 1
        and (active_row is None or (active_row.is_cuda and active_row.numel() == int(gu.shape[0])))
    ):
        M = int(gu.shape[0])
        has_mask = active_row is not None
        mask_1d = _as_u8_mask(active_row).reshape(M).contiguous() if (has_mask and active_row is not None) else gu
        out = torch.empty((M, H), device=gu.device, dtype=gu.dtype)
        grid = lambda meta: (M, triton.cdiv(H, meta["BLOCK_H"]))
        _masked_swiglu_kernel[grid](
            gu,
            mask_1d,
            out,
            gu.stride(0),
            out.stride(0),
            H,
            HAS_MASK=has_mask,
        )
        return out

    if active_row is not None:
        gu_safe = torch.where(active_row, gu, torch.zeros_like(gu))
        g, u = gu_safe.chunk(2, dim=-1)
        return torch.where(active_row, F.silu(g) * u, torch.zeros_like(g)).contiguous()
    g, u = gu.chunk(2, dim=-1)
    return (F.silu(g) * u).contiguous()


def fused_moe_unpermute_residual(
    x: torch.Tensor,
    y_shared: torch.Tensor,
    y_raw: torch.Tensor,
    perm: torch.Tensor,
    g_base: torch.Tensor,
    sample_mask: Optional[torch.Tensor] = None,
    *,
    inplace_x: bool = False,
) -> torch.Tensor:
    """Atomic-free MoE unpermute + 3-way residual add: `x + y_shared + sum_k g_base[n, k] * y_raw[inv_perm[n, k]]`."""
    N, D = x.shape
    top_k = int(g_base.shape[1])
    dev = x.device
    has_mask = sample_mask is not None
    no_alias_x = (not _tensors_share_storage(x, y_shared)) and (not _tensors_share_storage(x, y_raw))

    if (
        _can_use_triton_inference(x)
        and y_shared.is_cuda
        and y_raw.is_cuda
        and perm.is_cuda
        and g_base.is_cuda
        and (not has_mask or (sample_mask is not None and sample_mask.is_cuda and sample_mask.numel() == N))
        and x.ndim == 2
        and y_shared.shape == (N, D)
        and y_raw.shape == (N * top_k, D)
        and perm.ndim == 1
        and perm.numel() == N * top_k
        and g_base.shape == (N, top_k)
        and x.dtype == y_shared.dtype == y_raw.dtype
        and x.stride(1) == 1
        and y_shared.stride(1) == 1
        and y_raw.stride(1) == 1
        and top_k in (1, 2, 4, 8)
        and N > 0
        and D > 0
    ):
        inv_perm = torch.empty_like(perm)
        inv_perm.scatter_(0, perm, torch.arange(perm.numel(), device=dev, dtype=perm.dtype))
        g_flat = g_base.contiguous().view(-1)
        mask_1d = _as_u8_mask(sample_mask).reshape(N).contiguous() if (has_mask and sample_mask is not None) else x

        grid = lambda meta: (N, triton.cdiv(D, meta["BLOCK_D"]))
        if inplace_x and no_alias_x and _is_safe_inplace_2d_or_contig(x):
            _moe_unpermute_residual_inplace_kernel[grid](
                x,
                y_shared,
                y_raw,
                inv_perm,
                g_flat,
                mask_1d,
                x.stride(0),
                y_shared.stride(0),
                y_raw.stride(0),
                D,
                TOP_K=top_k,
                HAS_MASK=has_mask,
            )
            return x

        out = torch.empty((N, D), device=dev, dtype=x.dtype)
        _moe_unpermute_residual_oop_kernel[grid](
            x,
            y_shared,
            y_raw,
            inv_perm,
            g_flat,
            mask_1d,
            out,
            x.stride(0),
            y_shared.stride(0),
            y_raw.stride(0),
            out.stride(0),
            D,
            TOP_K=top_k,
            HAS_MASK=has_mask,
        )
        return out

    # Exact pure PyTorch fallback (also used during training / autograd)
    tok_sorted = torch.div(perm, top_k, rounding_mode="floor")
    if sample_mask is not None:
        pair_active = sample_mask.bool().view(N, 1).expand(N, top_k).reshape(-1)
        active_row = pair_active[perm].unsqueeze(-1)
        y_sorted = torch.where(active_row, y_raw, torch.zeros_like(y_raw))
        gate_sorted = torch.where(
            active_row,
            g_base.reshape(-1)[perm].unsqueeze(-1),
            torch.zeros((N * top_k, 1), device=dev, dtype=torch.float32),
        )
    else:
        y_sorted = y_raw
        gate_sorted = g_base.reshape(-1)[perm].unsqueeze(-1)
    y_routed = (
        torch.zeros((N, D), device=dev, dtype=torch.float32)
        .index_add(0, tok_sorted, y_sorted.float() * gate_sorted)
        .to(x.dtype)
    )
    out = x + y_shared + y_routed
    if inplace_x and no_alias_x and _can_mutate_inplace(x) and _has_unique_element_storage(x):
        x.copy_(out)
        return x
    return out


# ---------------------------------------------------------------------------
# Kernel 4 Wrappers: Flash-Style Online Softmax Window (+ Graph + Sink) & CopyRing
# ---------------------------------------------------------------------------


def fused_window_graph_attn(
    q_rot: torch.Tensor,
    k_rot: torch.Tensor,
    v_win: torch.Tensor,
    seg_doc_id: torch.Tensor,
    seg_valid: torch.Tensor,
    *,
    window_size: int,
    scale: float,
    strict_past: bool,
    scores_g: Optional[torch.Tensor] = None,
    v_g: Optional[torch.Tensor] = None,
    b_sink: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Flash-style online softmax for PreG1 (L1) & UnifiedWindowGraph (L4/L6) on CUDA inference.

    Returns `[P, S, H, Dh]` on CUDA+Triton inference, or `None` to signal PyTorch chunked fallback.
    """
    if not (
        _can_use_triton_inference(q_rot)
        and k_rot.is_cuda
        and v_win.is_cuda
        and seg_doc_id.is_cuda
        and seg_valid.is_cuda
        and q_rot.ndim == 4
        and q_rot.shape == k_rot.shape == v_win.shape
        and q_rot.dtype == k_rot.dtype == v_win.dtype
        and q_rot.stride(-1) == 1
        and k_rot.stride(-1) == 1
        and v_win.stride(-1) == 1
    ):
        return None

    P, S, H, Dh = q_rot.shape
    if Dh > 128 or S == 0 or P == 0 or seg_doc_id.shape != (P, S) or seg_valid.shape != (P, S):
        return None

    has_graph = scores_g is not None and v_g is not None
    has_sink = b_sink is not None
    if (scores_g is None) != (v_g is None):
        return None
    k_graph = int(scores_g.shape[-1]) if (has_graph and scores_g is not None) else 0
    if has_graph:
        assert scores_g is not None and v_g is not None
        if not (
            scores_g.is_cuda
            and v_g.is_cuda
            and scores_g.shape == (P, S, H, k_graph)
            and v_g.shape == (P, S, H, k_graph, Dh)
            and v_g.stride(-1) == 1
            and 0 < k_graph <= 16
        ):
            return None
    if has_sink:
        assert b_sink is not None
        if not (b_sink.is_cuda and b_sink.numel() == H):
            return None

    block_d = _next_pow2_min(Dh, 16)
    use_ieee_dot = _use_ieee_dot_for_tensor(q_rot)
    out = torch.empty((P, S, H, Dh), device=q_rot.device, dtype=q_rot.dtype)

    val_u8 = _as_u8_mask(seg_valid)
    sg_arg = scores_g if has_graph else q_rot
    vg_arg = v_g if has_graph else q_rot
    sink_arg = b_sink.reshape(H).contiguous() if (has_sink and b_sink is not None) else q_rot

    grid = lambda meta: (triton.cdiv(S, meta["BLOCK_M"]), P * H)
    _unified_window_graph_attn_kernel[grid](
        q_rot,
        k_rot,
        v_win,
        seg_doc_id,
        val_u8,
        sg_arg,
        vg_arg,
        sink_arg,
        out,
        q_rot.stride(0),
        q_rot.stride(1),
        q_rot.stride(2),
        k_rot.stride(0),
        k_rot.stride(1),
        k_rot.stride(2),
        v_win.stride(0),
        v_win.stride(1),
        v_win.stride(2),
        seg_doc_id.stride(0),
        seg_doc_id.stride(1),
        val_u8.stride(0),
        val_u8.stride(1),
        sg_arg.stride(0) if has_graph else 0,
        sg_arg.stride(1) if has_graph else 0,
        sg_arg.stride(2) if has_graph else 0,
        sg_arg.stride(3) if has_graph else 0,
        vg_arg.stride(0) if has_graph else 0,
        vg_arg.stride(1) if has_graph else 0,
        vg_arg.stride(2) if has_graph else 0,
        vg_arg.stride(3) if has_graph else 0,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        S,
        H,
        float(scale),
        D_HEAD=Dh,
        BLOCK_D=block_d,
        WINDOW_SIZE=int(window_size),
        STRICT_PAST=bool(strict_past),
        K_GRAPH=k_graph,
        HAS_SINK=bool(has_sink),
        USE_IEEE_DOT=use_ieee_dot,
    )
    return out


def fused_copy_ring_attn(
    q_rot: torch.Tensor,
    k_rot: torch.Tensor,
    f_stem: torch.Tensor,
    seg_doc_id: torch.Tensor,
    b_sink: torch.Tensor,
    *,
    window_size: int,
    scale: float,
) -> Optional[torch.Tensor]:
    """Flash-style online softmax for `HolographicCopyRing` (`1 <= Δs <= W` + sink + head mean)."""
    if not (
        _can_use_triton_inference(q_rot)
        and k_rot.is_cuda
        and f_stem.is_cuda
        and seg_doc_id.is_cuda
        and b_sink.is_cuda
        and q_rot.ndim == 4
        and q_rot.shape == k_rot.shape
        and q_rot.dtype == k_rot.dtype == f_stem.dtype
        and q_rot.stride(-1) == 1
        and k_rot.stride(-1) == 1
        and f_stem.stride(-1) == 1
    ):
        return None

    P, S, H, d_k = q_rot.shape
    d_s = int(f_stem.shape[-1])
    if (
        f_stem.shape != (P, S, d_s)
        or seg_doc_id.shape != (P, S)
        or b_sink.numel() != H
        or d_k > 128
        or d_s > 512
        or S == 0
        or P == 0
    ):
        return None

    block_dk = _next_pow2_min(d_k, 16)
    block_ds = _next_pow2_min(d_s, 16)
    use_ieee_dot = _use_ieee_dot_for_tensor(q_rot)
    sink_c = b_sink.reshape(H).contiguous()
    out = torch.empty((P, S, d_s), device=f_stem.device, dtype=f_stem.dtype)

    grid = lambda meta: (triton.cdiv(S, meta["BLOCK_M"]), P)
    _copy_ring_attn_kernel[grid](
        q_rot,
        k_rot,
        f_stem,
        seg_doc_id,
        sink_c,
        out,
        q_rot.stride(0),
        q_rot.stride(1),
        q_rot.stride(2),
        k_rot.stride(0),
        k_rot.stride(1),
        k_rot.stride(2),
        f_stem.stride(0),
        f_stem.stride(1),
        seg_doc_id.stride(0),
        seg_doc_id.stride(1),
        out.stride(0),
        out.stride(1),
        S,
        float(scale),
        1.0 / float(H),
        H=H,
        D_K=d_k,
        BLOCK_DK=block_dk,
        D_S=d_s,
        BLOCK_DS=block_ds,
        WINDOW_SIZE=int(window_size),
        USE_IEEE_DOT=use_ieee_dot,
    )
    return out


# ---------------------------------------------------------------------------
# Kernel 5 Wrapper: ContractiveGraphCarrier Fused State Update
# ---------------------------------------------------------------------------


def fused_carrier_state_update(
    slots_pre: torch.Tensor,
    edges_pre: torch.Tensor,
    occ_pre: torch.Tensor,
    pinned_pre: torch.Tensor,
    rho_tilde: torch.Tensor,
    u_in_f: torch.Tensor,
    s_merged: torch.Tensor,
    lam: torch.Tensor,
    e_out_cand: torch.Tensor,
    e_in_cand: torch.Tensor,
    k_star: torch.Tensor,
    k_cold: torch.Tensor,
    u_star: torch.Tensor,
    v_star: torch.Tensor,
    g_assim: torch.Tensor,
    sigma_full: torch.Tensor,
    rho_or: torch.Tensor,
    eta_e: torch.Tensor,
    valid_b: torch.Tensor,
    *,
    pin_trig: Optional[torch.Tensor],
    pin_enabled: bool,
    occ_min: float,
    occ_max: float,
    write_occ: float,
    edge_decay: float,
    eps: float,
    inplace: bool = False,
) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Fused Stage 1 + 2A + 2B + Slot-0 Pinning + valid-freeze for `ContractiveGraphCarrier`.

    When `inplace=True` (for owned state buffers), mutates `slots_pre`, `edges_pre`, `occ_pre`,
    `pinned_pre` directly in-place with zero cross-block race.
    When `inplace=False` (used when `prior_state` / `evict_target` must remain intact), writes fresh
    next-state buffers so `slots_pre` stays bit-exact untouched.
    Returns `None` to signal PyTorch fallback on CPU/MPS or when autograd is enabled.
    """
    if not (
        _can_use_triton_inference(slots_pre)
        and edges_pre.is_cuda
        and occ_pre.is_cuda
        and pinned_pre.is_cuda
        and rho_tilde.is_cuda
        and u_in_f.is_cuda
        and s_merged.is_cuda
        and lam.is_cuda
        and e_out_cand.is_cuda
        and e_in_cand.is_cuda
        and k_star.is_cuda
        and k_cold.is_cuda
        and u_star.is_cuda
        and v_star.is_cuda
        and g_assim.is_cuda
        and sigma_full.is_cuda
        and rho_or.is_cuda
        and eta_e.is_cuda
        and valid_b.is_cuda
        and slots_pre.ndim == 3
        and edges_pre.ndim == 4
        and occ_pre.ndim == 2
        and slots_pre.stride(-1) == 1
        and edges_pre.stride(-1) == 1
        and occ_pre.stride(-1) == 1
    ):
        return None

    P, K, D = slots_pre.shape
    d_r = int(edges_pre.shape[-1])
    if (
        K > 16
        or D > 2048
        or P == 0
        or edges_pre.shape != (P, K, K, d_r)
        or occ_pre.shape != (P, K)
        or pinned_pre.shape != (P,)
        or rho_tilde.shape != (P, K)
        or u_in_f.shape != (P, D)
        or s_merged.shape != (P, D)
        or lam.shape != (P, K)
        or e_out_cand.shape != (P, K, d_r)
        or e_in_cand.shape != (P, K, d_r)
        or k_star.numel() != P
        or k_cold.numel() != P
        or u_star.numel() != P
        or v_star.numel() != P
        or g_assim.numel() != P
        or sigma_full.numel() != P
        or rho_or.numel() != P
        or valid_b.numel() != P
    ):
        return None
    has_pin_trig = bool(pin_enabled and pin_trig is not None)
    if has_pin_trig and (pin_trig is None or (not pin_trig.is_cuda) or pin_trig.numel() != P):
        return None

    block_k = _next_pow2_min(K, 4)
    block_d = triton.next_power_of_2(D)

    rho_t = rho_tilde if rho_tilde.stride(-1) == 1 else rho_tilde.contiguous()
    u_in_c = u_in_f if u_in_f.stride(-1) == 1 else u_in_f.contiguous()
    s_mrg_c = s_merged if s_merged.stride(-1) == 1 else s_merged.contiguous()
    lam_c = lam if lam.stride(-1) == 1 else lam.contiguous()
    eo_c = e_out_cand if e_out_cand.is_contiguous() else e_out_cand.contiguous()
    ei_c = e_in_cand if e_in_cand.is_contiguous() else e_in_cand.contiguous()
    ks_c = k_star.view(P) if k_star.is_contiguous() else k_star.reshape(P).contiguous()
    kc_c = k_cold.view(P) if k_cold.is_contiguous() else k_cold.reshape(P).contiguous()
    us_c = u_star.view(P) if u_star.is_contiguous() else u_star.reshape(P).contiguous()
    vs_c = v_star.view(P) if v_star.is_contiguous() else v_star.reshape(P).contiguous()
    ga_c = g_assim.view(P) if g_assim.is_contiguous() else g_assim.reshape(P).contiguous()
    sf_c = sigma_full.view(P) if sigma_full.is_contiguous() else sigma_full.reshape(P).contiguous()
    ro_c = rho_or.view(P) if rho_or.is_contiguous() else rho_or.reshape(P).contiguous()
    eta_c = eta_e.view(()) if eta_e.is_contiguous() else eta_e.reshape(()).contiguous()
    val_raw = _as_u8_mask(valid_b)
    val_u8 = val_raw.view(P) if val_raw.is_contiguous() else val_raw.reshape(P).contiguous()
    if has_pin_trig and pin_trig is not None:
        pt_raw = _as_u8_mask(pin_trig)
        pt_u8 = pt_raw.view(P) if pt_raw.is_contiguous() else pt_raw.reshape(P).contiguous()
    else:
        pt_u8 = val_u8

    can_inplace = (
        inplace
        and _can_mutate_inplace(slots_pre)
        and _can_mutate_inplace(edges_pre)
        and _can_mutate_inplace(occ_pre)
        and _can_mutate_inplace(pinned_pre)
        and slots_pre.is_contiguous()
        and edges_pre.is_contiguous()
        and occ_pre.is_contiguous()
        and pinned_pre.is_contiguous()
        and pinned_pre.dtype == torch.bool
    )

    if can_inplace:
        pinned_u8 = pinned_pre.view(torch.uint8)
        _carrier_slots_occ_inplace_kernel[(P,)](
            slots_pre,
            occ_pre,
            pinned_u8,
            rho_t,
            u_in_c,
            s_mrg_c,
            lam_c,
            ks_c,
            kc_c,
            us_c,
            vs_c,
            ga_c,
            sf_c,
            ro_c,
            val_u8,
            pt_u8,
            slots_pre.stride(0),
            slots_pre.stride(1),
            occ_pre.stride(0),
            rho_t.stride(0),
            u_in_c.stride(0),
            s_mrg_c.stride(0),
            lam_c.stride(0),
            float(occ_min),
            float(occ_max),
            float(write_occ),
            float(eps),
            K=K,
            D=D,
            BLOCK_K=block_k,
            BLOCK_D=block_d,
            PIN_ENABLED=bool(pin_enabled),
            HAS_PIN_TRIG=has_pin_trig,
        )
        _carrier_edges_inplace_kernel[(P, d_r)](
            edges_pre,
            eo_c,
            ei_c,
            ks_c,
            kc_c,
            us_c,
            vs_c,
            ga_c,
            sf_c,
            eta_c,
            val_u8,
            edges_pre.stride(0),
            edges_pre.stride(1),
            edges_pre.stride(2),
            eo_c.stride(0),
            eo_c.stride(1),
            float(edge_decay),
            K=K,
            BLOCK_K=block_k,
        )
        return slots_pre, edges_pre, occ_pre, pinned_pre

    slots_out = torch.empty((P, K, D), device=slots_pre.device, dtype=slots_pre.dtype)
    edges_out = torch.empty((P, K, K, d_r), device=edges_pre.device, dtype=edges_pre.dtype)
    occ_out = torch.empty((P, K), device=occ_pre.device, dtype=torch.float32)
    pinned_out_b = torch.empty((P,), device=pinned_pre.device, dtype=torch.bool)
    pinned_out_u8 = pinned_out_b.view(torch.uint8)
    pin_pre_raw = _as_u8_mask(pinned_pre)
    pin_pre_u8 = pin_pre_raw.view(P) if pin_pre_raw.is_contiguous() else pin_pre_raw.reshape(P).contiguous()

    _carrier_slots_occ_oop_kernel[(P,)](
        slots_pre,
        occ_pre,
        rho_t,
        u_in_c,
        s_mrg_c,
        lam_c,
        ks_c,
        kc_c,
        us_c,
        vs_c,
        ga_c,
        sf_c,
        ro_c,
        val_u8,
        pin_pre_u8,
        pt_u8,
        slots_out,
        occ_out,
        pinned_out_u8,
        slots_pre.stride(0),
        slots_pre.stride(1),
        slots_out.stride(0),
        slots_out.stride(1),
        occ_pre.stride(0),
        occ_out.stride(0),
        rho_t.stride(0),
        u_in_c.stride(0),
        s_mrg_c.stride(0),
        lam_c.stride(0),
        float(occ_min),
        float(occ_max),
        float(write_occ),
        float(eps),
        K=K,
        D=D,
        BLOCK_K=block_k,
        BLOCK_D=block_d,
        PIN_ENABLED=bool(pin_enabled),
        HAS_PIN_TRIG=has_pin_trig,
    )
    _carrier_edges_oop_kernel[(P, d_r)](
        edges_pre,
        eo_c,
        ei_c,
        ks_c,
        kc_c,
        us_c,
        vs_c,
        ga_c,
        sf_c,
        eta_c,
        val_u8,
        edges_out,
        edges_pre.stride(0),
        edges_pre.stride(1),
        edges_pre.stride(2),
        edges_out.stride(0),
        edges_out.stride(1),
        edges_out.stride(2),
        eo_c.stride(0),
        eo_c.stride(1),
        float(edge_decay),
        K=K,
        BLOCK_K=block_k,
    )
    return slots_out, edges_out, occ_out, pinned_out_b


__all__ = [
    "HAS_TRITON",
    "is_triton_fused_enabled",
    "set_triton_fused_enabled",
    "triton_fused_override",
    "_can_mutate_inplace",
    "_has_unique_element_storage",
    "_tensors_share_storage",
    "_as_u8_mask",
    "fused_rmsnorm",
    "fused_rmsnorm_inplace",
    "fused_add_rmsnorm",
    "fused_residual_rmsnorm_inplace",
    "fused_concept_rope_2d",
    "fused_holographic_rope",
    "fused_gather_holographic_rope",
    "fused_swiglu_inplace_left",
    "fused_masked_swiglu",
    "fused_moe_unpermute_residual",
    "fused_window_graph_attn",
    "fused_copy_ring_attn",
    "fused_carrier_state_update",
]
