"""Training-Enabled Triton Forward + Backward `torch.library.custom_op` Suite (Stage 1-3 Acceleration).

Extends `dcpa.ops.triton_fused` (inference fast paths) with full analytical forward + backward
Triton kernels registered via `torch.library.custom_op` + `register_fake` + `register_autograd`
so they work seamlessly in:
  1. Eager CUDA training (BF16 / FP16 / FP32)
  2. `torch.compile(..., fullgraph=True, dynamic=False)` (zero graph breaks!)
  3. Local macOS CPU / MPS development (exact pure PyTorch fallback, zero CUDA calls)

Implemented Training Ops:
  - Op 1 (`dcpa::flash_win_graph_fwd` / `bwd`):
      FlashAttention-2 online softmax forward (saving compact `LSE [P, S, H]`) + atomic-free
      analytical backward (`dQ, dK, dV, dScores_g, dV_g, dSink`) for `PreG1CorticalLayer` (L1)
      and `UnifiedWindowGraphCorticalLayer` (L4/L6). Eliminates `2W` KV copies & 265-col softmax!
  - Op 2 (`dcpa::flash_copy_ring_fwd` / `bwd`):
      FlashAttention-2 forward + atomic-free analytical backward (recomputing exact per-head `D_h`
      without materializing `[P, S, H, d_s]`) for `HolographicCopyRing`.
  - Op 3 (`dcpa::fused_cosine_ce_fwd` / `bwd`):
      Fused row-L2-normalized cosine linear (`V = 256`) + Cross-Entropy for `SGSCFlat` & `PMDFlat`,
      eliminating 2 x 134 MiB `[P, T, 256]` FP32 logit buffers in Stage 1-3 training!
  - Op 4 (`dcpa::fused_rmsnorm_fwd` / `bwd`, `dcpa::fused_masked_swiglu_fwd` / `bwd`,
          `dcpa::fused_moe_unperm_res_fwd` / `bwd`):
      Training-enabled atomic-free RMSNorm, NaN-safe masked SwiGLU, and MoE unpermute+residual ops.
  - Op 5 (`dcpa::static_lif_discrete`):
      Single-pass per-lane Triton kernel replacing 16-step window + log2(T) pointer-doubling
      scatter/gather passes in `static_lif_scan` (zero backward needed: discrete no_grad spikes).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

from dcpa.ops.fp32 import fp32_island
from dcpa.ops.triton_fused import (
    HAS_TRITON,
    _as_u8_mask,
    _next_pow2_min,
    _use_ieee_dot_for_tensor,
    is_triton_fused_enabled,
)

if HAS_TRITON:
    import triton
    import triton.language as tl

    from dcpa.ops.triton_fused import _tl_dot_safe, _tl_silu_f32


def _use_triton_train_cuda(t: torch.Tensor) -> bool:
    """Return True if Triton custom_op kernels should execute for CUDA tensor `t` (train or eval)."""
    return bool(HAS_TRITON and is_triton_fused_enabled() and t.is_cuda)


# ===========================================================================
# Triton JIT Kernels (Forward + Backward, defined strictly when Triton exists)
# ===========================================================================

if HAS_TRITON:
    _FLASH_FWD_CONFIGS = [
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 32}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=8, num_stages=2),
    ]

    _FLASH_BWD_CONFIGS = [
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 32}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64}, num_warps=8, num_stages=2),
    ]

    _COPY_TRAIN_CONFIGS = [
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 16}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 32}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_warps=4, num_stages=2),
    ]

    @triton.jit
    def _flash_bwd_preprocess_di_kernel(
        do_ptr,
        out_ptr,
        di_ptr,
        stride_do_p,
        stride_do_s,
        stride_do_h,
        stride_o_p,
        stride_o_s,
        stride_o_h,
        stride_di_p,
        stride_di_s,
        S,
        H,
        D_HEAD: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """1-pass FP16/BF16 -> FP32 dot product `di[p, s, h] = sum_d(dO * O)` (saves 480 MiB HBM traffic!)."""
        pid_s = tl.program_id(0).to(tl.int64)
        pid_ph = tl.program_id(1).to(tl.int64)
        pid_p = pid_ph // H
        pid_h = pid_ph % H
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D_HEAD

        do_row = tl.load(
            do_ptr + pid_p * stride_do_p + pid_s * stride_do_s + pid_h * stride_do_h + offs_d,
            mask=mask_d,
            other=0.0,
        ).to(tl.float32)
        o_row = tl.load(
            out_ptr + pid_p * stride_o_p + pid_s * stride_o_s + pid_h * stride_o_h + offs_d,
            mask=mask_d,
            other=0.0,
        ).to(tl.float32)
        di_val = tl.sum(do_row * o_row, axis=0)
        tl.store(di_ptr + pid_p * stride_di_p + pid_s * stride_di_s + pid_h, di_val)

    # -----------------------------------------------------------------------
    # Op 1: Flash Window + Graph + Sink Forward (with LSE) & Analytical Backward
    # -----------------------------------------------------------------------

    @triton.autotune(configs=_FLASH_FWD_CONFIGS, key=["S", "D_HEAD", "K_GRAPH", "WINDOW_SIZE"])
    @triton.jit
    def _flash_win_graph_fwd_lse_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        doc_ptr,
        val_ptr,
        scores_g_ptr,
        vg_ptr,
        sink_ptr,
        out_ptr,
        lse_ptr,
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
        stride_lse_p,
        stride_lse_s,
        stride_lse_h,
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

        l_safe = tl.maximum(l_i, 1.0e-20)
        out = acc / l_safe[:, None]
        lse = m_i + tl.log(l_safe)

        o_ptrs = (
            out_ptr
            + pid_p * stride_o_p
            + offs_m[:, None].to(tl.int64) * stride_o_s
            + pid_h * stride_o_h
            + offs_d[None, :]
        )
        tl.store(o_ptrs, out.to(out_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_d[None, :])
        lse_ptrs = lse_ptr + pid_p * stride_lse_p + offs_m.to(tl.int64) * stride_lse_s + pid_h * stride_lse_h
        tl.store(lse_ptrs, lse, mask=mask_m)

    @triton.autotune(
        configs=_FLASH_BWD_CONFIGS,
        key=["S", "D_HEAD", "K_GRAPH", "WINDOW_SIZE"],
        reset_to_zero=["dsink_part_ptr"],
    )
    @triton.jit
    def _flash_win_graph_bwd_dq_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        do_ptr,
        lse_ptr,
        di_ptr,
        doc_ptr,
        val_ptr,
        scores_g_ptr,
        vg_ptr,
        sink_ptr,
        dq_ptr,
        dsg_ptr,
        dvg_ptr,
        dsink_part_ptr,
        stride_q_p,
        stride_q_s,
        stride_q_h,
        stride_k_p,
        stride_k_s,
        stride_k_h,
        stride_v_p,
        stride_v_s,
        stride_v_h,
        stride_do_p,
        stride_do_s,
        stride_do_h,
        stride_lse_p,
        stride_lse_s,
        stride_lse_h,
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
        stride_dq_p,
        stride_dq_s,
        stride_dq_h,
        stride_dsg_p,
        stride_dsg_s,
        stride_dsg_h,
        stride_dsg_k,
        stride_dvg_p,
        stride_dvg_s,
        stride_dvg_h,
        stride_dvg_k,
        stride_dsp_p,
        stride_dsp_h,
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
        """Atomic-free backward Pass 1: computes `dQ`, `dScores_g`, `dV_g`, and block-local `dSink`."""
        pid_m = tl.program_id(0)
        pid_ph = tl.program_id(1)
        pid_p = (pid_ph // H).to(tl.int64)
        pid_h = (pid_ph % H).to(tl.int64)

        q_start = pid_m * BLOCK_M
        offs_m = q_start + tl.arange(0, BLOCK_M)
        mask_m = offs_m < S
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D_HEAD

        q = tl.load(
            q_ptr + pid_p * stride_q_p + offs_m[:, None].to(tl.int64) * stride_q_s + pid_h * stride_q_h + offs_d[None, :],
            mask=mask_m[:, None] & mask_d[None, :],
            other=0.0,
        )
        do = tl.load(
            do_ptr + pid_p * stride_do_p + offs_m[:, None].to(tl.int64) * stride_do_s + pid_h * stride_do_h + offs_d[None, :],
            mask=mask_m[:, None] & mask_d[None, :],
            other=0.0,
        )
        lse = tl.load(
            lse_ptr + pid_p * stride_lse_p + offs_m.to(tl.int64) * stride_lse_s + pid_h * stride_lse_h,
            mask=mask_m,
            other=0.0,
        ).to(tl.float32)
        di = tl.load(
            di_ptr + pid_p * stride_lse_p + offs_m.to(tl.int64) * stride_lse_s + pid_h * stride_lse_h,
            mask=mask_m,
            other=0.0,
        ).to(tl.float32)
        doc_q = tl.load(doc_ptr + pid_p * stride_doc_p + offs_m.to(tl.int64) * stride_doc_s, mask=mask_m, other=-1)
        val_q_raw = tl.load(val_ptr + pid_p * stride_val_p + offs_m.to(tl.int64) * stride_val_s, mask=mask_m, other=0)
        val_q = val_q_raw != 0
        not_val_q = val_q_raw == 0

        dq_acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)
        k_lo = tl.maximum(0, q_start - WINDOW_SIZE)
        q_end = tl.minimum(S, q_start + BLOCK_M)
        k_base = k_ptr + pid_p * stride_k_p + pid_h * stride_k_h
        v_base = v_ptr + pid_p * stride_v_p + pid_h * stride_v_h
        doc_base = doc_ptr + pid_p * stride_doc_p

        for k_start in range(k_lo, q_end, BLOCK_N):
            offs_n = k_start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < S

            k_tile = tl.load(
                k_base + offs_n[:, None].to(tl.int64) * stride_k_s + offs_d[None, :],
                mask=mask_n[:, None] & mask_d[None, :],
                other=0.0,
            )
            v_tile = tl.load(
                v_base + offs_n[:, None].to(tl.int64) * stride_v_s + offs_d[None, :],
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

            p_ij = tl.where(valid_tile, tl.exp(tl.where(valid_tile, s_ij - lse[:, None], -1.0e20)), 0.0)
            dp_ij = _tl_dot_safe(do, tl.trans(v_tile), USE_IEEE_DOT).to(tl.float32)
            ds_ij = p_ij * (dp_ij - di[:, None]) * scale
            dq_acc = dq_acc + _tl_dot_safe(ds_ij.to(k_tile.dtype), k_tile, USE_IEEE_DOT).to(tl.float32)

        tl.store(
            dq_ptr + pid_p * stride_dq_p + offs_m[:, None].to(tl.int64) * stride_dq_s + pid_h * stride_dq_h + offs_d[None, :],
            dq_acc.to(dq_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_d[None, :],
        )

        if K_GRAPH > 0:
            do_f32 = do.to(tl.float32)
            sg_base = scores_g_ptr + pid_p * stride_sg_p + offs_m.to(tl.int64) * stride_sg_s + pid_h * stride_sg_h
            vg_base = (
                vg_ptr
                + pid_p * stride_vg_p
                + offs_m[:, None].to(tl.int64) * stride_vg_s
                + pid_h * stride_vg_h
                + offs_d[None, :]
            )
            dsg_base = dsg_ptr + pid_p * stride_dsg_p + offs_m.to(tl.int64) * stride_dsg_s + pid_h * stride_dsg_h
            dvg_base = (
                dvg_ptr
                + pid_p * stride_dvg_p
                + offs_m[:, None].to(tl.int64) * stride_dvg_s
                + pid_h * stride_dvg_h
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
                p_g = tl.where(mask_m, tl.exp(tl.where(mask_m, sg - lse, -1.0e20)), 0.0)
                dp_g = tl.sum(do_f32 * vg, axis=1)
                ds_g = p_g * (dp_g - di)
                tl.store(dsg_base + kg * stride_dsg_k, ds_g, mask=mask_m)
                dv_g = p_g[:, None] * do_f32
                tl.store(
                    dvg_base + kg * stride_dvg_k,
                    dv_g.to(dvg_ptr.dtype.element_ty),
                    mask=mask_m[:, None] & mask_d[None, :],
                )

        if HAS_SINK:
            b_s = tl.maximum(tl.load(sink_ptr + pid_h).to(tl.float32), -1.0e20)
            p_sink = tl.where(mask_m, tl.exp(tl.where(mask_m, b_s - lse, -1.0e20)), 0.0)
            dsink_blk = tl.sum(-p_sink * di, axis=0)
            tl.store(dsink_part_ptr + pid_p * stride_dsp_p + pid_h * stride_dsp_h + pid_m.to(tl.int64), dsink_blk)

    @triton.autotune(configs=_FLASH_BWD_CONFIGS, key=["S", "D_HEAD", "WINDOW_SIZE"])
    @triton.jit
    def _flash_win_graph_bwd_dkv_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        do_ptr,
        lse_ptr,
        di_ptr,
        doc_ptr,
        val_ptr,
        dk_ptr,
        dv_ptr,
        stride_q_p,
        stride_q_s,
        stride_q_h,
        stride_k_p,
        stride_k_s,
        stride_k_h,
        stride_v_p,
        stride_v_s,
        stride_v_h,
        stride_do_p,
        stride_do_s,
        stride_do_h,
        stride_lse_p,
        stride_lse_s,
        stride_lse_h,
        stride_doc_p,
        stride_doc_s,
        stride_val_p,
        stride_val_s,
        stride_dk_p,
        stride_dk_s,
        stride_dk_h,
        stride_dv_p,
        stride_dv_s,
        stride_dv_h,
        S,
        H,
        scale,
        D_HEAD: tl.constexpr,
        BLOCK_D: tl.constexpr,
        WINDOW_SIZE: tl.constexpr,
        STRICT_PAST: tl.constexpr,
        USE_IEEE_DOT: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Atomic-free backward Pass 2 (KV-parallel): computes `dK` and `dV` over `[k, k+W]` queries."""
        pid_n = tl.program_id(0)
        pid_ph = tl.program_id(1)
        pid_p = (pid_ph // H).to(tl.int64)
        pid_h = (pid_ph % H).to(tl.int64)

        k_start = pid_n * BLOCK_N
        offs_n = k_start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < S
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D_HEAD

        k_tile = tl.load(
            k_ptr + pid_p * stride_k_p + offs_n[:, None].to(tl.int64) * stride_k_s + pid_h * stride_k_h + offs_d[None, :],
            mask=mask_n[:, None] & mask_d[None, :],
            other=0.0,
        )
        v_tile = tl.load(
            v_ptr + pid_p * stride_v_p + offs_n[:, None].to(tl.int64) * stride_v_s + pid_h * stride_v_h + offs_d[None, :],
            mask=mask_n[:, None] & mask_d[None, :],
            other=0.0,
        )
        doc_base = doc_ptr + pid_p * stride_doc_p
        doc_k = tl.load(doc_base + offs_n.to(tl.int64) * stride_doc_s, mask=mask_n, other=-2)

        dk_acc = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)
        dv_acc = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)

        q_lo = (k_start + 1) if STRICT_PAST else k_start
        q_hi = tl.minimum(S, k_start + BLOCK_N + WINDOW_SIZE)
        q_base = q_ptr + pid_p * stride_q_p + pid_h * stride_q_h
        do_base = do_ptr + pid_p * stride_do_p + pid_h * stride_do_h
        lse_base = lse_ptr + pid_p * stride_lse_p + pid_h * stride_lse_h
        di_base = di_ptr + pid_p * stride_lse_p + pid_h * stride_lse_h
        val_base = val_ptr + pid_p * stride_val_p

        for q_start in range(q_lo, q_hi, BLOCK_M):
            offs_m = q_start + tl.arange(0, BLOCK_M)
            mask_m = offs_m < S

            q_tile = tl.load(
                q_base + offs_m[:, None].to(tl.int64) * stride_q_s + offs_d[None, :],
                mask=mask_m[:, None] & mask_d[None, :],
                other=0.0,
            )
            do_tile = tl.load(
                do_base + offs_m[:, None].to(tl.int64) * stride_do_s + offs_d[None, :],
                mask=mask_m[:, None] & mask_d[None, :],
                other=0.0,
            )
            lse_tile = tl.load(lse_base + offs_m.to(tl.int64) * stride_lse_s, mask=mask_m, other=0.0).to(tl.float32)
            di_tile = tl.load(di_base + offs_m.to(tl.int64) * stride_lse_s, mask=mask_m, other=0.0).to(tl.float32)
            doc_q = tl.load(doc_base + offs_m.to(tl.int64) * stride_doc_s, mask=mask_m, other=-1)
            val_q_raw = tl.load(val_base + offs_m.to(tl.int64) * stride_val_s, mask=mask_m, other=0)
            val_q = val_q_raw != 0
            not_val_q = val_q_raw == 0

            s_ij = _tl_dot_safe(q_tile, tl.trans(k_tile), USE_IEEE_DOT).to(tl.float32) * scale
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

            p_ij = tl.where(valid_tile, tl.exp(tl.where(valid_tile, s_ij - lse_tile[:, None], -1.0e20)), 0.0)
            dv_acc = dv_acc + _tl_dot_safe(tl.trans(p_ij.to(do_tile.dtype)), do_tile, USE_IEEE_DOT).to(tl.float32)
            dp_ij = _tl_dot_safe(do_tile, tl.trans(v_tile), USE_IEEE_DOT).to(tl.float32)
            ds_ij = p_ij * (dp_ij - di_tile[:, None]) * scale
            dk_acc = dk_acc + _tl_dot_safe(tl.trans(ds_ij.to(q_tile.dtype)), q_tile, USE_IEEE_DOT).to(tl.float32)

        tl.store(
            dk_ptr + pid_p * stride_dk_p + offs_n[:, None].to(tl.int64) * stride_dk_s + pid_h * stride_dk_h + offs_d[None, :],
            dk_acc.to(dk_ptr.dtype.element_ty),
            mask=mask_n[:, None] & mask_d[None, :],
        )
        tl.store(
            dv_ptr + pid_p * stride_dv_p + offs_n[:, None].to(tl.int64) * stride_dv_s + pid_h * stride_dv_h + offs_d[None, :],
            dv_acc.to(dv_ptr.dtype.element_ty),
            mask=mask_n[:, None] & mask_d[None, :],
        )

    # -----------------------------------------------------------------------
    # Op 2: Flash CopyRing Forward (with LSE) & Analytical Backward
    # -----------------------------------------------------------------------

    @triton.autotune(configs=_COPY_TRAIN_CONFIGS, key=["S", "D_K", "D_S", "H", "WINDOW_SIZE"])
    @triton.jit
    def _copy_ring_fwd_lse_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        doc_ptr,
        sink_ptr,
        out_ptr,
        lse_ptr,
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
        stride_lse_p,
        stride_lse_s,
        stride_lse_h,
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

            l_safe = tl.maximum(l_i, 1.0e-20)
            total_out = total_out + acc_h / l_safe[:, None]
            lse_h = m_i + tl.log(l_safe)
            tl.store(
                lse_ptr + pid_p * stride_lse_p + offs_m.to(tl.int64) * stride_lse_s + h * stride_lse_h,
                lse_h,
                mask=mask_m,
            )

        f_copy = total_out * inv_H
        tl.store(
            out_ptr + pid_p * stride_o_p + offs_m[:, None].to(tl.int64) * stride_o_s + offs_ds[None, :],
            f_copy.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_ds[None, :],
        )

    @triton.autotune(
        configs=_COPY_TRAIN_CONFIGS,
        key=["S", "D_K", "D_S", "WINDOW_SIZE"],
        reset_to_zero=["dsink_part_ptr"],
    )
    @triton.jit
    def _copy_ring_bwd_dq_dh_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        do_ptr,
        lse_ptr,
        doc_ptr,
        sink_ptr,
        dq_ptr,
        dh_ptr,
        dsink_part_ptr,
        stride_q_p,
        stride_q_s,
        stride_q_h,
        stride_k_p,
        stride_k_s,
        stride_k_h,
        stride_v_p,
        stride_v_s,
        stride_do_p,
        stride_do_s,
        stride_lse_p,
        stride_lse_s,
        stride_lse_h,
        stride_doc_p,
        stride_doc_s,
        stride_dq_p,
        stride_dq_s,
        stride_dq_h,
        stride_dsp_p,
        stride_dsp_h,
        S,
        H,
        scale,
        inv_H,
        D_K: tl.constexpr,
        BLOCK_DK: tl.constexpr,
        D_S: tl.constexpr,
        BLOCK_DS: tl.constexpr,
        WINDOW_SIZE: tl.constexpr,
        USE_IEEE_DOT: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """CopyRing bwd Pass 1: computes exact per-head `D_h`, `dQ`, and `dSink_partial` without storing `O_h`."""
        pid_m = tl.program_id(0)
        pid_ph = tl.program_id(1)
        pid_p = (pid_ph // H).to(tl.int64)
        pid_h = (pid_ph % H).to(tl.int64)

        q_start = pid_m * BLOCK_M
        offs_m = q_start + tl.arange(0, BLOCK_M)
        mask_m = offs_m < S
        offs_dk = tl.arange(0, BLOCK_DK)
        mask_dk = offs_dk < D_K
        offs_ds = tl.arange(0, BLOCK_DS)
        mask_ds = offs_ds < D_S

        q_tile = tl.load(
            q_ptr + pid_p * stride_q_p + offs_m[:, None].to(tl.int64) * stride_q_s + pid_h * stride_q_h + offs_dk[None, :],
            mask=mask_m[:, None] & mask_dk[None, :],
            other=0.0,
        )
        do_raw = tl.load(
            do_ptr + pid_p * stride_do_p + offs_m[:, None].to(tl.int64) * stride_do_s + offs_ds[None, :],
            mask=mask_m[:, None] & mask_ds[None, :],
            other=0.0,
        )
        do_h = (do_raw.to(tl.float32) * inv_H).to(v_ptr.dtype.element_ty)
        lse = tl.load(
            lse_ptr + pid_p * stride_lse_p + offs_m.to(tl.int64) * stride_lse_s + pid_h * stride_lse_h,
            mask=mask_m,
            other=0.0,
        ).to(tl.float32)
        doc_base = doc_ptr + pid_p * stride_doc_p
        doc_q = tl.load(doc_base + offs_m.to(tl.int64) * stride_doc_s, mask=mask_m, other=-1)

        k_lo = tl.maximum(0, q_start - WINDOW_SIZE)
        q_end = tl.minimum(S, q_start + BLOCK_M)
        k_base = k_ptr + pid_p * stride_k_p + pid_h * stride_k_h
        v_base = v_ptr + pid_p * stride_v_p

        # Sub-pass A: exact per-head D_h = sum_k P_{qk} * (do_h . V_k)
        di_acc = tl.zeros([BLOCK_M], dtype=tl.float32)
        for k_start in range(k_lo, q_end, BLOCK_N):
            offs_n = k_start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < S

            k_tile = tl.load(
                k_base + offs_n[:, None].to(tl.int64) * stride_k_s + offs_dk[None, :],
                mask=mask_n[:, None] & mask_dk[None, :],
                other=0.0,
            )
            v_tile = tl.load(
                v_base + offs_n[:, None].to(tl.int64) * stride_v_s + offs_ds[None, :],
                mask=mask_n[:, None] & mask_ds[None, :],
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
            p_ij = tl.where(valid_tile, tl.exp(tl.where(valid_tile, s_ij - lse[:, None], -1.0e20)), 0.0)
            dp_ij = _tl_dot_safe(do_h, tl.trans(v_tile), USE_IEEE_DOT).to(tl.float32)
            di_acc = di_acc + tl.sum(p_ij * dp_ij, axis=1)

        tl.store(
            dh_ptr + pid_p * stride_lse_p + offs_m.to(tl.int64) * stride_lse_s + pid_h * stride_lse_h,
            di_acc,
            mask=mask_m,
        )
        b_s = tl.maximum(tl.load(sink_ptr + pid_h).to(tl.float32), -1.0e20)
        p_sink = tl.where(mask_m, tl.exp(tl.where(mask_m, b_s - lse, -1.0e20)), 0.0)
        tl.store(
            dsink_part_ptr + pid_p * stride_dsp_p + pid_h * stride_dsp_h + pid_m.to(tl.int64),
            tl.sum(-p_sink * di_acc, axis=0),
        )

        # Sub-pass B: exact dQ
        dq_acc = tl.zeros([BLOCK_M, BLOCK_DK], dtype=tl.float32)
        for k_start in range(k_lo, q_end, BLOCK_N):
            offs_n = k_start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < S

            k_tile = tl.load(
                k_base + offs_n[:, None].to(tl.int64) * stride_k_s + offs_dk[None, :],
                mask=mask_n[:, None] & mask_dk[None, :],
                other=0.0,
            )
            v_tile = tl.load(
                v_base + offs_n[:, None].to(tl.int64) * stride_v_s + offs_ds[None, :],
                mask=mask_n[:, None] & mask_ds[None, :],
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
            p_ij = tl.where(valid_tile, tl.exp(tl.where(valid_tile, s_ij - lse[:, None], -1.0e20)), 0.0)
            dp_ij = _tl_dot_safe(do_h, tl.trans(v_tile), USE_IEEE_DOT).to(tl.float32)
            ds_ij = p_ij * (dp_ij - di_acc[:, None]) * scale
            dq_acc = dq_acc + _tl_dot_safe(ds_ij.to(k_tile.dtype), k_tile, USE_IEEE_DOT).to(tl.float32)

        tl.store(
            dq_ptr + pid_p * stride_dq_p + offs_m[:, None].to(tl.int64) * stride_dq_s + pid_h * stride_dq_h + offs_dk[None, :],
            dq_acc.to(dq_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_dk[None, :],
        )

    @triton.autotune(configs=_COPY_TRAIN_CONFIGS, key=["S", "D_K", "D_S", "H", "WINDOW_SIZE"])
    @triton.jit
    def _copy_ring_bwd_dkv_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        do_ptr,
        lse_ptr,
        dh_ptr,
        doc_ptr,
        dk_ptr,
        dv_ptr,
        stride_q_p,
        stride_q_s,
        stride_q_h,
        stride_k_p,
        stride_k_s,
        stride_k_h,
        stride_v_p,
        stride_v_s,
        stride_do_p,
        stride_do_s,
        stride_lse_p,
        stride_lse_s,
        stride_lse_h,
        stride_doc_p,
        stride_doc_s,
        stride_dk_p,
        stride_dk_s,
        stride_dk_h,
        stride_dv_p,
        stride_dv_s,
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
        """CopyRing bwd Pass 2 (KV-parallel across all H heads): atomic-free `dK` and shared `dV`."""
        pid_n = tl.program_id(0)
        pid_p = tl.program_id(1).to(tl.int64)

        k_start = pid_n * BLOCK_N
        offs_n = k_start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < S
        offs_dk = tl.arange(0, BLOCK_DK)
        mask_dk = offs_dk < D_K
        offs_ds = tl.arange(0, BLOCK_DS)
        mask_ds = offs_ds < D_S

        v_tile = tl.load(
            v_ptr + pid_p * stride_v_p + offs_n[:, None].to(tl.int64) * stride_v_s + offs_ds[None, :],
            mask=mask_n[:, None] & mask_ds[None, :],
            other=0.0,
        )
        doc_base = doc_ptr + pid_p * stride_doc_p
        doc_k = tl.load(doc_base + offs_n.to(tl.int64) * stride_doc_s, mask=mask_n, other=-2)

        dv_acc = tl.zeros([BLOCK_N, BLOCK_DS], dtype=tl.float32)
        q_lo = k_start
        q_hi = tl.minimum(S, k_start + BLOCK_N + WINDOW_SIZE)
        do_base = do_ptr + pid_p * stride_do_p

        for h in range(0, H):
            k_tile = tl.load(
                k_ptr + pid_p * stride_k_p + offs_n[:, None].to(tl.int64) * stride_k_s + h * stride_k_h + offs_dk[None, :],
                mask=mask_n[:, None] & mask_dk[None, :],
                other=0.0,
            )
            dk_acc = tl.zeros([BLOCK_N, BLOCK_DK], dtype=tl.float32)
            q_h_base = q_ptr + pid_p * stride_q_p + h * stride_q_h
            lse_h_base = lse_ptr + pid_p * stride_lse_p + h * stride_lse_h
            dh_h_base = dh_ptr + pid_p * stride_lse_p + h * stride_lse_h

            for q_start in range(q_lo, q_hi, BLOCK_M):
                offs_m = q_start + tl.arange(0, BLOCK_M)
                mask_m = offs_m < S

                q_tile = tl.load(
                    q_h_base + offs_m[:, None].to(tl.int64) * stride_q_s + offs_dk[None, :],
                    mask=mask_m[:, None] & mask_dk[None, :],
                    other=0.0,
                )
                do_raw = tl.load(
                    do_base + offs_m[:, None].to(tl.int64) * stride_do_s + offs_ds[None, :],
                    mask=mask_m[:, None] & mask_ds[None, :],
                    other=0.0,
                )
                do_h = (do_raw.to(tl.float32) * inv_H).to(v_tile.dtype)
                lse_tile = tl.load(lse_h_base + offs_m.to(tl.int64) * stride_lse_s, mask=mask_m, other=0.0).to(
                    tl.float32
                )
                di_tile = tl.load(dh_h_base + offs_m.to(tl.int64) * stride_lse_s, mask=mask_m, other=0.0).to(
                    tl.float32
                )
                doc_q = tl.load(doc_base + offs_m.to(tl.int64) * stride_doc_s, mask=mask_m, other=-1)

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
                p_ij = tl.where(valid_tile, tl.exp(tl.where(valid_tile, s_ij - lse_tile[:, None], -1.0e20)), 0.0)
                dv_acc = dv_acc + _tl_dot_safe(tl.trans(p_ij.to(do_h.dtype)), do_h, USE_IEEE_DOT).to(tl.float32)
                dp_ij = _tl_dot_safe(do_h, tl.trans(v_tile), USE_IEEE_DOT).to(tl.float32)
                ds_ij = p_ij * (dp_ij - di_tile[:, None]) * scale
                dk_acc = dk_acc + _tl_dot_safe(tl.trans(ds_ij.to(q_tile.dtype)), q_tile, USE_IEEE_DOT).to(tl.float32)

            tl.store(
                dk_ptr + pid_p * stride_dk_p + offs_n[:, None].to(tl.int64) * stride_dk_s + h * stride_dk_h + offs_dk[None, :],
                dk_acc.to(dk_ptr.dtype.element_ty),
                mask=mask_n[:, None] & mask_dk[None, :],
            )

        tl.store(
            dv_ptr + pid_p * stride_dv_p + offs_n[:, None].to(tl.int64) * stride_dv_s + offs_ds[None, :],
            dv_acc.to(dv_ptr.dtype.element_ty),
            mask=mask_n[:, None] & mask_ds[None, :],
        )

    # -----------------------------------------------------------------------
    # Op 3: Register-Resident 1-Pass Row Helper Kernels for Hybrid cuBLAS Cosine-CE
    # -----------------------------------------------------------------------

    @triton.jit
    def _cos_row_l2_norm_kernel(
        h_ptr,
        h_dot_ptr,
        stride_h_row,
        stride_hd_row,
        h_eps,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """1-pass row L2 normalization + dtype cast `h_dot = (h * rsqrt(sum(h^2) + eps)).to(dot_dtype)`."""
        r = tl.program_id(0).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        h = tl.load(h_ptr + r * stride_h_row + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        inv_h = 1.0 / tl.sqrt(tl.sum(h * h, axis=0) + h_eps)
        h_n = h * inv_h
        tl.store(h_dot_ptr + r * stride_hd_row + offs_d, h_n.to(h_dot_ptr.dtype.element_ty), mask=mask_d)

    @triton.jit
    def _cos_v256_ce_fwd_kernel(
        cos_ptr,
        temp_ptr,
        tgt_ptr,
        ce_out_ptr,
        lse_out_ptr,
        stride_cos_row,
    ):
        """1-pass V=256 register-resident Softmax + NLL from cuBLAS `raw_cos [M, 256]` (0 SMEM!)."""
        r = tl.program_id(0).to(tl.int64)
        offs_v = tl.arange(0, 256)
        raw_cos = tl.load(cos_ptr + r * stride_cos_row + offs_v).to(tl.float32)
        temp = tl.load(temp_ptr).to(tl.float32)
        tgt = tl.load(tgt_ptr + r).to(tl.int32)
        valid_t = (tgt >= 0) & (tgt < 256)

        logits = raw_cos * temp
        m = tl.max(logits, axis=0)
        lse = m + tl.log(tl.maximum(tl.sum(tl.exp(logits - m), axis=0), 1.0e-20))
        tgt_logit = tl.sum(tl.where(offs_v == tgt, logits, 0.0), axis=0)
        ce = tl.where(valid_t, lse - tgt_logit, 0.0)
        tl.store(ce_out_ptr + r, ce)
        tl.store(lse_out_ptr + r, lse)

    @triton.jit
    def _cos_v256_ce_bwd_prep_kernel(
        cos_ptr,
        temp_ptr,
        tgt_ptr,
        lse_ptr,
        gce_ptr,
        dl_out_ptr,
        row_scale_ptr,
        dtemp_row_ptr,
        stride_cos_row,
        stride_dl_row,
        USE_FP32: tl.constexpr,
    ):
        """1-pass V=256 Softmax-CE backward prep: emits `dl_q`, `row_scale`, and `dtemp_row` in registers."""
        r = tl.program_id(0).to(tl.int64)
        offs_v = tl.arange(0, 256)
        raw_cos = tl.load(cos_ptr + r * stride_cos_row + offs_v).to(tl.float32)
        temp = tl.load(temp_ptr).to(tl.float32)
        tgt = tl.load(tgt_ptr + r).to(tl.int32)
        valid_t = (tgt >= 0) & (tgt < 256)
        lse = tl.load(lse_ptr + r).to(tl.float32)
        gce_raw = tl.load(gce_ptr + r).to(tl.float32)
        gce = tl.where(valid_t, gce_raw, 0.0)

        probs = tl.exp(raw_cos * temp - lse)
        is_tgt = (offs_v == tgt).to(tl.float32)
        d_logits = gce * (probs - is_tgt)
        dtemp_r = tl.sum(d_logits * raw_cos, axis=0)
        tl.store(dtemp_row_ptr + r, dtemp_r)

        dl_t = d_logits * temp
        if USE_FP32:
            tl.store(dl_out_ptr + r * stride_dl_row + offs_v, dl_t)
        else:
            r_scale = tl.maximum(tl.max(tl.abs(dl_t), axis=0), 1.0e-12)
            tl.store(row_scale_ptr + r, r_scale)
            dl_q = (dl_t / r_scale).to(dl_out_ptr.dtype.element_ty)
            tl.store(dl_out_ptr + r * stride_dl_row + offs_v, dl_q)

    @triton.jit
    def _cos_bwd_dh_and_hscale_kernel(
        h_ptr,
        dhn_ptr,
        row_scale_ptr,
        g_max_ptr,
        dh_out_ptr,
        h_scaled_ptr,
        stride_h_row,
        stride_dhn_row,
        stride_dh_row,
        stride_hs_row,
        h_eps,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        USE_FP32: tl.constexpr,
    ):
        """1-pass exact L2-norm backward `dH` + globally normalized `h_scaled` for Tensor Core `dW`."""
        r = tl.program_id(0).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        h = tl.load(h_ptr + r * stride_h_row + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        inv_h = 1.0 / tl.sqrt(tl.sum(h * h, axis=0) + h_eps)
        h_n = h * inv_h
        dhn_raw = tl.load(dhn_ptr + r * stride_dhn_row + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        if USE_FP32:
            dhn = dhn_raw
        else:
            r_scale = tl.load(row_scale_ptr + r).to(tl.float32)
            g_max = tl.load(g_max_ptr).to(tl.float32)
            dhn = dhn_raw * r_scale
            # 0.25x scaling guarantees |dl_q^T @ h_scaled| <= 32768 * 0.25 = 8192 << 65504 (FP16 max)
            hs = h_n * (0.25 * r_scale / g_max)
            tl.store(h_scaled_ptr + r * stride_hs_row + offs_d, hs.to(h_scaled_ptr.dtype.element_ty), mask=mask_d)

        dot_hn = tl.sum(dhn * h_n, axis=0)
        dh = inv_h * (dhn - h_n * dot_hn)
        tl.store(dh_out_ptr + r * stride_dh_row + offs_d, dh.to(dh_out_ptr.dtype.element_ty), mask=mask_d)

    # -----------------------------------------------------------------------
    # Op 4: Training Backward Kernels for RMSNorm, Masked SwiGLU & MoE Unpermute
    # -----------------------------------------------------------------------

    _BWD_ROW_CONFIGS = [
        triton.Config({}, num_warps=2, num_stages=1),
        triton.Config({}, num_warps=4, num_stages=1),
        triton.Config({}, num_warps=8, num_stages=1),
    ]

    @triton.autotune(configs=_BWD_ROW_CONFIGS, key=["N"])
    @triton.jit
    def _rmsnorm_fwd_rstd_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        rstd_ptr,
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
        tl.store(rstd_ptr + row, rstd)

    @triton.autotune(configs=_BWD_ROW_CONFIGS, key=["N"])
    @triton.jit
    def _rmsnorm_bwd_kernel(
        x_ptr,
        w_ptr,
        dy_ptr,
        rstd_ptr,
        dx_ptr,
        dw_split_ptr,
        stride_x_row,
        stride_dy_row,
        stride_dx_row,
        stride_dws_row,
        M,
        rows_per_split,
        N,
        inv_N,
        BLOCK_N: tl.constexpr,
    ):
        """Split-K atomic-free RMSNorm backward: computes exact `dX` and partial `dW` in 1 pass."""
        pid_s = tl.program_id(0)
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N

        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros([BLOCK_N], dtype=tl.float32)

        row_start = pid_s * rows_per_split
        row_end = tl.minimum(M, row_start + rows_per_split)
        r0 = row_start.to(tl.int64)
        x_row_ptr = x_ptr + r0 * stride_x_row + offs
        dy_row_ptr = dy_ptr + r0 * stride_dy_row + offs
        dx_row_ptr = dx_ptr + r0 * stride_dx_row + offs
        rstd_row_ptr = rstd_ptr + r0
        for _row in range(row_start, row_end):
            x = tl.load(x_row_ptr, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_row_ptr, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_row_ptr).to(tl.float32)
            x_hat = x * rstd
            dy_w = dy * w
            c = tl.sum(dy_w * x_hat, axis=0) * inv_N
            dx = rstd * (dy_w - x_hat * c)
            tl.store(dx_row_ptr, dx.to(dx_ptr.dtype.element_ty), mask=mask)
            dw_acc = dw_acc + dy * x_hat
            x_row_ptr += stride_x_row
            dy_row_ptr += stride_dy_row
            dx_row_ptr += stride_dx_row
            rstd_row_ptr += 1

        tl.store(dw_split_ptr + pid_s.to(tl.int64) * stride_dws_row + offs, dw_acc, mask=mask)

    _SWIGLU_BWD_CONFIGS = [
        triton.Config({"BLOCK_H": 128}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_H": 256}, num_warps=4, num_stages=2),
    ]

    @triton.autotune(configs=_SWIGLU_BWD_CONFIGS, key=["H"])
    @triton.jit
    def _masked_swiglu_bwd_kernel(
        gu_ptr,
        active_ptr,
        dact_ptr,
        dgu_ptr,
        stride_gu_row,
        stride_da_row,
        stride_dgu_row,
        H,
        HAS_MASK: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1).to(tl.int64)
        offs = blk * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = offs < H

        gu_base = gu_ptr + row * stride_gu_row
        dgu_base = dgu_ptr + row * stride_dgu_row
        da_base = dact_ptr + row * stride_da_row

        if HAS_MASK:
            is_act = tl.load(active_ptr + row) != 0
            g = tl.load(gu_base + offs, mask=mask & is_act, other=0.0).to(tl.float32)
            u = tl.load(gu_base + H + offs, mask=mask & is_act, other=0.0).to(tl.float32)
            da = tl.load(da_base + offs, mask=mask & is_act, other=0.0).to(tl.float32)
            pos = g >= 0.0
            sig = tl.where(pos, 1.0 / (1.0 + tl.exp(tl.where(pos, -g, 0.0))), tl.exp(tl.where(pos, 0.0, g)) / (1.0 + tl.exp(tl.where(pos, 0.0, g))))
            silu_g = g * sig
            dsilu = sig * (1.0 + g * (1.0 - sig))
            dg = tl.where(is_act, da * u * dsilu, 0.0)
            du = tl.where(is_act, da * silu_g, 0.0)
        else:
            g = tl.load(gu_base + offs, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(gu_base + H + offs, mask=mask, other=0.0).to(tl.float32)
            da = tl.load(da_base + offs, mask=mask, other=0.0).to(tl.float32)
            pos = g >= 0.0
            sig = tl.where(pos, 1.0 / (1.0 + tl.exp(tl.where(pos, -g, 0.0))), tl.exp(tl.where(pos, 0.0, g)) / (1.0 + tl.exp(tl.where(pos, 0.0, g))))
            silu_g = g * sig
            dsilu = sig * (1.0 + g * (1.0 - sig))
            dg = da * u * dsilu
            du = da * silu_g

        tl.store(dgu_base + offs, dg.to(dgu_ptr.dtype.element_ty), mask=mask)
        tl.store(dgu_base + H + offs, du.to(dgu_ptr.dtype.element_ty), mask=mask)

    @triton.autotune(configs=_BWD_ROW_CONFIGS, key=["D", "TOP_K"])
    @triton.jit
    def _moe_unperm_bwd_kernel(
        dout_ptr,
        y_raw_ptr,
        inv_perm_ptr,
        g_base_ptr,
        sample_mask_ptr,
        dy_raw_ptr,
        dg_base_ptr,
        stride_do_row,
        stride_yr_row,
        stride_dyr_row,
        D,
        TOP_K: tl.constexpr,
        HAS_MASK: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Atomic-free MoE unpermute backward: writes unique `dY_raw[pos]` and reduces `dG_base[n, k]`."""
        n = tl.program_id(0).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        dout = tl.load(dout_ptr + n * stride_do_row + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        if HAS_MASK:
            tok_act = tl.load(sample_mask_ptr + n) != 0
            for k in tl.static_range(0, TOP_K):
                slot = n * TOP_K + k
                pos = tl.load(inv_perm_ptr + slot).to(tl.int64)
                g = tl.load(g_base_ptr + slot).to(tl.float32)
                yr = tl.load(y_raw_ptr + pos * stride_yr_row + offs_d, mask=mask_d & tok_act, other=0.0).to(tl.float32)
                dyr = tl.where(tok_act, g * dout, 0.0)
                tl.store(dy_raw_ptr + pos * stride_dyr_row + offs_d, dyr.to(dy_raw_ptr.dtype.element_ty), mask=mask_d)
                dg_val = tl.where(tok_act, tl.sum(dout * yr, axis=0), 0.0)
                tl.store(dg_base_ptr + slot, dg_val)
        else:
            for k in tl.static_range(0, TOP_K):
                slot = n * TOP_K + k
                pos = tl.load(inv_perm_ptr + slot).to(tl.int64)
                g = tl.load(g_base_ptr + slot).to(tl.float32)
                yr = tl.load(y_raw_ptr + pos * stride_yr_row + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                dyr = g * dout
                tl.store(dy_raw_ptr + pos * stride_dyr_row + offs_d, dyr.to(dy_raw_ptr.dtype.element_ty), mask=mask_d)
                dg_val = tl.sum(dout * yr, axis=0)
                tl.store(dg_base_ptr + slot, dg_val)

    # -----------------------------------------------------------------------
    # Op 5: Single-Pass Triton `static_lif_scan` Discrete Kernel (Zero Backward Needed!)
    # -----------------------------------------------------------------------

    @triton.jit
    def _static_lif_discrete_kernel(
        drive_ptr,
        raw_bytes_ptr,
        valid_ptr,
        doc_start_ptr,
        doc_end_ptr,
        theta_ptr,
        seg_starts_out_ptr,
        spikes_out_ptr,
        stride_drv_p,
        stride_rb_p,
        stride_val_p,
        stride_ds_p,
        stride_de_p,
        stride_ss_p,
        stride_sp_p,
        T,
        lif_lambda,
        MAX_SEG_LEN: tl.constexpr,
        UTF8_SOFT_CAP: tl.constexpr,
    ):
        """1 CTA per lane `p`: exact sequential UTF-8 + max_seg_len + LIF spike firing in 1 kernel."""
        p = tl.program_id(0).to(tl.int64)
        theta = tl.load(theta_ptr).to(tl.float32)

        drv_base = drive_ptr + p * stride_drv_p
        rb_base = raw_bytes_ptr + p * stride_rb_p
        val_base = valid_ptr + p * stride_val_p
        ds_base = doc_start_ptr + p * stride_ds_p
        de_base = doc_end_ptr + p * stride_de_p
        ss_base = seg_starts_out_ptr + p * stride_ss_p
        sp_base = spikes_out_ptr + p * stride_sp_p

        v = tl.full([1], 0.0, dtype=tl.float32)
        seg_len = tl.full([1], 0, dtype=tl.int32)
        utf8_rem = tl.full([1], 0, dtype=tl.int32)
        prev_fired = tl.full([1], 0, dtype=tl.int32)
        offs0 = tl.arange(0, 1)

        for t in range(0, T):
            valid_i = (tl.load(val_base + t + offs0) != 0).to(tl.int32)
            ds_i = (tl.load(ds_base + t + offs0) != 0).to(tl.int32)
            de_i = (tl.load(de_base + t + offs0) != 0).to(tl.int32)
            rb_i = tl.load(rb_base + t + offs0).to(tl.int32)
            drv = tl.load(drv_base + t + offs0).to(tl.float32)

            # UTF-8 continuation state (resets on doc_start or invalid)
            utf8_prev = tl.where((ds_i != 0) | (valid_i == 0), 0, utf8_rem)
            is_cont = (rb_i & 0xC0) == 0x80
            lead_rem = tl.where(
                (rb_i & 0xE0) == 0xC0,
                1,
                tl.where((rb_i & 0xF0) == 0xE0, 2, tl.where((rb_i & 0xF8) == 0xF0, 3, 0)),
            )
            utf8_rem = tl.where(is_cont, tl.maximum(utf8_prev - 1, 0), lead_rem)
            can_spike = utf8_rem == 0

            # Segment start & LIF update
            is_start = (valid_i != 0) & ((ds_i != 0) | (prev_fired != 0))
            v_prev = tl.where(is_start | (valid_i == 0), 0.0, v)
            len_prev = tl.where(is_start | (valid_i == 0), 0, seg_len)

            v_upd = tl.where(is_start, drv, lif_lambda * v_prev + drv)
            v = tl.where(valid_i != 0, v_upd, 0.0)
            seg_len = tl.where(valid_i != 0, len_prev + 1, 0)

            fire = (valid_i != 0) & (
                (de_i != 0)
                | (seg_len >= MAX_SEG_LEN)
                | (can_spike & ((v >= theta) | (seg_len >= UTF8_SOFT_CAP)))
            )
            tl.store(ss_base + t + offs0, tl.where(is_start, 1, 0).to(seg_starts_out_ptr.dtype.element_ty))
            tl.store(sp_base + t + offs0, tl.where(fire, 1, 0).to(spikes_out_ptr.dtype.element_ty))
            prev_fired = tl.where(fire, 1, 0)

    # -----------------------------------------------------------------------
    # Op 6: ContractiveGraphCarrier (K5) Analytical Backward Kernels
    # -----------------------------------------------------------------------

    _CARRIER_BWD_CONFIGS = [
        triton.Config({}, num_warps=4, num_stages=1),
        triton.Config({}, num_warps=8, num_stages=1),
    ]

    _EDGE_BWD_CONFIGS = [
        triton.Config({}, num_warps=2, num_stages=1),
        triton.Config({}, num_warps=4, num_stages=1),
    ]

    @triton.autotune(configs=_CARRIER_BWD_CONFIGS, key=["K", "D"])
    @triton.jit
    def _carrier_slots_occ_bwd_kernel(
        d_slots_next_ptr,
        d_occ_next_ptr,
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
        d_slots_pre_ptr,
        d_occ_pre_ptr,
        d_rho_tilde_ptr,
        d_u_in_ptr,
        d_s_merged_ptr,
        d_lam_ptr,
        d_ste_so_ptr,
        d_scal_so_ptr,
        stride_dsn_p,
        stride_dsn_k,
        stride_don_p,
        stride_sp_p,
        stride_sp_k,
        stride_dsp_p,
        stride_dsp_k,
        stride_op_p,
        stride_dop_p,
        stride_rt_p,
        stride_drt_p,
        stride_u_p,
        stride_du_p,
        stride_sm_p,
        stride_dsm_p,
        stride_lam_p,
        stride_dlam_p,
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
        """1 CTA per lane `p`: exact analytical backward for Carrier slots, occupancy, Slot-0 pin & STE."""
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
        d_on = tl.load(d_occ_next_ptr + p * stride_don_p + offs_k, mask=mask_k, other=0.0).to(tl.float32)

        rb_raw = rho_t + 0.35 * (occ_max - rho_t)
        rho_boost = tl.minimum(tl.maximum(rb_raw, occ_min), occ_max)
        occ_s1 = tl.where(offs_k == k_star, rho_boost, rho_t)
        occ_emp = tl.where(offs_k == k_cold, write_occ, rho_t)
        occ_mrg = tl.where(offs_k == u_star, rho_or, tl.where(offs_k == v_star, write_occ, rho_t))
        occ_s2 = occ_emp + sf * (occ_mrg - occ_emp)
        occ_raw = occ_s2 + ga * (occ_s1 - occ_s2)
        occ_upd1 = tl.minimum(tl.maximum(occ_raw, occ_min), occ_max)
        if PIN_ENABLED:
            occ_upd1 = tl.where(pinned_pre_p & (offs_k == 0), occ_pre, occ_upd1)

        occ_sum_raw = tl.sum(tl.where(mask_k, occ_upd1, 0.0), axis=0)
        occ_sum = tl.maximum(occ_sum_raw, eps)
        occ_w = tl.where(mask_k, occ_upd1 / occ_sum, 0.0)

        u_in = tl.load(u_in_ptr + p * stride_u_p + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        s_mrg = tl.load(s_merged_ptr + p * stride_sm_p + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        g_sum = tl.zeros([BLOCK_D], dtype=tl.float32)
        if PIN_ENABLED and HAS_PIN_TRIG:
            for kp in range(0, K):
                kp_i32 = kp + (k_star * 0)
                sp_p = tl.load(
                    slots_pre_ptr + p * stride_sp_p + kp * stride_sp_k + offs_d, mask=mask_d, other=0.0
                ).to(tl.float32)
                lk_p = tl.sum(tl.where(offs_k == kp_i32, lam_v, 0.0), axis=0)
                ow_p = tl.sum(tl.where(offs_k == kp_i32, occ_w, 0.0), axis=0)
                ss1_p = tl.where(kp_i32 == k_star, lk_p * sp_p + (1.0 - lk_p) * u_in, sp_p)
                semp_p = tl.where(kp_i32 == k_cold, u_in, sp_p)
                sm_p = tl.where(kp_i32 == u_star, s_mrg, tl.where(kp_i32 == v_star, u_in, sp_p))
                ss2_p = (1.0 - sf) * semp_p + sf * sm_p
                supd_p = ga * ss1_p + (1.0 - ga) * ss2_p
                supd_p = tl.where(pinned_pre_p & (kp_i32 == 0), sp_p, supd_p)
                g_sum = g_sum + ow_p * supd_p
            r_gs = 1.0 / tl.sqrt(tl.sum(g_sum * g_sum, axis=0) + 0.01)
            d_gp = tl.load(d_slots_next_ptr + p * stride_dsn_p + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            dot_gp_gs = tl.sum(d_gp * g_sum, axis=0)
            d_gsum = 0.92 * r_gs * (d_gp - (r_gs * r_gs) * dot_gp_gs * g_sum)
        else:
            d_gsum = g_sum

        d_u_in = tl.zeros([BLOCK_D], dtype=tl.float32)
        d_s_mrg = tl.zeros([BLOCK_D], dtype=tl.float32)
        d_lam_vec = tl.zeros([BLOCK_K], dtype=tl.float32)
        d_wa_vec = tl.zeros([BLOCK_K], dtype=tl.float32)
        d_wu_vec = tl.zeros([BLOCK_K], dtype=tl.float32)
        d_wv_vec = tl.zeros([BLOCK_K], dtype=tl.float32)
        d_ow_vec = tl.zeros([BLOCK_K], dtype=tl.float32)
        d_ga_acc = tl.sum(d_u_in, axis=0)
        d_sf_acc = tl.sum(d_u_in, axis=0)

        for k in range(0, K):
            k_i32 = k + (k_star * 0)
            s_pre = tl.load(
                slots_pre_ptr + p * stride_sp_p + k * stride_sp_k + offs_d, mask=mask_d, other=0.0
            ).to(tl.float32)
            d_sn_k = tl.load(
                d_slots_next_ptr + p * stride_dsn_p + k * stride_dsn_k + offs_d, mask=mask_d, other=0.0
            ).to(tl.float32)
            lam_k = tl.sum(tl.where(offs_k == k_i32, lam_v, 0.0), axis=0)

            s_assim_k = lam_k * s_pre + (1.0 - lam_k) * u_in
            s_s1 = tl.where(k_i32 == k_star, s_assim_k, s_pre)
            s_emp = tl.where(k_i32 == k_cold, u_in, s_pre)
            s_m = tl.where(k_i32 == u_star, s_mrg, tl.where(k_i32 == v_star, u_in, s_pre))
            s_s2 = (1.0 - sf) * s_emp + sf * s_m
            s_upd1_k = ga * s_s1 + (1.0 - ga) * s_s2
            if PIN_ENABLED:
                is_pin_s0_k = pinned_pre_p & (k_i32 == 0)
                s_upd1_k = tl.where(is_pin_s0_k, s_pre, s_upd1_k)
            else:
                is_pin_s0_k = valid_p != valid_p

            if PIN_ENABLED and HAS_PIN_TRIG:
                ow_k = tl.sum(tl.where(offs_k == k_i32, occ_w, 0.0), axis=0)
                d_ow_k = tl.sum(s_upd1_k * d_gsum, axis=0)
                d_ow_vec = tl.where(offs_k == k_i32, d_ow_k, d_ow_vec)
                d_s_upd1_k = tl.where(do_pin, tl.where(k_i32 == 0, ow_k * d_gsum, d_sn_k + ow_k * d_gsum), d_sn_k)
            else:
                d_s_upd1_k = d_sn_k

            gk = tl.where(valid_p, tl.where(is_pin_s0_k, 0.0, d_s_upd1_k), 0.0)

            d_ga_acc = d_ga_acc + tl.sum(gk * (s_s1 - s_s2), axis=0)
            gs1 = ga * gk
            gs2 = (1.0 - ga) * gk
            d_sf_acc = d_sf_acc + tl.sum(gs2 * (s_m - s_emp), axis=0)
            gemp = (1.0 - sf) * gs2
            gmrg = sf * gs2

            wa_dot = tl.sum(gs1 * (s_assim_k - s_pre), axis=0)
            wu_dot = tl.sum(gmrg * (s_mrg - s_pre), axis=0)
            wv_dot = tl.sum(gmrg * (u_in - s_pre), axis=0)
            d_wa_vec = tl.where(offs_k == k_i32, wa_dot, d_wa_vec)
            d_wu_vec = tl.where(offs_k == k_i32, wu_dot, d_wu_vec)
            d_wv_vec = tl.where(offs_k == k_i32, wv_dot, d_wv_vec)

            lam_dot = tl.where(k_i32 == k_star, tl.sum(gs1 * (s_pre - u_in), axis=0), 0.0)
            d_lam_vec = tl.where(offs_k == k_i32, lam_dot, d_lam_vec)

            d_u_in = d_u_in + tl.where(k_i32 == k_star, (1.0 - lam_k) * gs1, 0.0)
            d_u_in = d_u_in + tl.where(k_i32 == k_cold, gemp, 0.0)
            d_u_in = d_u_in + tl.where(k_i32 == v_star, gmrg, 0.0)
            d_s_mrg = d_s_mrg + tl.where(k_i32 == u_star, gmrg, 0.0)

            dsp_s1 = tl.where(k_i32 == k_star, lam_k * gs1, gs1)
            dsp_emp = tl.where(k_i32 == k_cold, 0.0, gemp)
            dsp_mrg = tl.where((k_i32 == u_star) | (k_i32 == v_star), 0.0, gmrg)
            dsp_upd = dsp_s1 + dsp_emp + dsp_mrg
            dsp_final = tl.where(valid_p, tl.where(is_pin_s0_k, d_s_upd1_k, dsp_upd), d_sn_k)
            tl.store(
                d_slots_pre_ptr + p * stride_dsp_p + k * stride_dsp_k + offs_d,
                dsp_final.to(d_slots_pre_ptr.dtype.element_ty),
                mask=mask_d,
            )

        # Occupancy backward (after accumulating d_ow_vec across K slots)
        d_occ_upd1 = d_on
        if PIN_ENABLED and HAS_PIN_TRIG:
            d_occ0_pin = tl.where(occ_upd1 > 0.85, d_on, 0.0)
            d_occ_upd1 = tl.where(do_pin & (offs_k == 0), d_occ0_pin, d_occ_upd1)
            c_ow = tl.sum(tl.where(mask_k, d_ow_vec * occ_w, 0.0), axis=0)
            d_occ_from_ow = tl.where(occ_sum_raw > eps, (d_ow_vec - c_ow) / occ_sum, d_ow_vec / occ_sum)
            d_occ_upd1 = tl.where(do_pin & mask_k, d_occ_upd1 + d_occ_from_ow, d_occ_upd1)

        if PIN_ENABLED:
            is_pin_s0_vec = pinned_pre_p & (offs_k == 0)
        else:
            is_pin_s0_vec = offs_k < 0

        d_occ_pre_out = tl.where(valid_p, tl.where(is_pin_s0_vec, d_occ_upd1, 0.0), d_on)
        d_occ_upd0 = tl.where(valid_p & mask_k, tl.where(is_pin_s0_vec, 0.0, d_occ_upd1), 0.0)

        in_occ = (occ_raw > occ_min) & (occ_raw < occ_max) & mask_k
        d_occ_raw = tl.where(in_occ, d_occ_upd0, 0.0)
        d_ga_acc = d_ga_acc + tl.sum(d_occ_raw * (occ_s1 - occ_s2), axis=0)
        d_occ_s1 = d_occ_raw * ga
        d_occ_s2 = d_occ_raw * (1.0 - ga)
        d_sf_acc = d_sf_acc + tl.sum(d_occ_s2 * (occ_mrg - occ_emp), axis=0)
        d_occ_emp = d_occ_s2 * (1.0 - sf)
        d_occ_mrg = d_occ_s2 * sf

        d_wa_vec = d_wa_vec + tl.where(mask_k, d_occ_s1 * (rho_boost - rho_t), 0.0)
        d_wu_vec = d_wu_vec + tl.where(mask_k, d_occ_mrg * (rho_or - rho_t), 0.0)
        d_wv_vec = d_wv_vec + tl.where(mask_k, d_occ_mrg * (write_occ - rho_t), 0.0)
        d_rho_or = tl.sum(tl.where(offs_k == u_star, d_occ_mrg, 0.0), axis=0)

        in_rb = (rb_raw > occ_min) & (rb_raw < occ_max)
        d_rt_s1 = tl.where(offs_k == k_star, tl.where(in_rb, d_occ_s1 * 0.65, 0.0), d_occ_s1)
        d_rt_emp = tl.where(offs_k == k_cold, 0.0, d_occ_emp)
        d_rt_mrg = tl.where((offs_k == u_star) | (offs_k == v_star), 0.0, d_occ_mrg)
        d_rho_t = d_rt_s1 + d_rt_emp + d_rt_mrg

        tl.store(d_occ_pre_ptr + p * stride_dop_p + offs_k, d_occ_pre_out, mask=mask_k)
        tl.store(d_rho_tilde_ptr + p * stride_drt_p + offs_k, d_rho_t, mask=mask_k)
        tl.store(d_u_in_ptr + p * stride_du_p + offs_d, d_u_in, mask=mask_d)
        tl.store(d_s_merged_ptr + p * stride_dsm_p + offs_d, d_s_mrg, mask=mask_d)
        tl.store(d_lam_ptr + p * stride_dlam_p + offs_k, d_lam_vec, mask=mask_k)

        ste_base = d_ste_so_ptr + p * (3 * K)
        tl.store(ste_base + offs_k, d_wa_vec, mask=mask_k)
        tl.store(ste_base + K + offs_k, d_wu_vec, mask=mask_k)
        tl.store(ste_base + 2 * K + offs_k, d_wv_vec, mask=mask_k)

        scal_base = d_scal_so_ptr + p * 3
        tl.store(scal_base + 0, d_ga_acc)
        tl.store(scal_base + 1, d_sf_acc)
        tl.store(scal_base + 2, d_rho_or)

    @triton.autotune(configs=_EDGE_BWD_CONFIGS, key=["K"])
    @triton.jit
    def _carrier_edges_bwd_kernel(
        d_edges_next_ptr,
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
        d_edges_pre_ptr,
        d_e_out_ptr,
        d_e_in_ptr,
        part_ste_e_ptr,
        part_scal_e_ptr,
        stride_den_p,
        stride_den_i,
        stride_den_j,
        stride_ep_p,
        stride_ep_i,
        stride_ep_j,
        stride_dep_p,
        stride_dep_i,
        stride_dep_j,
        stride_ec_p,
        stride_ec_k,
        stride_dec_p,
        stride_dec_k,
        d_r,
        edge_decay,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """1 CTA per `(p, r)`: atomic-free register-resident `K x K` analytical backward for Carrier edges."""
        p = tl.program_id(0).to(tl.int64)
        r = tl.program_id(1).to(tl.int64)

        offs_i = tl.arange(0, BLOCK_K)[:, None]
        offs_j = tl.arange(0, BLOCK_K)[None, :]
        mask_2d = (offs_i < K) & (offs_j < K)
        offs_1d = tl.arange(0, BLOCK_K)
        mask_1d = offs_1d < K
        off_diag = (offs_i != offs_j) & mask_2d

        valid_p = tl.load(valid_ptr + p) != 0
        k_star = tl.load(k_star_ptr + p).to(tl.int32)
        k_cold = tl.load(k_cold_ptr + p).to(tl.int32)
        u_star = tl.load(u_star_ptr + p).to(tl.int32)
        v_star = tl.load(v_star_ptr + p).to(tl.int32)
        ga = tl.load(g_assim_ptr + p).to(tl.float32)
        sf = tl.load(sigma_full_ptr + p).to(tl.float32)
        eta_e = tl.load(eta_e_ptr).to(tl.float32)

        ep_ptrs = (
            edges_pre_ptr + p * stride_ep_p + offs_i.to(tl.int64) * stride_ep_i + offs_j.to(tl.int64) * stride_ep_j + r
        )
        den_ptrs = (
            d_edges_next_ptr
            + p * stride_den_p
            + offs_i.to(tl.int64) * stride_den_i
            + offs_j.to(tl.int64) * stride_den_j
            + r
        )
        e_pre = tl.load(ep_ptrs, mask=mask_2d, other=0.0).to(tl.float32)
        d_en = tl.load(den_ptrs, mask=mask_2d, other=0.0).to(tl.float32)
        e_dec = e_pre * edge_decay

        e_out_j = tl.load(
            e_out_cand_ptr + p * stride_ec_p + offs_1d.to(tl.int64) * stride_ec_k + r, mask=mask_1d, other=0.0
        ).to(tl.float32)
        e_in_i = tl.load(
            e_in_cand_ptr + p * stride_ec_p + offs_1d.to(tl.int64) * stride_ec_k + r, mask=mask_1d, other=0.0
        ).to(tl.float32)

        # Recompute forward KxK intermediates in registers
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
        e_raw = ga * e_s1 + (1.0 - ga) * e_s2
        in_ec = (e_raw > -0.9999) & (e_raw < 0.9999) & mask_2d
        g_raw = tl.where(valid_p & in_ec, d_en, 0.0)

        d_ga_pr = tl.sum(g_raw * (e_s1 - e_s2))
        gs1 = tl.where(off_diag, ga * g_raw, 0.0)
        gs2_pre = (1.0 - ga) * g_raw
        d_sf_pr = tl.sum(gs2_pre * (e_mrg - e_emp))
        gemp = tl.where(off_diag, (1.0 - sf) * gs2_pre, 0.0)
        gmrg = tl.where(off_diag, sf * gs2_pre, 0.0)

        # Branch 1 (assimilation) adjoint
        da_col = tl.sum(gs1 * (e_in_i[:, None] - e_s1_row), axis=0)
        de_in = eta_e * tl.sum(tl.where(offs_j == k_star, gs1, 0.0), axis=1)
        gs1_row = tl.where(offs_j == k_star, (1.0 - eta_e) * gs1, gs1)
        da_row = tl.sum(gs1_row * (e_out_j[None, :] - e_dec), axis=1)
        de_out = eta_e * tl.sum(tl.where(offs_i == k_star, gs1_row, 0.0), axis=0)
        g_dec = tl.where(offs_i == k_star, (1.0 - eta_e) * gs1_row, gs1_row)
        da = da_row + da_col
        d_wa_pr = eta_e * da
        d_eta_pr = tl.sum(tl.where(offs_1d == k_star, da, 0.0), axis=0)

        # Branch 2A (empty-slot write) adjoint
        de_in = de_in + tl.sum(tl.where(offs_j == k_cold, gemp, 0.0), axis=1)
        gemp_row = tl.where(offs_j == k_cold, 0.0, gemp)
        de_out = de_out + tl.sum(tl.where(offs_i == k_cold, gemp_row, 0.0), axis=0)
        g_dec = g_dec + tl.where(offs_i == k_cold, 0.0, gemp_row)

        # Branch 2B (56-pair merge) adjoint
        d_wu_col = tl.sum(gmrg * (col_avg[:, None] - e_row), axis=0)
        d_wv_col = tl.sum(gmrg * (e_in_i[:, None] - e_row), axis=0)
        de_in = de_in + tl.sum(tl.where(offs_j == v_star, gmrg, 0.0), axis=1)
        d_col_avg = tl.sum(tl.where(offs_j == u_star, gmrg, 0.0), axis=1)
        g_row = tl.where((offs_j == u_star) | (offs_j == v_star), 0.5 * d_col_avg[:, None], gmrg)

        d_wu_row = tl.sum(g_row * (row_avg[None, :] - e_dec), axis=1)
        d_wv_row = tl.sum(g_row * (e_out_j[None, :] - e_dec), axis=1)
        de_out = de_out + tl.sum(tl.where(offs_i == v_star, g_row, 0.0), axis=0)
        d_row_avg = tl.sum(tl.where(offs_i == u_star, g_row, 0.0), axis=0)
        g_dec = g_dec + tl.where((offs_i == u_star) | (offs_i == v_star), 0.5 * d_row_avg[None, :], g_row)

        d_wu_pr = d_wu_col + d_wu_row
        d_wv_pr = d_wv_col + d_wv_row

        tl.store(d_e_out_ptr + p * stride_dec_p + offs_1d.to(tl.int64) * stride_dec_k + r, de_out, mask=mask_1d)
        tl.store(d_e_in_ptr + p * stride_dec_p + offs_1d.to(tl.int64) * stride_dec_k + r, de_in, mask=mask_1d)

        dep_out = tl.where(valid_p, edge_decay * g_dec, d_en)
        dep_ptrs = (
            d_edges_pre_ptr
            + p * stride_dep_p
            + offs_i.to(tl.int64) * stride_dep_i
            + offs_j.to(tl.int64) * stride_dep_j
            + r
        )
        tl.store(dep_ptrs, dep_out.to(d_edges_pre_ptr.dtype.element_ty), mask=mask_2d)

        pr_idx = p * d_r + r
        ste_base = part_ste_e_ptr + pr_idx * (3 * K)
        tl.store(ste_base + offs_1d, d_wa_pr, mask=mask_1d)
        tl.store(ste_base + K + offs_1d, d_wu_pr, mask=mask_1d)
        tl.store(ste_base + 2 * K + offs_1d, d_wv_pr, mask=mask_1d)

        scal_base = part_scal_e_ptr + pr_idx * 3
        tl.store(scal_base + 0, d_ga_pr)
        tl.store(scal_base + 1, d_sf_pr)
        tl.store(scal_base + 2, d_eta_pr)

    # -----------------------------------------------------------------------
    # Op 5B: Single-Pass Triton Byte AST Depths & Pin/Unpin Triggers
    # (Eliminates 15 integer kernels & PyTorch 2.14 Inductor indirect-gather crash at T=1024)
    # -----------------------------------------------------------------------

    @triton.jit
    def _static_byte_depths_triggers_kernel(
        raw_bytes_ptr,
        doc_id_ptr,
        doc_start_ptr,
        valid_ptr,
        depth_before_out_ptr,
        depth_after_out_ptr,
        pin_hit_out_ptr,
        unpin_hit_out_ptr,
        stride_rb_p,
        stride_doc_p,
        stride_ds_p,
        stride_val_p,
        stride_db_p,
        stride_da_p,
        stride_pin_p,
        stride_unpin_p,
        T,
        max_depth,
    ):
        """1 CTA per lane `p`: exact causal bracket depth & protocol pin/unpin scan in 1 kernel."""
        p = tl.program_id(0).to(tl.int64)
        rb_base = raw_bytes_ptr + p * stride_rb_p
        doc_base = doc_id_ptr + p * stride_doc_p
        ds_base = doc_start_ptr + p * stride_ds_p
        val_base = valid_ptr + p * stride_val_p
        db_base = depth_before_out_ptr + p * stride_db_p
        da_base = depth_after_out_ptr + p * stride_da_p
        pin_base = pin_hit_out_ptr + p * stride_pin_p
        unpin_base = unpin_hit_out_ptr + p * stride_unpin_p

        offs0 = tl.arange(0, 1)
        d_raw = tl.full([1], 0, dtype=tl.int32)
        prev_b1 = tl.full([1], -1, dtype=tl.int32)
        prev_b2 = tl.full([1], -1, dtype=tl.int32)
        prev_doc = tl.full([1], -2, dtype=tl.int32)
        is_first = tl.full([1], 1, dtype=tl.int32)
        zero_1 = tl.full([1], 0, dtype=tl.int32)

        for t in range(0, T):
            rb_i = tl.load(rb_base + t + offs0).to(tl.int32)
            doc_i = tl.load(doc_base + t + offs0).to(tl.int32)
            ds_i = (tl.load(ds_base + t + offs0) != 0).to(tl.int32)
            val_i = (tl.load(val_base + t + offs0) != 0).to(tl.int32)

            is_val = val_i != 0
            eff_ds = is_val & ((is_first != 0) | (ds_i != 0) | (doc_i != prev_doc))
            reset_pre = eff_ds | (val_i == 0)

            b1_cur = tl.where(reset_pre, -1, prev_b1)
            b2_cur = tl.where(reset_pre, -1, prev_b2)
            d_raw_in = tl.where(reset_pre, 0, d_raw)
            d_before = tl.where(reset_pre, 0, tl.minimum(d_raw, max_depth))

            pin_hit = is_val & (b2_cur == 0x1D) & (b1_cur == 69) & (rb_i == 0x0A)
            unpin_hit = is_val & ((rb_i == 0x04) | (rb_i == 0x1E))
            post_reset = (is_val & ((rb_i == 0x04) | (rb_i == 0x13) | (rb_i == 0x1E))) | pin_hit

            is_open = (rb_i == 0x28) | (rb_i == 0x5B) | (rb_i == 0x7B)
            is_close = (rb_i == 0x29) | (rb_i == 0x5D) | (rb_i == 0x7D)
            delta = is_open.to(tl.int32) - is_close.to(tl.int32)

            d_cand = tl.maximum(d_raw_in + delta, 0)
            d_raw = tl.where(is_val, tl.where(post_reset, 0, d_cand), 0)
            d_after = tl.minimum(d_raw, max_depth)

            tl.store(db_base + t + offs0, d_before)
            tl.store(da_base + t + offs0, d_after)
            tl.store(pin_base + t + offs0, tl.where(pin_hit, 1, 0).to(pin_hit_out_ptr.dtype.element_ty))
            tl.store(unpin_base + t + offs0, tl.where(unpin_hit, 1, 0).to(unpin_hit_out_ptr.dtype.element_ty))

            prev_b2 = tl.where(is_val, b1_cur, -1)
            prev_b1 = tl.where(is_val, rb_i, -1)
            prev_doc = doc_i
            is_first = zero_1


# ===========================================================================
# PyTorch `torch.library.custom_op` Registrations (compile-safe + exact bwd)
# ===========================================================================


# ---------------------------------------------------------------------------
# Op 1 Registration: Flash Window + Graph + Sink (L1 & L4/L6)
# ---------------------------------------------------------------------------


@torch.library.custom_op("dcpa::flash_win_graph_fwd", mutates_args=())
def _flash_win_graph_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seg_doc_id: torch.Tensor,
    seg_valid: torch.Tensor,
    scores_g: torch.Tensor,
    v_g: torch.Tensor,
    b_sink: torch.Tensor,
    window_size: int,
    scale: float,
    strict_past: bool,
    k_graph: int,
    has_sink: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    P, S, H, Dh = q.shape
    out = torch.empty((P, S, H, Dh), device=q.device, dtype=q.dtype)
    lse = torch.empty((P, S, H), device=q.device, dtype=torch.float32)
    if S == 0 or P == 0:
        return out, lse

    block_d = _next_pow2_min(Dh, 16)
    use_ieee = _use_ieee_dot_for_tensor(q)
    has_g = k_graph > 0
    val_u8 = _as_u8_mask(seg_valid)
    sink_c = b_sink.contiguous()
    grid = lambda meta: (triton.cdiv(S, meta["BLOCK_M"]), P * H)
    _flash_win_graph_fwd_lse_kernel[grid](
        q,
        k,
        v,
        seg_doc_id,
        val_u8,
        scores_g,
        v_g,
        sink_c,
        out,
        lse,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        seg_doc_id.stride(0),
        seg_doc_id.stride(1),
        val_u8.stride(0),
        val_u8.stride(1),
        scores_g.stride(0) if has_g else 0,
        scores_g.stride(1) if has_g else 0,
        scores_g.stride(2) if has_g else 0,
        scores_g.stride(3) if has_g else 0,
        v_g.stride(0) if has_g else 0,
        v_g.stride(1) if has_g else 0,
        v_g.stride(2) if has_g else 0,
        v_g.stride(3) if has_g else 0,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        lse.stride(0),
        lse.stride(1),
        lse.stride(2),
        S,
        H,
        float(scale),
        D_HEAD=Dh,
        BLOCK_D=block_d,
        WINDOW_SIZE=int(window_size),
        STRICT_PAST=bool(strict_past),
        K_GRAPH=int(k_graph),
        HAS_SINK=bool(has_sink),
        USE_IEEE_DOT=use_ieee,
    )
    return out, lse


@_flash_win_graph_fwd_op.register_fake
def _flash_win_graph_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seg_doc_id: torch.Tensor,
    seg_valid: torch.Tensor,
    scores_g: torch.Tensor,
    v_g: torch.Tensor,
    b_sink: torch.Tensor,
    window_size: int,
    scale: float,
    strict_past: bool,
    k_graph: int,
    has_sink: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    P, S, H, _ = q.shape
    return q.new_empty(q.shape), q.new_empty((P, S, H), dtype=torch.float32)


@torch.library.custom_op("dcpa::flash_win_graph_bwd", mutates_args=())
def _flash_win_graph_bwd_op(
    grad_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    seg_doc_id: torch.Tensor,
    seg_valid: torch.Tensor,
    scores_g: torch.Tensor,
    v_g: torch.Tensor,
    b_sink: torch.Tensor,
    window_size: int,
    scale: float,
    strict_past: bool,
    k_graph: int,
    has_sink: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    P, S, H, Dh = q.shape
    do = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
    dq = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    dk = torch.empty(k.shape, device=k.device, dtype=k.dtype)
    dv = torch.empty(v.shape, device=v.device, dtype=v.dtype)
    has_g = k_graph > 0
    dsg = torch.empty(scores_g.shape, device=q.device, dtype=scores_g.dtype) if has_g else torch.empty((1,), device=q.device, dtype=torch.float32)
    dvg = torch.empty(v_g.shape, device=q.device, dtype=v_g.dtype) if has_g else torch.empty((1,), device=q.device, dtype=q.dtype)
    dsink = torch.zeros(b_sink.shape, device=b_sink.device, dtype=b_sink.dtype)

    if S == 0 or P == 0:
        return dq, dk, dv, dsg, dvg, dsink

    block_d = _next_pow2_min(Dh, 16)
    di = torch.empty((P, S, H), device=q.device, dtype=torch.float32)
    _flash_bwd_preprocess_di_kernel[(S, P * H)](
        do,
        out,
        di,
        do.stride(0),
        do.stride(1),
        do.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        di.stride(0),
        di.stride(1),
        S,
        H,
        D_HEAD=Dh,
        BLOCK_D=block_d,
        num_warps=2,
        num_stages=1,
    )
    use_ieee = _use_ieee_dot_for_tensor(q)
    val_u8 = _as_u8_mask(seg_valid)
    sink_c = b_sink.contiguous()

    # Worst-case partial sink slots for min BLOCK_M = 16
    max_m_blks = (S + 15) // 16
    dsink_part = torch.zeros((P, H, max_m_blks), device=q.device, dtype=torch.float32) if has_sink else dsink

    grid_dq = lambda meta: (triton.cdiv(S, meta["BLOCK_M"]), P * H)
    _flash_win_graph_bwd_dq_kernel[grid_dq](
        q,
        k,
        v,
        do,
        lse,
        di,
        seg_doc_id,
        val_u8,
        scores_g,
        v_g,
        sink_c,
        dq,
        dsg,
        dvg,
        dsink_part,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        do.stride(0),
        do.stride(1),
        do.stride(2),
        lse.stride(0),
        lse.stride(1),
        lse.stride(2),
        seg_doc_id.stride(0),
        seg_doc_id.stride(1),
        val_u8.stride(0),
        val_u8.stride(1),
        scores_g.stride(0) if has_g else 0,
        scores_g.stride(1) if has_g else 0,
        scores_g.stride(2) if has_g else 0,
        scores_g.stride(3) if has_g else 0,
        v_g.stride(0) if has_g else 0,
        v_g.stride(1) if has_g else 0,
        v_g.stride(2) if has_g else 0,
        v_g.stride(3) if has_g else 0,
        dq.stride(0),
        dq.stride(1),
        dq.stride(2),
        dsg.stride(0) if has_g else 0,
        dsg.stride(1) if has_g else 0,
        dsg.stride(2) if has_g else 0,
        dsg.stride(3) if has_g else 0,
        dvg.stride(0) if has_g else 0,
        dvg.stride(1) if has_g else 0,
        dvg.stride(2) if has_g else 0,
        dvg.stride(3) if has_g else 0,
        dsink_part.stride(0) if has_sink else 0,
        dsink_part.stride(1) if has_sink else 0,
        S,
        H,
        float(scale),
        D_HEAD=Dh,
        BLOCK_D=block_d,
        WINDOW_SIZE=int(window_size),
        STRICT_PAST=bool(strict_past),
        K_GRAPH=int(k_graph),
        HAS_SINK=bool(has_sink),
        USE_IEEE_DOT=use_ieee,
    )

    grid_dkv = lambda meta: (triton.cdiv(S, meta["BLOCK_N"]), P * H)
    _flash_win_graph_bwd_dkv_kernel[grid_dkv](
        q,
        k,
        v,
        do,
        lse,
        di,
        seg_doc_id,
        val_u8,
        dk,
        dv,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        do.stride(0),
        do.stride(1),
        do.stride(2),
        lse.stride(0),
        lse.stride(1),
        lse.stride(2),
        seg_doc_id.stride(0),
        seg_doc_id.stride(1),
        val_u8.stride(0),
        val_u8.stride(1),
        dk.stride(0),
        dk.stride(1),
        dk.stride(2),
        dv.stride(0),
        dv.stride(1),
        dv.stride(2),
        S,
        H,
        float(scale),
        D_HEAD=Dh,
        BLOCK_D=block_d,
        WINDOW_SIZE=int(window_size),
        STRICT_PAST=bool(strict_past),
        USE_IEEE_DOT=use_ieee,
    )

    if has_sink:
        dsink = dsink_part.sum(dim=(0, 2)).to(b_sink.dtype)
    return dq, dk, dv, dsg, dvg, dsink


@_flash_win_graph_bwd_op.register_fake
def _flash_win_graph_bwd_fake(
    grad_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    seg_doc_id: torch.Tensor,
    seg_valid: torch.Tensor,
    scores_g: torch.Tensor,
    v_g: torch.Tensor,
    b_sink: torch.Tensor,
    window_size: int,
    scale: float,
    strict_past: bool,
    k_graph: int,
    has_sink: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    has_g = k_graph > 0
    dsg = scores_g.new_empty(scores_g.shape) if has_g else q.new_empty((1,), dtype=torch.float32)
    dvg = v_g.new_empty(v_g.shape) if has_g else q.new_empty((1,))
    return q.new_empty(q.shape), k.new_empty(k.shape), v.new_empty(v.shape), dsg, dvg, b_sink.new_empty(b_sink.shape)


def _flash_win_graph_setup_ctx(ctx, inputs, output) -> None:
    q, k, v, seg_doc_id, seg_valid, scores_g, v_g, b_sink, window_size, scale, strict_past, k_graph, has_sink = inputs
    out, lse = output
    ctx.save_for_backward(q, k, v, out, lse, seg_doc_id, seg_valid, scores_g, v_g, b_sink)
    ctx.window_size = int(window_size)
    ctx.scale = float(scale)
    ctx.strict_past = bool(strict_past)
    ctx.k_graph = int(k_graph)
    ctx.has_sink = bool(has_sink)


def _flash_win_graph_autograd_bwd(ctx, grad_out: torch.Tensor, _grad_lse: torch.Tensor):
    q, k, v, out, lse, seg_doc_id, seg_valid, scores_g, v_g, b_sink = ctx.saved_tensors
    dq, dk, dv, dsg, dvg, dsink = _flash_win_graph_bwd_op(
        grad_out,
        q,
        k,
        v,
        out,
        lse,
        seg_doc_id,
        seg_valid,
        scores_g,
        v_g,
        b_sink,
        ctx.window_size,
        ctx.scale,
        ctx.strict_past,
        ctx.k_graph,
        ctx.has_sink,
    )
    return (
        dq,
        dk,
        dv,
        None,
        None,
        dsg if ctx.k_graph > 0 else None,
        dvg if ctx.k_graph > 0 else None,
        dsink if ctx.has_sink else None,
        None,
        None,
        None,
        None,
        None,
    )


_flash_win_graph_fwd_op.register_autograd(_flash_win_graph_autograd_bwd, setup_context=_flash_win_graph_setup_ctx)


# ---------------------------------------------------------------------------
# Op 2 Registration: Flash CopyRing Forward + Backward
# ---------------------------------------------------------------------------


@torch.library.custom_op("dcpa::flash_copy_ring_fwd", mutates_args=())
def _flash_copy_ring_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    f_stem: torch.Tensor,
    seg_doc_id: torch.Tensor,
    b_sink: torch.Tensor,
    window_size: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    P, S, H, d_k = q.shape
    d_s = int(f_stem.shape[-1])
    out = torch.empty((P, S, d_s), device=f_stem.device, dtype=f_stem.dtype)
    lse = torch.empty((P, S, H), device=f_stem.device, dtype=torch.float32)
    if S == 0 or P == 0:
        return out, lse

    block_dk = _next_pow2_min(d_k, 16)
    block_ds = _next_pow2_min(d_s, 16)
    use_ieee = _use_ieee_dot_for_tensor(q)
    sink_c = b_sink.contiguous()
    grid = lambda meta: (triton.cdiv(S, meta["BLOCK_M"]), P)
    _copy_ring_fwd_lse_kernel[grid](
        q,
        k,
        f_stem,
        seg_doc_id,
        sink_c,
        out,
        lse,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        f_stem.stride(0),
        f_stem.stride(1),
        seg_doc_id.stride(0),
        seg_doc_id.stride(1),
        out.stride(0),
        out.stride(1),
        lse.stride(0),
        lse.stride(1),
        lse.stride(2),
        S,
        float(scale),
        1.0 / float(H),
        H=H,
        D_K=d_k,
        BLOCK_DK=block_dk,
        D_S=d_s,
        BLOCK_DS=block_ds,
        WINDOW_SIZE=int(window_size),
        USE_IEEE_DOT=use_ieee,
    )
    return out, lse


@_flash_copy_ring_fwd_op.register_fake
def _flash_copy_ring_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    f_stem: torch.Tensor,
    seg_doc_id: torch.Tensor,
    b_sink: torch.Tensor,
    window_size: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    P, S, H, _ = q.shape
    return f_stem.new_empty(f_stem.shape), f_stem.new_empty((P, S, H), dtype=torch.float32)


@torch.library.custom_op("dcpa::flash_copy_ring_bwd", mutates_args=())
def _flash_copy_ring_bwd_op(
    grad_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    f_stem: torch.Tensor,
    lse: torch.Tensor,
    seg_doc_id: torch.Tensor,
    b_sink: torch.Tensor,
    window_size: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    P, S, H, d_k = q.shape
    d_s = int(f_stem.shape[-1])
    do = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
    dq = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    dk = torch.empty(k.shape, device=k.device, dtype=k.dtype)
    dv = torch.empty(f_stem.shape, device=f_stem.device, dtype=f_stem.dtype)
    dsink = torch.zeros(b_sink.shape, device=b_sink.device, dtype=b_sink.dtype)
    if S == 0 or P == 0:
        return dq, dk, dv, dsink

    block_dk = _next_pow2_min(d_k, 16)
    block_ds = _next_pow2_min(d_s, 16)
    use_ieee = _use_ieee_dot_for_tensor(q)
    sink_c = b_sink.contiguous()
    dh_buf = torch.empty((P, S, H), device=q.device, dtype=torch.float32)
    max_m_blks = (S + 15) // 16
    dsink_part = torch.zeros((P, H, max_m_blks), device=q.device, dtype=torch.float32)

    grid_dq = lambda meta: (triton.cdiv(S, meta["BLOCK_M"]), P * H)
    _copy_ring_bwd_dq_dh_kernel[grid_dq](
        q,
        k,
        f_stem,
        do,
        lse,
        seg_doc_id,
        sink_c,
        dq,
        dh_buf,
        dsink_part,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        f_stem.stride(0),
        f_stem.stride(1),
        do.stride(0),
        do.stride(1),
        lse.stride(0),
        lse.stride(1),
        lse.stride(2),
        seg_doc_id.stride(0),
        seg_doc_id.stride(1),
        dq.stride(0),
        dq.stride(1),
        dq.stride(2),
        dsink_part.stride(0),
        dsink_part.stride(1),
        S,
        H,
        float(scale),
        1.0 / float(H),
        D_K=d_k,
        BLOCK_DK=block_dk,
        D_S=d_s,
        BLOCK_DS=block_ds,
        WINDOW_SIZE=int(window_size),
        USE_IEEE_DOT=use_ieee,
    )

    grid_dkv = lambda meta: (triton.cdiv(S, meta["BLOCK_N"]), P)
    _copy_ring_bwd_dkv_kernel[grid_dkv](
        q,
        k,
        f_stem,
        do,
        lse,
        dh_buf,
        seg_doc_id,
        dk,
        dv,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        f_stem.stride(0),
        f_stem.stride(1),
        do.stride(0),
        do.stride(1),
        lse.stride(0),
        lse.stride(1),
        lse.stride(2),
        seg_doc_id.stride(0),
        seg_doc_id.stride(1),
        dk.stride(0),
        dk.stride(1),
        dk.stride(2),
        dv.stride(0),
        dv.stride(1),
        S,
        float(scale),
        1.0 / float(H),
        H=H,
        D_K=d_k,
        BLOCK_DK=block_dk,
        D_S=d_s,
        BLOCK_DS=block_ds,
        WINDOW_SIZE=int(window_size),
        USE_IEEE_DOT=use_ieee,
    )
    dsink = dsink_part.sum(dim=(0, 2)).to(b_sink.dtype)
    return dq, dk, dv, dsink


@_flash_copy_ring_bwd_op.register_fake
def _flash_copy_ring_bwd_fake(
    grad_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    f_stem: torch.Tensor,
    lse: torch.Tensor,
    seg_doc_id: torch.Tensor,
    b_sink: torch.Tensor,
    window_size: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        q.new_empty(q.shape),
        k.new_empty(k.shape),
        f_stem.new_empty(f_stem.shape),
        b_sink.new_empty(b_sink.shape),
    )


def _flash_copy_ring_setup_ctx(ctx, inputs, output) -> None:
    q, k, f_stem, seg_doc_id, b_sink, window_size, scale = inputs
    _out, lse = output
    ctx.save_for_backward(q, k, f_stem, lse, seg_doc_id, b_sink)
    ctx.window_size = int(window_size)
    ctx.scale = float(scale)


def _flash_copy_ring_autograd_bwd(ctx, grad_out: torch.Tensor, _grad_lse: torch.Tensor):
    q, k, f_stem, lse, seg_doc_id, b_sink = ctx.saved_tensors
    dq, dk, dv, dsink = _flash_copy_ring_bwd_op(
        grad_out, q, k, f_stem, lse, seg_doc_id, b_sink, ctx.window_size, ctx.scale
    )
    return dq, dk, dv, None, dsink, None, None


_flash_copy_ring_fwd_op.register_autograd(_flash_copy_ring_autograd_bwd, setup_context=_flash_copy_ring_setup_ctx)


# ---------------------------------------------------------------------------
# Op 3 Registration: Fused Cosine-Linear + Cross-Entropy (V = 256)
# ---------------------------------------------------------------------------


@torch.library.custom_op("dcpa::fused_cosine_ce_fwd", mutates_args=())
def _fused_cosine_ce_fwd_op(
    h_2d: torch.Tensor,
    w_out: torch.Tensor,
    vocab_temp: torch.Tensor,
    targets_1d: torch.Tensor,
    h_eps: float,
    w_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Hybrid cuBLAS Tensor Core GEMM + 1-Pass Register-Resident Triton V=256 Softmax-CE Forward.

    Uses `chunk=32768` (~16 MiB FP16/BF16 logits tile, saving >580 MiB peak VRAM vs 2x134 MiB)
    with pre-allocated workspace and only 3 GPU kernel launches per chunk instead of ~21!
    """
    N, D = h_2d.shape
    ce_out = torch.empty((N,), device=h_2d.device, dtype=torch.float32)
    lse_out = torch.empty((N,), device=h_2d.device, dtype=torch.float32)
    if N == 0:
        return ce_out, lse_out

    use_fp32_dot = _use_ieee_dot_for_tensor(h_2d)
    dot_dtype = torch.float32 if use_fp32_dot else h_2d.dtype
    w_f = w_out.float()
    w_n = w_f * torch.rsqrt(w_f.pow(2).sum(dim=-1, keepdim=True) + float(w_eps))
    w_dot = (w_n if dot_dtype == torch.float32 else w_n.to(dot_dtype)).contiguous()
    w_dot_t = w_dot.t().contiguous()
    temp_c = vocab_temp.float().reshape(()).contiguous()
    h_c = h_2d if h_2d.stride(1) == 1 else h_2d.contiguous()
    tgt_c = targets_1d if targets_1d.is_contiguous() else targets_1d.contiguous()

    chunk = 32768
    c_alloc = min(N, chunk)
    block_d = _next_pow2_min(D, 16)
    h_dot_buf = torch.empty((c_alloc, D), device=h_2d.device, dtype=dot_dtype)
    raw_cos_buf = torch.empty((c_alloc, w_out.shape[0]), device=h_2d.device, dtype=dot_dtype)

    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        m_len = e - s
        h_dot = h_dot_buf[:m_len]
        raw_cos = raw_cos_buf[:m_len]
        _cos_row_l2_norm_kernel[(m_len,)](
            h_c[s:e],
            h_dot,
            h_c.stride(0),
            h_dot.stride(0),
            float(h_eps),
            D=D,
            BLOCK_D=block_d,
            num_warps=2,
            num_stages=1,
        )
        torch.mm(h_dot, w_dot_t, out=raw_cos)
        _cos_v256_ce_fwd_kernel[(m_len,)](
            raw_cos,
            temp_c,
            tgt_c[s:e],
            ce_out[s:e],
            lse_out[s:e],
            raw_cos.stride(0),
            num_warps=2,
            num_stages=1,
        )
    return ce_out, lse_out


@_fused_cosine_ce_fwd_op.register_fake
def _fused_cosine_ce_fwd_fake(
    h_2d: torch.Tensor,
    w_out: torch.Tensor,
    vocab_temp: torch.Tensor,
    targets_1d: torch.Tensor,
    h_eps: float,
    w_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    N = h_2d.shape[0]
    return h_2d.new_empty((N,), dtype=torch.float32), h_2d.new_empty((N,), dtype=torch.float32)


@torch.library.custom_op("dcpa::fused_cosine_ce_bwd", mutates_args=())
def _fused_cosine_ce_bwd_op(
    grad_ce: torch.Tensor,
    h_2d: torch.Tensor,
    w_out: torch.Tensor,
    vocab_temp: torch.Tensor,
    targets_1d: torch.Tensor,
    lse_1d: torch.Tensor,
    h_eps: float,
    w_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Hybrid cuBLAS Tensor Core + 1-Pass Register-Resident Triton V=256 Cosine-CE Backward."""
    N, D = h_2d.shape
    dh = torch.empty((N, D), device=h_2d.device, dtype=h_2d.dtype)
    dw_n = torch.zeros(w_out.shape, device=w_out.device, dtype=torch.float32)
    dtemp = torch.zeros((), device=h_2d.device, dtype=torch.float32)
    if N == 0:
        return dh, dw_n.to(w_out.dtype), dtemp.to(vocab_temp.dtype)

    use_fp32_dot = _use_ieee_dot_for_tensor(h_2d)
    dot_dtype = torch.float32 if use_fp32_dot else h_2d.dtype
    w_f = w_out.float()
    inv_w = torch.rsqrt(w_f.pow(2).sum(dim=-1, keepdim=True) + float(w_eps))
    w_n = w_f * inv_w
    w_dot = (w_n if dot_dtype == torch.float32 else w_n.to(dot_dtype)).contiguous()
    w_dot_t = w_dot.t().contiguous()
    temp_c = vocab_temp.float().reshape(()).contiguous()
    h_c = h_2d if h_2d.stride(1) == 1 else h_2d.contiguous()
    tgt_c = targets_1d if targets_1d.is_contiguous() else targets_1d.contiguous()
    lse_c = lse_1d if lse_1d.is_contiguous() else lse_1d.contiguous()
    gce_c = grad_ce if grad_ce.is_contiguous() else grad_ce.contiguous()

    chunk = 32768
    c_alloc = min(N, chunk)
    block_d = _next_pow2_min(D, 16)
    h_dot_buf = torch.empty((c_alloc, D), device=h_2d.device, dtype=dot_dtype)
    raw_cos_buf = torch.empty((c_alloc, w_out.shape[0]), device=h_2d.device, dtype=dot_dtype)
    dhn_buf = torch.empty((c_alloc, D), device=h_2d.device, dtype=dot_dtype)
    dtemp_row_buf = torch.empty((c_alloc,), device=h_2d.device, dtype=torch.float32)
    row_scale_buf = torch.empty((c_alloc,), device=h_2d.device, dtype=torch.float32) if (not use_fp32_dot) else dtemp_row_buf
    h_scaled_buf = torch.empty((c_alloc, D), device=h_2d.device, dtype=dot_dtype) if (not use_fp32_dot) else h_dot_buf
    dw_tmp_buf = torch.empty(w_out.shape, device=h_2d.device, dtype=dot_dtype) if (not use_fp32_dot) else w_dot
    dummy_scalar = temp_c

    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        m_len = e - s
        h_dot = h_dot_buf[:m_len]
        raw_cos = raw_cos_buf[:m_len]
        dhn_q = dhn_buf[:m_len]
        _cos_row_l2_norm_kernel[(m_len,)](
            h_c[s:e],
            h_dot,
            h_c.stride(0),
            h_dot.stride(0),
            float(h_eps),
            D=D,
            BLOCK_D=block_d,
            num_warps=2,
            num_stages=1,
        )
        torch.mm(h_dot, w_dot_t, out=raw_cos)
        # Overwrite `raw_cos` in-place with `dl_q` (same `[m_len, 256]` shape & `dot_dtype` -> 0 alloc!)
        dl_q = raw_cos
        _cos_v256_ce_bwd_prep_kernel[(m_len,)](
            raw_cos,
            temp_c,
            tgt_c[s:e],
            lse_c[s:e],
            gce_c[s:e],
            dl_q,
            row_scale_buf[:m_len],
            dtemp_row_buf[:m_len],
            raw_cos.stride(0),
            dl_q.stride(0),
            USE_FP32=use_fp32_dot,
            num_warps=2,
            num_stages=1,
        )
        dtemp.add_(dtemp_row_buf[:m_len].sum())
        torch.mm(dl_q, w_dot, out=dhn_q)

        if use_fp32_dot:
            dw_n.addmm_(dl_q.t(), h_dot)
            _cos_bwd_dh_and_hscale_kernel[(m_len,)](
                h_c[s:e],
                dhn_q,
                row_scale_buf,
                dummy_scalar,
                dh[s:e],
                h_scaled_buf,
                h_c.stride(0),
                dhn_q.stride(0),
                dh.stride(0),
                h_scaled_buf.stride(0),
                float(h_eps),
                D=D,
                BLOCK_D=block_d,
                USE_FP32=True,
                num_warps=2,
                num_stages=1,
            )
        else:
            r_sc = row_scale_buf[:m_len]
            g_max = r_sc.amax().clamp_min(1.0e-12)
            h_sc = h_scaled_buf[:m_len]
            _cos_bwd_dh_and_hscale_kernel[(m_len,)](
                h_c[s:e],
                dhn_q,
                r_sc,
                g_max,
                dh[s:e],
                h_sc,
                h_c.stride(0),
                dhn_q.stride(0),
                dh.stride(0),
                h_sc.stride(0),
                float(h_eps),
                D=D,
                BLOCK_D=block_d,
                USE_FP32=False,
                num_warps=2,
                num_stages=1,
            )
            torch.mm(dl_q.t(), h_sc, out=dw_tmp_buf)
            dw_n.addcmul_(dw_tmp_buf.float(), g_max, value=4.0)

    dw = (inv_w * (dw_n - w_n * (dw_n * w_n).sum(dim=-1, keepdim=True))).to(w_out.dtype)
    return dh, dw, dtemp.to(vocab_temp.dtype)


@_fused_cosine_ce_bwd_op.register_fake
def _fused_cosine_ce_bwd_fake(
    grad_ce: torch.Tensor,
    h_2d: torch.Tensor,
    w_out: torch.Tensor,
    vocab_temp: torch.Tensor,
    targets_1d: torch.Tensor,
    lse_1d: torch.Tensor,
    h_eps: float,
    w_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return h_2d.new_empty(h_2d.shape), w_out.new_empty(w_out.shape), vocab_temp.new_empty(vocab_temp.shape)


def _fused_cosine_ce_setup_ctx(ctx, inputs, output) -> None:
    h_2d, w_out, vocab_temp, targets_1d, h_eps, w_eps = inputs
    _ce, lse = output
    ctx.save_for_backward(h_2d, w_out, vocab_temp, targets_1d, lse)
    ctx.h_eps = float(h_eps)
    ctx.w_eps = float(w_eps)


def _fused_cosine_ce_autograd_bwd(ctx, grad_ce: torch.Tensor, _grad_lse: torch.Tensor):
    h_2d, w_out, vocab_temp, targets_1d, lse = ctx.saved_tensors
    dh, dw, dtemp = _fused_cosine_ce_bwd_op(
        grad_ce, h_2d, w_out, vocab_temp, targets_1d, lse, ctx.h_eps, ctx.w_eps
    )
    return dh, dw, dtemp, None, None, None


_fused_cosine_ce_fwd_op.register_autograd(_fused_cosine_ce_autograd_bwd, setup_context=_fused_cosine_ce_setup_ctx)


# ---------------------------------------------------------------------------
# Op 4 Registrations: Training RMSNorm, Masked SwiGLU, Atomic-Free MoE Unpermute
# ---------------------------------------------------------------------------


@torch.library.custom_op("dcpa::fused_rmsnorm_fwd", mutates_args=())
def _fused_rmsnorm_fwd_op(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    M, N = x_2d.shape
    y = torch.empty((M, N), device=x_2d.device, dtype=x_2d.dtype)
    rstd = torch.empty((M,), device=x_2d.device, dtype=torch.float32)
    if M == 0:
        return y, rstd
    x_c = x_2d if x_2d.stride(1) == 1 else x_2d.contiguous()
    block_n = triton.next_power_of_2(N)
    _rmsnorm_fwd_rstd_kernel[(M,)](
        x_c,
        weight,
        y,
        rstd,
        x_c.stride(0),
        y.stride(0),
        N,
        1.0 / float(N),
        float(eps),
        BLOCK_N=block_n,
    )
    return y, rstd


@_fused_rmsnorm_fwd_op.register_fake
def _fused_rmsnorm_fwd_fake(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return x_2d.new_empty(x_2d.shape), x_2d.new_empty((x_2d.shape[0],), dtype=torch.float32)


@torch.library.custom_op("dcpa::fused_rmsnorm_bwd", mutates_args=())
def _fused_rmsnorm_bwd_op(
    dy_2d: torch.Tensor,
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    M, N = x_2d.shape
    dx = torch.empty((M, N), device=x_2d.device, dtype=x_2d.dtype)
    if M == 0:
        return dx, torch.zeros_like(weight)
    x_c = x_2d if x_2d.stride(1) == 1 else x_2d.contiguous()
    dy_c = dy_2d if dy_2d.stride(1) == 1 else dy_2d.contiguous()
    block_n = triton.next_power_of_2(N)
    n_splits = min(64, max(1, (M + 127) // 128))
    rows_per_split = (M + n_splits - 1) // n_splits
    dw_splits = torch.empty((n_splits, N), device=x_2d.device, dtype=torch.float32)
    _rmsnorm_bwd_kernel[(n_splits,)](
        x_c,
        weight,
        dy_c,
        rstd,
        dx,
        dw_splits,
        x_c.stride(0),
        dy_c.stride(0),
        dx.stride(0),
        dw_splits.stride(0),
        M,
        rows_per_split,
        N,
        1.0 / float(N),
        BLOCK_N=block_n,
    )
    dw = dw_splits.sum(dim=0).to(weight.dtype)
    return dx, dw


@_fused_rmsnorm_bwd_op.register_fake
def _fused_rmsnorm_bwd_fake(
    dy_2d: torch.Tensor,
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return x_2d.new_empty(x_2d.shape), weight.new_empty(weight.shape)


def _fused_rmsnorm_setup_ctx(ctx, inputs, output) -> None:
    x_2d, weight, _eps = inputs
    _y, rstd = output
    ctx.save_for_backward(x_2d, weight, rstd)


def _fused_rmsnorm_autograd_bwd(ctx, grad_y: torch.Tensor, _grad_rstd: torch.Tensor):
    x_2d, weight, rstd = ctx.saved_tensors
    dx, dw = _fused_rmsnorm_bwd_op(grad_y, x_2d, weight, rstd)
    return dx, dw, None


_fused_rmsnorm_fwd_op.register_autograd(_fused_rmsnorm_autograd_bwd, setup_context=_fused_rmsnorm_setup_ctx)


@torch.library.custom_op("dcpa::fused_masked_swiglu_fwd", mutates_args=())
def _fused_masked_swiglu_fwd_op(
    gu: torch.Tensor,
    active_row: torch.Tensor,
    has_mask: bool,
) -> torch.Tensor:
    from dcpa.ops.triton_fused import _masked_swiglu_kernel

    M, two_h = gu.shape
    H = two_h // 2
    out = torch.empty((M, H), device=gu.device, dtype=gu.dtype)
    if M == 0:
        return out
    gu_c = gu if gu.stride(1) == 1 else gu.contiguous()
    mask_1d = _as_u8_mask(active_row).reshape(M).contiguous() if has_mask else gu_c
    grid = lambda meta: (M, triton.cdiv(H, meta["BLOCK_H"]))
    _masked_swiglu_kernel[grid](
        gu_c,
        mask_1d,
        out,
        gu_c.stride(0),
        out.stride(0),
        H,
        HAS_MASK=bool(has_mask),
    )
    return out


@_fused_masked_swiglu_fwd_op.register_fake
def _fused_masked_swiglu_fwd_fake(
    gu: torch.Tensor,
    active_row: torch.Tensor,
    has_mask: bool,
) -> torch.Tensor:
    return gu.new_empty((gu.shape[0], gu.shape[1] // 2))


@torch.library.custom_op("dcpa::fused_masked_swiglu_bwd", mutates_args=())
def _fused_masked_swiglu_bwd_op(
    dact: torch.Tensor,
    gu: torch.Tensor,
    active_row: torch.Tensor,
    has_mask: bool,
) -> torch.Tensor:
    M, two_h = gu.shape
    H = two_h // 2
    dgu = torch.empty((M, two_h), device=gu.device, dtype=gu.dtype)
    if M == 0:
        return dgu
    gu_c = gu if gu.stride(1) == 1 else gu.contiguous()
    da_c = dact if dact.stride(1) == 1 else dact.contiguous()
    mask_1d = _as_u8_mask(active_row).reshape(M).contiguous() if has_mask else gu_c
    grid = lambda meta: (M, triton.cdiv(H, meta["BLOCK_H"]))
    _masked_swiglu_bwd_kernel[grid](
        gu_c,
        mask_1d,
        da_c,
        dgu,
        gu_c.stride(0),
        da_c.stride(0),
        dgu.stride(0),
        H,
        HAS_MASK=bool(has_mask),
    )
    return dgu


@_fused_masked_swiglu_bwd_op.register_fake
def _fused_masked_swiglu_bwd_fake(
    dact: torch.Tensor,
    gu: torch.Tensor,
    active_row: torch.Tensor,
    has_mask: bool,
) -> torch.Tensor:
    return gu.new_empty(gu.shape)


def _fused_masked_swiglu_setup_ctx(ctx, inputs, output) -> None:
    gu, active_row, has_mask = inputs
    ctx.save_for_backward(gu, active_row)
    ctx.has_mask = bool(has_mask)


def _fused_masked_swiglu_autograd_bwd(ctx, grad_act: torch.Tensor):
    gu, active_row = ctx.saved_tensors
    dgu = _fused_masked_swiglu_bwd_op(grad_act, gu, active_row, ctx.has_mask)
    return dgu, None, None


_fused_masked_swiglu_fwd_op.register_autograd(
    _fused_masked_swiglu_autograd_bwd, setup_context=_fused_masked_swiglu_setup_ctx
)


@torch.library.custom_op("dcpa::fused_moe_unperm_res_fwd", mutates_args=())
def _fused_moe_unperm_res_fwd_op(
    x: torch.Tensor,
    y_shared: torch.Tensor,
    y_raw: torch.Tensor,
    inv_perm: torch.Tensor,
    g_base: torch.Tensor,
    sample_mask: torch.Tensor,
    has_mask: bool,
) -> torch.Tensor:
    from dcpa.ops.triton_fused import _moe_unpermute_residual_oop_kernel

    N, D = x.shape
    top_k = int(g_base.shape[1])
    out = torch.empty((N, D), device=x.device, dtype=x.dtype)
    if N == 0:
        return out
    x_c = x if x.stride(1) == 1 else x.contiguous()
    ys_c = y_shared if y_shared.stride(1) == 1 else y_shared.contiguous()
    yr_c = y_raw if y_raw.stride(1) == 1 else y_raw.contiguous()
    g_flat = g_base.contiguous().view(-1)
    mask_1d = _as_u8_mask(sample_mask).reshape(N).contiguous() if has_mask else x_c
    grid = lambda meta: (N, triton.cdiv(D, meta["BLOCK_D"]))
    _moe_unpermute_residual_oop_kernel[grid](
        x_c,
        ys_c,
        yr_c,
        inv_perm,
        g_flat,
        mask_1d,
        out,
        x_c.stride(0),
        ys_c.stride(0),
        yr_c.stride(0),
        out.stride(0),
        D,
        TOP_K=top_k,
        HAS_MASK=bool(has_mask),
    )
    return out


@_fused_moe_unperm_res_fwd_op.register_fake
def _fused_moe_unperm_res_fwd_fake(
    x: torch.Tensor,
    y_shared: torch.Tensor,
    y_raw: torch.Tensor,
    inv_perm: torch.Tensor,
    g_base: torch.Tensor,
    sample_mask: torch.Tensor,
    has_mask: bool,
) -> torch.Tensor:
    return x.new_empty(x.shape)


@torch.library.custom_op("dcpa::fused_moe_unperm_res_bwd", mutates_args=())
def _fused_moe_unperm_res_bwd_op(
    grad_out: torch.Tensor,
    y_raw: torch.Tensor,
    inv_perm: torch.Tensor,
    g_base: torch.Tensor,
    sample_mask: torch.Tensor,
    has_mask: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, D = grad_out.shape
    top_k = int(g_base.shape[1])
    dy_raw = torch.empty(y_raw.shape, device=y_raw.device, dtype=y_raw.dtype)
    dg_base = torch.empty(g_base.shape, device=g_base.device, dtype=torch.float32)
    if N == 0:
        return dy_raw, dg_base.to(g_base.dtype)
    do_c = grad_out if grad_out.stride(1) == 1 else grad_out.contiguous()
    yr_c = y_raw if y_raw.stride(1) == 1 else y_raw.contiguous()
    g_flat = g_base.contiguous().view(-1)
    mask_1d = _as_u8_mask(sample_mask).reshape(N).contiguous() if has_mask else do_c
    block_d = triton.next_power_of_2(D)
    _moe_unperm_bwd_kernel[(N,)](
        do_c,
        yr_c,
        inv_perm,
        g_flat,
        mask_1d,
        dy_raw,
        dg_base.view(-1),
        do_c.stride(0),
        yr_c.stride(0),
        dy_raw.stride(0),
        D,
        TOP_K=top_k,
        HAS_MASK=bool(has_mask),
        BLOCK_D=block_d,
    )
    return dy_raw, dg_base.to(g_base.dtype)


@_fused_moe_unperm_res_bwd_op.register_fake
def _fused_moe_unperm_res_bwd_fake(
    grad_out: torch.Tensor,
    y_raw: torch.Tensor,
    inv_perm: torch.Tensor,
    g_base: torch.Tensor,
    sample_mask: torch.Tensor,
    has_mask: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return y_raw.new_empty(y_raw.shape), g_base.new_empty(g_base.shape)


def _fused_moe_unperm_setup_ctx(ctx, inputs, output) -> None:
    _x, _y_shared, y_raw, inv_perm, g_base, sample_mask, has_mask = inputs
    ctx.save_for_backward(y_raw, inv_perm, g_base, sample_mask)
    ctx.has_mask = bool(has_mask)


def _fused_moe_unperm_autograd_bwd(ctx, grad_out: torch.Tensor):
    y_raw, inv_perm, g_base, sample_mask = ctx.saved_tensors
    dy_raw, dg_base = _fused_moe_unperm_res_bwd_op(grad_out, y_raw, inv_perm, g_base, sample_mask, ctx.has_mask)
    return grad_out, grad_out, dy_raw, None, dg_base, None, None


_fused_moe_unperm_res_fwd_op.register_autograd(
    _fused_moe_unperm_autograd_bwd, setup_context=_fused_moe_unperm_setup_ctx
)


# ---------------------------------------------------------------------------
# Op 5 Registration: Single-Pass Triton `static_lif_scan` Discrete Firing
# ---------------------------------------------------------------------------


@torch.library.custom_op("dcpa::static_lif_discrete", mutates_args=())
def _static_lif_discrete_op(
    drive_det: torch.Tensor,
    raw_bytes: torch.Tensor,
    byte_valid: torch.Tensor,
    eff_doc_start: torch.Tensor,
    eff_doc_end: torch.Tensor,
    theta_f: torch.Tensor,
    lif_lambda: float,
    max_seg_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    P, T = drive_det.shape
    if T == 0 or P == 0:
        return (
            torch.empty((P, T), device=drive_det.device, dtype=torch.bool),
            torch.empty((P, T), device=drive_det.device, dtype=torch.bool),
        )

    seg_starts_b = torch.empty((P, T), device=drive_det.device, dtype=torch.bool)
    spikes_b = torch.empty((P, T), device=drive_det.device, dtype=torch.bool)
    seg_starts_u8 = seg_starts_b.view(torch.uint8)
    spikes_u8 = spikes_b.view(torch.uint8)
    drv_c = drive_det.float() if (drive_det.dtype != torch.float32 or drive_det.stride(-1) != 1) else drive_det
    if drv_c.stride(-1) != 1:
        drv_c = drv_c.contiguous()
    rb_c = raw_bytes if raw_bytes.stride(-1) == 1 else raw_bytes.contiguous()
    val_u8 = _as_u8_mask(byte_valid)
    val_c = val_u8 if val_u8.stride(-1) == 1 else val_u8.contiguous()
    ds_u8 = _as_u8_mask(eff_doc_start)
    ds_c = ds_u8 if ds_u8.stride(-1) == 1 else ds_u8.contiguous()
    de_u8 = _as_u8_mask(eff_doc_end)
    de_c = de_u8 if de_u8.stride(-1) == 1 else de_u8.contiguous()
    th_c = theta_f.float().reshape(()).contiguous()
    L = int(max_seg_len)
    utf8_soft_cap = max(1, L - 3) if L > 3 else L

    _static_lif_discrete_kernel[(P,)](
        drv_c,
        rb_c,
        val_c,
        ds_c,
        de_c,
        th_c,
        seg_starts_u8,
        spikes_u8,
        drv_c.stride(0),
        rb_c.stride(0),
        val_c.stride(0),
        ds_c.stride(0),
        de_c.stride(0),
        seg_starts_u8.stride(0),
        spikes_u8.stride(0),
        T,
        float(lif_lambda),
        MAX_SEG_LEN=L,
        UTF8_SOFT_CAP=utf8_soft_cap,
        num_warps=1,
        num_stages=1,
    )
    return seg_starts_b, spikes_b


@_static_lif_discrete_op.register_fake
def _static_lif_discrete_fake(
    drive_det: torch.Tensor,
    raw_bytes: torch.Tensor,
    byte_valid: torch.Tensor,
    eff_doc_start: torch.Tensor,
    eff_doc_end: torch.Tensor,
    theta_f: torch.Tensor,
    lif_lambda: float,
    max_seg_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return drive_det.new_empty(drive_det.shape, dtype=torch.bool), drive_det.new_empty(drive_det.shape, dtype=torch.bool)


@torch.library.custom_op("dcpa::static_byte_depths_triggers", mutates_args=())
def _static_byte_depths_triggers_op(
    raw_bytes: torch.Tensor,
    doc_id_byte: torch.Tensor,
    doc_start_byte: torch.Tensor,
    byte_valid: torch.Tensor,
    max_depth: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    P, T = raw_bytes.shape
    dev = raw_bytes.device
    depth_before = torch.empty((P, T), device=dev, dtype=torch.int32)
    depth_after = torch.empty((P, T), device=dev, dtype=torch.int32)
    pin_hit_b = torch.empty((P, T), device=dev, dtype=torch.bool)
    unpin_hit_b = torch.empty((P, T), device=dev, dtype=torch.bool)
    if P == 0 or T == 0:
        return depth_before, depth_after, pin_hit_b, unpin_hit_b

    rb_c = raw_bytes if raw_bytes.stride(-1) == 1 else raw_bytes.contiguous()
    doc_c = (
        doc_id_byte
        if (doc_id_byte.dtype == torch.int32 and doc_id_byte.stride(-1) == 1)
        else doc_id_byte.to(torch.int32).contiguous()
    )
    ds_u8 = _as_u8_mask(doc_start_byte)
    ds_c = ds_u8 if ds_u8.stride(-1) == 1 else ds_u8.contiguous()
    val_u8 = _as_u8_mask(byte_valid)
    val_c = val_u8 if val_u8.stride(-1) == 1 else val_u8.contiguous()
    pin_u8 = pin_hit_b.view(torch.uint8)
    unpin_u8 = unpin_hit_b.view(torch.uint8)

    _static_byte_depths_triggers_kernel[(P,)](
        rb_c,
        doc_c,
        ds_c,
        val_c,
        depth_before,
        depth_after,
        pin_u8,
        unpin_u8,
        rb_c.stride(0),
        doc_c.stride(0),
        ds_c.stride(0),
        val_c.stride(0),
        depth_before.stride(0),
        depth_after.stride(0),
        pin_u8.stride(0),
        unpin_u8.stride(0),
        T,
        int(max_depth),
        num_warps=1,
        num_stages=1,
    )
    return depth_before, depth_after, pin_hit_b, unpin_hit_b


@_static_byte_depths_triggers_op.register_fake
def _static_byte_depths_triggers_fake(
    raw_bytes: torch.Tensor,
    doc_id_byte: torch.Tensor,
    doc_start_byte: torch.Tensor,
    byte_valid: torch.Tensor,
    max_depth: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        raw_bytes.new_empty(raw_bytes.shape, dtype=torch.int32),
        raw_bytes.new_empty(raw_bytes.shape, dtype=torch.int32),
        raw_bytes.new_empty(raw_bytes.shape, dtype=torch.bool),
        raw_bytes.new_empty(raw_bytes.shape, dtype=torch.bool),
    )


# ---------------------------------------------------------------------------
# Op 6 Registration: K2 Orthogonal RoPE Training Autograd (Zero New Kernels!)
# ---------------------------------------------------------------------------


@torch.library.custom_op("dcpa::fused_concept_rope_2d", mutates_args=())
def _fused_concept_rope_2d_op(
    x4: torch.Tensor,
    pos2: torch.Tensor,
    dep2: torch.Tensor,
    theta_base: float,
    scope_period: float,
    inverse: bool,
) -> torch.Tensor:
    from dcpa.ops.triton_fused import _concept_rope_2d_oop_kernel

    P, S, H, Dh = x4.shape
    out4 = torch.empty((P, S, H, Dh), device=x4.device, dtype=x4.dtype)
    if x4.numel() == 0:
        return out4
    x_c = x4 if x4.stride(-1) == 1 else x4.contiguous()
    half = Dh // 2
    scope_pairs = max(1, half // 4)
    pos_pairs = half - scope_pairs
    pos_dim = max(pos_pairs * 2, 2)
    pos_log_scale = -2.0 * math.log(float(theta_base)) / float(pos_dim)
    scope_step = 2.0 * math.pi / float(scope_period)
    block_half = triton.next_power_of_2(half)
    block_h = min(16, triton.next_power_of_2(H))
    _concept_rope_2d_oop_kernel[(P * S,)](
        x_c,
        pos2,
        dep2,
        out4,
        x_c.stride(0),
        x_c.stride(1),
        x_c.stride(2),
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
    return out4


@_fused_concept_rope_2d_op.register_fake
def _fused_concept_rope_2d_fake(
    x4: torch.Tensor,
    pos2: torch.Tensor,
    dep2: torch.Tensor,
    theta_base: float,
    scope_period: float,
    inverse: bool,
) -> torch.Tensor:
    return x4.new_empty(x4.shape)


def _fused_concept_rope_setup_ctx(ctx, inputs, output) -> None:
    _x4, pos2, dep2, theta_base, scope_period, inverse = inputs
    ctx.save_for_backward(pos2, dep2)
    ctx.theta_base = float(theta_base)
    ctx.scope_period = float(scope_period)
    ctx.inverse = bool(inverse)


def _fused_concept_rope_autograd_bwd(ctx, grad_out: torch.Tensor):
    pos2, dep2 = ctx.saved_tensors
    dx = _fused_concept_rope_2d_op(
        grad_out, pos2, dep2, ctx.theta_base, ctx.scope_period, not ctx.inverse
    )
    return dx, None, None, None, None, None


_fused_concept_rope_2d_op.register_autograd(
    _fused_concept_rope_autograd_bwd, setup_context=_fused_concept_rope_setup_ctx
)


@torch.library.custom_op("dcpa::fused_holo_rope", mutates_args=())
def _fused_holo_rope_op(
    x_2d: torch.Tensor,
    pos_1d: torch.Tensor,
    cos_tbl: torch.Tensor,
    sin_tbl: torch.Tensor,
    period: float,
    num_harmonics: int,
    max_pos: int,
    use_table: bool,
    inverse: bool,
) -> torch.Tensor:
    from dcpa.ops.triton_fused import _holo_rope_oop_kernel

    M, D = x_2d.shape
    out = torch.empty((M, D), device=x_2d.device, dtype=x_2d.dtype)
    if M == 0:
        return out
    x_c = x_2d if x_2d.stride(1) == 1 else x_2d.contiguous()
    pos_c = pos_1d if pos_1d.is_contiguous() else pos_1d.contiguous()
    half = D // 2
    block_half = triton.next_power_of_2(half)
    holo_step = 2.0 * math.pi / float(period)
    stride_tbl = int(cos_tbl.stride(0)) if use_table else 1
    _holo_rope_oop_kernel[(M,)](
        x_c,
        pos_c,
        cos_tbl if use_table else x_c,
        sin_tbl if use_table else x_c,
        out,
        x_c.stride(0),
        out.stride(0),
        stride_tbl,
        HALF=half,
        MAX_POS=int(max_pos) if use_table else 0,
        NUM_HARMONICS=int(num_harmonics),
        HOLO_STEP=holo_step,
        USE_TABLE=bool(use_table),
        INVERSE=bool(inverse),
        BLOCK_HALF=block_half,
    )
    return out


@_fused_holo_rope_op.register_fake
def _fused_holo_rope_fake(
    x_2d: torch.Tensor,
    pos_1d: torch.Tensor,
    cos_tbl: torch.Tensor,
    sin_tbl: torch.Tensor,
    period: float,
    num_harmonics: int,
    max_pos: int,
    use_table: bool,
    inverse: bool,
) -> torch.Tensor:
    return x_2d.new_empty(x_2d.shape)


def _fused_holo_rope_setup_ctx(ctx, inputs, output) -> None:
    _x_2d, pos_1d, cos_tbl, sin_tbl, period, num_harmonics, max_pos, use_table, inverse = inputs
    ctx.save_for_backward(pos_1d, cos_tbl, sin_tbl)
    ctx.period = float(period)
    ctx.num_harmonics = int(num_harmonics)
    ctx.max_pos = int(max_pos)
    ctx.use_table = bool(use_table)
    ctx.inverse = bool(inverse)


def _fused_holo_rope_autograd_bwd(ctx, grad_out: torch.Tensor):
    pos_1d, cos_tbl, sin_tbl = ctx.saved_tensors
    dx = _fused_holo_rope_op(
        grad_out,
        pos_1d,
        cos_tbl,
        sin_tbl,
        ctx.period,
        ctx.num_harmonics,
        ctx.max_pos,
        ctx.use_table,
        not ctx.inverse,
    )
    return dx, None, None, None, None, None, None, None, None


_fused_holo_rope_op.register_autograd(
    _fused_holo_rope_autograd_bwd, setup_context=_fused_holo_rope_setup_ctx
)


@torch.library.custom_op("dcpa::fused_gather_holo_rope_fwd", mutates_args=())
def _fused_gather_holo_rope_fwd_op(
    seg_vals: torch.Tensor,
    byte_to_seg: torch.Tensor,
    positions: torch.Tensor,
    cos_tbl: torch.Tensor,
    sin_tbl: torch.Tensor,
    max_pos: int,
    inverse: bool,
) -> torch.Tensor:
    from dcpa.ops.triton_fused import _gather_holo_rope_kernel

    P, S, D = seg_vals.shape
    _, T = byte_to_seg.shape
    out = torch.empty((P, T, D), device=seg_vals.device, dtype=seg_vals.dtype)
    if out.numel() == 0:
        return out
    sv_c = seg_vals if seg_vals.stride(-1) == 1 else seg_vals.contiguous()
    half = D // 2
    block_half = triton.next_power_of_2(half)
    _gather_holo_rope_kernel[(P * T,)](
        sv_c,
        byte_to_seg,
        positions,
        cos_tbl,
        sin_tbl,
        out,
        sv_c.stride(0),
        sv_c.stride(1),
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


@_fused_gather_holo_rope_fwd_op.register_fake
def _fused_gather_holo_rope_fwd_fake(
    seg_vals: torch.Tensor,
    byte_to_seg: torch.Tensor,
    positions: torch.Tensor,
    cos_tbl: torch.Tensor,
    sin_tbl: torch.Tensor,
    max_pos: int,
    inverse: bool,
) -> torch.Tensor:
    return seg_vals.new_empty((byte_to_seg.shape[0], byte_to_seg.shape[1], seg_vals.shape[2]))


@torch.library.custom_op("dcpa::fused_gather_holo_rope_bwd", mutates_args=())
def _fused_gather_holo_rope_bwd_op(
    grad_out: torch.Tensor,
    byte_to_seg: torch.Tensor,
    positions: torch.Tensor,
    cos_tbl: torch.Tensor,
    sin_tbl: torch.Tensor,
    dtype_ref: torch.Tensor,
    num_segs: int,
    max_pos: int,
    inverse: bool,
) -> torch.Tensor:
    from dcpa.ops.triton_fused import _holo_rope_oop_kernel

    P, T, D = grad_out.shape
    S = int(num_segs)
    if S == 0 or P == 0 or T == 0:
        return dtype_ref.new_zeros((P, S, D))
    go_c = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
    go_2d = go_c.reshape(P * T, D)
    pos_1d = positions.reshape(P * T) if positions.is_contiguous() else positions.contiguous().view(P * T)
    g_unrot_2d = torch.empty((P * T, D), device=grad_out.device, dtype=grad_out.dtype)
    half = D // 2
    block_half = triton.next_power_of_2(half)
    _holo_rope_oop_kernel[(P * T,)](
        go_2d,
        pos_1d,
        cos_tbl,
        sin_tbl,
        g_unrot_2d,
        go_2d.stride(0),
        g_unrot_2d.stride(0),
        cos_tbl.stride(0),
        HALF=half,
        MAX_POS=int(max_pos),
        NUM_HARMONICS=16,
        HOLO_STEP=1.0,
        USE_TABLE=True,
        INVERSE=not bool(inverse),
        BLOCK_HALF=block_half,
    )
    g_unrot = g_unrot_2d.view(P, T, D).float()
    valid_s = (byte_to_seg >= 0) & (byte_to_seg < S)
    idx_s = torch.where(valid_s, byte_to_seg, S).to(torch.int64).unsqueeze(-1).expand(P, T, D)
    d_seg_f = torch.zeros((P, S + 1, D), device=grad_out.device, dtype=torch.float32)
    d_seg_f.scatter_add_(1, idx_s, g_unrot)
    return d_seg_f[:, :S, :].to(dtype_ref.dtype).contiguous()


@_fused_gather_holo_rope_bwd_op.register_fake
def _fused_gather_holo_rope_bwd_fake(
    grad_out: torch.Tensor,
    byte_to_seg: torch.Tensor,
    positions: torch.Tensor,
    cos_tbl: torch.Tensor,
    sin_tbl: torch.Tensor,
    dtype_ref: torch.Tensor,
    num_segs: int,
    max_pos: int,
    inverse: bool,
) -> torch.Tensor:
    return dtype_ref.new_empty((grad_out.shape[0], int(num_segs), grad_out.shape[2]))


def _fused_gather_holo_rope_setup_ctx(ctx, inputs, output) -> None:
    seg_vals, byte_to_seg, positions, cos_tbl, sin_tbl, max_pos, inverse = inputs
    dtype_ref = seg_vals.new_empty((0,))
    ctx.save_for_backward(byte_to_seg, positions, cos_tbl, sin_tbl, dtype_ref)
    ctx.num_segs = int(seg_vals.shape[1])
    ctx.max_pos = int(max_pos)
    ctx.inverse = bool(inverse)


def _fused_gather_holo_rope_autograd_bwd(ctx, grad_out: torch.Tensor):
    byte_to_seg, positions, cos_tbl, sin_tbl, dtype_ref = ctx.saved_tensors
    d_seg = _fused_gather_holo_rope_bwd_op(
        grad_out,
        byte_to_seg,
        positions,
        cos_tbl,
        sin_tbl,
        dtype_ref,
        ctx.num_segs,
        ctx.max_pos,
        ctx.inverse,
    )
    return d_seg, None, None, None, None, None, None


_fused_gather_holo_rope_fwd_op.register_autograd(
    _fused_gather_holo_rope_autograd_bwd, setup_context=_fused_gather_holo_rope_setup_ctx
)


# ---------------------------------------------------------------------------
# Op 7 Registration: K5 ContractiveGraphCarrier Training Forward & Backward
# ---------------------------------------------------------------------------


@torch.library.custom_op("dcpa::fused_carrier_train_fwd", mutates_args=())
def _fused_carrier_train_fwd_op(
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
    w_assim: torch.Tensor,
    w_u: torch.Tensor,
    w_v: torch.Tensor,
    k_star: torch.Tensor,
    k_cold: torch.Tensor,
    u_star: torch.Tensor,
    v_star: torch.Tensor,
    g_assim: torch.Tensor,
    sigma_full: torch.Tensor,
    rho_or: torch.Tensor,
    eta_e: torch.Tensor,
    valid_b: torch.Tensor,
    pin_trig: torch.Tensor,
    pin_enabled: bool,
    has_pin_trig: bool,
    occ_min: float,
    occ_max: float,
    write_occ: float,
    edge_decay: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from dcpa.ops.triton_fused import _carrier_edges_oop_kernel, _carrier_slots_occ_oop_kernel

    P, K, D = slots_pre.shape
    d_r = int(edges_pre.shape[-1])
    slots_out = torch.empty((P, K, D), device=slots_pre.device, dtype=slots_pre.dtype)
    edges_out = torch.empty((P, K, K, d_r), device=edges_pre.device, dtype=edges_pre.dtype)
    occ_out = torch.empty((P, K), device=occ_pre.device, dtype=torch.float32)
    pinned_out_b = torch.empty((P,), device=pinned_pre.device, dtype=torch.bool)
    if P == 0:
        return slots_out, edges_out, occ_out, pinned_out_b

    block_k = _next_pow2_min(K, 4)
    block_d = triton.next_power_of_2(D)

    sp_c = slots_pre if slots_pre.stride(-1) == 1 else slots_pre.contiguous()
    ep_c = edges_pre if edges_pre.stride(-1) == 1 else edges_pre.contiguous()
    op_c = occ_pre if occ_pre.stride(-1) == 1 else occ_pre.contiguous()
    rt_c = rho_tilde if rho_tilde.stride(-1) == 1 else rho_tilde.contiguous()
    uin_c = u_in_f if u_in_f.stride(-1) == 1 else u_in_f.contiguous()
    sm_c = s_merged if s_merged.stride(-1) == 1 else s_merged.contiguous()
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
    pin_pre_raw = _as_u8_mask(pinned_pre)
    pin_pre_u8 = pin_pre_raw.view(P) if pin_pre_raw.is_contiguous() else pin_pre_raw.reshape(P).contiguous()
    if has_pin_trig:
        pt_raw = _as_u8_mask(pin_trig)
        pt_u8 = pt_raw.view(P) if pt_raw.is_contiguous() else pt_raw.reshape(P).contiguous()
    else:
        pt_u8 = val_u8
    pinned_out_u8 = pinned_out_b.view(torch.uint8)

    _carrier_slots_occ_oop_kernel[(P,)](
        sp_c,
        op_c,
        rt_c,
        uin_c,
        sm_c,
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
        sp_c.stride(0),
        sp_c.stride(1),
        slots_out.stride(0),
        slots_out.stride(1),
        op_c.stride(0),
        occ_out.stride(0),
        rt_c.stride(0),
        uin_c.stride(0),
        sm_c.stride(0),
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
        HAS_PIN_TRIG=bool(has_pin_trig),
    )
    _carrier_edges_oop_kernel[(P, d_r)](
        ep_c,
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
        ep_c.stride(0),
        ep_c.stride(1),
        ep_c.stride(2),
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


@_fused_carrier_train_fwd_op.register_fake
def _fused_carrier_train_fwd_fake(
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
    w_assim: torch.Tensor,
    w_u: torch.Tensor,
    w_v: torch.Tensor,
    k_star: torch.Tensor,
    k_cold: torch.Tensor,
    u_star: torch.Tensor,
    v_star: torch.Tensor,
    g_assim: torch.Tensor,
    sigma_full: torch.Tensor,
    rho_or: torch.Tensor,
    eta_e: torch.Tensor,
    valid_b: torch.Tensor,
    pin_trig: torch.Tensor,
    pin_enabled: bool,
    has_pin_trig: bool,
    occ_min: float,
    occ_max: float,
    write_occ: float,
    edge_decay: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        slots_pre.new_empty(slots_pre.shape),
        edges_pre.new_empty(edges_pre.shape),
        occ_pre.new_empty(occ_pre.shape, dtype=torch.float32),
        pinned_pre.new_empty(pinned_pre.shape, dtype=torch.bool),
    )


@torch.library.custom_op("dcpa::fused_carrier_train_bwd", mutates_args=())
def _fused_carrier_train_bwd_op(
    d_slots_next: torch.Tensor,
    d_edges_next: torch.Tensor,
    d_occ_next: torch.Tensor,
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
    pin_trig: torch.Tensor,
    pin_enabled: bool,
    has_pin_trig: bool,
    occ_min: float,
    occ_max: float,
    write_occ: float,
    edge_decay: float,
    eps: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    P, K, D = slots_pre.shape
    d_r = int(edges_pre.shape[-1])
    dev = slots_pre.device

    d_slots_pre = torch.empty((P, K, D), device=dev, dtype=slots_pre.dtype)
    d_edges_pre = torch.empty((P, K, K, d_r), device=dev, dtype=edges_pre.dtype)
    d_occ_pre = torch.empty((P, K), device=dev, dtype=torch.float32)
    d_rho_tilde = torch.empty((P, K), device=dev, dtype=torch.float32)
    d_u_in = torch.empty((P, D), device=dev, dtype=torch.float32)
    d_s_merged = torch.empty((P, D), device=dev, dtype=torch.float32)
    d_lam = torch.empty((P, K), device=dev, dtype=torch.float32)
    d_e_out = torch.empty((P, K, d_r), device=dev, dtype=torch.float32)
    d_e_in = torch.empty((P, K, d_r), device=dev, dtype=torch.float32)
    if P == 0:
        return (
            d_slots_pre,
            d_edges_pre,
            d_occ_pre,
            d_rho_tilde,
            d_u_in,
            d_s_merged,
            d_lam,
            d_e_out,
            d_e_in,
            torch.zeros((P, K), device=dev, dtype=torch.float32),
            torch.zeros((P, K), device=dev, dtype=torch.float32),
            torch.zeros((P, K), device=dev, dtype=torch.float32),
            torch.zeros_like(g_assim),
            torch.zeros_like(sigma_full),
            torch.zeros_like(rho_or),
            torch.zeros_like(eta_e),
        )

    block_k = _next_pow2_min(K, 4)
    block_d = triton.next_power_of_2(D)

    dsn_c = d_slots_next if d_slots_next.stride(-1) == 1 else d_slots_next.contiguous()
    den_c = d_edges_next if d_edges_next.stride(-1) == 1 else d_edges_next.contiguous()
    don_c = d_occ_next if d_occ_next.stride(-1) == 1 else d_occ_next.contiguous()
    sp_c = slots_pre if slots_pre.stride(-1) == 1 else slots_pre.contiguous()
    ep_c = edges_pre if edges_pre.stride(-1) == 1 else edges_pre.contiguous()
    op_c = occ_pre if occ_pre.stride(-1) == 1 else occ_pre.contiguous()
    rt_c = rho_tilde if rho_tilde.stride(-1) == 1 else rho_tilde.contiguous()
    uin_c = u_in_f if u_in_f.stride(-1) == 1 else u_in_f.contiguous()
    sm_c = s_merged if s_merged.stride(-1) == 1 else s_merged.contiguous()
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
    pin_pre_raw = _as_u8_mask(pinned_pre)
    pin_pre_u8 = pin_pre_raw.view(P) if pin_pre_raw.is_contiguous() else pin_pre_raw.reshape(P).contiguous()
    if has_pin_trig:
        pt_raw = _as_u8_mask(pin_trig)
        pt_u8 = pt_raw.view(P) if pt_raw.is_contiguous() else pt_raw.reshape(P).contiguous()
    else:
        pt_u8 = val_u8

    d_ste_so = torch.empty((P, 3, K), device=dev, dtype=torch.float32)
    d_scal_so = torch.empty((P, 3), device=dev, dtype=torch.float32)
    part_ste_e = torch.empty((P, d_r, 3, K), device=dev, dtype=torch.float32)
    part_scal_e = torch.empty((P, d_r, 3), device=dev, dtype=torch.float32)

    _carrier_slots_occ_bwd_kernel[(P,)](
        dsn_c,
        don_c,
        sp_c,
        op_c,
        rt_c,
        uin_c,
        sm_c,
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
        d_slots_pre,
        d_occ_pre,
        d_rho_tilde,
        d_u_in,
        d_s_merged,
        d_lam,
        d_ste_so,
        d_scal_so,
        dsn_c.stride(0),
        dsn_c.stride(1),
        don_c.stride(0),
        sp_c.stride(0),
        sp_c.stride(1),
        d_slots_pre.stride(0),
        d_slots_pre.stride(1),
        op_c.stride(0),
        d_occ_pre.stride(0),
        rt_c.stride(0),
        d_rho_tilde.stride(0),
        uin_c.stride(0),
        d_u_in.stride(0),
        sm_c.stride(0),
        d_s_merged.stride(0),
        lam_c.stride(0),
        d_lam.stride(0),
        float(occ_min),
        float(occ_max),
        float(write_occ),
        float(eps),
        K=K,
        D=D,
        BLOCK_K=block_k,
        BLOCK_D=block_d,
        PIN_ENABLED=bool(pin_enabled),
        HAS_PIN_TRIG=bool(has_pin_trig),
    )
    _carrier_edges_bwd_kernel[(P, d_r)](
        den_c,
        ep_c,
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
        d_edges_pre,
        d_e_out,
        d_e_in,
        part_ste_e,
        part_scal_e,
        den_c.stride(0),
        den_c.stride(1),
        den_c.stride(2),
        ep_c.stride(0),
        ep_c.stride(1),
        ep_c.stride(2),
        d_edges_pre.stride(0),
        d_edges_pre.stride(1),
        d_edges_pre.stride(2),
        eo_c.stride(0),
        eo_c.stride(1),
        d_e_out.stride(0),
        d_e_out.stride(1),
        d_r,
        float(edge_decay),
        K=K,
        BLOCK_K=block_k,
    )

    d_ste = d_ste_so + part_ste_e.sum(dim=1)  # [P, 3, K]
    scal_e = part_scal_e.sum(dim=1)           # [P, 3]
    d_wa = d_ste[:, 0].clone()
    d_wu = d_ste[:, 1].clone()
    d_wv = d_ste[:, 2].clone()
    d_ga = (d_scal_so[:, 0] + scal_e[:, 0]).reshape(g_assim.shape).to(g_assim.dtype)
    d_sf = (d_scal_so[:, 1] + scal_e[:, 1]).reshape(sigma_full.shape).to(sigma_full.dtype)
    d_rho_or = d_scal_so[:, 2].clone().reshape(rho_or.shape).to(rho_or.dtype)
    d_eta = scal_e[:, 2].sum().reshape(eta_e.shape).to(eta_e.dtype)
    return (
        d_slots_pre,
        d_edges_pre,
        d_occ_pre.to(occ_pre.dtype),
        d_rho_tilde.to(rho_tilde.dtype),
        d_u_in.to(u_in_f.dtype),
        d_s_merged.to(s_merged.dtype),
        d_lam.to(lam.dtype),
        d_e_out.to(e_out_cand.dtype),
        d_e_in.to(e_in_cand.dtype),
        d_wa,
        d_wu,
        d_wv,
        d_ga,
        d_sf,
        d_rho_or,
        d_eta,
    )


@_fused_carrier_train_bwd_op.register_fake
def _fused_carrier_train_bwd_fake(
    d_slots_next: torch.Tensor,
    d_edges_next: torch.Tensor,
    d_occ_next: torch.Tensor,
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
    pin_trig: torch.Tensor,
    pin_enabled: bool,
    has_pin_trig: bool,
    occ_min: float,
    occ_max: float,
    write_occ: float,
    edge_decay: float,
    eps: float,
):
    P, K, _ = slots_pre.shape
    return (
        slots_pre.new_empty(slots_pre.shape),
        edges_pre.new_empty(edges_pre.shape),
        occ_pre.new_empty(occ_pre.shape),
        rho_tilde.new_empty(rho_tilde.shape),
        u_in_f.new_empty(u_in_f.shape),
        s_merged.new_empty(s_merged.shape),
        lam.new_empty(lam.shape),
        e_out_cand.new_empty(e_out_cand.shape),
        e_in_cand.new_empty(e_in_cand.shape),
        slots_pre.new_empty((P, K), dtype=torch.float32),
        slots_pre.new_empty((P, K), dtype=torch.float32),
        slots_pre.new_empty((P, K), dtype=torch.float32),
        g_assim.new_empty(g_assim.shape),
        sigma_full.new_empty(sigma_full.shape),
        rho_or.new_empty(rho_or.shape),
        eta_e.new_empty(eta_e.shape),
    )


def _fused_carrier_train_setup_ctx(ctx, inputs, output) -> None:
    (
        slots_pre,
        edges_pre,
        occ_pre,
        pinned_pre,
        rho_tilde,
        u_in_f,
        s_merged,
        lam,
        e_out_cand,
        e_in_cand,
        _w_assim,
        _w_u,
        _w_v,
        k_star,
        k_cold,
        u_star,
        v_star,
        g_assim,
        sigma_full,
        rho_or,
        eta_e,
        valid_b,
        pin_trig,
        pin_enabled,
        has_pin_trig,
        occ_min,
        occ_max,
        write_occ,
        edge_decay,
        eps,
    ) = inputs
    ctx.save_for_backward(
        slots_pre,
        edges_pre,
        occ_pre,
        pinned_pre,
        rho_tilde,
        u_in_f,
        s_merged,
        lam,
        e_out_cand,
        e_in_cand,
        k_star,
        k_cold,
        u_star,
        v_star,
        g_assim,
        sigma_full,
        rho_or,
        eta_e,
        valid_b,
        pin_trig,
    )
    ctx.pin_enabled = bool(pin_enabled)
    ctx.has_pin_trig = bool(has_pin_trig)
    ctx.occ_min = float(occ_min)
    ctx.occ_max = float(occ_max)
    ctx.write_occ = float(write_occ)
    ctx.edge_decay = float(edge_decay)
    ctx.eps = float(eps)


def _fused_carrier_train_autograd_bwd(
    ctx,
    d_slots_next: torch.Tensor,
    d_edges_next: torch.Tensor,
    d_occ_next: torch.Tensor,
    _d_pinned_next: torch.Tensor,
):
    (
        slots_pre,
        edges_pre,
        occ_pre,
        pinned_pre,
        rho_tilde,
        u_in_f,
        s_merged,
        lam,
        e_out_cand,
        e_in_cand,
        k_star,
        k_cold,
        u_star,
        v_star,
        g_assim,
        sigma_full,
        rho_or,
        eta_e,
        valid_b,
        pin_trig,
    ) = ctx.saved_tensors
    (
        d_sp,
        d_ep,
        d_op,
        d_rt,
        d_uin,
        d_sm,
        d_lam,
        d_eo,
        d_ei,
        d_wa,
        d_wu,
        d_wv,
        d_ga,
        d_sf,
        d_ro,
        d_eta,
    ) = _fused_carrier_train_bwd_op(
        torch.zeros_like(slots_pre) if d_slots_next is None else d_slots_next,
        torch.zeros_like(edges_pre) if d_edges_next is None else d_edges_next,
        torch.zeros_like(occ_pre) if d_occ_next is None else d_occ_next,
        slots_pre,
        edges_pre,
        occ_pre,
        pinned_pre,
        rho_tilde,
        u_in_f,
        s_merged,
        lam,
        e_out_cand,
        e_in_cand,
        k_star,
        k_cold,
        u_star,
        v_star,
        g_assim,
        sigma_full,
        rho_or,
        eta_e,
        valid_b,
        pin_trig,
        ctx.pin_enabled,
        ctx.has_pin_trig,
        ctx.occ_min,
        ctx.occ_max,
        ctx.write_occ,
        ctx.edge_decay,
        ctx.eps,
    )
    return (
        d_sp,
        d_ep,
        d_op,
        None,  # pinned_pre (bool)
        d_rt,
        d_uin,
        d_sm,
        d_lam,
        d_eo,
        d_ei,
        d_wa,
        d_wu,
        d_wv,
        None,  # k_star (int)
        None,  # k_cold (int)
        None,  # u_star (int)
        None,  # v_star (int)
        d_ga,
        d_sf,
        d_ro,
        d_eta,
        None,  # valid_b (bool)
        None,  # pin_trig (bool)
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


_fused_carrier_train_fwd_op.register_autograd(
    _fused_carrier_train_autograd_bwd, setup_context=_fused_carrier_train_setup_ctx
)


# ===========================================================================
# Dual-Backend Public Wrappers (CUDA Training + Eval <-> CPU/MPS Fallback)
# ===========================================================================


def flash_window_graph_attn_autograd(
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
    """Training + compile-safe Flash Window (+ Graph K + Sink) attention; returns `None` for PyTorch fallback."""
    if not (
        _use_triton_train_cuda(q_rot)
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
    if (scores_g is None) != (v_g is None):
        return None
    has_g = scores_g is not None and v_g is not None
    has_s = b_sink is not None
    k_g = int(scores_g.shape[-1]) if (has_g and scores_g is not None) else 0
    if has_g:
        assert scores_g is not None and v_g is not None
        if not (
            scores_g.is_cuda
            and v_g.is_cuda
            and scores_g.shape == (P, S, H, k_g)
            and v_g.shape == (P, S, H, k_g, Dh)
            and v_g.stride(-1) == 1
            and 0 < k_g <= 16
        ):
            return None
    if has_s:
        assert b_sink is not None
        if not (b_sink.is_cuda and b_sink.numel() == H):
            return None

    sg_arg = scores_g.float() if (has_g and scores_g is not None) else q_rot.new_empty((1,), dtype=torch.float32)
    vg_arg = v_g if (has_g and v_g is not None) else q_rot.new_empty((1,))
    sink_arg = b_sink.float().reshape(H) if (has_s and b_sink is not None) else q_rot.new_empty((1,), dtype=torch.float32)
    out, _lse = _flash_win_graph_fwd_op(
        q_rot,
        k_rot,
        v_win,
        seg_doc_id,
        seg_valid,
        sg_arg,
        vg_arg,
        sink_arg,
        int(window_size),
        float(scale),
        bool(strict_past),
        int(k_g),
        bool(has_s),
    )
    return out


def flash_copy_ring_attn_autograd(
    q_rot: torch.Tensor,
    k_rot: torch.Tensor,
    f_stem: torch.Tensor,
    seg_doc_id: torch.Tensor,
    b_sink: torch.Tensor,
    *,
    window_size: int,
    scale: float,
) -> Optional[torch.Tensor]:
    """Training + compile-safe Flash CopyRing attention; returns `None` for PyTorch fallback."""
    if not (
        _use_triton_train_cuda(q_rot)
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
    out, _lse = _flash_copy_ring_fwd_op(
        q_rot, k_rot, f_stem, seg_doc_id, b_sink.float().reshape(H), int(window_size), float(scale)
    )
    return out


def fused_cosine_linear_ce(
    h: torch.Tensor,
    w_out: torch.Tensor,
    vocab_temp: torch.Tensor,
    targets: torch.Tensor,
    *,
    h_eps: float = 1e-6,
    w_eps: float = 1e-6,
) -> torch.Tensor:
    """Fused row-L2-normalized cosine linear (`V=256`) + per-element Cross-Entropy (zero `[P, T, 256]` logits!)."""
    orig_lead = h.shape[:-1]
    D = int(h.shape[-1])
    N = int(targets.numel())
    if (
        _use_triton_train_cuda(h)
        and w_out.is_cuda
        and vocab_temp.is_cuda
        and targets.is_cuda
        and targets.shape == orig_lead
        and w_out.shape == (256, D)
        and vocab_temp.numel() == 1
        and D <= 512
        and N > 0
    ):
        h_2d = h.reshape(N, D)
        tgt_1d = targets.reshape(N).to(torch.int32)
        ce_1d, _lse = _fused_cosine_ce_fwd_op(h_2d, w_out, vocab_temp, tgt_1d, float(h_eps), float(w_eps))
        return ce_1d.view(orig_lead)

    # Exact PyTorch fallback (CPU / MPS / non-256 vocab)
    with fp32_island(h.device):
        h_f = h.float()
        h_n = h_f * torch.rsqrt(h_f.pow(2).sum(dim=-1, keepdim=True) + float(h_eps))
        w_f = w_out.float()
        w_n = w_f * torch.rsqrt(w_f.pow(2).sum(dim=-1, keepdim=True) + float(w_eps))
        logits = F.linear(h_n, w_n) * vocab_temp.float()
        ce = F.cross_entropy(
            logits.reshape(-1, w_out.shape[0]),
            targets.reshape(-1).to(torch.long),
            reduction="none",
        ).view(orig_lead)
    return ce


def fused_rmsnorm_autograd(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> Optional[torch.Tensor]:
    """Training-enabled Triton RMSNorm custom_op; returns `None` for non-CUDA / unsupported shapes."""
    N = int(x.shape[-1])
    if (
        _use_triton_train_cuda(x)
        and weight.is_cuda
        and weight.ndim == 1
        and weight.shape[0] == N
        and N <= 8192
        and x.numel() > 0
        and weight.is_contiguous()
    ):
        x_in = x if (x.is_contiguous() or (x.ndim == 2 and x.stride(1) == 1)) else x.contiguous()
        x_2d = x_in if x_in.ndim == 2 else x_in.view(-1, N)
        y_2d, _rstd = _fused_rmsnorm_fwd_op(x_2d, weight, float(eps))
        return y_2d.view(x.shape)
    return None


def fused_masked_swiglu_autograd(
    gu: torch.Tensor,
    active_row: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Training-enabled Triton NaN-safe masked SwiGLU custom_op; returns `None` on non-CUDA."""
    H = int(gu.shape[-1]) // 2
    if (
        _use_triton_train_cuda(gu)
        and gu.ndim == 2
        and gu.shape[1] == 2 * H
        and gu.numel() > 0
        and gu.stride(1) == 1
        and (active_row is None or (active_row.is_cuda and active_row.numel() == int(gu.shape[0])))
    ):
        has_mask = active_row is not None
        mask_arg = active_row.bool() if (has_mask and active_row is not None) else gu.new_empty((1,), dtype=torch.bool)
        return _fused_masked_swiglu_fwd_op(gu, mask_arg, has_mask)
    return None


def fused_moe_unpermute_residual_autograd(
    x: torch.Tensor,
    y_shared: torch.Tensor,
    y_raw: torch.Tensor,
    perm: torch.Tensor,
    g_base: torch.Tensor,
    sample_mask: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Training-enabled atomic-free MoE unpermute + 3-way residual custom_op; returns `None` on non-CUDA."""
    N, D = x.shape
    top_k = int(g_base.shape[1])
    has_mask = sample_mask is not None
    if (
        _use_triton_train_cuda(x)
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
        and top_k in (1, 2, 4, 8)
        and D <= 4096
        and N > 0
    ):
        inv_perm = torch.empty_like(perm)
        inv_perm.scatter_(0, perm, torch.arange(perm.numel(), device=x.device, dtype=perm.dtype))
        mask_arg = sample_mask.bool() if (has_mask and sample_mask is not None) else x.new_empty((1,), dtype=torch.bool)
        return _fused_moe_unperm_res_fwd_op(x, y_shared, y_raw, inv_perm, g_base.float(), mask_arg, has_mask)
    return None


def fused_static_lif_discrete(
    drive_det: torch.Tensor,
    raw_bytes: torch.Tensor,
    byte_valid: torch.Tensor,
    eff_doc_start: torch.Tensor,
    eff_doc_end: torch.Tensor,
    theta_f: torch.Tensor,
    lif_lambda: float,
    max_seg_len: int,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Single-pass Triton discrete LIF firing (`seg_starts, spikes`); returns `None` for PyTorch fallback."""
    if not (
        _use_triton_train_cuda(drive_det)
        and raw_bytes.is_cuda
        and byte_valid.is_cuda
        and eff_doc_start.is_cuda
        and eff_doc_end.is_cuda
        and theta_f.is_cuda
        and drive_det.ndim == 2
        and raw_bytes.shape == drive_det.shape
        and byte_valid.shape == drive_det.shape
        and eff_doc_start.shape == drive_det.shape
        and eff_doc_end.shape == drive_det.shape
        and theta_f.numel() == 1
        and drive_det.shape[0] > 0
        and drive_det.shape[1] > 0
    ):
        return None
    return _static_lif_discrete_op(
        drive_det,
        raw_bytes,
        byte_valid,
        eff_doc_start,
        eff_doc_end,
        theta_f,
        float(lif_lambda),
        int(max_seg_len),
    )


def fused_concept_rope_2d_autograd(
    x: torch.Tensor,
    concept_pos: torch.Tensor,
    scope_depth: torch.Tensor,
    *,
    theta_base: float = 10000.0,
    scope_period: float = 33.0,
    inverse: bool = False,
) -> Optional[torch.Tensor]:
    """Training + compile-safe 2D Concept-RoPE via orthogonal inverse backward (0 saved FP tensors!)."""
    if not (
        _use_triton_train_cuda(x)
        and concept_pos.is_cuda
        and scope_depth.is_cuda
        and (not concept_pos.requires_grad)
        and (not scope_depth.requires_grad)
        and x.ndim in (2, 3, 4)
        and x.stride(-1) == 1
        and x.numel() > 0
    ):
        return None
    Dh = int(x.shape[-1])
    if Dh % 2 != 0 or Dh > 512:
        return None

    if x.ndim == 4 and concept_pos.ndim == 2 and scope_depth.ndim == 2:
        P, S, H, _ = x.shape
        x4 = x
        pos2 = concept_pos.expand(P, S)
        dep2 = scope_depth.expand(P, S)
    elif x.ndim == 3 and concept_pos.ndim == 2 and scope_depth.ndim == 2:
        P, S, _ = x.shape
        x4 = x.unsqueeze(2)
        pos2 = concept_pos.expand(P, S)
        dep2 = scope_depth.expand(P, S)
    elif x.ndim == 3 and concept_pos.ndim == 1 and scope_depth.ndim == 1:
        S, H, _ = x.shape
        x4 = x.unsqueeze(0)
        pos2 = concept_pos.unsqueeze(0).expand(1, S)
        dep2 = scope_depth.unsqueeze(0).expand(1, S)
    elif x.ndim == 2 and concept_pos.ndim == 1 and scope_depth.ndim == 1:
        S = int(x.shape[0])
        x4 = x.view(1, S, 1, Dh)
        pos2 = concept_pos.unsqueeze(0)
        dep2 = scope_depth.unsqueeze(0)
    else:
        return None

    out4 = _fused_concept_rope_2d_op(
        x4, pos2, dep2, float(theta_base), float(scope_period), bool(inverse)
    )
    return out4.view(x.shape)


def fused_holographic_rope_autograd(
    x: torch.Tensor,
    positions: torch.Tensor,
    *,
    period: float = 33.0,
    num_harmonics: int = 16,
    inverse: bool = False,
    max_pos: Optional[int] = None,
    cos_tbl: Optional[torch.Tensor] = None,
    sin_tbl: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Training + compile-safe Holographic RoPE via orthogonal inverse backward (0 saved FP tensors!)."""
    D = int(x.shape[-1])
    if not (
        _use_triton_train_cuda(x)
        and positions.is_cuda
        and (not positions.requires_grad)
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

    x_in = x if (x.is_contiguous() or (x.ndim == 2 and x.stride(1) == 1)) else x.contiguous()
    M = int(positions.numel())
    x_2d = x_in if x_in.ndim == 2 else x_in.view(M, D)
    pos_1d = positions.view(M) if positions.is_contiguous() else positions.reshape(M).contiguous()
    dummy = x_2d.new_empty((1, 1))
    out_2d = _fused_holo_rope_op(
        x_2d,
        pos_1d,
        cos_tbl if (use_table and cos_tbl is not None) else dummy,
        sin_tbl if (use_table and sin_tbl is not None) else dummy,
        float(period),
        int(num_harmonics),
        int(max_pos) if (use_table and max_pos is not None) else 0,
        use_table,
        bool(inverse),
    )
    return out_2d.view(x.shape)


def fused_gather_holographic_rope_autograd(
    seg_vals: torch.Tensor,
    byte_to_seg: torch.Tensor,
    positions: torch.Tensor,
    cos_tbl: torch.Tensor,
    sin_tbl: torch.Tensor,
    *,
    max_pos: int,
    inverse: bool = True,
) -> Optional[torch.Tensor]:
    """Training + compile-safe Gather+HoloRoPE (eliminates `[P, T, d_s]` intermediate & saved FP32 trig!)."""
    if not (
        _use_triton_train_cuda(seg_vals)
        and byte_to_seg.is_cuda
        and positions.is_cuda
        and cos_tbl.is_cuda
        and sin_tbl.is_cuda
        and (not byte_to_seg.requires_grad)
        and (not positions.requires_grad)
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
    P, _S, D = seg_vals.shape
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
    return _fused_gather_holo_rope_fwd_op(
        seg_vals, byte_to_seg, positions, cos_tbl, sin_tbl, int(max_pos), bool(inverse)
    )


def fused_carrier_state_update_autograd(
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
    w_assim: torch.Tensor,
    w_u: torch.Tensor,
    w_v: torch.Tensor,
    k_star: torch.Tensor,
    k_cold: torch.Tensor,
    u_star: torch.Tensor,
    v_star: torch.Tensor,
    g_assim: torch.Tensor,
    sigma_full: torch.Tensor,
    rho_or: torch.Tensor,
    eta_e: torch.Tensor,
    valid_b: torch.Tensor,
    pin_trig: Optional[torch.Tensor],
    *,
    pin_enabled: bool,
    occ_min: float,
    occ_max: float,
    write_occ: float,
    edge_decay: float,
    eps: float,
) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Training + compile-safe Triton K5 Carrier state update with exact 16-input analytical backward."""
    if not (
        _use_triton_train_cuda(slots_pre)
        and edges_pre.is_cuda
        and occ_pre.is_cuda
        and pinned_pre.is_cuda
        and rho_tilde.is_cuda
        and u_in_f.is_cuda
        and s_merged.is_cuda
        and lam.is_cuda
        and e_out_cand.is_cuda
        and e_in_cand.is_cuda
        and w_assim.is_cuda
        and w_u.is_cuda
        and w_v.is_cuda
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
        or w_assim.shape != (P, K)
        or w_u.shape != (P, K)
        or w_v.shape != (P, K)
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
    pt_arg = pin_trig if (has_pin_trig and pin_trig is not None) else valid_b
    return _fused_carrier_train_fwd_op(
        slots_pre,
        edges_pre,
        occ_pre,
        pinned_pre,
        rho_tilde,
        u_in_f,
        s_merged,
        lam,
        e_out_cand,
        e_in_cand,
        w_assim,
        w_u,
        w_v,
        k_star,
        k_cold,
        u_star,
        v_star,
        g_assim,
        sigma_full,
        rho_or,
        eta_e,
        valid_b,
        pt_arg,
        bool(pin_enabled),
        has_pin_trig,
        float(occ_min),
        float(occ_max),
        float(write_occ),
        float(edge_decay),
        float(eps),
    )


def fused_static_byte_depths_triggers(
    raw_bytes: torch.Tensor,
    doc_id_byte: torch.Tensor,
    doc_start_byte: torch.Tensor,
    byte_valid: torch.Tensor,
    *,
    max_depth: int = 31,
) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Single-pass Triton causal AST bracket depths & pin/unpin triggers; returns `None` for PyTorch fallback."""
    if not (
        _use_triton_train_cuda(raw_bytes)
        and doc_id_byte.is_cuda
        and doc_start_byte.is_cuda
        and byte_valid.is_cuda
        and raw_bytes.ndim == 2
        and doc_id_byte.shape == raw_bytes.shape
        and doc_start_byte.shape == raw_bytes.shape
        and byte_valid.shape == raw_bytes.shape
        and raw_bytes.shape[0] > 0
        and raw_bytes.shape[1] > 0
    ):
        return None
    return _static_byte_depths_triggers_op(
        raw_bytes, doc_id_byte, doc_start_byte, byte_valid, int(max_depth)
    )


__all__ = [
    "flash_window_graph_attn_autograd",
    "flash_copy_ring_attn_autograd",
    "fused_cosine_linear_ce",
    "fused_rmsnorm_autograd",
    "fused_masked_swiglu_autograd",
    "fused_moe_unpermute_residual_autograd",
    "fused_static_lif_discrete",
    "fused_static_byte_depths_triggers",
    "fused_concept_rope_2d_autograd",
    "fused_holographic_rope_autograd",
    "fused_gather_holographic_rope_autograd",
    "fused_carrier_state_update_autograd",
]
