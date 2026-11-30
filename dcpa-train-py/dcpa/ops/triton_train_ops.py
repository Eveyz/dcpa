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


__all__ = [
    "flash_window_graph_attn_autograd",
    "flash_copy_ring_attn_autograd",
    "fused_cosine_linear_ce",
    "fused_rmsnorm_autograd",
    "fused_masked_swiglu_autograd",
    "fused_moe_unpermute_residual_autograd",
    "fused_static_lif_discrete",
]
