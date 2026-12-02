"""Unified Doc-Isolated Causal Sliding-Window Attention via native PyTorch SDPA (zero custom Triton).

Serves BOTH:
  - Local Byte Encoder & Local Byte Decoder (`W_byte = 32`, `SwiGLUFFN`)
  - Backbone Sliding-Window Attention layers (`W_patch = 128`, `DecoupledMoE`)
with exact O(1) FIFO ring-buffer streaming parity (`< 1e-5` fp32).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from dcpa.interfaces import DCPAV5Config, PluginExpertPack, SlidingWindowState
from dcpa.modules.moe import DecoupledMoE, SwiGLUFFN
from dcpa.ops.fp32 import fp32_island
from dcpa.ops.rmsnorm import RMSNorm
from dcpa.ops.rope1d import apply_rope_1d


class CausalSlidingWindowAttn(nn.Module):
    """Pre-RMSNorm + QK-RMSNorm + 1D RoPE + Doc-Isolated Causal Sliding-Window SDPA."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        window_size: int,
        rope_theta: float = 10000.0,
        eps: float = 1e-6,
        use_qk_norm: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.window_size = int(window_size)
        self.rope_theta = float(rope_theta)
        self.eps = float(eps)
        self.use_qk_norm = bool(use_qk_norm)

        self.norm = RMSNorm(self.d_model, eps=self.eps)
        self.w_qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.w_o = nn.Linear(self.d_model, self.d_model, bias=False)
        self.q_norm: nn.Module = RMSNorm(self.d_head, eps=self.eps) if self.use_qk_norm else nn.Identity()
        self.k_norm: nn.Module = RMSNorm(self.d_head, eps=self.eps) if self.use_qk_norm else nn.Identity()
        nn.init.normal_(self.w_o.weight, std=0.02)

        # Precomputed [W, 2W] causal band mask: 0 <= diff < W
        W = self.window_size
        q_loc = torch.arange(W, dtype=torch.int64) + W
        k_loc = torch.arange(2 * W, dtype=torch.int64)
        diff = q_loc.unsqueeze(1) - k_loc.unsqueeze(0)  # [W, 2W]
        self.register_buffer("_in_win_chunk", ((diff >= 0) & (diff < W)), persistent=False)
        self.register_buffer("_diag_chunk", (diff == 0), persistent=False)

    def init_state(
        self,
        batch_size: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> SlidingWindowState:
        dev = self.w_qkv.weight.device if device is None else device
        dt = self.w_qkv.weight.dtype if dtype is None else dtype
        return SlidingWindowState(
            k_buf=torch.zeros((batch_size, self.window_size, self.n_heads, self.d_head), device=dev, dtype=dt),
            v_buf=torch.zeros((batch_size, self.window_size, self.n_heads, self.d_head), device=dev, dtype=dt),
            pos_buf=torch.zeros((batch_size, self.window_size), device=dev, dtype=torch.int32),
            valid_buf=torch.zeros((batch_size, self.window_size), device=dev, dtype=torch.bool),
            step_pos=torch.zeros((batch_size,), device=dev, dtype=torch.int32),
            write_ptr=0,
        )

    def forward(
        self,
        x: torch.Tensor,          # [P, L, D]
        doc_id: torch.Tensor,     # [P, L] int32 (>=0 valid, <0 pad)
        valid: torch.Tensor,      # [P, L] bool
    ) -> torch.Tensor:
        P, L, D = x.shape
        H, Dh, W = self.n_heads, self.d_head, self.window_size
        device = x.device
        orig_dtype = x.dtype

        x_n = self.norm(x)
        q, k, v = self.w_qkv(x_n).chunk(3, dim=-1)
        q = self.q_norm(q.view(P, L, H, Dh))
        k = self.k_norm(k.view(P, L, H, Dh))
        v = v.view(P, L, H, Dh)

        pos = torch.arange(L, device=device, dtype=torch.int32).unsqueeze(0).expand(P, L)
        q_rot = apply_rope_1d(q, pos, theta=self.rope_theta)
        k_rot = apply_rope_1d(k, pos, theta=self.rope_theta)

        if L >= W and (L % W == 0):
            # O(L * W) chunked native SDPA (zero O(L^2) allocation!)
            N_c = L // W
            B_blk = P * N_c
            q_ch = q_rot.view(P, N_c, W, H, Dh)
            k_ch = k_rot.view(P, N_c, W, H, Dh)
            v_ch = v.view(P, N_c, W, H, Dh)
            doc_ch = doc_id.view(P, N_c, W)
            val_ch = valid.bool().view(P, N_c, W)

            z_kv = torch.zeros((P, 1, W, H, Dh), device=device, dtype=k_ch.dtype)
            neg_d = torch.full((P, 1, W), -1, device=device, dtype=doc_ch.dtype)
            if N_c > 1:
                k_prev = torch.cat([z_kv, k_ch[:, :-1]], dim=1)
                v_prev = torch.cat([z_kv.to(v_ch.dtype), v_ch[:, :-1]], dim=1)
                doc_prev = torch.cat([neg_d, doc_ch[:, :-1]], dim=1)
            else:
                k_prev = z_kv
                v_prev = z_kv.to(v_ch.dtype)
                doc_prev = neg_d

            q_blk = q_ch.reshape(B_blk, W, H, Dh).permute(0, 2, 1, 3)  # [B_blk, H, W, Dh]
            k_2w = torch.cat([k_prev, k_ch], dim=2).reshape(B_blk, 2 * W, H, Dh).permute(0, 2, 1, 3)
            v_2w = torch.cat([v_prev, v_ch], dim=2).reshape(B_blk, 2 * W, H, Dh).permute(0, 2, 1, 3)
            doc_q = doc_ch.reshape(B_blk, W)
            doc_2w = torch.cat([doc_prev, doc_ch], dim=2).reshape(B_blk, 2 * W)
            val_q = val_ch.reshape(B_blk, W)

            same_doc = (doc_q.unsqueeze(-1) == doc_2w.unsqueeze(-2)) & (doc_q.unsqueeze(-1) >= 0) & val_q.unsqueeze(-1)
            valid_mask = same_doc & self._in_win_chunk.unsqueeze(0)
            # Safe self-diagonal fallback on padded/invalid rows so SDPA never hits all-False -> NaN
            diag_fb = self._diag_chunk.unsqueeze(0) & (~val_q.unsqueeze(-1) | (doc_q.unsqueeze(-1) < 0))
            attn_mask = (valid_mask | diag_fb).unsqueeze(1)  # [B_blk, 1, W, 2W]
            if device.type == "cuda" and q_blk.dtype in (torch.float16, torch.bfloat16):
                # Float additive bias unlocks CUTLASS Memory-Efficient SDPA on Turing T4 (sm_75)!
                sdpa_mask: torch.Tensor = torch.zeros(
                    attn_mask.shape, device=device, dtype=q_blk.dtype
                ).masked_fill(~attn_mask, float("-inf"))
            else:
                sdpa_mask = attn_mask

            ctx_blk = F.scaled_dot_product_attention(q_blk, k_2w, v_2w, attn_mask=sdpa_mask)
            ctx = ctx_blk.permute(0, 2, 1, 3).reshape(P, L, D)
        else:
            # General fallback for short or non-divisible eval/test lengths
            idx = torch.arange(L, device=device, dtype=torch.int64)
            diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # [L, L]
            in_win = (diff >= 0) & (diff < W)
            same_doc = (doc_id.unsqueeze(-1) == doc_id.unsqueeze(-2)) & (doc_id.unsqueeze(-1) >= 0) & valid.bool().unsqueeze(-1)
            diag_fb = (diff == 0).unsqueeze(0) & (~valid.bool().unsqueeze(-1) | (doc_id.unsqueeze(-1) < 0))
            attn_mask = ((same_doc & in_win.unsqueeze(0)) | diag_fb).unsqueeze(1)  # [P, 1, L, L]
            if device.type == "cuda" and q_rot.dtype in (torch.float16, torch.bfloat16):
                sdpa_mask = torch.zeros(
                    attn_mask.shape, device=device, dtype=q_rot.dtype
                ).masked_fill(~attn_mask, float("-inf"))
            else:
                sdpa_mask = attn_mask

            ctx = F.scaled_dot_product_attention(
                q_rot.permute(0, 2, 1, 3),
                k_rot.permute(0, 2, 1, 3),
                v.permute(0, 2, 1, 3),
                attn_mask=sdpa_mask,
            ).permute(0, 2, 1, 3).reshape(P, L, D)

        delta = self.w_o(ctx.to(orig_dtype))
        delta = torch.where(valid.bool().unsqueeze(-1), delta, torch.zeros_like(delta))
        return x + delta

    @torch.no_grad()
    def step_streaming(
        self,
        x_step: torch.Tensor,     # [B, D]
        doc_reset: torch.Tensor,  # [B] bool
        state: SlidingWindowState,
    ) -> tuple[torch.Tensor, SlidingWindowState]:
        """Single-step O(1) FIFO sliding-window attention (bit-equivalent to chunked SDPA)."""
        B, D = x_step.shape
        H, Dh, W = self.n_heads, self.d_head, self.window_size
        orig_dtype = x_step.dtype
        rst = doc_reset.bool()

        k_buf = state.k_buf.clone()
        v_buf = state.v_buf.clone()
        pos_buf = state.pos_buf.clone()
        valid_buf = torch.where(rst.unsqueeze(1), torch.zeros_like(state.valid_buf), state.valid_buf)
        step_pos = torch.where(rst, torch.zeros_like(state.step_pos), state.step_pos)

        x_n = self.norm(x_step)
        q, k, v = self.w_qkv(x_n).chunk(3, dim=-1)
        q = self.q_norm(q.view(B, H, Dh))
        k = self.k_norm(k.view(B, H, Dh))
        v = v.view(B, H, Dh)

        q_rot = apply_rope_1d(q, step_pos, theta=self.rope_theta)  # [B, H, Dh]
        k_rot = apply_rope_1d(k, step_pos, theta=self.rope_theta)  # [B, H, Dh]

        slot = (step_pos % W).to(torch.long)  # [B] per-lane circular slot
        b_idx = torch.arange(B, device=x_step.device)
        k_buf[b_idx, slot] = k_rot.to(k_buf.dtype)
        v_buf[b_idx, slot] = v.to(v_buf.dtype)
        pos_buf[b_idx, slot] = step_pos
        valid_buf[b_idx, slot] = True

        diff = step_pos.unsqueeze(1) - pos_buf  # [B, W]
        mask = valid_buf & (diff >= 0) & (diff < W)  # [B, W]

        scale = 1.0 / math.sqrt(float(Dh))
        with fp32_island(x_step.device):
            scores = torch.einsum("bhd,bwhd->bhw", q_rot.float(), k_buf.float()) * scale
            scores = torch.where(mask.unsqueeze(1), scores, torch.full_like(scores, float("-inf")))
            attn = F.softmax(scores, dim=-1)
            ctx = torch.einsum("bhw,bwhd->bhd", attn, v_buf.float()).reshape(B, D)

        out = x_step + self.w_o(ctx.to(orig_dtype))
        next_state = SlidingWindowState(
            k_buf=k_buf,
            v_buf=v_buf,
            pos_buf=pos_buf,
            valid_buf=valid_buf,
            step_pos=step_pos + 1,
            write_ptr=0,
        )
        return out, next_state


class LocalTransformerBlock(nn.Module):
    """Lightweight Local Byte Transformer Block: CausalSlidingWindowAttn + SwiGLUFFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        window_size: int,
        ffn_hidden: int,
        rope_theta: float = 10000.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.attn = CausalSlidingWindowAttn(d_model, n_heads, window_size, rope_theta=rope_theta, eps=eps)
        self.ffn = SwiGLUFFN(d_model, ffn_hidden, eps=eps)

    def init_state(
        self, batch_size: int, device: Optional[torch.device] = None, dtype: Optional[torch.dtype] = None
    ) -> SlidingWindowState:
        return self.attn.init_state(batch_size, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, doc_id: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        x = self.attn(x, doc_id, valid)
        return self.ffn(x)

    @torch.no_grad()
    def step_streaming(
        self, x_step: torch.Tensor, doc_reset: torch.Tensor, state: SlidingWindowState
    ) -> tuple[torch.Tensor, SlidingWindowState]:
        x_mid, next_state = self.attn.step_streaming(x_step, doc_reset, state)
        return self.ffn(x_mid), next_state


class SlidingWindowBackboneLayer(nn.Module):
    """Backbone Sliding-Window Attention Layer (W=128) + DecoupledMoE."""

    is_swa: bool = True

    def __init__(self, cfg: DCPAV5Config) -> None:
        super().__init__()
        self.attn = CausalSlidingWindowAttn(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            window_size=cfg.swa_window,
            rope_theta=cfg.rope_theta,
            eps=cfg.eps,
            use_qk_norm=cfg.use_qk_norm,
        )
        if cfg.is_dense_backbone:
            self.ffn: Optional[SwiGLUFFN] = SwiGLUFFN(cfg.d_model, cfg.dense_ffn_hidden, eps=cfg.eps)
            self.moe: Optional[DecoupledMoE] = None
        else:
            self.ffn = None
            self.moe = DecoupledMoE(
                d_model=cfg.d_model,
                shared_hidden=cfg.shared_hidden,
                routed_hidden=cfg.routed_hidden,
                num_experts=cfg.num_experts,
                top_k=cfg.top_k_experts,
                router_bias_lr=cfg.router_bias_lr,
                router_logit_min=cfg.router_logit_min,
                plugin_top_k=cfg.plugin_top_k,
                plugin_tau_min=cfg.plugin_tau_min,
                use_surprise_adaptive=cfg.use_surprise_adaptive_moe,
                top_k_surprise=cfg.top_k_surprise,
                surprise_threshold=cfg.surprise_moe_threshold,
                eps=cfg.eps,
            )

    def mount_expert_pack(self, pack: PluginExpertPack, layer_idx: int) -> None:
        if self.moe is not None:
            self.moe.mount_expert_pack(pack, layer_idx)

    def unmount_expert_pack(self, pack_id: str) -> bool:
        return self.moe.unmount_expert_pack(pack_id) if self.moe is not None else False

    def init_state(
        self, batch_size: int, device: Optional[torch.device] = None, dtype: Optional[torch.dtype] = None
    ) -> SlidingWindowState:
        return self.attn.init_state(batch_size, device=device, dtype=dtype)

    def forward(
        self,
        x: torch.Tensor,
        seg_doc_id: torch.Tensor,
        seg_reset: torch.Tensor,
        seg_valid: torch.Tensor,
        patch_surp: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _ = seg_reset
        h = self.attn(x, seg_doc_id, seg_valid)
        if self.moe is not None:
            y, counts = self.moe(h, sample_mask=seg_valid, surprise=patch_surp)
        else:
            assert self.ffn is not None
            y = self.ffn(h)
            counts = torch.zeros((0,), device=h.device, dtype=torch.float32)
        y = torch.where(seg_valid.unsqueeze(-1), y, torch.zeros_like(y))
        return y, counts

    @torch.no_grad()
    def step_streaming(
        self,
        x_step: torch.Tensor,
        doc_id: torch.Tensor,
        doc_reset: torch.Tensor,
        state: SlidingWindowState,
        patch_surp: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, SlidingWindowState]:
        _ = doc_id
        h, next_state = self.attn.step_streaming(x_step, doc_reset, state)
        if self.moe is not None:
            y, _ = self.moe(h, surprise=patch_surp)
        else:
            assert self.ffn is not None
            y = self.ffn(h)
        return y, next_state


__all__ = ["CausalSlidingWindowAttn", "LocalTransformerBlock", "SlidingWindowBackboneLayer"]
