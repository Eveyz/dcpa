"""Chunk-Parallel Gated DeltaNet Backbone Layer (100% Tensor-Core WY GEMMs, O(1) State).

Implements the exact inclusive-causal Gated Delta Rule:
    M_t = gamma_t M_{t-1} + beta_t k_t (v_t - gamma_t M_{t-1}^T k_t)^T
    o_t = M_t^T q_t

with strict multi-document isolation (`seg_doc_id` / `seg_reset`), exact chunk-parallel WY / UT
formulation (`C = delta_chunk_size`, batched `C x C` `solve_triangular` + pure GEMMs), Swish output
gate (`SiLU(W_g x) * RMSNorm(o)`), and DecoupledMoE. Bit-equivalent (`< 1e-4` fp32) to single-step
O(1) streaming `step_streaming(...)`.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from dcpa.interfaces import DCPAV5Config, DeltaNetState, PluginExpertPack
from dcpa.modules.moe import DecoupledMoE
from dcpa.ops.fp32 import fp32_island
from dcpa.ops.rmsnorm import RMSNorm

EMPTY_DOC_SENTINEL: int = -999999


def _safe_l2_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).sum(dim=-1, keepdim=True) + float(eps))


class GatedDeltaNetLayer(nn.Module):
    """Pre-RMSNorm Chunk-Parallel Gated DeltaNet + Swish Output Gate + DecoupledMoE."""

    is_swa: bool = False

    def __init__(self, cfg: DCPAV5Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.D = int(cfg.d_model)
        self.H = int(cfg.delta_heads)
        self.d_k = int(cfg.delta_dk)
        self.d_v = int(cfg.delta_dv)
        self.chunk_size = int(cfg.delta_chunk_size)
        self.k_conv = max(1, int(cfg.delta_conv_kernel))
        self.eps = float(cfg.eps)

        hd_k = self.H * self.d_k
        hd_v = self.H * self.d_v

        self.norm = RMSNorm(self.D, eps=self.eps)

        # Doc-isolated causal short depthwise conv [D, k_conv] (identity at lag 0)
        conv_init = torch.zeros((self.D, self.k_conv), dtype=torch.float32)
        conv_init[:, 0] = 1.0
        self.conv_w = nn.Parameter(conv_init)

        # Projections (all dense Tensor-Core GEMMs)
        self.w_q = nn.Linear(self.D, hd_k, bias=False)
        self.w_k = nn.Linear(self.D, hd_k, bias=False)
        self.w_v = nn.Linear(self.D, hd_v, bias=False)
        self.w_g = nn.Linear(self.D, hd_v, bias=False)  # Swish output gate
        self.w_o = nn.Linear(hd_v, self.D, bias=False)
        self.norm_o = RMSNorm(hd_v, eps=self.eps)

        # Per-head write strength beta_t in (0, 1) and retention decay gamma_t in (0, 1)
        self.w_beta = nn.Linear(self.D, self.H, bias=True)
        self.w_gamma = nn.Linear(self.D, self.H, bias=True)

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
            eps=cfg.eps,
        )

        # Precomputed intra-chunk masks
        c = self.chunk_size
        self.register_buffer("_eye_c", torch.eye(c, dtype=torch.float32), persistent=False)
        self.register_buffer("_strict_lower_c", torch.tril(torch.ones((c, c), dtype=torch.bool), diagonal=-1), persistent=False)
        self.register_buffer("_lower_c", torch.tril(torch.ones((c, c), dtype=torch.bool), diagonal=0), persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.w_o.weight, std=0.02)
        nn.init.normal_(self.w_beta.weight, std=0.02)
        nn.init.constant_(self.w_beta.bias, -0.5)
        nn.init.zeros_(self.w_gamma.weight)
        # Slow retention init: softplus(-3.5) ~= 0.03 -> gamma ~= 0.97
        nn.init.constant_(self.w_gamma.bias, -3.5)

    def mount_expert_pack(self, pack: PluginExpertPack, layer_idx: int) -> None:
        self.moe.mount_expert_pack(pack, layer_idx)

    def unmount_expert_pack(self, pack_id: str) -> bool:
        return self.moe.unmount_expert_pack(pack_id)

    def init_state(
        self,
        batch_size: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> DeltaNetState:
        _ = dtype  # Fast weights stay strictly fp32 for long-horizon stability
        dev = self.conv_w.device if device is None else device
        return DeltaNetState(
            m=torch.zeros((batch_size, self.H, self.d_k, self.d_v), device=dev, dtype=torch.float32),
            conv_buf=torch.zeros((batch_size, max(self.k_conv - 1, 1), self.D), device=dev, dtype=torch.float32),
            base_doc_id=torch.full((batch_size,), EMPTY_DOC_SENTINEL, device=dev, dtype=torch.int32),
        )

    def _causal_doc_conv(
        self,
        x_n: torch.Tensor,         # [P, S, D]
        seg_doc_id: torch.Tensor,  # [P, S] int32
        seg_valid: torch.Tensor,   # [P, S] bool
    ) -> torch.Tensor:
        P, S, D = x_n.shape
        w = self.conv_w.to(device=x_n.device, dtype=x_n.dtype)  # [D, K]
        out = x_n * w[:, 0].view(1, 1, D)
        for lag in range(1, self.k_conv):
            if S > lag:
                shifted = torch.cat([torch.zeros((P, lag, D), device=x_n.device, dtype=x_n.dtype), x_n[:, :-lag]], dim=1)
                doc_shifted = torch.cat(
                    [torch.full((P, lag), EMPTY_DOC_SENTINEL, device=x_n.device, dtype=torch.int32), seg_doc_id[:, :-lag]],
                    dim=1,
                )
            else:
                shifted = torch.zeros_like(x_n)
                doc_shifted = torch.full((P, S), EMPTY_DOC_SENTINEL, device=x_n.device, dtype=torch.int32)
            same_doc = (doc_shifted == seg_doc_id) & seg_valid
            out = out + torch.where(same_doc.unsqueeze(-1), shifted, torch.zeros_like(shifted)) * w[:, lag].view(1, 1, D)
        return out

    def _chunk_wy_step(
        self,
        q_c: torch.Tensor,         # [P, H, C, d_k] fp32
        k_c: torch.Tensor,         # [P, H, C, d_k] fp32
        v_c: torch.Tensor,         # [P, H, C, d_v] fp32
        beta_c: torch.Tensor,      # [P, H, C] fp32
        log_gamma_c: torch.Tensor, # [P, H, C] fp32 <= 0
        reset_c: torch.Tensor,     # [P, C] bool
        valid_c: torch.Tensor,     # [P, C] bool
        doc_id_c: torch.Tensor,    # [P, C] int32
        m_base: torch.Tensor,      # [P, H, d_k, d_v] fp32
        base_doc_id: torch.Tensor, # [P] int32
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        P, H, C, _ = k_c.shape
        dev = k_c.device

        if C == self.chunk_size:
            eye_c = self._eye_c
            strict_lower = self._strict_lower_c
            lower = self._lower_c
        else:
            eye_c = torch.eye(C, device=dev, dtype=torch.float32)
            strict_lower = torch.tril(torch.ones((C, C), device=dev, dtype=torch.bool), diagonal=-1)
            lower = torch.tril(torch.ones((C, C), device=dev, dtype=torch.bool), diagonal=0)

        doc_grp = reset_c.to(torch.int32).cumsum(dim=1)  # [P, C]
        base_alive = (doc_grp == 0) & (doc_id_c == base_doc_id.unsqueeze(1)) & valid_c  # [P, C]
        g_cum = log_gamma_c.cumsum(dim=-1)  # [P, H, C]

        same_doc = doc_grp.unsqueeze(2) == doc_grp.unsqueeze(1)  # [P, C, C]
        write_mask = same_doc & strict_lower.unsqueeze(0)        # i > j in same doc
        read_mask = same_doc & lower.unsqueeze(0)                # i >= j in same doc (inclusive causal!)

        log_diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)     # [P, H, C, C]

        # 1. Exact unit-lower-triangular WY solve: T @ U = RHS
        safe_log_w = torch.where(write_mask.unsqueeze(1), log_diff.clamp(-40.0, 0.0), torch.zeros_like(log_diff))
        decay_w = torch.exp(safe_log_w) * write_mask.unsqueeze(1).to(torch.float32)
        kk = torch.matmul(k_c, k_c.transpose(-1, -2))  # [P, H, C, C]
        t_mat = eye_c.view(1, 1, C, C) + beta_c.unsqueeze(-1) * decay_w * kk

        safe_g_base = torch.where(base_alive.unsqueeze(1), g_cum.clamp(-40.0, 0.0), torch.zeros_like(g_cum))
        decay_base = torch.exp(safe_g_base) * base_alive.unsqueeze(1).to(torch.float32)  # [P, H, C]
        base_pred = torch.matmul(k_c, m_base) * decay_base.unsqueeze(-1)                 # [P, H, C, d_v]
        rhs = beta_c.unsqueeze(-1) * (v_c - base_pred)                                   # [P, H, C, d_v]
        u_c = torch.linalg.solve_triangular(t_mat, rhs, upper=False, unitriangular=True) # [P, H, C, d_v]

        # 2. Exact inclusive-causal readout: o_i = M_i^T @ q_i
        o_inter = torch.matmul(q_c, m_base) * decay_base.unsqueeze(-1)  # [P, H, C, d_v]
        safe_log_r = torch.where(read_mask.unsqueeze(1), log_diff.clamp(-40.0, 0.0), torch.zeros_like(log_diff))
        decay_r = torch.exp(safe_log_r) * read_mask.unsqueeze(1).to(torch.float32)
        qk_eff = torch.matmul(q_c, k_c.transpose(-1, -2)) * decay_r     # [P, H, C, C]
        o_intra = torch.matmul(qk_eff, u_c)                             # [P, H, C, d_v]
        o_c = o_inter + o_intra

        # 3. Fold chunk into next state M_next for the chunk's final active document
        any_valid = valid_c.any(dim=1)
        final_grp = doc_grp[:, -1]
        last_valid_idx = (valid_c.to(torch.int64).sum(dim=1) - 1).clamp(0, C - 1)
        last_valid_doc = doc_id_c.gather(1, last_valid_idx.unsqueeze(1)).squeeze(1)
        next_doc = torch.where(any_valid, last_valid_doc, base_doc_id)

        base_survives = any_valid & (final_grp == 0) & (doc_id_c[:, 0] == base_doc_id)
        g_end = g_cum[:, :, -1]
        safe_g_end = torch.where(base_survives.unsqueeze(1), g_end.clamp(-40.0, 0.0), torch.zeros_like(g_end))
        decay_base_end = torch.exp(safe_g_end) * base_survives.unsqueeze(1).to(torch.float32)

        keep_j = (doc_grp == final_grp.unsqueeze(1)) & valid_c
        log_end_j = g_end.unsqueeze(-1) - g_cum
        safe_log_end_j = torch.where(keep_j.unsqueeze(1), log_end_j.clamp(-40.0, 0.0), torch.zeros_like(log_end_j))
        decay_end_j = torch.exp(safe_log_end_j) * keep_j.unsqueeze(1).to(torch.float32)

        k_dec = k_c * decay_end_j.unsqueeze(-1)
        m_folded = m_base * decay_base_end.view(P, H, 1, 1) + torch.matmul(k_dec.transpose(-1, -2), u_c)
        m_next = torch.where(any_valid.view(P, 1, 1, 1), m_folded, m_base)
        return o_c, m_next, next_doc

    def forward(
        self,
        x: torch.Tensor,          # [P, S, D]
        seg_doc_id: torch.Tensor, # [P, S] int32
        seg_reset: torch.Tensor,  # [P, S] bool
        seg_valid: torch.Tensor,  # [P, S] bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        P, S, D = x.shape
        device = x.device
        orig_dtype = x.dtype

        x_n = self.norm(x)
        x_conv = self._causal_doc_conv(x_n, seg_doc_id, seg_valid)

        q_raw = self.w_q(x_conv).view(P, S, self.H, self.d_k)
        k_raw = self.w_k(x_conv).view(P, S, self.H, self.d_k)
        v_raw = self.w_v(x_n).view(P, S, self.H, self.d_v)
        g_out = F.silu(self.w_g(x_n))
        beta_logits = self.w_beta(x_n)
        gamma_logits = self.w_gamma(x_n)

        # Choose clean chunk size dividing S (handles arbitrary short test lengths seamlessly)
        C = self.chunk_size if (S % self.chunk_size == 0) else min(self.chunk_size, S)
        while C > 1 and (S % C) != 0:
            C -= 1
        N_c = S // C

        with fp32_island(device):
            q_f = _safe_l2_normalize(F.silu(q_raw.float()), eps=self.eps)
            k_f = _safe_l2_normalize(F.silu(k_raw.float()), eps=self.eps)
            v_f = v_raw.float()
            val_f = seg_valid.to(torch.float32).unsqueeze(-1)
            beta_f = torch.sigmoid(beta_logits.float()) * val_f
            log_gamma_f = -F.softplus(gamma_logits.float()) * val_f

            q_ch = q_f.view(P, N_c, C, self.H, self.d_k).permute(0, 1, 3, 2, 4).contiguous()
            k_ch = k_f.view(P, N_c, C, self.H, self.d_k).permute(0, 1, 3, 2, 4).contiguous()
            v_ch = v_f.view(P, N_c, C, self.H, self.d_v).permute(0, 1, 3, 2, 4).contiguous()
            b_ch = beta_f.view(P, N_c, C, self.H).permute(0, 1, 3, 2).contiguous()
            g_ch = log_gamma_f.view(P, N_c, C, self.H).permute(0, 1, 3, 2).contiguous()
            rst_ch = (seg_reset & seg_valid).view(P, N_c, C)
            val_ch = seg_valid.view(P, N_c, C)
            doc_ch = seg_doc_id.view(P, N_c, C)

            m_cur = torch.zeros((P, self.H, self.d_k, self.d_v), device=device, dtype=torch.float32)
            doc_cur = torch.full((P,), EMPTY_DOC_SENTINEL, device=device, dtype=torch.int32)
            o_chunks: list[torch.Tensor] = []

            for c_idx in range(N_c):
                o_c, m_cur, doc_cur = self._chunk_wy_step(
                    q_ch[:, c_idx],
                    k_ch[:, c_idx],
                    v_ch[:, c_idx],
                    b_ch[:, c_idx],
                    g_ch[:, c_idx],
                    rst_ch[:, c_idx],
                    val_ch[:, c_idx],
                    doc_ch[:, c_idx],
                    m_cur,
                    doc_cur,
                )
                o_chunks.append(o_c)

            o_seq = (
                torch.stack(o_chunks, dim=1)
                .permute(0, 1, 3, 2, 4)
                .reshape(P, S, self.H * self.d_v)
            )

        delta = self.w_o(self.norm_o(o_seq.to(orig_dtype)) * g_out)
        delta = torch.where(seg_valid.unsqueeze(-1), delta, torch.zeros_like(delta))
        h = x + delta
        y, counts = self.moe(h, sample_mask=seg_valid)
        y = torch.where(seg_valid.unsqueeze(-1), y, torch.zeros_like(y))
        return y, counts

    @torch.no_grad()
    def step_streaming(
        self,
        x_step: torch.Tensor,     # [B, D]
        doc_id: torch.Tensor,     # [B] int32
        doc_reset: torch.Tensor,  # [B] bool
        state: DeltaNetState,
    ) -> tuple[torch.Tensor, DeltaNetState]:
        """Exact single-step O(1) Gated DeltaNet update + inclusive readout (matches chunk WY)."""
        B, D = x_step.shape
        orig_dtype = x_step.dtype
        rst = doc_reset.bool()

        x_n = self.norm(x_step)
        w = self.conv_w.float()
        alive = (~rst) & (doc_id == state.base_doc_id)
        cbuf = torch.where(alive.view(B, 1, 1), state.conv_buf.float(), torch.zeros_like(state.conv_buf.float()))

        x_conv_f = x_n.float() * w[:, 0].unsqueeze(0)
        for lag in range(1, self.k_conv):
            x_conv_f = x_conv_f + cbuf[:, lag - 1, :] * w[:, lag].unsqueeze(0)
        new_cbuf = torch.cat([x_n.float().unsqueeze(1), cbuf[:, :-1, :]], dim=1) if self.k_conv > 1 else cbuf
        x_conv = x_conv_f.to(orig_dtype)

        q_f = _safe_l2_normalize(F.silu(self.w_q(x_conv).float()).view(B, self.H, self.d_k), eps=self.eps)
        k_f = _safe_l2_normalize(F.silu(self.w_k(x_conv).float()).view(B, self.H, self.d_k), eps=self.eps)
        v_f = self.w_v(x_n).float().view(B, self.H, self.d_v)
        g_out = F.silu(self.w_g(x_n))
        beta_f = torch.sigmoid(self.w_beta(x_n).float())
        gamma_f = torch.exp(-F.softplus(self.w_gamma(x_n).float()))

        m_prev = torch.where(alive.view(B, 1, 1, 1), state.m.float(), torch.zeros_like(state.m.float()))
        m_tilde = m_prev * gamma_f.view(B, self.H, 1, 1)
        pred_v = torch.einsum("bhk,bhkv->bhv", k_f, m_tilde)
        delta_v = beta_f.unsqueeze(-1) * (v_f - pred_v)
        m_new = m_tilde + torch.einsum("bhk,bhv->bhkv", k_f, delta_v)

        o_step = torch.einsum("bhk,bhkv->bhv", q_f, m_new).reshape(B, self.H * self.d_v)
        h = x_step + self.w_o(self.norm_o(o_step.to(orig_dtype)) * g_out)
        y, _ = self.moe(h)

        next_state = DeltaNetState(m=m_new, conv_buf=new_cbuf, base_doc_id=doc_id.to(torch.int32))
        return y, next_state


__all__ = ["GatedDeltaNetLayer"]
