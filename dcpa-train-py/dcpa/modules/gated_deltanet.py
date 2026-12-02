"""Chunk-Parallel Gated DeltaNet Backbone Layer for DCPA v6 (100% Tensor-Core WY GEMMs, O(1) State).

Implements the exact inclusive-causal Gated Delta Rule:
    M_t = gamma_t M_{t-1} + beta_t k_t (v_t - gamma_t M_{t-1}^T k_t)^T
    o_t = M_t^T q_t

with strict multi-document isolation, 1-shot batched `solve_triangular` WY factorization,
causal surprise memory gate modulation, Swish output gate, surprise-adaptive DecoupledMoE
(including deep-loop `Top-0`), and read-only streaming deliberation support for `--auto-ponder`.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from dcpa.interfaces import DCPAV6Config, DeltaNetState, PluginExpertPack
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

    def __init__(self, cfg: DCPAV6Config) -> None:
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

        # Projections (100% dense Tensor-Core GEMMs)
        self.w_q = nn.Linear(self.D, hd_k, bias=False)
        self.w_k = nn.Linear(self.D, hd_k, bias=False)
        self.w_v = nn.Linear(self.D, hd_v, bias=False)
        self.w_g = nn.Linear(self.D, hd_v, bias=False)
        self.w_o = nn.Linear(hd_v, self.D, bias=False)
        self.norm_o = RMSNorm(hd_v, eps=self.eps)

        # Per-head write strength beta_t in (0, 1) and retention decay gamma_t in (0, 1)
        self.w_beta = nn.Linear(self.D, self.H, bias=True)
        self.w_gamma = nn.Linear(self.D, self.H, bias=True)

        # Surprise-Modulated Memory Consolidation gates
        self.use_surprise_memory = bool(cfg.use_surprise_memory)
        if self.use_surprise_memory:
            self.w_beta_surp: Optional[nn.Parameter] = nn.Parameter(torch.full((self.H,), 0.3, dtype=torch.float32))
            self.w_gamma_surp: Optional[nn.Parameter] = nn.Parameter(torch.zeros((self.H,), dtype=torch.float32))
        else:
            self.w_beta_surp = None
            self.w_gamma_surp = None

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
            arousal_ramp_width=cfg.arousal_ramp_width,
            arousal_base_top2_quantile=cfg.arousal_base_top2_quantile,
            arousal_deep_skip_quantile=cfg.arousal_deep_skip_quantile,
            arousal_deep_top2_quantile=cfg.arousal_deep_top2_quantile,
            capacity_factor_base=cfg.moe_capacity_factor_base,
            capacity_factor_deep=cfg.moe_capacity_factor_deep,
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
        _ = dtype  # Fast associative weights stay strictly fp32 for long-horizon stability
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
        w = self.conv_w.to(device=x_n.device, dtype=x_n.dtype)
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

    def _chunk_parallel_wy_forward(
        self,
        q_ch: torch.Tensor,
        k_ch: torch.Tensor,
        v_ch: torch.Tensor,
        b_ch: torch.Tensor,
        g_ch: torch.Tensor,
        rst_ch: torch.Tensor,
        val_ch: torch.Tensor,
        doc_ch: torch.Tensor,
    ) -> torch.Tensor:
        """Exact inclusive-causal WY chunk-parallel DeltaNet with 1-shot batched `solve_triangular`."""
        P, N_c, H, C, _ = k_ch.shape
        dev = k_ch.device

        if C == self.chunk_size:
            eye_c = self._eye_c
            strict_lower = self._strict_lower_c
            lower = self._lower_c
        else:
            eye_c = torch.eye(C, device=dev, dtype=torch.float32)
            strict_lower = torch.tril(torch.ones((C, C), dtype=torch.bool, device=dev), diagonal=-1)
            lower = torch.tril(torch.ones((C, C), dtype=torch.bool, device=dev), diagonal=0)

        # 1. Active incoming document ID entering each chunk [P, N_c]
        pos_c = torch.arange(C, device=dev, dtype=torch.int64).unsqueeze(0)
        doc_cur = torch.full((P,), EMPTY_DOC_SENTINEL, device=dev, dtype=torch.int32)
        base_docs: list[torch.Tensor] = []
        for c_idx in range(N_c):
            base_docs.append(doc_cur)
            vc = val_ch[:, c_idx]
            dc = doc_ch[:, c_idx]
            any_v = vc.any(dim=1)
            last_idx = torch.where(vc, pos_c, torch.zeros_like(pos_c)).max(dim=1).values
            last_doc = dc.gather(1, last_idx.unsqueeze(1)).squeeze(1)
            doc_cur = torch.where(any_v, last_doc, doc_cur)
        base_doc_all = torch.stack(base_docs, dim=1)

        # 2. All-chunk parallel masks, decays, and 1-shot WY triangular solve
        doc_grp = rst_ch.to(torch.int32).cumsum(dim=-1)
        base_alive = (doc_grp == 0) & (doc_ch == base_doc_all.unsqueeze(-1)) & val_ch
        g_cum = g_ch.cumsum(dim=-1)

        same_doc = doc_grp.unsqueeze(-1) == doc_grp.unsqueeze(-2)
        write_mask = (same_doc & strict_lower.view(1, 1, C, C)).unsqueeze(2)
        read_mask = (same_doc & lower.view(1, 1, C, C)).unsqueeze(2)
        log_diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)

        safe_log_w = torch.where(write_mask, log_diff.clamp(-40.0, 0.0), torch.zeros_like(log_diff))
        decay_w = torch.exp(safe_log_w) * write_mask.to(torch.float32)
        kk = torch.matmul(k_ch, k_ch.transpose(-1, -2))
        t_mat = eye_c.view(1, 1, 1, C, C) + b_ch.unsqueeze(-1) * decay_w * kk

        base_alive_h = base_alive.unsqueeze(2)
        safe_g_base = torch.where(base_alive_h, g_cum.clamp(-40.0, 0.0), torch.zeros_like(g_cum))
        decay_base = torch.exp(safe_g_base) * base_alive_h.to(torch.float32)

        rhs_k = (b_ch * decay_base).unsqueeze(-1) * k_ch
        rhs_v = b_ch.unsqueeze(-1) * v_ch
        rhs_cat = torch.cat([rhs_k, rhs_v], dim=-1)
        B_tri = P * N_c * H
        wu_cat = torch.linalg.solve_triangular(
            t_mat.reshape(B_tri, C, C).contiguous(),
            rhs_cat.reshape(B_tri, C, self.d_k + self.d_v).contiguous(),
            upper=False,
            unitriangular=True,
        ).view(P, N_c, H, C, self.d_k + self.d_v)
        w_ch, u_v_ch = wu_cat.split([self.d_k, self.d_v], dim=-1)

        # 3. All-chunk readout & end-of-chunk decay weights
        safe_log_r = torch.where(read_mask, log_diff.clamp(-40.0, 0.0), torch.zeros_like(log_diff))
        decay_r = torch.exp(safe_log_r) * read_mask.to(torch.float32)
        qk_eff = torch.matmul(q_ch, k_ch.transpose(-1, -2)) * decay_r
        q_base = q_ch * decay_base.unsqueeze(-1)

        any_valid = val_ch.any(dim=-1)
        final_grp = doc_grp[..., -1]
        base_survives = (any_valid & (final_grp == 0) & (doc_ch[..., 0] == base_doc_all)).unsqueeze(2)
        g_end = g_cum[..., -1]
        safe_g_end = torch.where(base_survives, g_end.clamp(-40.0, 0.0), torch.zeros_like(g_end))
        decay_base_end = torch.exp(safe_g_end) * base_survives.to(torch.float32)

        keep_j = ((doc_grp == final_grp.unsqueeze(-1)) & val_ch).unsqueeze(2)
        log_end_j = g_end.unsqueeze(-1) - g_cum
        safe_log_end_j = torch.where(keep_j, log_end_j.clamp(-40.0, 0.0), torch.zeros_like(log_end_j))
        decay_end_j = torch.exp(safe_log_end_j) * keep_j.to(torch.float32)
        k_dec_t = (k_ch * decay_end_j.unsqueeze(-1)).transpose(-1, -2)

        # 4. Tiny N_c-step inter-chunk state fold (pure GEMMs)
        m_cur = torch.zeros((P, H, self.d_k, self.d_v), device=dev, dtype=torch.float32)
        u_chunks: list[torch.Tensor] = []
        o_inter_chunks: list[torch.Tensor] = []
        for c_idx in range(N_c):
            u_c = u_v_ch[:, c_idx] - torch.matmul(w_ch[:, c_idx], m_cur)
            u_chunks.append(u_c)
            o_inter_chunks.append(torch.matmul(q_base[:, c_idx], m_cur))
            if c_idx + 1 < N_c:
                m_folded = (
                    m_cur * decay_base_end[:, c_idx].unsqueeze(-1).unsqueeze(-1)
                    + torch.matmul(k_dec_t[:, c_idx], u_c)
                )
                m_cur = torch.where(any_valid[:, c_idx].view(P, 1, 1, 1), m_folded, m_cur)

        u_all = torch.stack(u_chunks, dim=1)
        o_inter = torch.stack(o_inter_chunks, dim=1)
        return o_inter + torch.matmul(qk_eff, u_all)

    def forward(
        self,
        x: torch.Tensor,
        seg_doc_id: torch.Tensor,
        seg_reset: torch.Tensor,
        seg_valid: torch.Tensor,
        patch_surp: Optional[torch.Tensor] = None,
        churn: Optional[torch.Tensor] = None,
        allow_top0: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        P, S, _ = x.shape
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

        C = self.chunk_size if (S % self.chunk_size == 0) else min(self.chunk_size, S)
        while C > 1 and (S % C) != 0:
            C -= 1
        N_c = S // C

        with fp32_island(device):
            q_f = _safe_l2_normalize(F.silu(q_raw.float()), eps=self.eps)
            k_f = _safe_l2_normalize(F.silu(k_raw.float()), eps=self.eps)
            v_f = v_raw.float()
            val_f = seg_valid.to(torch.float32).unsqueeze(-1)
            b_log_f = beta_logits.float()
            g_log_f = gamma_logits.float()
            if (
                self.use_surprise_memory
                and (patch_surp is not None or churn is not None)
                and self.w_beta_surp is not None
                and self.w_gamma_surp is not None
            ):
                if patch_surp is not None and churn is not None:
                    s_mem = torch.maximum(patch_surp.float(), churn.float())
                elif patch_surp is not None:
                    s_mem = patch_surp.float()
                else:
                    assert churn is not None
                    s_mem = churn.float()
                s_in = s_mem.unsqueeze(-1)
                b_log_f = b_log_f + s_in * self.w_beta_surp.float().view(1, 1, self.H)
                g_log_f = g_log_f + s_in * self.w_gamma_surp.float().view(1, 1, self.H)
            beta_f = torch.sigmoid(b_log_f) * val_f
            log_gamma_f = -F.softplus(g_log_f) * val_f

            q_ch = q_f.view(P, N_c, C, self.H, self.d_k).permute(0, 1, 3, 2, 4).contiguous()
            k_ch = k_f.view(P, N_c, C, self.H, self.d_k).permute(0, 1, 3, 2, 4).contiguous()
            v_ch = v_f.view(P, N_c, C, self.H, self.d_v).permute(0, 1, 3, 2, 4).contiguous()
            b_ch = beta_f.view(P, N_c, C, self.H).permute(0, 1, 3, 2).contiguous()
            g_ch = log_gamma_f.view(P, N_c, C, self.H).permute(0, 1, 3, 2).contiguous()
            rst_ch = (seg_reset & seg_valid).view(P, N_c, C)
            val_ch = seg_valid.view(P, N_c, C)
            doc_ch = seg_doc_id.view(P, N_c, C)

            o_all = self._chunk_parallel_wy_forward(q_ch, k_ch, v_ch, b_ch, g_ch, rst_ch, val_ch, doc_ch)
            o_seq = o_all.permute(0, 1, 3, 2, 4).reshape(P, S, self.H * self.d_v)

        delta = self.w_o(self.norm_o(o_seq.to(orig_dtype)) * g_out)
        h = x + torch.where(seg_valid.unsqueeze(-1), delta, torch.zeros_like(delta))
        y, counts, a_out, drop_r = self.moe(
            h, sample_mask=seg_valid, surprise=patch_surp, churn=churn, allow_top0=allow_top0
        )
        y = torch.where(seg_valid.unsqueeze(-1), y, torch.zeros_like(y))
        return y, counts, a_out, drop_r

    @torch.no_grad()
    def step_streaming(
        self,
        x_step: torch.Tensor,
        doc_id: torch.Tensor,
        doc_reset: torch.Tensor,
        state: DeltaNetState,
        patch_surp: Optional[torch.Tensor] = None,
        churn: Optional[torch.Tensor] = None,
        allow_top0: bool = False,
    ) -> tuple[torch.Tensor, DeltaNetState]:
        """Exact single-step O(1) Gated DeltaNet update + inclusive readout (matches chunk WY)."""
        B, _ = x_step.shape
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
        b_log_f = self.w_beta(x_n).float()
        g_log_f = self.w_gamma(x_n).float()
        if (
            self.use_surprise_memory
            and (patch_surp is not None or churn is not None)
            and self.w_beta_surp is not None
            and self.w_gamma_surp is not None
        ):
            if patch_surp is not None and churn is not None:
                s_mem = torch.maximum(patch_surp.float(), churn.float())
            elif patch_surp is not None:
                s_mem = patch_surp.float()
            else:
                assert churn is not None
                s_mem = churn.float()
            s_in = s_mem.view(B, 1)
            b_log_f = b_log_f + s_in * self.w_beta_surp.float().view(1, self.H)
            g_log_f = g_log_f + s_in * self.w_gamma_surp.float().view(1, self.H)
        beta_f = torch.sigmoid(b_log_f)
        gamma_f = torch.exp(-F.softplus(g_log_f))

        m_prev = torch.where(alive.view(B, 1, 1, 1), state.m.float(), torch.zeros_like(state.m.float()))
        m_tilde = m_prev * gamma_f.view(B, self.H, 1, 1)
        pred_v = torch.einsum("bhk,bhkv->bhv", k_f, m_tilde)
        delta_v = beta_f.unsqueeze(-1) * (v_f - pred_v)
        m_new = m_tilde + torch.einsum("bhk,bhv->bhkv", k_f, delta_v)

        o_step = torch.einsum("bhk,bhkv->bhv", q_f, m_new).reshape(B, self.H * self.d_v)
        h = x_step + self.w_o(self.norm_o(o_step.to(orig_dtype)) * g_out)
        y, _, _, _ = self.moe(h, surprise=patch_surp, churn=churn, allow_top0=allow_top0)

        next_state = DeltaNetState(m=m_new, conv_buf=new_cbuf, base_doc_id=doc_id.to(torch.int32))
        return y, next_state

    @torch.no_grad()
    def step_streaming_readonly(
        self,
        x_step: torch.Tensor,
        doc_id: torch.Tensor,
        state: DeltaNetState,
        patch_surp: Optional[torch.Tensor] = None,
        churn: Optional[torch.Tensor] = None,
        allow_top0: bool = True,
    ) -> torch.Tensor:
        """Read-only deliberation step for `--auto-ponder` (queries `state.m` without mutating timeline!)."""
        B, _ = x_step.shape
        orig_dtype = x_step.dtype
        x_n = self.norm(x_step)
        w = self.conv_w.float()
        alive = doc_id == state.base_doc_id
        cbuf = torch.where(alive.view(B, 1, 1), state.conv_buf.float(), torch.zeros_like(state.conv_buf.float()))

        # `state.conv_buf[:, 0]` holds the current patch's prior-pass norm; use lag>=1 from cbuf[:, 1:] safely
        x_conv_f = x_n.float() * w[:, 0].unsqueeze(0)
        for lag in range(1, self.k_conv):
            if lag < cbuf.shape[1]:
                x_conv_f = x_conv_f + cbuf[:, lag, :] * w[:, lag].unsqueeze(0)
        x_conv = x_conv_f.to(orig_dtype)

        q_f = _safe_l2_normalize(F.silu(self.w_q(x_conv).float()).view(B, self.H, self.d_k), eps=self.eps)
        g_out = F.silu(self.w_g(x_n))
        m_cur = torch.where(alive.view(B, 1, 1, 1), state.m.float(), torch.zeros_like(state.m.float()))
        o_step = torch.einsum("bhk,bhkv->bhv", q_f, m_cur).reshape(B, self.H * self.d_v)
        h = x_step + self.w_o(self.norm_o(o_step.to(orig_dtype)) * g_out)
        y, _, _, _ = self.moe(h, surprise=patch_surp, churn=churn, allow_top0=allow_top0)
        return y


__all__ = ["GatedDeltaNetLayer"]
