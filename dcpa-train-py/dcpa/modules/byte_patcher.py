"""Byte-Native Frontend & Backend for DCPA v6 (Zero Tokenizer, Unified Causal Reflex Surprise)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from dcpa.interfaces import DCPAV6Config, PatcherStreamState, SlidingWindowState
from dcpa.modules.sliding_window import LocalTransformerBlock
from dcpa.ops.fp32 import fp32_island
from dcpa.ops.rmsnorm import RMSNorm
from dcpa.ops.static_grid import (
    StaticSegmentMap,
    build_static_segment_map,
    compute_effective_doc_boundaries,
    gather_seg_to_byte,
    last_true_pos,
    static_segment_mean,
    static_segment_scatter_at_mask,
    static_segment_weighted_mean,
)


def _causal_utf8_incomplete_parallel(
    x_bytes: torch.Tensor,        # [P, T] uint8
    eff_doc_start: torch.Tensor,  # [P, T] bool
) -> torch.Tensor:
    """O(1) parallel strictly-causal check: True iff byte `t` is an incomplete UTF-8 lead prefix."""
    P, T = x_bytes.shape
    dev = x_bytes.device
    b0 = x_bytes.to(torch.int32)
    # 2-byte lead (0xC0..0xDF) incomplete at lag 0; 3-byte (0xE0..0xEF) at lag 0..1; 4-byte (0xF0..0xF7) at lag 0..2
    inc0 = (b0 >= 0xC0) & (b0 <= 0xF7)
    if T <= 1:
        return inc0

    has_m1 = ~eff_doc_start
    b1 = torch.cat([torch.zeros((P, 1), device=dev, dtype=torch.int32), b0[:, :-1]], dim=1)
    inc1 = has_m1 & (b1 >= 0xE0) & (b1 <= 0xF7)
    if T <= 2:
        return inc0 | inc1

    prev_has_m1 = torch.cat([torch.zeros((P, 1), device=dev, dtype=torch.bool), has_m1[:, :-1]], dim=1)
    has_m2 = has_m1 & prev_has_m1
    b2 = torch.cat([torch.zeros((P, 2), device=dev, dtype=torch.int32), b0[:, :-2]], dim=1)
    inc2 = has_m2 & (b2 >= 0xF0) & (b2 <= 0xF7)
    return inc0 | inc1 | inc2


def _causal_utf8_incomplete_step(
    b0: torch.Tensor,          # [B] int32 current byte
    prev2: torch.Tensor,       # [B, 2] int32 [b_{t-1}, b_{t-2}] (-1 if unavailable)
) -> torch.Tensor:
    """Single-step strictly causal UTF-8 completion check (bit-exact with parallel version)."""
    inc0 = (b0 >= 0xC0) & (b0 <= 0xF7)
    b1 = prev2[:, 0]
    b2 = prev2[:, 1]
    inc1 = (b1 >= 0xE0) & (b1 <= 0xF7)
    inc2 = (b2 >= 0xF0) & (b2 <= 0xF7)
    return inc0 | inc1 | inc2


@dataclass(frozen=True)
class PatcherOutput:
    patch_h: torch.Tensor        # [P, S, D] pooled patch vectors
    patch_surp: torch.Tensor     # [P, S] fp32 standardized causal patch surprise
    byte_surprise: torch.Tensor  # [P, T] fp32 raw Shannon reflex surprise in nats
    seg_map: StaticSegmentMap    # static byte <-> patch routing map
    p_boundary: torch.Tensor     # [P, T] fp32 boundary probabilities
    boundaries: torch.Tensor     # [P, T] bool hard boundaries (end of patch)
    loss_ratio: torch.Tensor     # scalar fp32 ratio balance loss
    loss_fast_ce: torch.Tensor   # scalar fp32 honest reflex next-byte CE loss
    boundary_rate: torch.Tensor  # scalar fp32 empirical hard boundary rate
    surp_mean_batch: torch.Tensor  # scalar fp32 batch mean of raw reflex surprise
    surp_std_batch: torch.Tensor   # scalar fp32 batch std of raw reflex surprise


class LocalByteEncoder(nn.Module):
    """Lightweight causal sliding-window (`W_byte=32`) byte encoder."""

    def __init__(self, cfg: DCPAV6Config, shared_embed: nn.Embedding) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = shared_embed
        self.embed_scale = math.sqrt(float(cfg.d_byte))
        self.layers = nn.ModuleList(
            [
                LocalTransformerBlock(
                    d_model=cfg.d_byte,
                    n_heads=cfg.n_byte_heads,
                    window_size=cfg.byte_window,
                    ffn_hidden=cfg.byte_ffn_hidden,
                    rope_theta=cfg.rope_theta,
                    eps=cfg.eps,
                )
                for _ in range(cfg.n_enc_layers)
            ]
        )
        self.norm = RMSNorm(cfg.d_byte, eps=cfg.eps)

    def init_states(
        self, batch_size: int, device: Optional[torch.device] = None, dtype: Optional[torch.dtype] = None
    ) -> list[SlidingWindowState]:
        return [layer.init_state(batch_size, device=device, dtype=dtype) for layer in self.layers]

    def forward(
        self,
        x_bytes: torch.Tensor,   # [P, T] uint8
        doc_id: torch.Tensor,    # [P, T] int32
        valid: torch.Tensor,     # [P, T] bool
    ) -> torch.Tensor:
        h = self.embed(x_bytes.to(torch.long)) * self.embed_scale
        for layer in self.layers:
            h = layer(h, doc_id, valid)
        return torch.where(valid.unsqueeze(-1), self.norm(h), torch.zeros_like(h))

    @torch.no_grad()
    def step_streaming(
        self,
        byte_t: torch.Tensor,     # [B] int64
        doc_reset: torch.Tensor,  # [B] bool
        states: list[SlidingWindowState],
    ) -> tuple[torch.Tensor, list[SlidingWindowState]]:
        h = self.embed(byte_t.to(torch.long)) * self.embed_scale
        next_states: list[SlidingWindowState] = []
        for layer, st in zip(self.layers, states):
            h, nst = layer.step_streaming(h, doc_reset, st)
            next_states.append(nst)
        return self.norm(h), next_states


class DynamicBytePatcher(nn.Module):
    """100% Parallel, Strictly Causal, UTF-8-Safe Dynamic Byte Patcher.

    Supports 4 clean ablation modes sharing the exact same O(1) parallel & streaming infrastructure:
      - `"fixed"`: UTF-8-safe fixed stride (`round(1 / target_patch_rate)` bytes per patch)
      - `"cosine"`: H-Net cosine dissimilarity + zero-momentum `b_rate`
      - `"surprise"`: Pure causal Shannon reflex surprise `s_t = -log p_fast(x_t | x_{<t})` + `b_rate`
      - `"surprise_hybrid"`: Causal Shannon reflex surprise + H-Net cosine dissimilarity + `b_rate`
    """

    def __init__(self, cfg: DCPAV6Config, shared_embed: Optional[nn.Embedding] = None) -> None:
        super().__init__()
        self.cfg = cfg
        d_b = int(cfg.d_byte)
        D = int(cfg.d_model)
        self.max_patch_len = int(cfg.max_patch_len)
        self.target_rate = float(cfg.target_patch_rate)
        self.mode = str(cfg.patcher_mode)
        self.fixed_stride = max(1, int(round(1.0 / max(self.target_rate, 1e-4))))
        self.uses_cosine = self.mode in ("cosine", "surprise_hybrid")
        self.uses_reflex = bool(cfg.uses_reflex_surprise)

        # Optional H-Net cosine projections (only allocated when cosine routing is active)
        if self.uses_cosine:
            self.w_q_b: Optional[nn.Linear] = nn.Linear(d_b, d_b, bias=False)
            self.w_k_b: Optional[nn.Linear] = nn.Linear(d_b, d_b, bias=False)
        else:
            self.w_q_b = None
            self.w_k_b = None

        # Optional 0-extra-embedding reflex surprise head (weight-tied with `shared_embed`)
        self.embed: Optional[nn.Embedding] = shared_embed if self.uses_reflex else None
        if self.uses_reflex:
            if shared_embed is None:
                raise ValueError("DynamicBytePatcher requires `shared_embed` when reflex surprise is enabled.")
            self.w_fast_pred: Optional[nn.Linear] = nn.Linear(d_b, d_b, bias=False)
            # Learnable surprise-weighted pool-in slope (softplus(beta) == 0.5 at init)
            self.pool_surp_beta: Optional[nn.Parameter] = nn.Parameter(
                torch.tensor(math.log(math.expm1(0.5)), dtype=torch.float32)
            )
            self.register_buffer("s_ema", torch.tensor(math.log(float(cfg.vocab_size)), dtype=torch.float32))
            self.register_buffer("s_std_ema", torch.tensor(1.5, dtype=torch.float32))
        else:
            self.w_fast_pred = None
            self.pool_surp_beta = None
            self.register_buffer("s_ema", torch.tensor(0.0, dtype=torch.float32))
            self.register_buffer("s_std_ema", torch.tensor(1.0, dtype=torch.float32))

        # Non-grad overdamped proportional threshold buffer (DeepSeek b_bal style; zero Adam momentum!)
        init_b = -1.9 if self.mode == "surprise" else (-1.2 if self.mode == "surprise_hybrid" else -0.3)
        self.register_buffer("b_rate", torch.tensor(init_b, dtype=torch.float32))

        # Patch upscaling: combine patch-end state + patch-mean state -> D
        self.w_end = nn.Linear(d_b, D, bias=False)
        self.w_mean = nn.Linear(d_b, D, bias=False)
        self.norm_patch = RMSNorm(D, eps=cfg.eps)

        self._init_weights()

    def _init_weights(self) -> None:
        if self.w_q_b is not None and self.w_k_b is not None:
            # Align W_q and W_k at init so adjacent bytes start positively correlated (zero step-1 overflow)
            nn.init.orthogonal_(self.w_q_b.weight)
            self.w_k_b.weight.data.copy_(self.w_q_b.weight.data)
        if self.w_fast_pred is not None:
            # Small init -> step-1 fast reflex entropy starts cleanly near exact log(256) = 5.545 nats
            nn.init.normal_(self.w_fast_pred.weight, std=0.02)
        nn.init.xavier_uniform_(self.w_end.weight)
        nn.init.xavier_uniform_(self.w_mean.weight)

    @torch.no_grad()
    def update_rate_bias(self, empirical_rate: torch.Tensor, lr: float = 0.40) -> None:
        """Zero-momentum overdamped proportional controller for `b_rate` (prevents bang-bang oscillation)."""
        if self.mode == "fixed":
            return
        r_emp = empirical_rate.detach().to(device=self.b_rate.device, dtype=torch.float32).reshape(())
        err = (float(self.target_rate) - r_emp).clamp(-0.15, 0.15)
        self.b_rate.add_(float(lr) * err).clamp_(-6.0, 6.0)

    @torch.no_grad()
    def update_surprise_stats(
        self,
        surp_mean: torch.Tensor,
        surp_std: torch.Tensor,
        decay: float = 0.95,
    ) -> None:
        """Update running EMA mean/std of raw Shannon reflex surprise (synced across DDP ranks)."""
        if not self.uses_reflex:
            return
        m = surp_mean.detach().to(device=self.s_ema.device, dtype=torch.float32).reshape(())
        s = surp_std.detach().to(device=self.s_std_ema.device, dtype=torch.float32).reshape(()).clamp_min(0.25)
        if bool(torch.isfinite(m) and torch.isfinite(s)):
            self.s_ema.mul_(decay).add_(m * (1.0 - decay))
            self.s_std_ema.mul_(decay).add_(s * (1.0 - decay)).clamp_(0.25, 10.0)

    def _compute_reflex_surprise(
        self,
        h_prev: torch.Tensor,    # [..., d_b]
        x_bytes: torch.Tensor,   # [...] uint8 or int64
        has_prev: torch.Tensor,  # [...] bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Strictly causal Shannon surprise `s_t = -log p_fast(x_t | x_{<t})` (nats) + detached z-score."""
        if not self.uses_reflex:
            z = torch.zeros(x_bytes.shape, device=h_prev.device, dtype=torch.float32)
            return z, z
        assert self.w_fast_pred is not None and self.embed is not None
        with fp32_island(h_prev.device):
            pred_h = F.linear(h_prev.float(), self.w_fast_pred.weight.float())
            # Detach shared 256-byte vocab weights so main LocalByteDecoder solely shapes vocab geometry!
            logits = F.linear(pred_h, self.embed.weight.detach().float())  # [..., 256]
            s_raw = F.cross_entropy(
                logits.reshape(-1, self.cfg.vocab_size),
                x_bytes.to(torch.long).reshape(-1),
                reduction="none",
            ).view(x_bytes.shape)
            s_raw = torch.where(has_prev, s_raw, torch.zeros_like(s_raw))
            # Strictly detach standardized surprise so boundary/memory/MoE gates NEVER sabotage fast prediction!
            s_rel = ((s_raw.detach() - self.s_ema.float()) / self.s_std_ema.float().clamp_min(0.25)).clamp(-4.0, 4.0)
            s_rel = torch.where(has_prev, s_rel, torch.zeros_like(s_rel))
            return s_raw, s_rel

    def _boundary_prob_from_pair(
        self,
        h_cur: torch.Tensor,     # [..., d_b]
        h_prev: torch.Tensor,    # [..., d_b]
        has_prev: torch.Tensor,  # [...] bool
        s_rel: torch.Tensor,     # [...] fp32 detached standardized surprise
    ) -> torch.Tensor:
        if self.mode == "fixed":
            return torch.zeros(has_prev.shape, device=h_cur.device, dtype=torch.float32)
        with fp32_island(h_cur.device):
            if self.mode == "surprise":
                prob = torch.sigmoid(2.0 * s_rel.float() + self.b_rate.float())
                return torch.where(has_prev, prob, torch.zeros_like(prob))
            assert self.w_q_b is not None and self.w_k_b is not None
            q = F.normalize(F.linear(h_cur.float(), self.w_q_b.weight.float()), dim=-1, eps=1e-6)
            k = F.normalize(F.linear(h_prev.float(), self.w_k_b.weight.float()), dim=-1, eps=1e-6)
            neg_cos = -(q * k).sum(dim=-1)
            if self.mode == "surprise_hybrid":
                prob = torch.sigmoid(2.0 * s_rel.float() + 2.5 * neg_cos + self.b_rate.float())
            else:
                prob = torch.sigmoid(4.0 * neg_cos + self.b_rate.float())
            return torch.where(has_prev, prob, torch.zeros_like(prob))

    def forward(
        self,
        h_enc: torch.Tensor,           # [P, T, d_b]
        x_bytes: torch.Tensor,         # [P, T] uint8
        doc_id_byte: torch.Tensor,     # [P, T] int32
        doc_start_byte: torch.Tensor,  # [P, T] bool
        doc_end_byte: torch.Tensor,    # [P, T] bool
        grid_segs: Optional[int] = None,
        forced_boundaries: Optional[torch.Tensor] = None,
    ) -> PatcherOutput:
        P, T, _ = h_enc.shape
        S = int(self.cfg.grid_segs if grid_segs is None else grid_segs)
        dev = h_enc.device

        byte_valid, eff_doc_start, eff_doc_end = compute_effective_doc_boundaries(
            doc_id_byte, doc_start_byte, doc_end_byte
        )
        h_prev = (
            torch.cat([torch.zeros_like(h_enc[:, :1]), h_enc[:, :-1]], dim=1)
            if T > 1
            else torch.zeros_like(h_enc)
        )
        has_prev = (~eff_doc_start) & byte_valid

        # 1. Causal Reflex Shannon Surprise (0 extra embedding params, 100% parallel)
        s_raw, s_rel = self._compute_reflex_surprise(h_prev, x_bytes, has_prev)
        with fp32_island(dev):
            if self.uses_reflex:
                m_f = has_prev.float()
                cnt_f = m_f.sum().clamp_min(1.0)
                loss_fast_ce = (s_raw * m_f).sum() / cnt_f
                surp_mean_b = (s_raw.detach() * m_f).sum() / cnt_f
                surp_var_b = (((s_raw.detach() - surp_mean_b) ** 2) * m_f).sum() / cnt_f
                surp_std_b = torch.sqrt(surp_var_b.clamp_min(1e-4))
            else:
                zero_s = torch.zeros((), device=dev, dtype=torch.float32)
                loss_fast_ce = zero_s
                surp_mean_b = zero_s
                surp_std_b = torch.ones((), device=dev, dtype=torch.float32)

        # 2. Boundary probabilities & UTF-8-safe parallel boundaries
        p_t = self._boundary_prob_from_pair(h_enc, h_prev, has_prev, s_rel) * byte_valid.float()  # [P, T] fp32

        if forced_boundaries is not None:
            boundaries = (forced_boundaries.bool() | eff_doc_end) & byte_valid
        else:
            utf8_inc = _causal_utf8_incomplete_parallel(x_bytes, eff_doc_start)
            t_idx = torch.arange(T, device=dev, dtype=torch.int32).unsqueeze(0).expand(P, T)
            doc_start_pos = last_true_pos(eff_doc_start).clamp_min(0)
            doc_pos = t_idx - doc_start_pos  # 0-indexed within each doc

            if self.mode == "fixed":
                raw_fire = (((doc_pos + 1) % self.fixed_stride) == 0) & (~utf8_inc) & byte_valid
            else:
                raw_fire = (p_t >= 0.5) & (~utf8_inc) & byte_valid

            # O(1) parallel exact max_patch_len fallback (100% causal, MPS/CUDA native, streaming bit-exact!)
            last_fire = last_true_pos(raw_fire)
            anchor = torch.maximum(last_fire, doc_start_pos - 1)
            steps_since_raw = t_idx - anchor
            force_cap = (
                (steps_since_raw >= self.max_patch_len)
                & ((steps_since_raw % self.max_patch_len) == 0)
                & (~utf8_inc)
                & byte_valid
            )
            boundaries = (raw_fire | force_cap | eff_doc_end) & byte_valid
            if self.mode == "fixed":
                p_t = boundaries.float()

        seg_map = build_static_segment_map(
            boundaries=boundaries,
            doc_id_byte=doc_id_byte,
            doc_start_byte=doc_start_byte,
            doc_end_byte=doc_end_byte,
            grid_segs=S,
            max_patch_len=self.max_patch_len,
        )

        # 3. Static S+1 surprise-weighted scatter pooling + end-byte anchor (+ H-Net STE for cosine modes)
        h_end = static_segment_scatter_at_mask(h_enc, seg_map.is_seg_end, seg_map.byte_to_seg, S)
        if self.uses_reflex and self.pool_surp_beta is not None:
            with fp32_island(dev):
                beta_w = F.softplus(self.pool_surp_beta.float())
                byte_w = (1.0 + beta_w * F.softplus(s_rel.float())) * byte_valid.float()
            h_mean = static_segment_weighted_mean(h_enc, byte_w, seg_map.byte_to_seg, seg_map.seg_lens, S)
        else:
            h_mean = static_segment_mean(h_enc, seg_map.byte_to_seg, seg_map.seg_lens, S)
        patch_raw = self.norm_patch(self.w_end(h_end) + self.w_mean(h_mean))
        if self.uses_cosine:
            p_end = static_segment_scatter_at_mask(p_t, seg_map.is_seg_end, seg_map.byte_to_seg, S)  # [P, S] fp32
            ste_scale = ((1.0 - p_end).detach() + p_end).unsqueeze(-1).to(h_enc.dtype)
            patch_raw = patch_raw * ste_scale
        patch_h = torch.where(seg_map.seg_valid.unsqueeze(-1), patch_raw, torch.zeros_like(patch_raw))

        # 4. Causal per-patch surprise summary [P, S] fp32 (0.5 * end_spike + 0.5 * mean_patch_surprise)
        if self.uses_reflex:
            s_end = static_segment_scatter_at_mask(s_rel, seg_map.is_seg_end, seg_map.byte_to_seg, S)
            s_mean = static_segment_mean(s_rel.unsqueeze(-1), seg_map.byte_to_seg, seg_map.seg_lens, S).squeeze(-1)
            patch_surp = torch.where(seg_map.seg_valid, 0.5 * s_end + 0.5 * s_mean, torch.zeros_like(s_end))
        else:
            patch_surp = torch.zeros((P, S), device=dev, dtype=torch.float32)

        # 5. Ratio load-balancing loss (active only for differentiable cosine modes; pure surprise uses b_rate)
        with fp32_island(dev):
            valid_f = (byte_valid & (~seg_map.byte_overflow)).float()
            denom = valid_f.sum().clamp_min(1.0)
            f_hard = (boundaries.float() * valid_f).sum() / denom
            if self.uses_cosine:
                g_soft = (p_t * valid_f).sum() / denom
                r = self.target_rate
                loss_ratio = 0.25 * (
                    ((1.0 - f_hard.detach()) * (1.0 - g_soft)) / max(1.0 - r, 1e-4)
                    + (f_hard.detach() * g_soft) / max(r, 1e-4)
                )
            else:
                loss_ratio = torch.zeros((), device=dev, dtype=torch.float32)

        return PatcherOutput(
            patch_h=patch_h,
            patch_surp=patch_surp,
            byte_surprise=s_raw.detach(),
            seg_map=seg_map,
            p_boundary=p_t,
            boundaries=boundaries,
            loss_ratio=loss_ratio,
            loss_fast_ce=loss_fast_ce,
            boundary_rate=f_hard,
            surp_mean_batch=surp_mean_b,
            surp_std_batch=surp_std_b,
        )

    @torch.no_grad()
    def step_streaming(
        self,
        h_enc_t: torch.Tensor,    # [B, d_b]
        byte_t: torch.Tensor,     # [B] int64
        doc_reset: torch.Tensor,  # [B] bool
        state: PatcherStreamState,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, PatcherStreamState]:
        """Single-byte streaming boundary check & patch finalizer (bit-exact with `forward`).

        Returns `(is_boundary [B] bool, finalized_patch_h [B, D], finalized_patch_surp [B] fp32,
                  byte_surp_raw [B] fp32, next_state)`.
        """
        B = h_enc_t.shape[0]
        rst = doc_reset.bool()

        has_prev = torch.where(rst, torch.zeros_like(state.has_prev), state.has_prev)
        prev_h = torch.where(rst.unsqueeze(-1), torch.zeros_like(state.prev_h_enc), state.prev_h_enc)
        prev2 = torch.where(rst.unsqueeze(-1), torch.full_like(state.prev2_bytes, -1), state.prev2_bytes)
        doc_pos = torch.where(rst, torch.zeros_like(state.doc_pos), state.doc_pos)
        steps_since = torch.where(rst, torch.zeros_like(state.steps_since_raw_fire), state.steps_since_raw_fire)
        p_sum = torch.where(rst.unsqueeze(-1), torch.zeros_like(state.patch_sum), state.patch_sum)
        p_w_sum = torch.where(rst, torch.zeros_like(state.patch_w_sum), state.patch_w_sum)
        p_surp_sum = torch.where(rst, torch.zeros_like(state.patch_surp_sum), state.patch_surp_sum)
        p_cnt = torch.where(rst, torch.zeros_like(state.patch_count), state.patch_count)

        s_raw, s_rel = self._compute_reflex_surprise(prev_h, byte_t, has_prev)
        b0 = byte_t.to(torch.int32)
        utf8_inc = _causal_utf8_incomplete_step(b0, prev2)

        if self.mode == "fixed":
            raw_fire = (((doc_pos + 1) % self.fixed_stride) == 0) & (~utf8_inc)
        else:
            p_t = self._boundary_prob_from_pair(h_enc_t, prev_h, has_prev, s_rel)  # [B]
            raw_fire = (p_t >= 0.5) & (~utf8_inc)

        steps_now = torch.where(raw_fire, torch.zeros_like(steps_since), steps_since + 1)
        force_cap = (steps_now >= self.max_patch_len) & ((steps_now % self.max_patch_len) == 0) & (~utf8_inc)
        is_boundary = raw_fire | force_cap

        if self.uses_reflex and self.pool_surp_beta is not None:
            beta_w = F.softplus(self.pool_surp_beta.float())
            byte_w = 1.0 + beta_w * F.softplus(s_rel.float())
        else:
            byte_w = torch.ones((B,), device=h_enc_t.device, dtype=torch.float32)

        p_sum_new = p_sum + h_enc_t.float() * byte_w.unsqueeze(-1)
        p_w_sum_new = p_w_sum + byte_w
        p_surp_new = p_surp_sum + s_rel.float()
        p_cnt_new = p_cnt + 1
        h_mean = (p_sum_new / p_w_sum_new.clamp_min(1e-6).unsqueeze(-1)).to(h_enc_t.dtype)
        patch_h = self.norm_patch(self.w_end(h_enc_t) + self.w_mean(h_mean))
        if self.uses_reflex:
            s_mean = p_surp_new / p_cnt_new.float().clamp_min(1.0)
            patch_surp = 0.5 * s_rel.float() + 0.5 * s_mean
        else:
            patch_surp = torch.zeros((B,), device=h_enc_t.device, dtype=torch.float32)

        # Reset patch accumulators on boundary for next byte
        next_p_sum = torch.where(is_boundary.unsqueeze(-1), torch.zeros_like(p_sum_new), p_sum_new)
        next_p_w_sum = torch.where(is_boundary, torch.zeros_like(p_w_sum_new), p_w_sum_new)
        next_p_surp_sum = torch.where(is_boundary, torch.zeros_like(p_surp_new), p_surp_new)
        next_p_cnt = torch.where(is_boundary, torch.zeros_like(p_cnt_new), p_cnt_new)
        next_prev2 = torch.stack([b0, prev2[:, 0]], dim=-1)

        next_state = PatcherStreamState(
            prev_h_enc=h_enc_t,
            has_prev=torch.ones((B,), device=h_enc_t.device, dtype=torch.bool),
            patch_sum=next_p_sum,
            patch_w_sum=next_p_w_sum,
            patch_surp_sum=next_p_surp_sum,
            patch_count=next_p_cnt,
            doc_pos=doc_pos + 1,
            steps_since_raw_fire=steps_now,
            prev2_bytes=next_prev2,
            intra_pos=torch.where(is_boundary, torch.zeros_like(state.intra_pos), (state.intra_pos + 1).clamp_max(self.max_patch_len)),
            cur_z_hat=state.cur_z_hat,
        )
        return is_boundary, patch_h, patch_surp, s_raw, next_state


class LocalByteDecoder(nn.Module):
    """Lightweight causal sliding-window (`W_byte=32`) byte decoder (weight-tied with input embed).

    Predicts `x[t]` strictly from:
      - `u_prev[t] = embed(x[t-1])` (BOS=0 on doc_start)
      - `W_down(z_hat[byte_to_seg[t]])` (strictly causal context from completed patches `< byte_to_seg[t]`)
      - `intra_pos_embed(intra_seg_pos[t])` (0-indexed offset inside current patch)
    Zero inverse RoPE, zero pushdown stack, zero motor charge depletion gate!
    """

    def __init__(self, cfg: DCPAV6Config, shared_embed: nn.Embedding) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = shared_embed
        self.embed_scale = math.sqrt(float(cfg.d_byte))
        self.w_down = nn.Linear(cfg.d_model, cfg.d_byte, bias=False)
        self.intra_pos_embed = nn.Embedding(cfg.max_patch_len + 2, cfg.d_byte)
        self.layers = nn.ModuleList(
            [
                LocalTransformerBlock(
                    d_model=cfg.d_byte,
                    n_heads=cfg.n_byte_heads,
                    window_size=cfg.byte_window,
                    ffn_hidden=cfg.byte_ffn_hidden,
                    rope_theta=cfg.rope_theta,
                    eps=cfg.eps,
                )
                for _ in range(cfg.n_dec_layers)
            ]
        )
        self.norm_out = RMSNorm(cfg.d_byte, eps=cfg.eps)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.w_down.weight, gain=0.5)
        nn.init.normal_(self.intra_pos_embed.weight, std=0.02)

    def init_states(
        self, batch_size: int, device: Optional[torch.device] = None, dtype: Optional[torch.dtype] = None
    ) -> list[SlidingWindowState]:
        return [layer.init_state(batch_size, device=device, dtype=dtype) for layer in self.layers]

    def forward(
        self,
        x_bytes: torch.Tensor,       # [P, T] uint8
        z_hat: torch.Tensor,         # [P, S, D] strictly causal backbone outputs
        seg_map: StaticSegmentMap,
        doc_id_byte: torch.Tensor,   # [P, T] int32
        doc_start_byte: torch.Tensor,
        doc_end_byte: torch.Tensor,
        loss_weight: torch.Tensor,   # [P, T] float32
    ) -> tuple[torch.Tensor, torch.Tensor]:
        P, T = x_bytes.shape
        dev = x_bytes.device
        byte_valid, eff_doc_start, _ = compute_effective_doc_boundaries(doc_id_byte, doc_start_byte, doc_end_byte)

        # Previous byte y_{t-1} (BOS=0 on lane start, doc_start, and pad)
        bos = torch.zeros((P, 1), device=dev, dtype=torch.long)
        prev_bytes = torch.cat([bos, x_bytes[:, :-1].to(torch.long)], dim=1) if T > 1 else bos[:, :T]
        prev_bytes = torch.where(eff_doc_start | (~byte_valid), torch.zeros_like(prev_bytes), prev_bytes)

        u_prev = self.embed(prev_bytes) * self.embed_scale               # [P, T, d_byte]
        cond_seg = self.w_down(z_hat)                                    # [P, S, d_byte]
        cond_bt = gather_seg_to_byte(cond_seg, seg_map.byte_to_seg)      # [P, T, d_byte]
        pos_bt = self.intra_pos_embed(seg_map.intra_seg_pos.to(torch.long))

        h = u_prev + cond_bt + pos_bt
        for layer in self.layers:
            h = layer(h, doc_id_byte, byte_valid)
        h = self.norm_out(h)

        # Weight-tied output logits in fp32
        with fp32_island(dev):
            logits = F.linear(h.float(), self.embed.weight.float())  # [P, T, 256]
            per_byte_ce = F.cross_entropy(
                logits.reshape(P * T, self.cfg.vocab_size),
                x_bytes.to(torch.long).reshape(P * T),
                reduction="none",
            ).view(P, T)
            valid_non_ovf = byte_valid & (~seg_map.byte_overflow)
            eff_w = loss_weight.float() * valid_non_ovf.float()
            loss_lang = (per_byte_ce * eff_w).sum() / eff_w.sum().clamp_min(1.0)

        return logits, loss_lang

    @torch.no_grad()
    def step_streaming(
        self,
        prev_byte: torch.Tensor,    # [B] int64
        z_hat_cur: torch.Tensor,    # [B, D]
        intra_pos: torch.Tensor,    # [B] int32
        doc_reset: torch.Tensor,    # [B] bool
        states: list[SlidingWindowState],
    ) -> tuple[torch.Tensor, list[SlidingWindowState]]:
        u_prev = self.embed(prev_byte.to(torch.long)) * self.embed_scale
        cond = self.w_down(z_hat_cur)
        pos_e = self.intra_pos_embed(intra_pos.to(torch.long).clamp(0, self.cfg.max_patch_len))
        h = u_prev + cond + pos_e

        next_states: list[SlidingWindowState] = []
        for layer, st in zip(self.layers, states):
            h, nst = layer.step_streaming(h, doc_reset, st)
            next_states.append(nst)
        h = self.norm_out(h)
        with fp32_island(h.device):
            logits = F.linear(h.float(), self.embed.weight.float())  # [B, 256] fp32
        return logits, next_states


__all__ = ["PatcherOutput", "LocalByteEncoder", "DynamicBytePatcher", "LocalByteDecoder"]
