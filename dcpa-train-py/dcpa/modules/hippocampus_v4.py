"""DCPA v4.0 Decoupled Dual-Pathway Parallel Hippocampus (`HippocampusV4DualParallel`).

Eliminates the v3.3 step-by-step `HIPR <-> Carrier G2` serial sandwich and sparse `d_h=4096`
gather/scatter bottleneck with two strictly O(1)-state, Tensor-Core-friendly parallel pathways:

  1. Pathway A (`ChunkGatedDeltaNet`):
     - Causal doc-isolated short depthwise conv (`K_conv=4`) for multi-morpheme phrase keys.
     - Multi-head dense fast associative weights `M [P, H, d_k, d_v]` (`8x64x64 = 128 KB` fp32).
     - Surprise-driven write gate `beta_t` from `(x3, mean_info, RMS sem_norm)` — zero dependency
       on Carrier G2 slot eviction; immediately fires on novel words and mid-chat user corrections.
     - Exact doc-isolated chunk-parallel WY / UT-transform solver (`C=32`, batched `32x32`
       `solve_triangular` + pure Tensor Core GEMMs), mathematically bit-equivalent (`< 1e-5` fp32)
       to single-step streaming Gated Delta Rule:
           M_t = gamma_t M_{t-1} + beta_t k_t (v_t - gamma_t M_{t-1}^T k_t)^T.

  2. Pathway B (`EpisodicSlotBank`):
     - Fixed `N_slots` (64/128) Modern Hopfield episodic slot bank (`~65 KB` fp32 for 64 slots)
       for lossless exact symbol / password / rare-entity recall and in-place overwrite correction.
     - 100% parallel Cross-Attention read per chunk (`Q @ K^T` + learnable attention sink).
     - Chunk-boundary Top-m (`m=4`) surprise write with cosine-similarity conflict detection:
       matching keys (`sim >= overwrite_sim`) overwrite the existing slot in-place; novel keys
       replace the lowest-importance / empty slot.

Global DCPA hot-path red lines strictly enforced:
  - ZERO `torch.nonzero`, ZERO `repeat_interleave`, ZERO `.item()` / `.cpu()` / `.tolist()`.
  - Strictly causal (`< s`), strictly document-isolated (`seg_doc_id` / `seg_reset`), and
    bit-equivalent (`< 1e-4` fp32) between chunk-parallel training and O(1) streaming inference.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from dcpa.interfaces import DCPAFlatConfig, HippocampusV4State
from dcpa.ops.fp32 import fp32_island
from dcpa.ops.rmsnorm import RMSNorm

EMPTY_DOC_SENTINEL: int = -999999


def _safe_l2_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Smooth zero-safe L2 normalization (`x * rsqrt(sum(x^2) + eps)`): zero-free bwd, bounded grad at 0."""
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).sum(dim=-1, keepdim=True) + float(eps))


@dataclass(frozen=True)
class HippocampusV4Cache:
    """Reusable chunk-level fast-weight snapshots for zero-recompute expression readout."""

    # Pathway A (Gated DeltaNet) chunk caches
    k_chunks: torch.Tensor          # [P, N_c, H, C, d_k] float32
    u_chunks: torch.Tensor          # [P, N_c, H, C, d_v] float32 (solved delta writes)
    g_cum_chunks: torch.Tensor      # [P, N_c, H, C]      float32
    m_base_chunks: torch.Tensor     # [P, N_c, H, d_k, d_v] float32
    base_alive_prev: torch.Tensor   # [P, N_c, C]         bool
    read_pair_mask: torch.Tensor    # [P, N_c, C, C]      bool
    # Pathway B (Episodic Slot Bank) chunk-start snapshots (optional)
    slot_keys_chunks: Optional[torch.Tensor]   # [P, N_c, N_slots, d_slot_k] float32
    slot_vals_chunks: Optional[torch.Tensor]   # [P, N_c, N_slots, d_slot_v] float32
    slot_valid_chunks: Optional[torch.Tensor]  # [P, N_c, N_slots] bool
    slot_doc_id_chunks: Optional[torch.Tensor] # [P, N_c, N_slots] int32
    doc_id_chunks: torch.Tensor                # [P, N_c, C] int32


@dataclass(frozen=True)
class HippocampusV4Out:
    """Output of decoupled `HippocampusV4DualParallel` comprehension + cached expression state."""

    c_hip_prior: torch.Tensor       # [P, S, D]   causal comprehension augmentation before L4-L6
    final_state: HippocampusV4State # Strictly O(1) end-of-sequence state (~199 KB fp32)
    cache: HippocampusV4Cache       # Cached chunk states for fast expression readout after L7-L8
    mean_beta: torch.Tensor         # scalar float32 average DeltaNet write strength
    mean_salience: torch.Tensor     # scalar float32 average Episodic Bank salience
    overwrite_rate: torch.Tensor    # scalar float32 fraction of episodic writes that updated existing slots
    aux_loss: torch.Tensor          # scalar float32 key-orthogonality / homeostasis regularizer


@dataclass(frozen=True)
class HippocampusV4StreamReadOut:
    """Causal pre-absorption streaming readout for segment `s`."""

    c_hip_prior: torch.Tensor  # [P, D]   comprehension augmentation for L4-L6
    delta_out: torch.Tensor    # [P, H*d_v]
    slot_out: torch.Tensor     # [P, d_slot_v]


class HippocampusV4DualParallel(nn.Module):
    """Decoupled Dual-Pathway Parallel Hippocampus: Multi-Head Gated DeltaNet + Episodic Slot Bank."""

    def __init__(self, cfg: DCPAFlatConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.D = int(cfg.d_concept)
        self.d_s = int(cfg.d_s)
        self.H = int(cfg.hip_v4_heads)
        self.d_k = int(cfg.hip_v4_dk)
        self.d_v = int(cfg.hip_v4_dv)
        self.chunk_size = int(cfg.hip_v4_chunk_size)
        self.k_conv = max(1, int(cfg.hip_v4_conv_kernel))

        self.enable_slot_bank = bool(cfg.hip_v4_enable_slot_bank)
        self.n_slots = int(cfg.hip_v4_num_slots)
        self.d_slot_k = int(cfg.hip_v4_slot_dk)
        self.d_slot_v = int(cfg.hip_v4_slot_dv)
        self.writes_per_chunk = int(cfg.hip_v4_writes_per_chunk)
        self.overwrite_sim = float(cfg.hip_v4_overwrite_sim)
        self.slot_decay = float(cfg.hip_v4_slot_decay)

        # ---- Shared input normalization & causal doc-isolated short depthwise conv ----
        self.norm_x = RMSNorm(self.D, eps=cfg.eps)
        self.norm_seed = RMSNorm(self.D, eps=cfg.eps)
        self.norm_z = RMSNorm(self.D, eps=cfg.eps)
        # Depthwise causal kernel [D, k_conv], initialized to exact identity on lag 0
        conv_init = torch.zeros((self.D, self.k_conv), dtype=torch.float32)
        conv_init[:, 0] = 1.0
        self.conv_w = nn.Parameter(conv_init)

        # ---- Pathway A: Multi-Head Chunk-Parallel Gated DeltaNet ----
        hd_k = self.H * self.d_k
        hd_v = self.H * self.d_v
        self.w_k = nn.Linear(self.D, hd_k, bias=False)
        self.w_v = nn.Linear(self.D + self.d_s, hd_v, bias=False)
        self.w_q_sem = nn.Linear(self.D, hd_k, bias=False)
        self.w_q_lex = nn.Linear(self.D, hd_k, bias=False)

        # Data-dependent + surprise-driven write strength beta_t and decay gamma_t
        self.w_beta = nn.Linear(self.D, self.H, bias=True)
        self.w_gamma = nn.Linear(self.D, self.H, bias=True)
        # Initialize slow forgetting (gamma ~ 0.992 -> softplus(b) ~ 0.008 -> b ~ -4.8)
        nn.init.zeros_(self.w_gamma.weight)
        nn.init.constant_(self.w_gamma.bias, -4.8)
        # Initialize moderate responsive write bias (beta ~ 0.25 at baseline, spikes to ~0.9 on high surprise)
        nn.init.normal_(self.w_beta.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.w_beta.bias, -1.0)

        # Surprise-modulation scalars (using fixed RMS sem_norm ~ 0.6..1.0 and mean_info ~ 1.5..4.0)
        self.alpha_info = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.theta_info = nn.Parameter(torch.tensor(2.2, dtype=torch.float32))
        self.alpha_norm = nn.Parameter(torch.tensor(0.8, dtype=torch.float32))
        self.theta_norm = nn.Parameter(torch.tensor(0.85, dtype=torch.float32))

        self.norm_delta_out = RMSNorm(hd_v, eps=cfg.eps)
        self.w_out_delta_c = nn.Linear(hd_v, self.D, bias=False)
        self.w_out_delta_l = nn.Linear(hd_v, self.d_s, bias=False)

        # ---- Pathway B: Fixed-Slot Differentiable Episodic Bank ----
        if self.enable_slot_bank:
            self.w_slot_k = nn.Linear(self.D, self.d_slot_k, bias=False)
            self.w_slot_v = nn.Linear(self.D + self.d_s, self.d_slot_v, bias=False)
            self.w_slot_q_sem = nn.Linear(self.D, self.d_slot_k, bias=False)
            self.w_slot_q_lex = nn.Linear(self.D, self.d_slot_k, bias=False)
            self.w_slot_sal = nn.Linear(self.D, 1, bias=True)
            nn.init.normal_(self.w_slot_sal.weight, mean=0.0, std=0.02)
            nn.init.constant_(self.w_slot_sal.bias, -0.5)

            self.alpha_ep_info = nn.Parameter(torch.tensor(1.2, dtype=torch.float32))
            self.theta_ep_info = nn.Parameter(torch.tensor(2.4, dtype=torch.float32))
            self.log_temp_ep = nn.Parameter(torch.tensor(math.log(12.0), dtype=torch.float32))
            self.b_sink_ep_sem = nn.Parameter(torch.tensor(6.0, dtype=torch.float32))
            self.b_sink_ep_lex = nn.Parameter(torch.tensor(6.0, dtype=torch.float32))

            self.norm_slot_out = RMSNorm(self.d_slot_v, eps=cfg.eps)
            self.w_out_slot_c = nn.Linear(self.d_slot_v, self.D, bias=False)
            self.w_out_slot_l = nn.Linear(self.d_slot_v, self.d_s, bias=False)

        # Learnable output gates (small initial residual so Stage 4 transition is smooth & stable)
        self.gate_c_delta = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        self.gate_c_slot = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        self.gate_l_delta = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        self.gate_l_slot = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

        # Precompute fixed intra-chunk triangular masks (registered as non-persistent buffers)
        c = self.chunk_size
        self.register_buffer("_eye_c", torch.eye(c, dtype=torch.float32), persistent=False)
        self.register_buffer(
            "_strict_lower_c",
            torch.tril(torch.ones((c, c), dtype=torch.bool), diagonal=-1),
            persistent=False,
        )

    def scalar_gate_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = [
            self.alpha_info,
            self.theta_info,
            self.alpha_norm,
            self.theta_norm,
            self.gate_c_delta,
            self.gate_c_slot,
            self.gate_l_delta,
            self.gate_l_slot,
        ]
        if self.enable_slot_bank:
            params.extend(
                [
                    self.alpha_ep_info,
                    self.theta_ep_info,
                    self.log_temp_ep,
                    self.b_sink_ep_sem,
                    self.b_sink_ep_lex,
                ]
            )
        return params

    def init_state(
        self,
        P: int,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> HippocampusV4State:
        """Allocate strictly O(1) fp32 Dual-Pathway Hippocampus state (~199 KB/lane for 48M v4)."""
        _ = dtype  # Fast weights & slot keys/values are strictly fp32 for long-horizon stability
        dev = self.conv_w.device if device is None else device
        n_s = self.n_slots if self.enable_slot_bank else 1
        return HippocampusV4State(
            delta_m=torch.zeros((P, self.H, self.d_k, self.d_v), device=dev, dtype=torch.float32),
            conv_buf=torch.zeros((P, max(self.k_conv - 1, 1), self.D), device=dev, dtype=torch.float32),
            base_doc_id=torch.full((P,), EMPTY_DOC_SENTINEL, device=dev, dtype=torch.int32),
            slot_keys=torch.zeros((P, n_s, self.d_slot_k), device=dev, dtype=torch.float32),
            slot_vals=torch.zeros((P, n_s, self.d_slot_v), device=dev, dtype=torch.float32),
            slot_imp=torch.zeros((P, n_s), device=dev, dtype=torch.float32),
            slot_valid=torch.zeros((P, n_s), device=dev, dtype=torch.bool),
            slot_doc_id=torch.full((P, n_s), EMPTY_DOC_SENTINEL, device=dev, dtype=torch.int32),
        )

    # ------------------------------------------------------------------
    # Causal Doc-Isolated Short Depthwise Convolution
    # ------------------------------------------------------------------

    def _causal_doc_conv_seq(
        self,
        x_norm: torch.Tensor,      # [P, S, D]
        seg_doc_id: torch.Tensor,  # [P, S] int32
        seg_valid: torch.Tensor,   # [P, S] bool
        conv_buf: Optional[torch.Tensor] = None,  # [P, K-1, D] optional incoming state
        base_doc_id: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Strictly causal, document-isolated depthwise short conv across `[P, S, D]`."""
        P, S, D = x_norm.shape
        K = self.k_conv
        w = self.conv_w.to(device=x_norm.device, dtype=x_norm.dtype)  # [D, K]
        out = x_norm * w[:, 0].view(1, 1, D)
        for lag in range(1, K):
            if S > lag:
                shifted = torch.cat(
                    [
                        torch.zeros((P, lag, D), device=x_norm.device, dtype=x_norm.dtype),
                        x_norm[:, :-lag, :],
                    ],
                    dim=1,
                )
                doc_shifted = torch.cat(
                    [
                        torch.full((P, lag), EMPTY_DOC_SENTINEL, device=x_norm.device, dtype=torch.int32),
                        seg_doc_id[:, :-lag],
                    ],
                    dim=1,
                )
            else:
                shifted = torch.zeros_like(x_norm)
                doc_shifted = torch.full((P, S), EMPTY_DOC_SENTINEL, device=x_norm.device, dtype=torch.int32)

            if conv_buf is not None and base_doc_id is not None and lag <= conv_buf.shape[1]:
                # Fill leading positions `0..lag-1` from carried `conv_buf` when doc matches `base_doc_id`
                for pos in range(min(lag, S)):
                    buf_idx = lag - 1 - pos
                    if buf_idx < conv_buf.shape[1]:
                        match = seg_doc_id[:, pos] == base_doc_id
                        shifted[:, pos, :] = torch.where(
                            match.unsqueeze(-1), conv_buf[:, buf_idx, :].to(x_norm.dtype), shifted[:, pos, :]
                        )
                        doc_shifted[:, pos] = torch.where(match, base_doc_id, doc_shifted[:, pos])

            same_doc = (doc_shifted == seg_doc_id) & seg_valid
            out = out + torch.where(same_doc.unsqueeze(-1), shifted, torch.zeros_like(shifted)) * w[:, lag].view(1, 1, D)

        # Build next `conv_buf` [P, K-1, D] from the final valid segments of each lane
        buf_len = max(K - 1, 1)
        next_buf = torch.zeros((P, buf_len, D), device=x_norm.device, dtype=torch.float32)
        if K > 1 and S > 0:
            last_idx = (seg_valid.to(torch.int64).sum(dim=1) - 1).clamp(0, S - 1)  # [P]
            last_doc = seg_doc_id.gather(1, last_idx.unsqueeze(1)).squeeze(1)     # [P]
            has_any = seg_valid.any(dim=1)
            for b_i in range(K - 1):
                src_idx = (last_idx - b_i).clamp(0, S - 1)
                in_bounds = (last_idx - b_i) >= 0
                src_doc = seg_doc_id.gather(1, src_idx.unsqueeze(1)).squeeze(1)
                src_val = x_norm.float().gather(1, src_idx.view(P, 1, 1).expand(P, 1, D)).squeeze(1)
                ok = has_any & in_bounds & (src_doc == last_doc)
                next_buf[:, b_i, :] = torch.where(ok.unsqueeze(-1), src_val, torch.zeros_like(src_val))
        return out, next_buf

    # ------------------------------------------------------------------
    # Pathway A: Exact Chunk-Parallel WY Gated DeltaNet Solver
    # ------------------------------------------------------------------

    def _delta_chunk_step(
        self,
        k_c: torch.Tensor,         # [P, H, C, d_k] float32 (unit norm)
        v_c: torch.Tensor,         # [P, H, C, d_v] float32
        q_c: torch.Tensor,         # [P, H, C, d_k] float32 (unit norm)
        beta_c: torch.Tensor,      # [P, H, C]      float32 (0 on invalid)
        log_gamma_c: torch.Tensor, # [P, H, C]      float32 <= 0 (0 on invalid)
        reset_c: torch.Tensor,     # [P, C]         bool (already & valid_c)
        valid_c: torch.Tensor,     # [P, C]         bool
        doc_id_c: torch.Tensor,    # [P, C]         int32
        m_base: torch.Tensor,      # [P, H, d_k, d_v] float32
        base_doc_id: torch.Tensor, # [P]            int32
    ) -> tuple[
        torch.Tensor,  # o_c [P, H, C, d_v]
        torch.Tensor,  # m_next [P, H, d_k, d_v]
        torch.Tensor,  # next_base_doc_id [P]
        torch.Tensor,  # u_c [P, H, C, d_v]
        torch.Tensor,  # g_cum [P, H, C]
        torch.Tensor,  # base_alive_prev [P, C]
        torch.Tensor,  # read_pair_mask [P, C, C]
    ]:
        """Exact doc-isolated chunk-parallel WY solve for one chunk of length `C` (zero loops)."""
        P, H, C, _ = k_c.shape
        device = k_c.device

        # Eye and strict-lower masks (handle dynamic C <= self.chunk_size gracefully)
        if C == self.chunk_size:
            eye_c = self._eye_c.to(device=device)
            strict_lower = self._strict_lower_c.to(device=device)
        else:
            eye_c = torch.eye(C, device=device, dtype=torch.float32)
            strict_lower = torch.tril(torch.ones((C, C), device=device, dtype=torch.bool), diagonal=-1)

        # Document instance group within chunk: increments on every valid doc start (`reset_c`)
        doc_grp = reset_c.to(torch.int32).cumsum(dim=1)  # [P, C]
        base_alive = (doc_grp == 0) & (doc_id_c == base_doc_id.unsqueeze(1)) & valid_c  # [P, C]

        # Cumulative log-decay inside chunk (invalid tail has log_gamma_c = 0 so values stay frozen)
        g_cum = log_gamma_c.cumsum(dim=-1)  # [P, H, C]

        # Pairwise intra-chunk masks
        same_doc = doc_grp.unsqueeze(2) == doc_grp.unsqueeze(1)  # [P, C, C]
        # Write dependence (i > j in same doc_grp)
        write_pair_mask = same_doc & strict_lower.unsqueeze(0)   # [P, C, C]

        log_diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)     # [P, H, C, C]
        safe_log_w = torch.where(
            write_pair_mask.unsqueeze(1), log_diff.clamp(-40.0, 0.0), torch.zeros_like(log_diff)
        )
        decay_write_ij = torch.exp(safe_log_w) * write_pair_mask.unsqueeze(1).to(torch.float32)

        # Unit-lower-triangular WY matrix: T = I + diag(beta) * (decay_write_ij * (K @ K^T))
        kk = torch.matmul(k_c, k_c.transpose(-1, -2))  # [P, H, C, C]
        t_mat = eye_c.view(1, 1, C, C) + beta_c.unsqueeze(-1) * decay_write_ij * kk

        # Base contribution to RHS at step i: gamma_{0..i} * (k_i^T M_base)
        safe_g_base = torch.where(
            base_alive.unsqueeze(1), g_cum.clamp(-40.0, 0.0), torch.zeros_like(g_cum)
        )
        decay_base_i = torch.exp(safe_g_base) * base_alive.unsqueeze(1).to(torch.float32)  # [P, H, C]
        base_pred = torch.matmul(k_c, m_base) * decay_base_i.unsqueeze(-1)                 # [P, H, C, d_v]
        rhs = beta_c.unsqueeze(-1) * (v_c - base_pred)                                     # [P, H, C, d_v]

        # Batched C x C unit-lower-triangular solve -> exact per-step delta writes U [P, H, C, d_v]
        u_c = torch.linalg.solve_triangular(t_mat, rhs, upper=False, unitriangular=True)

        # Strictly causal read: o_i = M_{i-1}^T @ q_i
        read_pair_mask = same_doc & strict_lower.unsqueeze(0) & (~reset_c).unsqueeze(2)
        o_c = self._delta_chunk_read(
            q_c=q_c,
            k_c=k_c,
            u_c=u_c,
            g_cum=g_cum,
            m_base=m_base,
            base_alive_prev=base_alive,
            read_pair_mask=read_pair_mask,
        )

        # Fold chunk into next state M_next for the chunk's final active document
        any_valid = valid_c.any(dim=1)  # [P]
        final_grp = doc_grp[:, -1]      # [P] (invalid tail never increments doc_grp)
        last_valid_idx = (valid_c.to(torch.int64).sum(dim=1) - 1).clamp(0, C - 1)  # [P]
        last_valid_doc = doc_id_c.gather(1, last_valid_idx.unsqueeze(1)).squeeze(1)
        next_base_doc_id = torch.where(any_valid, last_valid_doc, base_doc_id)

        first_doc = doc_id_c[:, 0]
        base_survives = any_valid & (final_grp == 0) & (first_doc == base_doc_id)
        g_end = g_cum[:, :, -1]  # [P, H]
        safe_g_end = torch.where(
            base_survives.unsqueeze(1), g_end.clamp(-40.0, 0.0), torch.zeros_like(g_end)
        )
        decay_base_end = torch.exp(safe_g_end) * base_survives.unsqueeze(1).to(torch.float32)  # [P, H]

        keep_j = (doc_grp == final_grp.unsqueeze(1)) & valid_c  # [P, C]
        log_end_j = g_end.unsqueeze(-1) - g_cum                 # [P, H, C]
        safe_log_end_j = torch.where(
            keep_j.unsqueeze(1), log_end_j.clamp(-40.0, 0.0), torch.zeros_like(log_end_j)
        )
        decay_end_j = torch.exp(safe_log_end_j) * keep_j.unsqueeze(1).to(torch.float32)  # [P, H, C]

        k_decayed = k_c * decay_end_j.unsqueeze(-1)                                 # [P, H, C, d_k]
        m_folded = m_base * decay_base_end.view(P, H, 1, 1) + torch.matmul(k_decayed.transpose(-1, -2), u_c)
        m_next = torch.where(any_valid.view(P, 1, 1, 1), m_folded, m_base)

        return o_c, m_next, next_base_doc_id, u_c, g_cum, base_alive, read_pair_mask

    @staticmethod
    def _delta_chunk_read(
        q_c: torch.Tensor,             # [P, H, C, d_k] float32
        k_c: torch.Tensor,             # [P, H, C, d_k] float32
        u_c: torch.Tensor,             # [P, H, C, d_v] float32
        g_cum: torch.Tensor,           # [P, H, C]      float32
        m_base: torch.Tensor,          # [P, H, d_k, d_v] float32
        base_alive_prev: torch.Tensor, # [P, C]         bool
        read_pair_mask: torch.Tensor,  # [P, C, C]      bool
    ) -> torch.Tensor:
        """Exact strictly-causal read `o_i = M_{i-1}^T @ q_i` in 2 pure GEMMs."""
        P, H, C, _ = q_c.shape
        g_cum_prev = torch.cat(
            [torch.zeros((P, H, 1), device=q_c.device, dtype=torch.float32), g_cum[:, :, :-1]], dim=-1
        )
        safe_g_prev = torch.where(
            base_alive_prev.unsqueeze(1), g_cum_prev.clamp(-40.0, 0.0), torch.zeros_like(g_cum_prev)
        )
        decay_base_prev = torch.exp(safe_g_prev) * base_alive_prev.unsqueeze(1).to(torch.float32)  # [P, H, C]
        o_inter = torch.matmul(q_c, m_base) * decay_base_prev.unsqueeze(-1)                        # [P, H, C, d_v]

        log_read_diff = g_cum_prev.unsqueeze(-1) - g_cum.unsqueeze(-2)                             # [P, H, C, C]
        safe_log_r = torch.where(
            read_pair_mask.unsqueeze(1), log_read_diff.clamp(-40.0, 0.0), torch.zeros_like(log_read_diff)
        )
        decay_read_ij = torch.exp(safe_log_r) * read_pair_mask.unsqueeze(1).to(torch.float32)
        qk_eff = torch.matmul(q_c, k_c.transpose(-1, -2)) * decay_read_ij                          # [P, H, C, C]
        o_intra = torch.matmul(qk_eff, u_c)                                                        # [P, H, C, d_v]
        return o_inter + o_intra

    # ------------------------------------------------------------------
    # Pathway B: Fixed-Slot Differentiable Episodic Bank (Read + Write)
    # ------------------------------------------------------------------

    def _slot_bank_read(
        self,
        q_ep: torch.Tensor,        # [P, C, d_slot_k] float32 (unit norm)
        doc_id_c: torch.Tensor,    # [P, C] int32
        slot_keys: torch.Tensor,   # [P, N_slots, d_slot_k] float32
        slot_vals: torch.Tensor,   # [P, N_slots, d_slot_v] float32
        slot_valid: torch.Tensor,  # [P, N_slots] bool
        slot_doc_id: torch.Tensor, # [P, N_slots] int32
        b_sink: torch.Tensor,      # scalar float32
    ) -> torch.Tensor:
        """Parallel Cross-Attention over the fixed episodic slot bank with zero-pollution sink."""
        P, C, _ = q_ep.shape
        temp = torch.exp(self.log_temp_ep.float().clamp(-2.0, 4.0))
        sims = torch.matmul(q_ep, slot_keys.transpose(-1, -2))  # [P, C, N_slots]
        mask = slot_valid.unsqueeze(1) & (slot_doc_id.unsqueeze(1) == doc_id_c.unsqueeze(2))
        logits = torch.where(mask, temp * sims, torch.full_like(sims, -1.0e4))
        sink = b_sink.float().view(1, 1, 1).expand(P, C, 1)
        probs = F.softmax(torch.cat([logits, sink], dim=-1), dim=-1)[..., :-1]  # [P, C, N_slots]
        return torch.matmul(probs, slot_vals)                                   # [P, C, d_slot_v]

    def _slot_bank_chunk_write(
        self,
        cand_keys_c: torch.Tensor,  # [P, C, d_slot_k] float32 (unit norm)
        cand_vals_c: torch.Tensor,  # [P, C, d_slot_v] float32
        sal_c: torch.Tensor,        # [P, C] float32 in (0, 1)
        valid_c: torch.Tensor,      # [P, C] bool
        doc_id_c: torch.Tensor,     # [P, C] int32
        slot_keys: torch.Tensor,    # [P, N_slots, d_slot_k]
        slot_vals: torch.Tensor,    # [P, N_slots, d_slot_v]
        slot_imp: torch.Tensor,     # [P, N_slots]
        slot_valid: torch.Tensor,   # [P, N_slots]
        slot_doc_id: torch.Tensor,  # [P, N_slots]
        next_base_doc_id: torch.Tensor,  # [P] int32 (final valid doc of chunk)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Chunk-boundary Top-m surprise write with cosine-similarity in-place overwrite correction."""
        P, C, _ = cand_keys_c.shape
        N_s = self.n_slots
        m = min(self.writes_per_chunk, C)
        device = cand_keys_c.device

        any_valid = valid_c.any(dim=1)  # [P]
        # Decay importance & invalidate slots belonging to obsolete documents
        same_as_final = slot_valid & (slot_doc_id == next_base_doc_id.unsqueeze(1))
        cur_valid = torch.where(any_valid.unsqueeze(1), same_as_final, slot_valid)
        cur_imp = torch.where(
            any_valid.unsqueeze(1),
            torch.where(same_as_final, slot_imp * float(self.slot_decay), torch.zeros_like(slot_imp)),
            slot_imp,
        )
        cur_keys = slot_keys
        cur_vals = slot_vals
        cur_doc = slot_doc_id

        # Eligible segments in chunk: belong to chunk's final active doc and valid
        elig = valid_c & (doc_id_c == next_base_doc_id.unsqueeze(1))
        score_for_topk = torch.where(elig, sal_c, torch.full_like(sal_c, -1.0))
        top_sal, top_idx = torch.topk(score_for_topk, k=m, dim=1)  # [P, m]
        # Sort top_idx ascending in time so later corrections in the SAME chunk overwrite earlier ones!
        order = torch.argsort(top_idx, dim=1)
        top_idx = top_idx.gather(1, order)
        top_sal = top_sal.gather(1, order)

        cand_k = cand_keys_c.gather(1, top_idx.unsqueeze(-1).expand(P, m, self.d_slot_k))
        cand_v = cand_vals_c.gather(1, top_idx.unsqueeze(-1).expand(P, m, self.d_slot_v))
        cand_ok = (top_sal > 0.0) & any_valid.unsqueeze(1)  # [P, m]

        ow_count = torch.zeros((), device=device, dtype=torch.float32)
        wr_count = torch.zeros((), device=device, dtype=torch.float32)

        for j in range(m):
            k_j = cand_k[:, j, :]    # [P, d_slot_k]
            v_j = cand_v[:, j, :]    # [P, d_slot_v]
            s_j = top_sal[:, j].clamp(0.0, 1.0)  # [P]
            ok_j = cand_ok[:, j]     # [P]

            # Detect matching existing slot in the same document for in-place overwrite correction
            sims = (cur_keys * k_j.unsqueeze(1)).sum(dim=-1)  # [P, N_s]
            sims_masked = torch.where(cur_valid, sims, torch.full_like(sims, -2.0))
            max_sim, match_idx = sims_masked.max(dim=1)       # [P]
            is_ow = (max_sim >= self.overwrite_sim) & ok_j

            # Otherwise evict empty slot (score=-1) or lowest-importance slot
            evict_score = torch.where(cur_valid, cur_imp, torch.full_like(cur_imp, -1.0))
            evict_idx = evict_score.argmin(dim=1)             # [P]
            tgt_idx = torch.where(is_ow, match_idx, evict_idx)

            w_oh = F.one_hot(tgt_idx, num_classes=N_s).to(torch.float32) * ok_j.to(torch.float32).unsqueeze(1)
            w_u = w_oh.unsqueeze(-1)  # [P, N_s, 1]

            # Functional update (zero in-place autograd version conflicts, differentiable through k_j, v_j, s_j)
            cur_keys = (1.0 - w_u) * cur_keys + w_u * k_j.unsqueeze(1)
            cur_vals = (1.0 - w_u) * cur_vals + w_u * (s_j.view(P, 1, 1) * v_j.unsqueeze(1))
            cur_imp = (1.0 - w_oh) * cur_imp + w_oh * s_j.unsqueeze(1)
            cur_valid = cur_valid | (w_oh > 0.5)
            cur_doc = torch.where(w_oh > 0.5, next_base_doc_id.unsqueeze(1).expand(P, N_s), cur_doc)

            ow_count = ow_count + is_ow.to(torch.float32).sum()
            wr_count = wr_count + ok_j.to(torch.float32).sum()

        ow_rate = ow_count / wr_count.clamp_min(1.0)
        return cur_keys, cur_vals, cur_imp, cur_valid, cur_doc, ow_rate

    # ------------------------------------------------------------------
    # Unified Projections & Parallel Forward (Step 5: Comprehension + Write)
    # ------------------------------------------------------------------

    def _compute_write_inputs(
        self,
        x3: torch.Tensor,          # [P, S, D]
        f_stem: torch.Tensor,      # [P, S, d_s]
        sem_norm: torch.Tensor,    # [P, S] float32 (RMS norm ~ 0.6..1.0)
        mean_info: torch.Tensor,   # [P, S] float32
        seg_doc_id: torch.Tensor,  # [P, S] int32
        seg_valid: torch.Tensor,   # [P, S] bool
        conv_buf: Optional[torch.Tensor] = None,
        base_doc_id: Optional[torch.Tensor] = None,
    ) -> tuple[
        torch.Tensor,  # k [P, S, H, d_k] fp32 unit-norm
        torch.Tensor,  # v [P, S, H, d_v] fp32
        torch.Tensor,  # beta [P, S, H] fp32
        torch.Tensor,  # log_gamma [P, S, H] fp32
        Optional[torch.Tensor],  # slot_k [P, S, d_slot_k] fp32 unit-norm
        Optional[torch.Tensor],  # slot_v [P, S, d_slot_v] fp32
        Optional[torch.Tensor],  # slot_sal [P, S] fp32
        torch.Tensor,            # next_conv_buf [P, K-1, D] fp32
    ]:
        P, S, _ = x3.shape
        x_n = self.norm_x(x3)
        x_conv, next_conv_buf = self._causal_doc_conv_seq(
            x_n, seg_doc_id, seg_valid, conv_buf=conv_buf, base_doc_id=base_doc_id
        )
        xv = torch.cat([x_n, f_stem.to(x_n.dtype)], dim=-1)

        k_raw = self.w_k(x_conv).view(P, S, self.H, self.d_k)
        v_raw = self.w_v(xv).view(P, S, self.H, self.d_v)
        beta_logits = self.w_beta(x_n)    # [P, S, H]
        gamma_logits = self.w_gamma(x_n)  # [P, S, H]

        with fp32_island(x3.device):
            k_f = _safe_l2_normalize(F.silu(k_raw.float()), eps=self.cfg.eps)
            v_f = v_raw.float()
            surprise = (
                self.alpha_info.float() * (mean_info.float() - self.theta_info.float())
                - self.alpha_norm.float() * (sem_norm.float() - self.theta_norm.float())
            ).unsqueeze(-1)
            valid_f = seg_valid.to(torch.float32).unsqueeze(-1)
            beta_f = torch.sigmoid(beta_logits.float() + surprise) * valid_f
            log_gamma_f = -F.softplus(gamma_logits.float()) * valid_f

        if self.enable_slot_bank:
            sk_raw = self.w_slot_k(x_conv)
            sv_raw = self.w_slot_v(xv)
            sal_raw = self.w_slot_sal(x_n).squeeze(-1)  # [P, S]
            with fp32_island(x3.device):
                slot_k = _safe_l2_normalize(F.silu(sk_raw.float()), eps=self.cfg.eps)
                slot_v = sv_raw.float()
                ep_surp = self.alpha_ep_info.float() * (mean_info.float() - self.theta_ep_info.float())
                slot_sal = torch.sigmoid(sal_raw.float() + ep_surp) * seg_valid.to(torch.float32)
        else:
            slot_k, slot_v, slot_sal = None, None, None

        return k_f, v_f, beta_f, log_gamma_f, slot_k, slot_v, slot_sal, next_conv_buf

    def forward_parallel(
        self,
        *,
        x3: torch.Tensor,          # [P, S, D]
        x_seed: torch.Tensor,      # [P, S, D] strictly causal prior seed (`bos if reset else x3[s-1]`)
        f_stem: torch.Tensor,      # [P, S, d_s]
        sem_norm: torch.Tensor,    # [P, S] float32
        mean_info: torch.Tensor,   # [P, S] float32
        seg_doc_id: torch.Tensor,  # [P, S] int32
        seg_reset: torch.Tensor,   # [P, S] bool
        seg_valid: torch.Tensor,   # [P, S] bool
        init_state: Optional[HippocampusV4State] = None,
        use_checkpoint: bool = False,
    ) -> HippocampusV4Out:
        """Decoupled chunk-parallel comprehension read + write across `[P, S]` (100% Tensor-Core)."""
        P, S, _ = x3.shape
        C = self.chunk_size
        if S % C != 0:
            raise ValueError(f"S={S} must be divisible by hip_v4_chunk_size={C}")
        N_c = S // C
        device = x3.device
        orig_dtype = x3.dtype

        st = self.init_state(P, device=device) if init_state is None else init_state

        # 1. Parallel projections across all P x S segments at once (BF16 Tensor Core!)
        k_f, v_f, beta_f, log_gamma_f, slot_k, slot_v, slot_sal, next_conv_buf = self._compute_write_inputs(
            x3=x3,
            f_stem=f_stem,
            sem_norm=sem_norm,
            mean_info=mean_info,
            seg_doc_id=seg_doc_id,
            seg_valid=seg_valid,
            conv_buf=st.conv_buf,
            base_doc_id=st.base_doc_id,
        )
        seed_n = self.norm_seed(x_seed)
        q_sem_raw = self.w_q_sem(seed_n).view(P, S, self.H, self.d_k)
        q_slot_sem_raw = self.w_slot_q_sem(seed_n) if self.enable_slot_bank else None

        with fp32_island(device):
            q_sem_f = _safe_l2_normalize(F.silu(q_sem_raw.float()), eps=self.cfg.eps)
            q_slot_sem_f = (
                _safe_l2_normalize(F.silu(q_slot_sem_raw.float()), eps=self.cfg.eps)
                if q_slot_sem_raw is not None
                else None
            )

            # Reshape into [P, N_c, ...] chunks
            k_ch = k_f.view(P, N_c, C, self.H, self.d_k).permute(0, 1, 3, 2, 4).contiguous()
            v_ch = v_f.view(P, N_c, C, self.H, self.d_v).permute(0, 1, 3, 2, 4).contiguous()
            q_ch = q_sem_f.view(P, N_c, C, self.H, self.d_k).permute(0, 1, 3, 2, 4).contiguous()
            b_ch = beta_f.view(P, N_c, C, self.H).permute(0, 1, 3, 2).contiguous()
            g_ch = log_gamma_f.view(P, N_c, C, self.H).permute(0, 1, 3, 2).contiguous()
            rst_ch = (seg_reset & seg_valid).view(P, N_c, C)
            val_ch = seg_valid.view(P, N_c, C)
            doc_ch = seg_doc_id.view(P, N_c, C)

            m_cur = st.delta_m.float()
            doc_cur = st.base_doc_id

            s_keys = st.slot_keys.float()
            s_vals = st.slot_vals.float()
            s_imp = st.slot_imp.float()
            s_val = st.slot_valid
            s_doc = st.slot_doc_id

            o_delta_list: list[torch.Tensor] = []
            u_list: list[torch.Tensor] = []
            gcum_list: list[torch.Tensor] = []
            mbase_list: list[torch.Tensor] = []
            balive_list: list[torch.Tensor] = []
            rpm_list: list[torch.Tensor] = []

            o_slot_list: list[torch.Tensor] = []
            sk_base_list: list[torch.Tensor] = []
            sv_base_list: list[torch.Tensor] = []
            sval_base_list: list[torch.Tensor] = []
            sdoc_base_list: list[torch.Tensor] = []
            ow_rates: list[torch.Tensor] = []

            # 2. Only N_c (= S // 32) chunk iterations! Inside each chunk: pure GEMMs + 32x32 solve_triangular
            for c_idx in range(N_c):
                mbase_list.append(m_cur)
                if use_checkpoint and self.training and torch.is_grad_enabled():
                    o_c, m_next, next_doc, u_c, g_cum, b_alive, r_pm = torch_checkpoint(
                        self._delta_chunk_step,
                        k_ch[:, c_idx],
                        v_ch[:, c_idx],
                        q_ch[:, c_idx],
                        b_ch[:, c_idx],
                        g_ch[:, c_idx],
                        rst_ch[:, c_idx],
                        val_ch[:, c_idx],
                        doc_ch[:, c_idx],
                        m_cur,
                        doc_cur,
                        use_reentrant=False,
                    )
                else:
                    o_c, m_next, next_doc, u_c, g_cum, b_alive, r_pm = self._delta_chunk_step(
                        k_ch[:, c_idx],
                        v_ch[:, c_idx],
                        q_ch[:, c_idx],
                        b_ch[:, c_idx],
                        g_ch[:, c_idx],
                        rst_ch[:, c_idx],
                        val_ch[:, c_idx],
                        doc_ch[:, c_idx],
                        m_cur,
                        doc_cur,
                    )
                o_delta_list.append(o_c)
                u_list.append(u_c)
                gcum_list.append(g_cum)
                balive_list.append(b_alive)
                rpm_list.append(r_pm)
                m_cur = m_next
                doc_cur = next_doc

                if self.enable_slot_bank and q_slot_sem_f is not None and slot_k is not None and slot_v is not None and slot_sal is not None:
                    sk_base_list.append(s_keys)
                    sv_base_list.append(s_vals)
                    sval_base_list.append(s_val)
                    sdoc_base_list.append(s_doc)

                    s0 = c_idx * C
                    s1 = s0 + C
                    o_ep_c = self._slot_bank_read(
                        q_ep=q_slot_sem_f[:, s0:s1],
                        doc_id_c=doc_ch[:, c_idx],
                        slot_keys=s_keys,
                        slot_vals=s_vals,
                        slot_valid=s_val,
                        slot_doc_id=s_doc,
                        b_sink=self.b_sink_ep_sem,
                    )
                    o_slot_list.append(o_ep_c)

                    s_keys, s_vals, s_imp, s_val, s_doc, ow_r = self._slot_bank_chunk_write(
                        cand_keys_c=slot_k[:, s0:s1],
                        cand_vals_c=slot_v[:, s0:s1],
                        sal_c=slot_sal[:, s0:s1],
                        valid_c=val_ch[:, c_idx],
                        doc_id_c=doc_ch[:, c_idx],
                        slot_keys=s_keys,
                        slot_vals=s_vals,
                        slot_imp=s_imp,
                        slot_valid=s_val,
                        slot_doc_id=s_doc,
                        next_base_doc_id=doc_cur,
                    )
                    ow_rates.append(ow_r)

            # Reassemble [P, S, ...]
            o_delta_seq = (
                torch.stack(o_delta_list, dim=1)       # [P, N_c, H, C, d_v]
                .permute(0, 1, 3, 2, 4)                # [P, N_c, C, H, d_v]
                .reshape(P, S, self.H * self.d_v)
            )
            o_slot_seq = torch.cat(o_slot_list, dim=1) if o_slot_list else None

            # Lightweight key-decorrelation regularizer (encourages sharp orthogonal slot/head keys)
            valid_denom = seg_valid.to(torch.float32).sum().clamp_min(1.0)
            mean_beta = (beta_f.mean(dim=-1) * seg_valid.to(torch.float32)).sum() / valid_denom
            mean_sal = (
                (slot_sal * seg_valid.to(torch.float32)).sum() / valid_denom
                if slot_sal is not None
                else torch.zeros((), device=device, dtype=torch.float32)
            )
            overwrite_rate = (
                torch.stack(ow_rates).mean()
                if ow_rates
                else torch.zeros((), device=device, dtype=torch.float32)
            )
            # Mild key-off-diagonal hinge strictly over valid segment pairs inside each chunk
            kk_diag_mask = (1.0 - self._eye_c.to(device=device)).view(1, 1, 1, C, C)
            pair_valid = (val_ch.unsqueeze(-1) & val_ch.unsqueeze(-2)).to(torch.float32).unsqueeze(2)
            kk_mask = kk_diag_mask * pair_valid
            kk_all = torch.matmul(k_ch, k_ch.transpose(-1, -2))
            aux_loss = (F.relu(kk_all.abs() - 0.35).pow(2) * kk_mask).sum() / kk_mask.sum().clamp_min(1.0)

        # 3. Output projection & gated comprehension augmentation (BF16 Tensor Core!)
        c_delta = self.w_out_delta_c(self.norm_delta_out(o_delta_seq.to(orig_dtype)))
        g_cd = torch.tanh(self.gate_c_delta).to(orig_dtype)
        c_hip = g_cd * c_delta
        if self.enable_slot_bank and o_slot_seq is not None:
            c_slot = self.w_out_slot_c(self.norm_slot_out(o_slot_seq.to(orig_dtype)))
            g_cs = torch.tanh(self.gate_c_slot).to(orig_dtype)
            c_hip = c_hip + g_cs * c_slot
        c_hip = torch.where(seg_valid.unsqueeze(-1), c_hip, torch.zeros_like(c_hip))

        cache = HippocampusV4Cache(
            k_chunks=k_ch,
            u_chunks=torch.stack(u_list, dim=1),
            g_cum_chunks=torch.stack(gcum_list, dim=1),
            m_base_chunks=torch.stack(mbase_list, dim=1),
            base_alive_prev=torch.stack(balive_list, dim=1),
            read_pair_mask=torch.stack(rpm_list, dim=1),
            slot_keys_chunks=torch.stack(sk_base_list, dim=1) if sk_base_list else None,
            slot_vals_chunks=torch.stack(sv_base_list, dim=1) if sv_base_list else None,
            slot_valid_chunks=torch.stack(sval_base_list, dim=1) if sval_base_list else None,
            slot_doc_id_chunks=torch.stack(sdoc_base_list, dim=1) if sdoc_base_list else None,
            doc_id_chunks=doc_ch,
        )
        final_state = HippocampusV4State(
            delta_m=m_cur,
            conv_buf=next_conv_buf,
            base_doc_id=doc_cur,
            slot_keys=s_keys,
            slot_vals=s_vals,
            slot_imp=s_imp,
            slot_valid=s_val,
            slot_doc_id=s_doc,
        )
        return HippocampusV4Out(
            c_hip_prior=c_hip,
            final_state=final_state,
            cache=cache,
            mean_beta=mean_beta,
            mean_salience=mean_sal,
            overwrite_rate=overwrite_rate,
            aux_loss=aux_loss,
        )

    def read_expression_parallel(
        self,
        z_hat: torch.Tensor,        # [P, S, D]
        seg_valid: torch.Tensor,    # [P, S] bool
        cache: HippocampusV4Cache,
    ) -> torch.Tensor:
        """Zero-recompute parallel expression readout `[P, S, d_s]` across all `N_c` chunks at once!"""
        P, S, _ = z_hat.shape
        N_c = cache.k_chunks.shape[1]
        C = cache.k_chunks.shape[3]
        orig_dtype = z_hat.dtype

        z_n = self.norm_z(z_hat)
        q_lex_raw = self.w_q_lex(z_n).view(P, S, self.H, self.d_k)
        q_slot_lex_raw = self.w_slot_q_lex(z_n) if self.enable_slot_bank else None

        with fp32_island(z_hat.device):
            q_lex_ch = (
                _safe_l2_normalize(F.silu(q_lex_raw.float()), eps=self.cfg.eps)
                .view(P, N_c, C, self.H, self.d_k)
                .permute(0, 1, 3, 2, 4)
                .reshape(P * N_c, self.H, C, self.d_k)
            )
            # Vectorize across ALL P * N_c chunks simultaneously in a SINGLE batched matmul!
            o_delta_flat = self._delta_chunk_read(
                q_c=q_lex_ch,
                k_c=cache.k_chunks.reshape(P * N_c, self.H, C, self.d_k),
                u_c=cache.u_chunks.reshape(P * N_c, self.H, C, self.d_v),
                g_cum=cache.g_cum_chunks.reshape(P * N_c, self.H, C),
                m_base=cache.m_base_chunks.reshape(P * N_c, self.H, self.d_k, self.d_v),
                base_alive_prev=cache.base_alive_prev.reshape(P * N_c, C),
                read_pair_mask=cache.read_pair_mask.reshape(P * N_c, C, C),
            )  # [P*N_c, H, C, d_v]
            o_delta_seq = (
                o_delta_flat.view(P, N_c, self.H, C, self.d_v)
                .permute(0, 1, 3, 2, 4)
                .reshape(P, S, self.H * self.d_v)
            )

            o_slot_seq: Optional[torch.Tensor] = None
            if (
                self.enable_slot_bank
                and q_slot_lex_raw is not None
                and cache.slot_keys_chunks is not None
                and cache.slot_vals_chunks is not None
                and cache.slot_valid_chunks is not None
                and cache.slot_doc_id_chunks is not None
            ):
                q_ep_flat = _safe_l2_normalize(F.silu(q_slot_lex_raw.float()), eps=self.cfg.eps).view(
                    P * N_c, C, self.d_slot_k
                )
                o_slot_flat = self._slot_bank_read(
                    q_ep=q_ep_flat,
                    doc_id_c=cache.doc_id_chunks.reshape(P * N_c, C),
                    slot_keys=cache.slot_keys_chunks.reshape(P * N_c, self.n_slots, self.d_slot_k),
                    slot_vals=cache.slot_vals_chunks.reshape(P * N_c, self.n_slots, self.d_slot_v),
                    slot_valid=cache.slot_valid_chunks.reshape(P * N_c, self.n_slots),
                    slot_doc_id=cache.slot_doc_id_chunks.reshape(P * N_c, self.n_slots),
                    b_sink=self.b_sink_ep_lex,
                )
                o_slot_seq = o_slot_flat.view(P, S, self.d_slot_v)

        f_delta = self.w_out_delta_l(self.norm_delta_out(o_delta_seq.to(orig_dtype)))
        f_hip = torch.tanh(self.gate_l_delta).to(orig_dtype) * f_delta
        if self.enable_slot_bank and o_slot_seq is not None:
            f_slot = self.w_out_slot_l(self.norm_slot_out(o_slot_seq.to(orig_dtype)))
            f_hip = f_hip + torch.tanh(self.gate_l_slot).to(orig_dtype) * f_slot
        return torch.where(seg_valid.unsqueeze(-1), f_hip, torch.zeros_like(f_hip))

    # ------------------------------------------------------------------
    # Exact O(1) Single-Step Streaming API (Parity with Chunk-Parallel!)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def step_streaming_read_comprehension(
        self,
        x_seed_step: torch.Tensor,  # [P, D]
        doc_id: torch.Tensor,       # [P] int32
        reset: torch.Tensor,        # [P] bool
        state: HippocampusV4State,
    ) -> torch.Tensor:
        """Strictly causal comprehension read `[P, D]` BEFORE absorbing segment `s`."""
        P = x_seed_step.shape[0]
        orig_dtype = x_seed_step.dtype
        seed_n = self.norm_seed(x_seed_step)
        q_sem = _safe_l2_normalize(F.silu(self.w_q_sem(seed_n).float()).view(P, self.H, self.d_k), eps=self.cfg.eps)
        alive = (~reset) & (doc_id == state.base_doc_id)
        o_delta = torch.einsum("phk,phkv->phv", q_sem, state.delta_m.float()) * alive.to(torch.float32).view(P, 1, 1)
        o_delta_flat = o_delta.reshape(P, self.H * self.d_v)
        c_hip = torch.tanh(self.gate_c_delta).to(orig_dtype) * self.w_out_delta_c(
            self.norm_delta_out(o_delta_flat.to(orig_dtype))
        )
        if self.enable_slot_bank:
            q_ep = _safe_l2_normalize(F.silu(self.w_slot_q_sem(seed_n).float()), eps=self.cfg.eps).unsqueeze(1)
            o_slot = self._slot_bank_read(
                q_ep=q_ep,
                doc_id_c=doc_id.unsqueeze(1),
                slot_keys=state.slot_keys.float(),
                slot_vals=state.slot_vals.float(),
                slot_valid=state.slot_valid,
                slot_doc_id=state.slot_doc_id,
                b_sink=self.b_sink_ep_sem,
            ).squeeze(1)
            c_hip = c_hip + torch.tanh(self.gate_c_slot).to(orig_dtype) * self.w_out_slot_c(
                self.norm_slot_out(o_slot.to(orig_dtype))
            )
        return c_hip

    @torch.no_grad()
    def step_streaming_read_expression(
        self,
        z_hat_step: torch.Tensor,   # [P, D]
        doc_id: torch.Tensor,       # [P] int32
        reset: torch.Tensor,        # [P] bool
        state: HippocampusV4State,
    ) -> torch.Tensor:
        """Strictly causal expression read `[P, d_s]` BEFORE absorbing segment `s`."""
        P = z_hat_step.shape[0]
        orig_dtype = z_hat_step.dtype
        z_n = self.norm_z(z_hat_step)
        q_lex = _safe_l2_normalize(F.silu(self.w_q_lex(z_n).float()).view(P, self.H, self.d_k), eps=self.cfg.eps)
        alive = (~reset) & (doc_id == state.base_doc_id)
        o_delta = torch.einsum("phk,phkv->phv", q_lex, state.delta_m.float()) * alive.to(torch.float32).view(P, 1, 1)
        f_hip = torch.tanh(self.gate_l_delta).to(orig_dtype) * self.w_out_delta_l(
            self.norm_delta_out(o_delta.reshape(P, self.H * self.d_v).to(orig_dtype))
        )
        if self.enable_slot_bank:
            q_ep = _safe_l2_normalize(F.silu(self.w_slot_q_lex(z_n).float()), eps=self.cfg.eps).unsqueeze(1)
            o_slot = self._slot_bank_read(
                q_ep=q_ep,
                doc_id_c=doc_id.unsqueeze(1),
                slot_keys=state.slot_keys.float(),
                slot_vals=state.slot_vals.float(),
                slot_valid=state.slot_valid,
                slot_doc_id=state.slot_doc_id,
                b_sink=self.b_sink_ep_lex,
            ).squeeze(1)
            f_hip = f_hip + torch.tanh(self.gate_l_slot).to(orig_dtype) * self.w_out_slot_l(
                self.norm_slot_out(o_slot.to(orig_dtype))
            )
        return f_hip

    @torch.no_grad()
    def step_streaming_write_delta(
        self,
        *,
        x3_step: torch.Tensor,      # [P, D]
        f_stem_step: torch.Tensor,  # [P, d_s]
        sem_norm_step: torch.Tensor,# [P]
        mean_info_step: torch.Tensor,# [P]
        doc_id: torch.Tensor,       # [P] int32
        reset: torch.Tensor,        # [P] bool
        valid: torch.Tensor,        # [P] bool
        state: HippocampusV4State,
    ) -> tuple[HippocampusV4State, dict[str, torch.Tensor]]:
        """Exact single-step Pathway A Gated DeltaNet write + Pathway B candidate extraction."""
        P = x3_step.shape[0]
        device = x3_step.device
        x_n = self.norm_x(x3_step).float()
        w = self.conv_w.float()  # [D, K]

        # Doc-isolated short conv step
        alive_conv = (~reset) & (doc_id == state.base_doc_id)
        cbuf = torch.where(alive_conv.view(P, 1, 1), state.conv_buf.float(), torch.zeros_like(state.conv_buf.float()))
        x_conv = x_n * w[:, 0].unsqueeze(0)
        for lag in range(1, self.k_conv):
            x_conv = x_conv + cbuf[:, lag - 1, :] * w[:, lag].unsqueeze(0)

        if self.k_conv > 1:
            new_cbuf = torch.cat([x_n.unsqueeze(1), cbuf[:, :-1, :]], dim=1)
        else:
            new_cbuf = cbuf
        next_cbuf = torch.where(valid.view(P, 1, 1), new_cbuf, state.conv_buf.float())

        xv = torch.cat([x_n, f_stem_step.float()], dim=-1).to(self.w_v.weight.dtype)
        k_f = _safe_l2_normalize(
            F.silu(self.w_k(x_conv.to(self.w_k.weight.dtype)).float()).view(P, self.H, self.d_k),
            eps=self.cfg.eps,
        )
        v_f = self.w_v(xv).float().view(P, self.H, self.d_v)
        surprise = (
            self.alpha_info.float() * (mean_info_step.float() - self.theta_info.float())
            - self.alpha_norm.float() * (sem_norm_step.float() - self.theta_norm.float())
        ).unsqueeze(-1)
        beta_f = torch.sigmoid(self.w_beta(x_n.to(self.w_beta.weight.dtype)).float() + surprise) * valid.float().unsqueeze(-1)
        gamma_f = torch.exp(-F.softplus(self.w_gamma(x_n.to(self.w_gamma.weight.dtype)).float()) * valid.float().unsqueeze(-1))

        # Exact single-step Gated Delta update: M_t = M_tilde + beta * k * (v - M_tilde^T k)^T
        keep_prev = (~reset) & (doc_id == state.base_doc_id)
        m_prev = torch.where(keep_prev.view(P, 1, 1, 1), state.delta_m.float(), torch.zeros_like(state.delta_m.float()))
        m_tilde = m_prev * gamma_f.view(P, self.H, 1, 1)
        pred_v = torch.einsum("phk,phkv->phv", k_f, m_tilde)
        delta_v = beta_f.unsqueeze(-1) * (v_f - pred_v)
        m_updated = m_tilde + torch.einsum("phk,phv->phkv", k_f, delta_v)
        next_m = torch.where(valid.view(P, 1, 1, 1), m_updated, state.delta_m.float())
        next_doc = torch.where(valid, doc_id, state.base_doc_id)

        cand: dict[str, torch.Tensor] = {"beta": beta_f.mean(dim=-1)}
        if self.enable_slot_bank:
            cand["slot_k"] = _safe_l2_normalize(
                F.silu(self.w_slot_k(x_conv.to(self.w_slot_k.weight.dtype)).float()), eps=self.cfg.eps
            )
            cand["slot_v"] = self.w_slot_v(xv).float()
            ep_surp = self.alpha_ep_info.float() * (mean_info_step.float() - self.theta_ep_info.float())
            cand["slot_sal"] = (
                torch.sigmoid(self.w_slot_sal(x_n.to(self.w_slot_sal.weight.dtype)).squeeze(-1).float() + ep_surp)
                * valid.float()
            )
            cand["doc_id"] = doc_id
            cand["valid"] = valid

        next_state = HippocampusV4State(
            delta_m=next_m,
            conv_buf=next_cbuf,
            base_doc_id=next_doc,
            slot_keys=state.slot_keys,
            slot_vals=state.slot_vals,
            slot_imp=state.slot_imp,
            slot_valid=state.slot_valid,
            slot_doc_id=state.slot_doc_id,
        )
        return next_state, cand

    @torch.no_grad()
    def flush_streaming_slot_bank_chunk(
        self,
        state: HippocampusV4State,
        chunk_cands: list[dict[str, torch.Tensor]],
    ) -> HippocampusV4State:
        """Flush buffered chunk candidates into Pathway B EpisodicSlotBank (exact match to chunk-end write)."""
        if not self.enable_slot_bank or not chunk_cands:
            return state
        sk = torch.stack([c["slot_k"] for c in chunk_cands], dim=1)
        sv = torch.stack([c["slot_v"] for c in chunk_cands], dim=1)
        sal = torch.stack([c["slot_sal"] for c in chunk_cands], dim=1)
        val = torch.stack([c["valid"] for c in chunk_cands], dim=1)
        doc = torch.stack([c["doc_id"] for c in chunk_cands], dim=1)
        s_keys, s_vals, s_imp, s_val, s_doc, _ = self._slot_bank_chunk_write(
            cand_keys_c=sk,
            cand_vals_c=sv,
            sal_c=sal,
            valid_c=val,
            doc_id_c=doc,
            slot_keys=state.slot_keys.float(),
            slot_vals=state.slot_vals.float(),
            slot_imp=state.slot_imp.float(),
            slot_valid=state.slot_valid,
            slot_doc_id=state.slot_doc_id,
            next_base_doc_id=state.base_doc_id,
        )
        return HippocampusV4State(
            delta_m=state.delta_m,
            conv_buf=state.conv_buf,
            base_doc_id=state.base_doc_id,
            slot_keys=s_keys,
            slot_vals=s_vals,
            slot_imp=s_imp,
            slot_valid=s_val,
            slot_doc_id=s_doc,
        )


__all__ = [
    "HippocampusV4Cache",
    "HippocampusV4Out",
    "HippocampusV4StreamReadOut",
    "HippocampusV4DualParallel",
]
