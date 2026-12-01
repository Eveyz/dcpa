"""WS-3A: True-Contractive Closed-Unit-Ball Concept Graph Carrier (DCPA-Flat v3.3).

Implements `ContractiveGraphCarrier` for both dual concept-graph carriers:
  - `G1` (`pin_enabled=False, return_prior=False`): free-flowing post-update syntax/entity graph.
  - `G2` (`pin_enabled=True, return_prior=True`): strictly causal pre-update discourse/proposition
    graph with Slot-0 Thesis Pinning (R3) and Write-Before-Merge eviction signaling for WS-4
    Hippocampus (`evict_weight`, `evict_target`).

Hard architectural invariants enforced across every step:
  1. Closed unit ball slots `||S_k||_2 <= 1.0` with ZERO RMSNorm on the recurrent slot backbone.
  2. Bounded directed edges `A in (-1, 1)^{K x K x d_r}` with explicit per-step spectral decay
     `gamma_A = cfg.edge_decay <= 0.99` (R3).
  3. Bounded float32 occupancy `rho in [occ_min, occ_max]` (`[0.05, 0.95]`) with R3 relaxed
     fullness temperature `full_gate_temp = 0.10` and Probabilistic-OR merge cap `0.90`.
  4. Configurable gradient guard `carrier_grad_guard in {"none", "router_sg", "soft_clip"}` (R3).
  5. Static `c_scan`-chunked execution (`forward_chunk`) passing
     `torch.compile(..., fullgraph=True, dynamic=False)` with zero `.item()`, `.cpu()`, `.tolist()`,
     `torch.nonzero`, `repeat_interleave`, dynamic boolean slicing, or step-growing Python lists.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from dcpa.interfaces import (
    CarrierGradGuardMode,
    CarrierGraphState,
    CarrierScanOut,
    ClauseCarrierStreamState,
    DCPAFlatConfig,
)
from dcpa.ops.fp32 import fp32_island
from dcpa.ops.rmsnorm import RMSNorm
from dcpa.ops.triton_fused import fused_carrier_state_update
from dcpa.ops.triton_train_ops import fused_carrier_state_update_autograd


def _project_closed_unit_ball(v: torch.Tensor, max_norm: float = 0.995, eps: float = 1e-6) -> torch.Tensor:
    """Firm-nonexpansive Euclidean projection onto closed ball `B(0, max_norm)` (1-Lipschitz, NOT RMSNorm).

    - Inside `||v||_2 <= max_norm`: exact identity (`df/dv = I`, zero small-vector amplification).
    - Outside `||v||_2 > max_norm`: projects radially to `max_norm` (`||df/dv||_2 <= 1.0`).
    """
    orig_dtype = v.dtype
    with fp32_island(v.device):
        vf = v.float()
        norm = torch.sqrt(vf.pow(2).sum(dim=-1, keepdim=True) + eps)
        scale = float(max_norm) / torch.clamp(norm, min=float(max_norm))
        out = vf * scale
    return out.to(orig_dtype)


class _SoftClipCarryGrad(torch.autograd.Function):
    """Exact bit-identical forward carry with smooth per-lane backward RMS soft-clipping.

    Forward: exact identity (`0.0` ULP drift, preserves Slot-0 pinning & Gate 6 parity).
    Backward: smooth 1-Lipschitz norm bound `g / sqrt(1 + (rms / max_rms)^2)` when `rms` grows large.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, max_rms: float) -> torch.Tensor:
        ctx.max_rms = float(max_rms)
        return x

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        g = grad_out.float()
        if g.ndim > 1:
            reduce_dims = tuple(range(1, g.ndim))
            g_max = g.abs().amax(dim=reduce_dims, keepdim=True).clamp_min(1e-12)
            g_scaled = g / g_max
            rms = g_max * torch.sqrt(g_scaled.pow(2).mean(dim=reduce_dims, keepdim=True) + 1e-12)
        else:
            rms = g.abs().clamp_min(1e-12)
        ratio = rms / max(ctx.max_rms, 1e-6)
        scale = torch.rsqrt(1.0 + ratio * ratio)
        return (g * scale).to(grad_out.dtype), None


def _build_ordered_pairs(
    k_slots: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pre-build static constant tables for all `K*(K-1)` (= 56 for K=8) ordered pairs `(i, j)` (`i != j`).

    Returns:
      - `pair_i`, `pair_j`: `[M_pairs]` int64 primary/secondary slot indices
      - `pair_u`, `pair_v`: `[M_pairs]` int64 `min(i, j)` (merged target) and `max(i, j)` (freed target)
      - `pair_uses_slot0`: `[M_pairs]` bool (True for the `2*(K-1) = 14` pairs involving slot 0)
      - `u_oh`, `v_oh`: `[M_pairs, K]` float32 one-hot scatter bases for `(u, v)`
    """
    pairs: list[tuple[int, int]] = []
    for i in range(k_slots):
        for j in range(k_slots):
            if i != j:
                pairs.append((i, j))

    m_pairs = len(pairs)
    pair_i = torch.empty(m_pairs, dtype=torch.int64)
    pair_j = torch.empty(m_pairs, dtype=torch.int64)
    pair_u = torch.empty(m_pairs, dtype=torch.int64)
    pair_v = torch.empty(m_pairs, dtype=torch.int64)
    pair_uses_slot0 = torch.zeros(m_pairs, dtype=torch.bool)
    u_oh = torch.zeros((m_pairs, k_slots), dtype=torch.float32)
    v_oh = torch.zeros((m_pairs, k_slots), dtype=torch.float32)

    for p, (i, j) in enumerate(pairs):
        u = min(i, j)
        v = max(i, j)
        pair_i[p] = i
        pair_j[p] = j
        pair_u[p] = u
        pair_v[p] = v
        pair_uses_slot0[p] = (i == 0) or (j == 0)
        u_oh[p, u] = 1.0
        v_oh[p, v] = 1.0

    return pair_i, pair_j, pair_u, pair_v, pair_uses_slot0, u_oh, v_oh


class ContractiveGraphCarrier(nn.Module):
    """Two-stage branchless contractive concept-graph carrier (`G1` or `G2`) on the closed unit ball."""

    def __init__(
        self,
        cfg: DCPAFlatConfig,
        pin_enabled: bool = False,
        return_prior: bool = False,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.pin_enabled = bool(pin_enabled)
        self.return_prior = bool(return_prior)
        self.k_slots = int(cfg.k_slots)
        self.d_concept = int(cfg.d_concept)
        self.d_r = int(cfg.d_r)
        self.d_merge = int(cfg.d_merge)
        self.c_scan = int(cfg.c_scan)
        self.occ_min = float(cfg.occ_min)
        self.occ_max = float(cfg.occ_max)
        self.occ_relax = float(cfg.occ_relax)
        self.slot_keep_max = float(cfg.slot_keep_max)
        self.full_gate_center = float(cfg.full_gate_center)
        self.full_gate_temp = float(cfg.full_gate_temp)
        self.edge_decay = float(cfg.edge_decay)
        self.grad_guard: CarrierGradGuardMode = cfg.carrier_grad_guard
        self.grad_clip_rms = float(cfg.carrier_grad_clip_rms)
        self.eps = float(cfg.eps)
        # Occupancy assigned to a newly written slot (strictly inside [occ_min, occ_max])
        self.write_occ = float(self.occ_min + 0.80 * (self.occ_max - self.occ_min))
        self.num_pairs = self.k_slots * (self.k_slots - 1)

        K = self.k_slots
        D = self.d_concept
        d_r = self.d_r
        d_m = self.d_merge

        # Learnable document-start initial graph state G_init (projected into closed unit ball)
        self.init_slots_raw = nn.Parameter(torch.empty((K, D)))
        self.init_edges_raw = nn.Parameter(torch.zeros((K, K, d_r)))

        # Read-only input side-path RMSNorm (NEVER applied to recurrent slots backbone!)
        self.norm_in = RMSNorm(D, eps=self.eps)
        self.w_in = nn.Linear(D, D, bias=False)

        # Stage 1 (O(K) Coreference Assimilation) scalar retention & gate parameters
        self.w_lam = nn.Linear(D, K, bias=True)
        self.assim_scale = nn.Parameter(torch.tensor(2.5, dtype=torch.float32))
        self.assim_threshold = nn.Parameter(torch.tensor(0.55, dtype=torch.float32))
        self.lam_sim_gain = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

        # Low-rank bilinear edge projections (output bounded by tanh in (-1, 1))
        self.w_edge_in_src = nn.Linear(D, d_r, bias=False)
        self.w_edge_in_dst = nn.Linear(D, d_r, bias=False)
        self.w_edge_slot_src = nn.Linear(D, d_r, bias=False)
        self.w_edge_slot_dst = nn.Linear(D, d_r, bias=False)
        self.edge_write_logit = nn.Parameter(torch.tensor(-0.5, dtype=torch.float32))

        # Stage 2B (56-pair Probabilistic-OR Merge) factorized scorer explicitly taking
        # (s_i, s_j, a_ij, rho_tilde_i, rho_tilde_j) in O(K*D*d_m + K^2*d_m)
        self.w_pair_si = nn.Linear(D, d_m, bias=False)
        self.w_pair_sj = nn.Linear(D, d_m, bias=False)
        self.w_pair_edge = nn.Linear(d_r, d_m, bias=False)
        self.w_pair_rho_i = nn.Parameter(torch.zeros(d_m))
        self.w_pair_rho_j = nn.Parameter(torch.zeros(d_m))
        self.pair_bias = nn.Parameter(torch.zeros(d_m))
        self.w_pair_score = nn.Linear(d_m, 1, bias=True)
        self.pair_cos_gain = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

        # Bounded convex/orthogonal merge blend & small residual refinement inside unit ball
        self.w_merge_beta = nn.Linear(d_m, 1, bias=True)
        self.w_merge_delta = nn.Linear(d_m, D, bias=False)

        # Static prebuilt constant buffers (zero dynamic allocations in hot paths)
        pair_i, pair_j, pair_u, pair_v, pair_uses_slot0, u_oh, v_oh = _build_ordered_pairs(K)
        self.register_buffer("pair_i", pair_i, persistent=False)
        self.register_buffer("pair_j", pair_j, persistent=False)
        self.register_buffer("pair_u", pair_u, persistent=False)
        self.register_buffer("pair_v", pair_v, persistent=False)
        self.register_buffer("pair_flat_idx", pair_i * K + pair_j, persistent=False)
        self.register_buffer("pair_ijuv", torch.stack([pair_i, pair_j, pair_u, pair_v], dim=-1), persistent=False)
        self.register_buffer("pair_uses_slot0", pair_uses_slot0, persistent=False)
        self.register_buffer("u_oh", u_oh, persistent=False)
        self.register_buffer("v_oh", v_oh, persistent=False)
        self.register_buffer("slot_idx", torch.arange(K, dtype=torch.int64), persistent=False)
        off_diag = 1.0 - torch.eye(K, dtype=torch.float32)
        self.register_buffer("off_diag_mask", off_diag.view(1, K, K, 1), persistent=False)

        self._init_weights()
        self._compiled_forward_chunk: Any = None
        self._compiled_forward_chunk_preproj: Any = None

    def enable_compiled_chunk(self, **compile_kwargs: Any) -> None:
        """Compile static `C = c_scan` chunk step for CUDA acceleration."""
        if hasattr(torch, "compile"):
            self._compiled_forward_chunk = torch.compile(self.forward_chunk, **compile_kwargs)
            self._compiled_forward_chunk_preproj = torch.compile(self._forward_chunk_preproj, **compile_kwargs)

    def disable_compiled_chunk(self) -> None:
        self._compiled_forward_chunk = None
        self._compiled_forward_chunk_preproj = None

    def _init_weights(self) -> None:
        K, D = self.k_slots, self.d_concept
        # Orthogonal unit-ball initial slots at norm ~0.35 (strictly in [0.15, 0.50])
        with torch.no_grad():
            q = torch.randn((K, D), dtype=torch.float32)
            q = F.normalize(q, dim=-1) * 0.35
            self.init_slots_raw.copy_(q)
            self.init_edges_raw.zero_()

        nn.init.normal_(self.w_in.weight, std=1.0 / math.sqrt(float(D)))
        nn.init.normal_(self.w_lam.weight, std=0.02)
        nn.init.constant_(self.w_lam.bias, 1.5)  # initial lam ~ 0.82 * slot_keep_max

        edge_std = 0.5 / math.sqrt(float(D))
        nn.init.normal_(self.w_edge_in_src.weight, std=edge_std)
        nn.init.normal_(self.w_edge_in_dst.weight, std=edge_std)
        nn.init.normal_(self.w_edge_slot_src.weight, std=edge_std)
        nn.init.normal_(self.w_edge_slot_dst.weight, std=edge_std)

        # Well-conditioned small pair-scorer init keeps unguarded 512-step Jacobians contractive
        pair_std = 0.35 / math.sqrt(float(D))
        nn.init.normal_(self.w_pair_si.weight, std=pair_std)
        nn.init.normal_(self.w_pair_sj.weight, std=pair_std)
        nn.init.normal_(self.w_pair_edge.weight, std=0.35 / math.sqrt(float(self.d_r)))
        nn.init.normal_(self.w_pair_rho_i, std=0.05)
        nn.init.normal_(self.w_pair_rho_j, std=0.05)
        nn.init.zeros_(self.pair_bias)
        nn.init.normal_(self.w_pair_score.weight, std=0.02)
        nn.init.zeros_(self.w_pair_score.bias)

        nn.init.normal_(self.w_merge_beta.weight, std=0.02)
        nn.init.constant_(self.w_merge_beta.bias, 0.4)  # head-biased initial beta ~ 0.73
        nn.init.normal_(self.w_merge_delta.weight, std=0.01)

    def _get_init_tensors(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        init_slots = _project_closed_unit_ball(self.init_slots_raw, max_norm=0.50, eps=self.eps).to(
            device=device, dtype=dtype
        )
        init_edges = (0.5 * torch.tanh(self.init_edges_raw.float())).to(device=device, dtype=dtype)
        init_edges = init_edges * self.off_diag_mask.squeeze(0).to(device=device, dtype=dtype)
        slots_b = init_slots.unsqueeze(0).expand(batch_size, -1, -1)
        edges_b = init_edges.unsqueeze(0).expand(batch_size, -1, -1, -1)
        occ_b = torch.full((batch_size, self.k_slots), self.occ_min, device=device, dtype=torch.float32)
        pinned_b = torch.zeros((batch_size,), device=device, dtype=torch.bool)
        return slots_b, edges_b, occ_b, pinned_b

    def init_state(
        self,
        batch_size: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> CarrierGraphState:
        """Create initial document-start graph state `G_init` inside the closed unit ball."""
        dev = self.init_slots_raw.device if device is None else device
        dt = self.init_slots_raw.dtype if dtype is None else dtype
        slots_b, edges_b, occ_b, pinned_b = self._get_init_tensors(batch_size, dev, dt)
        if torch.is_grad_enabled() and self.init_slots_raw.requires_grad and not occ_b.requires_grad:
            occ_b = occ_b.requires_grad_(True)
        return CarrierGraphState(
            slots=slots_b.clone(),
            edges=edges_b.clone(),
            occ=occ_b,
            slot0_pinned=pinned_b,
        )

    def _fused_in_weight(self, dtype: torch.dtype) -> torch.Tensor:
        w = torch.cat(
            [self.w_in.weight, self.w_edge_in_src.weight, self.w_edge_in_dst.weight],
            dim=0,
        )
        if w.dtype != dtype:
            w = w.to(dtype=dtype)
        return w

    def _preproject_inputs(
        self,
        x_in: torch.Tensor,
        hip_inject: Optional[torch.Tensor] = None,
        w_in_fused: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute all recurrent-state-independent input projections in one parallel batched pass.

        Works identically for single-step `[P, D]` and full-sequence `[P, S, D]` tensors.
        """
        orig_dtype = x_in.dtype
        dev = x_in.device
        x_eff = x_in if hip_inject is None else (x_in + hip_inject.to(orig_dtype))
        x_n = self.norm_in(x_eff)
        w_in = self._fused_in_weight(x_n.dtype) if w_in_fused is None else w_in_fused
        if w_in.dtype != x_n.dtype:
            w_in = w_in.to(dtype=x_n.dtype)
        in_proj = F.linear(x_n, w_in)
        v_in, e_in_src, e_in_dst = in_proj.split([self.d_concept, self.d_r, self.d_r], dim=-1)
        lam_in_logits = self.w_lam(x_n)
        with fp32_island(dev):
            v_f = v_in.float()
            u_in_f = (0.96 * v_f) / torch.sqrt(v_f.pow(2).sum(dim=-1, keepdim=True) + 0.04)
            e_in_src_f = e_in_src.float()
            e_in_dst_f = e_in_dst.float()
            lam_in_f = lam_in_logits.float()
        return u_in_f, e_in_src_f, e_in_dst_f, lam_in_f

    def _fused_slot_weight(self, dtype: torch.dtype) -> torch.Tensor:
        w = torch.cat(
            [
                self.w_edge_slot_src.weight,
                self.w_edge_slot_dst.weight,
                self.w_pair_si.weight,
                self.w_pair_sj.weight,
            ],
            dim=0,
        )
        if w.dtype != dtype:
            w = w.to(dtype=dtype)
        return w

    def _build_fp32_scorer_params(self, device: torch.device) -> tuple[torch.Tensor, ...]:
        """Hoist all FP32 scorer/merge parameter casts & fuse merge-beta/delta once per chunk."""
        with fp32_island(device):
            u_oh_f = self.u_oh.float()
            v_oh_f = self.v_oh.float()
            w_mb_w = self.w_merge_beta.weight.float()
            w_mb_b = self.w_merge_beta.bias.float()
            w_md_w = self.w_merge_delta.weight.float()
            w_mb_md_w = torch.cat([w_mb_w, w_md_w], dim=0)
            w_mb_md_b = torch.cat([w_mb_b, torch.zeros((self.d_concept,), device=device, dtype=torch.float32)], dim=0)
            return (
                0.25 * torch.sigmoid(self.edge_write_logit.float()),
                self.assim_scale.float().clamp(0.5, 6.0),
                self.lam_sim_gain.float().clamp(-2.0, 2.0),
                self.pair_cos_gain.float().clamp(-2.0, 2.0),
                self.assim_threshold.float(),
                self.w_pair_rho_i.float().view(1, 1, -1),
                self.w_pair_rho_j.float().view(1, 1, -1),
                self.pair_bias.float().view(1, 1, -1),
                self.w_pair_edge.weight.float() * self.edge_decay,
                self.w_pair_score.weight.float(),
                self.w_pair_score.bias.float(),
                w_mb_md_w,
                w_mb_md_b,
                u_oh_f,
                v_oh_f,
                u_oh_f + v_oh_f,
            )

    def prepare_step_context(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> dict[str, Any]:
        """Hoist invariant weight concatenations, `G_init`, and scalar gates once per chunk/pass."""
        init_slots_b, init_edges_b, init_occ_b, init_pinned_b = self._get_init_tensors(batch_size, device, dtype)
        w_in_fused = self._fused_in_weight(dtype)
        w_slot_fused = self._fused_slot_weight(dtype)
        free_mask_always = None if self.pin_enabled else torch.ones((batch_size, self.k_slots), device=device, dtype=torch.bool)
        sc_params = self._build_fp32_scorer_params(device)
        return {
            "batch_size": int(batch_size),
            "device": device,
            "dtype": dtype,
            "init_slots_b": init_slots_b,
            "init_edges_b": init_edges_b,
            "init_occ_b": init_occ_b,
            "init_pinned_b": init_pinned_b,
            "w_in_fused": w_in_fused,
            "w_slot_fused": w_slot_fused,
            "free_mask_always": free_mask_always,
            "eta_e": sc_params[0],
            "assim_scale_c": sc_params[1],
            "lam_sim_gain_c": sc_params[2],
            "pair_cos_gain_c": sc_params[3],
            "scorer_fp32": sc_params[4:],
        }

    def _step_single_core(
        self,
        state: CarrierGraphState,
        u_in_f: torch.Tensor,
        e_in_src_f: torch.Tensor,
        e_in_dst_f: torch.Tensor,
        lam_in_f: torch.Tensor,
        seg_reset: torch.Tensor,
        seg_valid: torch.Tensor,
        *,
        orig_dtype: torch.dtype,
        init_slots_b: torch.Tensor,
        init_edges_b: torch.Tensor,
        init_occ_b: torch.Tensor,
        init_pinned_b: torch.Tensor,
        w_slot_fused: torch.Tensor,
        eta_e: torch.Tensor,
        assim_scale_c: torch.Tensor,
        lam_sim_gain_c: torch.Tensor,
        pair_cos_gain_c: torch.Tensor,
        scorer_fp32: Optional[tuple[torch.Tensor, ...]] = None,
        free_mask_always: Optional[torch.Tensor] = None,
        pin_trig: Optional[torch.Tensor] = None,
        unpin_trig: Optional[torch.Tensor] = None,
        return_slot_info: bool = False,
        allow_inplace: bool = False,
        force_return_post: bool = False,
    ) -> tuple[Any, ...]:
        P, D = u_in_f.shape
        K = self.k_slots
        d_r = self.d_r
        d_m = self.d_merge
        dev = u_in_f.device
        need_grad = torch.is_grad_enabled()

        # 0. Pre-update document reset to learnable G_init + optional unpin (G2 only)
        reset_b = seg_reset if seg_reset.dtype == torch.bool else seg_reset.bool()
        valid_b = seg_valid if seg_valid.dtype == torch.bool else seg_valid.bool()

        slots_in = state.slots if state.slots.dtype == orig_dtype else state.slots.to(orig_dtype)
        edges_in = state.edges if state.edges.dtype == orig_dtype else state.edges.to(orig_dtype)
        occ_in = state.occ if state.occ.dtype == torch.float32 else state.occ.float()

        slots_pre = torch.where(reset_b[:, None, None], init_slots_b, slots_in)
        edges_pre = torch.where(reset_b[:, None, None, None], init_edges_b, edges_in)
        occ_pre = torch.where(reset_b[:, None], init_occ_b, occ_in)
        if self.pin_enabled:
            pin_in = state.slot0_pinned if state.slot0_pinned.dtype == torch.bool else state.slot0_pinned.bool()
            pinned_pre = torch.where(reset_b, init_pinned_b, pin_in)
            if unpin_trig is not None:
                pinned_pre = pinned_pre & (~(unpin_trig if unpin_trig.dtype == torch.bool else unpin_trig.bool()))
        else:
            pinned_pre = init_pinned_b

        # Apply optional smooth carry-gradient guard (`soft_clip` mode) on recurrent backbone
        if self.grad_guard == "soft_clip" and self.training:
            slots_pre = _SoftClipCarryGrad.apply(slots_pre, self.grad_clip_rms)
            edges_pre = _SoftClipCarryGrad.apply(edges_pre, self.grad_clip_rms)
            occ_pre = _SoftClipCarryGrad.apply(occ_pre, self.grad_clip_rms)

        # Strictly causal post-reset, pre-update snapshot (recorded as G2_prior!)
        prior_state = CarrierGraphState(
            slots=slots_pre,
            edges=edges_pre,
            occ=occ_pre,
            slot0_pinned=pinned_pre,
        )

        # Optional stop-grad view for routing/merge scorers (`router_sg` mode) while keeping
        # the recurrent state backbone 100% grad-flowing
        use_router_sg = need_grad and (self.grad_guard == "router_sg")
        slots_r = slots_pre.detach() if use_router_sg else slots_pre
        edges_r = edges_pre.detach() if use_router_sg else edges_pre

        # 1. Single fused slot projection (4 linears -> 1 GEMM over [P, K, D])
        slot_proj = F.linear(slots_r, w_slot_fused)
        e_slot_src, e_slot_dst, h_si, h_sj = slot_proj.split([d_r, d_r, d_m, d_m], dim=-1)

        # Free-slot mask: exclude Slot-0 while pinned (G2 only)
        if self.pin_enabled:
            free_mask = (self.slot_idx.unsqueeze(0) != 0) | (~pinned_pre.unsqueeze(1))  # [P, K]
        elif free_mask_always is not None:
            free_mask = free_mask_always
        else:
            free_mask = torch.ones((P, K), device=dev, dtype=torch.bool)

        with fp32_island(dev):
            if scorer_fp32 is None:
                scorer_fp32 = self._build_fp32_scorer_params(dev)[4:]
            (
                assim_th_f,
                rho_i_f,
                rho_j_f,
                pair_b_f,
                w_pe_dec_f,
                w_ps_w_f,
                w_ps_b_f,
                w_mb_md_w_f,
                w_mb_md_b_f,
                u_oh_f,
                v_oh_f,
                uv_oh_f,
            ) = scorer_fp32

            slots_pre_f = slots_pre.float()
            slots_r_f = slots_pre_f.detach() if use_router_sg else slots_pre_f

            # Occupancy relaxation: rho_tilde = occ_min + occ_relax * (occ_pre - occ_min)
            rho_tilde = (self.occ_min + self.occ_relax * (occ_pre - self.occ_min)).clamp(
                self.occ_min, self.occ_max
            )
            rho_tilde_r = rho_tilde.detach() if use_router_sg else rho_tilde

            # Bounded bilinear candidate directed edges in (-1, 1)
            e_out_cand = torch.tanh(e_in_src_f.unsqueeze(1) * e_slot_dst.float())  # [P, K, d_r]
            e_in_cand = torch.tanh(e_slot_src.float() * e_in_dst_f.unsqueeze(1))   # [P, K, d_r]

            # ------------------------------------------------------------------
            # Stage 1: O(K) Coreference Assimilation
            # ------------------------------------------------------------------
            sim = torch.bmm(slots_r_f, u_in_f.unsqueeze(-1)).squeeze(-1)  # [P, K] in [-1, 1]
            occ_frac = ((rho_tilde_r - self.occ_min) / max(self.occ_max - self.occ_min, 1e-6)).clamp(0.0, 1.0)
            occ_active = (occ_frac * 4.0).clamp(0.0, 1.0)  # [P, K]
            assim_score = sim * occ_active  # [P, K]
            assim_logits = torch.where(free_mask, assim_score * 2.0, torch.full_like(assim_score, -1.0e9))

            k_star = assim_logits.argmax(dim=-1)  # [P]
            if need_grad:
                p_assim = F.softmax(assim_logits, dim=-1)  # [P, K]
                oh_assim = F.one_hot(k_star, num_classes=K).float()  # [P, K]
                w_assim: Optional[torch.Tensor] = oh_assim + (p_assim - p_assim.detach())  # [P, K] STE
                best_sim = (w_assim * assim_score).sum(dim=-1, keepdim=True)  # [P, 1]
                best_occ_active = (oh_assim * occ_active).sum(dim=-1, keepdim=True)  # [P, 1]
            else:
                w_assim = None
                ks_col = k_star.unsqueeze(1)
                best_sim = assim_score.gather(1, ks_col)  # [P, 1]
                best_occ_active = occ_active.gather(1, ks_col)  # [P, 1]

            g_assim = best_occ_active * torch.sigmoid(
                assim_scale_c * (best_sim - assim_th_f)
            )  # [P, 1] in [0, 1]

            # Per-slot scalar retention lam_k in (0, slot_keep_max=0.990]
            lam = self.slot_keep_max * torch.sigmoid(
                lam_in_f + lam_sim_gain_c * sim
            )  # [P, K]

            # ------------------------------------------------------------------
            # Stage 2: Empty-Slot Direct Write vs 56-Pair Probabilistic-OR Merge
            # ------------------------------------------------------------------
            rho_for_min = torch.where(free_mask, rho_tilde_r, torch.full_like(rho_tilde_r, 2.0))
            min_free_rho, k_cold = rho_for_min.min(dim=-1)  # [P], [P]
            sigma_full = torch.sigmoid(
                (min_free_rho - self.full_gate_center) / self.full_gate_temp
            )  # [P]
            has_empty_slot = (min_free_rho < self.full_gate_center).float()

            # Branch 2B: Full-load 56-pair (K*(K-1)) Probabilistic-OR Merge scorer
            # Slice 56 off-diagonal pairs via 1D `index_select` & fold `edge_decay` into `w_pe_dec_f`
            rho_r_u = rho_tilde_r.unsqueeze(-1)
            h_si_full = h_si.float() + rho_r_u * rho_i_f + pair_b_f  # [P, K, d_m]
            h_sj_full = h_sj.float() + rho_r_u * rho_j_f             # [P, K, d_m]
            edges_pairs_r = edges_r.flatten(1, 2).index_select(1, self.pair_flat_idx).float()  # [P, M_pairs, d_r]
            h_edge = F.linear(edges_pairs_r, w_pe_dec_f)  # [P, M_pairs, d_m]
            h_pair = (
                h_si_full.index_select(1, self.pair_i)
                + h_sj_full.index_select(1, self.pair_j)
                + h_edge
            )  # [P, M_pairs, d_m]
            h_pair_act = F.silu(h_pair)

            # Direct slot-pair dot similarity via compact [P, K, K] Gram matrix
            slot_gram = torch.bmm(slots_r_f, slots_r_f.transpose(1, 2))  # [P, K, K]
            pair_cos = slot_gram.flatten(1, 2).index_select(1, self.pair_flat_idx)  # [P, M_pairs]
            raw_pair_logits = (
                F.linear(h_pair_act, w_ps_w_f, w_ps_b_f).squeeze(-1)
                + pair_cos_gain_c * pair_cos
            )
            pair_logits = 4.0 * torch.tanh(raw_pair_logits * 0.25)

            if self.pin_enabled:
                pair_valid = ~(pinned_pre.unsqueeze(1) & self.pair_uses_slot0.unsqueeze(0))
                pair_logits = torch.where(pair_valid, pair_logits, torch.full_like(pair_logits, -1.0e9))

            win_p = pair_logits.argmax(dim=-1)  # [P]
            if need_grad:
                p_merge = F.softmax(pair_logits, dim=-1)  # [P, M_pairs]
                oh_merge = F.one_hot(win_p, num_classes=self.num_pairs).float()  # [P, M_pairs]
                w_pair: Optional[torch.Tensor] = oh_merge + (p_merge - p_merge.detach())  # [P, M_pairs] STE
                oh_uv = torch.matmul(oh_merge, uv_oh_f)  # [P, K]
            else:
                w_pair = None
                oh_uv = uv_oh_f.index_select(0, win_p)  # [P, K] in 1 table gather!

            # Gather winning pair (i*, j*) and ordered target slots u* = min(i*, j*), v* = max(i*, j*) in 1 op!
            ijuv = self.pair_ijuv.index_select(0, win_p)  # [P, 4]
            win_ij = ijuv[:, :2]  # [P, 2]
            win_i = ijuv[:, 0]
            win_j = ijuv[:, 1]
            u_star = ijuv[:, 2]
            v_star = ijuv[:, 3]

            s_ij_star = slots_pre_f.gather(1, win_ij.unsqueeze(-1).expand(P, 2, D))  # [P, 2, D]
            s_i_star = s_ij_star[:, 0, :]
            s_j_star = s_ij_star[:, 1, :]
            rho_ij_star = rho_tilde.gather(1, win_ij)  # [P, 2]
            rho_i_star = rho_ij_star[:, 0]
            rho_j_star = rho_ij_star[:, 1]

            h_star_act = h_pair_act.gather(
                1, win_p.view(P, 1, 1).expand(P, 1, self.d_merge)
            ).squeeze(1)  # [P, d_m]

            mb_md = F.linear(h_star_act, w_mb_md_w_f, w_mb_md_b_f)  # [P, 1 + D] fused GEMM!
            beta_m = 0.55 + 0.30 * torch.sigmoid(mb_md[:, :1])      # [P, 1] in [0.55, 0.85]
            delta_m = 0.12 * torch.tanh(mb_md[:, 1:])               # [P, D]
            s_comb = (
                self.slot_keep_max * (torch.sqrt(beta_m) * s_i_star + torch.sqrt(1.0 - beta_m) * s_j_star)
                + delta_m
            )
            s_merged = _project_closed_unit_ball(s_comb, max_norm=0.995, eps=self.eps)  # [P, D]

            # Bounded Probabilistic-OR occupancy for merged parent slot u* (capped at 0.90)
            rho_or = (rho_i_star + rho_j_star - rho_i_star * rho_j_star).clamp(self.occ_min, 0.90)  # [P]

            # Write-Before-Merge eviction signal (G2 -> WS-4 Hippocampus): strictly supported on (u*, v*)
            evict_intensity = (sigma_full.unsqueeze(1) * (1.0 - g_assim)) * oh_uv  # [P, K]
            evict_weight = torch.where(valid_b.unsqueeze(1), evict_intensity, torch.zeros_like(evict_intensity))

            # Gate C diagnostic: empty-slot direct write indicator on steps with an available empty slot
            empty_write = (
                valid_b.float()
                * has_empty_slot
                * (g_assim.squeeze(-1) < 0.5).float()
                * (sigma_full < 0.5).float()
            )
            has_empty_valid = valid_b.float() * has_empty_slot

            w_u_pre: Optional[torch.Tensor] = None
            w_v_pre: Optional[torch.Tensor] = None
            if need_grad or torch.compiler.is_compiling():
                if w_assim is None:
                    w_assim = F.one_hot(k_star, num_classes=K).float()
                if w_pair is None:
                    w_pair = F.one_hot(win_p, num_classes=self.num_pairs).float()
                w_u_pre = torch.matmul(w_pair, u_oh_f)
                w_v_pre = torch.matmul(w_pair, v_oh_f)
                fused_state = fused_carrier_state_update_autograd(
                    slots_pre=slots_pre,
                    edges_pre=edges_pre,
                    occ_pre=occ_pre,
                    pinned_pre=pinned_pre,
                    rho_tilde=rho_tilde,
                    u_in_f=u_in_f,
                    s_merged=s_merged,
                    lam=lam,
                    e_out_cand=e_out_cand,
                    e_in_cand=e_in_cand,
                    w_assim=w_assim,
                    w_u=w_u_pre,
                    w_v=w_v_pre,
                    k_star=k_star,
                    k_cold=k_cold,
                    u_star=u_star,
                    v_star=v_star,
                    g_assim=g_assim,
                    sigma_full=sigma_full,
                    rho_or=rho_or,
                    eta_e=eta_e,
                    valid_b=valid_b,
                    pin_trig=pin_trig,
                    pin_enabled=self.pin_enabled,
                    occ_min=self.occ_min,
                    occ_max=self.occ_max,
                    write_occ=self.write_occ,
                    edge_decay=self.edge_decay,
                    eps=self.eps,
                )
            else:
                # Kernel 5 fast path (CUDA + Triton inference): collapses 25+ Stage 1/2A/2B/Pin/Freeze ops into 2 kernels
                fused_state = fused_carrier_state_update(
                    slots_pre=slots_pre,
                    edges_pre=edges_pre,
                    occ_pre=occ_pre,
                    pinned_pre=pinned_pre,
                    rho_tilde=rho_tilde,
                    u_in_f=u_in_f,
                    s_merged=s_merged,
                    lam=lam,
                    e_out_cand=e_out_cand,
                    e_in_cand=e_in_cand,
                    k_star=k_star,
                    k_cold=k_cold,
                    u_star=u_star,
                    v_star=v_star,
                    g_assim=g_assim,
                    sigma_full=sigma_full,
                    rho_or=rho_or,
                    eta_e=eta_e,
                    valid_b=valid_b,
                    pin_trig=pin_trig,
                    pin_enabled=self.pin_enabled,
                    occ_min=self.occ_min,
                    occ_max=self.occ_max,
                    write_occ=self.write_occ,
                    edge_decay=self.edge_decay,
                    eps=self.eps,
                    inplace=bool(allow_inplace and (not self.return_prior)),
                )

            if fused_state is None:
                # Pure PyTorch fallback (CPU / MPS / Triton disabled)
                edges_dec_f = edges_pre.float() * self.edge_decay
                if w_assim is None:
                    w_assim = F.one_hot(k_star, num_classes=K).float()
                if w_pair is None:
                    w_pair = F.one_hot(win_p, num_classes=self.num_pairs).float()
                # Stage 1: Convex closed-ball update on k*: ||lam*s + (1-lam)*u|| <= 1.0 guaranteed, zero RMSNorm
                s_assim_all = lam.unsqueeze(-1) * slots_pre_f + (1.0 - lam.unsqueeze(-1)) * u_in_f.unsqueeze(1)
                slots_s1 = slots_pre_f + w_assim.unsqueeze(-1) * (s_assim_all - slots_pre_f)

                rho_boost = (rho_tilde + 0.35 * (self.occ_max - rho_tilde)).clamp(self.occ_min, self.occ_max)
                occ_s1 = rho_tilde + w_assim * (rho_boost - rho_tilde)

                # Bounded convex edge refresh on assimilated slot k*
                off_diag_f = self.off_diag_mask.float()
                w_a_row = (eta_e * w_assim)[:, :, None, None]  # [P, K, 1, 1]
                w_a_col = (eta_e * w_assim)[:, None, :, None]  # [P, 1, K, 1]
                edges_s1 = (1.0 - w_a_row) * edges_dec_f + w_a_row * e_out_cand.unsqueeze(1)
                edges_s1 = (1.0 - w_a_col) * edges_s1 + w_a_col * e_in_cand.unsqueeze(2)
                edges_s1 = edges_s1 * off_diag_f

                # Branch 2A: Lossless empty-slot direct write into coldest free slot k_cold
                w_cold = F.one_hot(k_cold, num_classes=K).float()  # [P, K]
                slots_empty = slots_pre_f + w_cold.unsqueeze(-1) * (u_in_f.unsqueeze(1) - slots_pre_f)
                occ_empty = rho_tilde + w_cold * (self.write_occ - rho_tilde)

                w_c_row = w_cold[:, :, None, None]
                w_c_col = w_cold[:, None, :, None]
                edges_empty = (1.0 - w_c_row) * edges_dec_f + w_c_row * e_out_cand.unsqueeze(1)
                edges_empty = (1.0 - w_c_col) * edges_empty + w_c_col * e_in_cand.unsqueeze(2)
                edges_empty = edges_empty * off_diag_f

                # Differentiable STE scatter onto (u*, v*)
                w_u = torch.matmul(w_pair, u_oh_f) if w_u_pre is None else w_u_pre  # [P, K]
                w_v = torch.matmul(w_pair, v_oh_f) if w_v_pre is None else w_v_pre  # [P, K]
                w_keep = 1.0 - w_u - w_v                                            # [P, K]

                slots_merge = (
                    w_keep.unsqueeze(-1) * slots_pre_f
                    + w_u.unsqueeze(-1) * s_merged.unsqueeze(1)
                    + w_v.unsqueeze(-1) * u_in_f.unsqueeze(1)
                )
                occ_merge = (
                    rho_tilde
                    + w_u * (rho_or.unsqueeze(1) - rho_tilde)
                    + w_v * (self.write_occ - rho_tilde)
                )

                # Edge contraction & merge for Branch 2B: average incident edges of (i*, j*) into u*,
                # write fresh bilinear edges for freed slot v*, zero self-loops
                idx_i_row = win_i.view(P, 1, 1, 1).expand(P, 1, K, d_r)
                idx_j_row = win_j.view(P, 1, 1, 1).expand(P, 1, K, d_r)
                row_u = 0.5 * (edges_dec_f.gather(1, idx_i_row) + edges_dec_f.gather(1, idx_j_row))  # [P, 1, K, d_r]
                edges_row = (
                    w_keep[:, :, None, None] * edges_dec_f
                    + w_u[:, :, None, None] * row_u
                    + w_v[:, :, None, None] * e_out_cand.unsqueeze(1)
                )
                idx_i_col = win_i.view(P, 1, 1, 1).expand(P, K, 1, d_r)
                idx_j_col = win_j.view(P, 1, 1, 1).expand(P, K, 1, d_r)
                col_u = 0.5 * (edges_row.gather(2, idx_i_col) + edges_row.gather(2, idx_j_col))  # [P, K, 1, d_r]
                edges_merge = (
                    w_keep[:, None, :, None] * edges_row
                    + w_u[:, None, :, None] * col_u
                    + w_v[:, None, :, None] * e_in_cand.unsqueeze(2)
                )
                edges_merge = edges_merge * off_diag_f

                # Smooth interpolation: Stage 1 (assim) vs Stage 2 (empty vs merge)
                sf_s = sigma_full.view(P, 1, 1)
                sf_o = sigma_full.view(P, 1)
                sf_e = sigma_full.view(P, 1, 1, 1)
                slots_s2 = (1.0 - sf_s) * slots_empty + sf_s * slots_merge
                occ_s2 = occ_empty + sf_o * (occ_merge - occ_empty)
                edges_s2 = (1.0 - sf_e) * edges_empty + sf_e * edges_merge

                ga_s = g_assim.view(P, 1, 1)
                ga_o = g_assim
                ga_e = g_assim.view(P, 1, 1, 1)
                slots_upd = ga_s * slots_s1 + (1.0 - ga_s) * slots_s2
                occ_upd = (occ_s2 + ga_o * (occ_s1 - occ_s2)).clamp(self.occ_min, self.occ_max)
                edges_upd = (ga_e * edges_s1 + (1.0 - ga_e) * edges_s2).clamp(-0.9999, 0.9999)

                # Bit-exact preservation of Slot-0 while already pinned (lam_0 = 1.0)
                if self.pin_enabled:
                    pin_slot0_mask = pinned_pre.unsqueeze(1) & (self.slot_idx.unsqueeze(0) == 0)  # [P, K]
                    slots_upd = torch.where(pin_slot0_mask.unsqueeze(-1), slots_pre_f, slots_upd)
                    occ_upd = torch.where(pin_slot0_mask, occ_pre.float(), occ_upd)

                    # Post-update Slot-0 pinning trigger (\x1dE\n -> write graph summary to Slot-0)
                    if pin_trig is not None:
                        do_pin = valid_b & pin_trig.bool() & (~pinned_pre)
                        occ_w = occ_upd / occ_upd.sum(dim=-1, keepdim=True).clamp_min(self.eps)
                        g_sum = torch.einsum("pk,pkd->pd", occ_w, slots_upd)
                        g_sum_proj = (0.92 * g_sum) / torch.sqrt(g_sum.pow(2).sum(dim=-1, keepdim=True) + 0.01)
                        do_pin_s0 = do_pin.unsqueeze(1) & (self.slot_idx.unsqueeze(0) == 0)
                        slots_upd = torch.where(
                            do_pin_s0.unsqueeze(-1), g_sum_proj.unsqueeze(1).expand(P, K, D), slots_upd
                        )
                        occ_pin_val = torch.clamp(occ_upd[:, 0:1], min=0.85).expand(P, K)
                        occ_upd = torch.where(do_pin_s0, occ_pin_val, occ_upd)
                        pinned_next = pinned_pre | do_pin
                    else:
                        pinned_next = pinned_pre
                else:
                    pinned_next = pinned_pre

                # Freeze padded steps (`~seg_valid`) bit-exactly
                slots_next = torch.where(valid_b[:, None, None], slots_upd.to(orig_dtype), slots_pre)
                edges_next = torch.where(valid_b[:, None, None, None], edges_upd.to(orig_dtype), edges_pre)
                occ_next = torch.where(valid_b[:, None], occ_upd.float(), occ_pre.float())
                pinned_next = torch.where(valid_b, pinned_next, pinned_pre)
            else:
                slots_next, edges_next, occ_next, pinned_next = fused_state

        next_state = CarrierGraphState(
            slots=slots_next,
            edges=edges_next,
            occ=occ_next,
            slot0_pinned=pinned_next,
        )
        out_state = next_state if force_return_post else (prior_state if self.return_prior else next_state)
        if return_slot_info:
            is_assim = g_assim.squeeze(-1) >= 0.5
            is_merge = (~is_assim) & (sigma_full >= 0.5)
            slot_star = torch.where(is_assim, k_star, torch.where(is_merge, v_star, k_cold))
            slot_info = {
                "slot_assign": slot_star,
                "win_i": u_star,
                "win_j": v_star,
                "merge_active": is_merge,
                "evict_pair": torch.stack([u_star, v_star], dim=-1),
            }
            return next_state, out_state, evict_weight, slots_pre, empty_write, has_empty_valid, slot_info
        return next_state, out_state, evict_weight, slots_pre, empty_write, has_empty_valid

    def step_single(
        self,
        state: CarrierGraphState,
        x_in: torch.Tensor,
        seg_reset: torch.Tensor,
        seg_valid: torch.Tensor,
        pin_trig: Optional[torch.Tensor] = None,
        unpin_trig: Optional[torch.Tensor] = None,
        hip_inject: Optional[torch.Tensor] = None,
        return_slot_info: bool = False,
        step_ctx: Optional[dict[str, Any]] = None,
    ) -> tuple[Any, ...]:
        """Execute one strictly branchless contractive graph transition step."""
        P = int(x_in.shape[0])
        dev = x_in.device
        orig_dtype = x_in.dtype
        if (
            step_ctx is not None
            and step_ctx.get("batch_size") == P
            and step_ctx.get("device") == dev
            and step_ctx.get("dtype") == orig_dtype
        ):
            u_in_f, e_in_src_f, e_in_dst_f, lam_in_f = self._preproject_inputs(
                x_in, hip_inject=hip_inject, w_in_fused=step_ctx["w_in_fused"]
            )
            init_slots_b = step_ctx["init_slots_b"]
            init_edges_b = step_ctx["init_edges_b"]
            init_occ_b = step_ctx["init_occ_b"]
            init_pinned_b = step_ctx["init_pinned_b"]
            w_slot_fused = step_ctx["w_slot_fused"]
            free_mask_always = step_ctx["free_mask_always"]
            eta_e = step_ctx["eta_e"]
            assim_scale_c = step_ctx["assim_scale_c"]
            lam_sim_gain_c = step_ctx["lam_sim_gain_c"]
            pair_cos_gain_c = step_ctx["pair_cos_gain_c"]
            scorer_fp32 = step_ctx.get("scorer_fp32")
        else:
            u_in_f, e_in_src_f, e_in_dst_f, lam_in_f = self._preproject_inputs(x_in, hip_inject=hip_inject)
            init_slots_b, init_edges_b, init_occ_b, init_pinned_b = self._get_init_tensors(P, dev, orig_dtype)
            w_slot_fused = self._fused_slot_weight(orig_dtype)
            free_mask_always = None
            sc_all = self._build_fp32_scorer_params(dev)
            eta_e, assim_scale_c, lam_sim_gain_c, pair_cos_gain_c = sc_all[:4]
            scorer_fp32 = sc_all[4:]
        return self._step_single_core(
            state,
            u_in_f,
            e_in_src_f,
            e_in_dst_f,
            lam_in_f,
            seg_reset,
            seg_valid,
            orig_dtype=orig_dtype,
            init_slots_b=init_slots_b,
            init_edges_b=init_edges_b,
            init_occ_b=init_occ_b,
            init_pinned_b=init_pinned_b,
            w_slot_fused=w_slot_fused,
            eta_e=eta_e,
            assim_scale_c=assim_scale_c,
            lam_sim_gain_c=lam_sim_gain_c,
            pair_cos_gain_c=pair_cos_gain_c,
            scorer_fp32=scorer_fp32,
            free_mask_always=free_mask_always,
            pin_trig=pin_trig,
            unpin_trig=unpin_trig,
            return_slot_info=return_slot_info,
        )

    def _forward_chunk_preproj(
        self,
        state: CarrierGraphState,
        u_in_chunk: torch.Tensor,
        e_in_src_chunk: torch.Tensor,
        e_in_dst_chunk: torch.Tensor,
        lam_in_chunk: torch.Tensor,
        reset_chunk: torch.Tensor,
        valid_chunk: torch.Tensor,
        pin_chunk: Optional[torch.Tensor] = None,
        unpin_chunk: Optional[torch.Tensor] = None,
        force_return_post: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        CarrierGraphState,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Static-length `C = c_scan` chunk scan on hoisted sequence input projections."""
        P, C = int(u_in_chunk.shape[0]), int(u_in_chunk.shape[1])
        dev = u_in_chunk.device
        orig_dtype = state.slots.dtype

        init_slots_b, init_edges_b, init_occ_b, init_pinned_b = self._get_init_tensors(P, dev, orig_dtype)
        w_slot_fused = self._fused_slot_weight(orig_dtype)
        free_mask_always = None if self.pin_enabled else torch.ones((P, self.k_slots), device=dev, dtype=torch.bool)
        sc_all = self._build_fp32_scorer_params(dev)
        eta_e, assim_scale_c, lam_sim_gain_c, pair_cos_gain_c = sc_all[:4]
        scorer_fp32 = sc_all[4:]

        # Pre-transpose `[C, P, ...]` contiguous once per chunk so every step `t` slice is contiguous!
        u_steps = u_in_chunk.transpose(0, 1).contiguous()
        es_steps = e_in_src_chunk.transpose(0, 1).contiguous()
        ed_steps = e_in_dst_chunk.transpose(0, 1).contiguous()
        lam_steps = lam_in_chunk.transpose(0, 1).contiguous()
        rst_steps = (reset_chunk if reset_chunk.dtype == torch.bool else reset_chunk.bool()).transpose(0, 1).contiguous()
        val_steps = (valid_chunk if valid_chunk.dtype == torch.bool else valid_chunk.bool()).transpose(0, 1).contiguous()
        pin_steps = (
            None
            if pin_chunk is None
            else (pin_chunk if pin_chunk.dtype == torch.bool else pin_chunk.bool()).transpose(0, 1).contiguous()
        )
        unpin_steps = (
            None
            if unpin_chunk is None
            else (unpin_chunk if unpin_chunk.dtype == torch.bool else unpin_chunk.bool()).transpose(0, 1).contiguous()
        )

        slots_arr: list[Optional[torch.Tensor]] = [None] * C
        edges_arr: list[Optional[torch.Tensor]] = [None] * C
        occ_arr: list[Optional[torch.Tensor]] = [None] * C
        ew_arr: list[Optional[torch.Tensor]] = [None] * C
        et_arr: list[Optional[torch.Tensor]] = [None] * C

        cur = state
        ew_num = torch.zeros((), device=dev, dtype=torch.float32)
        ew_den = torch.zeros((), device=dev, dtype=torch.float32)

        for t in range(C):
            p_t = None if pin_steps is None else pin_steps[t]
            u_t = None if unpin_steps is None else unpin_steps[t]
            cur, out_t, ew_t, et_t, is_ew, has_e = self._step_single_core(
                cur,
                u_steps[t],
                es_steps[t],
                ed_steps[t],
                lam_steps[t],
                rst_steps[t],
                val_steps[t],
                orig_dtype=orig_dtype,
                init_slots_b=init_slots_b,
                init_edges_b=init_edges_b,
                init_occ_b=init_occ_b,
                init_pinned_b=init_pinned_b,
                w_slot_fused=w_slot_fused,
                eta_e=eta_e,
                assim_scale_c=assim_scale_c,
                lam_sim_gain_c=lam_sim_gain_c,
                pair_cos_gain_c=pair_cos_gain_c,
                scorer_fp32=scorer_fp32,
                free_mask_always=free_mask_always,
                pin_trig=p_t,
                unpin_trig=u_t,
                # Keep `slots_pre` immutable here because it is returned as `et_t` (`evict_target_seq`)!
                allow_inplace=False,
                force_return_post=force_return_post,
            )
            slots_arr[t] = out_t.slots
            edges_arr[t] = out_t.edges
            occ_arr[t] = out_t.occ
            ew_arr[t] = ew_t
            et_arr[t] = et_t
            ew_num = ew_num + is_ew.sum()
            ew_den = ew_den + has_e.sum()

        slots_seq = torch.stack(slots_arr, dim=1)  # type: ignore[arg-type]
        edges_seq = torch.stack(edges_arr, dim=1)  # type: ignore[arg-type]
        occ_seq = torch.stack(occ_arr, dim=1)      # type: ignore[arg-type]
        evict_w_seq = torch.stack(ew_arr, dim=1)   # type: ignore[arg-type]
        evict_t_seq = torch.stack(et_arr, dim=1)   # type: ignore[arg-type]
        return slots_seq, edges_seq, occ_seq, cur, evict_w_seq, evict_t_seq, ew_num, ew_den

    def forward_chunk(
        self,
        state: CarrierGraphState,
        x_chunk: torch.Tensor,
        reset_chunk: torch.Tensor,
        valid_chunk: torch.Tensor,
        pin_chunk: Optional[torch.Tensor] = None,
        unpin_chunk: Optional[torch.Tensor] = None,
        hip_chunk: Optional[torch.Tensor] = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        CarrierGraphState,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Static-length `C = c_scan` chunk scan passing `torch.compile(fullgraph=True, dynamic=False)`."""
        u_in_c, e_src_c, e_dst_c, lam_c = self._preproject_inputs(x_chunk, hip_inject=hip_chunk)
        st_in = (
            state
            if state.slots.dtype == x_chunk.dtype
            else CarrierGraphState(
                slots=state.slots.to(x_chunk.dtype),
                edges=state.edges.to(x_chunk.dtype),
                occ=state.occ,
                slot0_pinned=state.slot0_pinned,
            )
        )
        return self._forward_chunk_preproj(
            st_in, u_in_c, e_src_c, e_dst_c, lam_c, reset_chunk, valid_chunk, pin_chunk, unpin_chunk
        )

    def _chunk_preproj_ckpt_wrapper(
        self,
        slots: torch.Tensor,
        edges: torch.Tensor,
        occ: torch.Tensor,
        pinned: torch.Tensor,
        u_in_chunk: torch.Tensor,
        e_in_src_chunk: torch.Tensor,
        e_in_dst_chunk: torch.Tensor,
        lam_in_chunk: torch.Tensor,
        reset_chunk: torch.Tensor,
        valid_chunk: torch.Tensor,
        pin_chunk: Optional[torch.Tensor],
        unpin_chunk: Optional[torch.Tensor],
        force_return_post: bool = False,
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
    ]:
        st = CarrierGraphState(slots=slots, edges=edges, occ=occ, slot0_pinned=pinned)
        chunk_fn = (
            self._compiled_forward_chunk_preproj
            if self._compiled_forward_chunk_preproj is not None
            else self._forward_chunk_preproj
        )
        s_seq, e_seq, o_seq, nxt, ew_seq, et_seq, ew_num, ew_den = chunk_fn(
            st,
            u_in_chunk,
            e_in_src_chunk,
            e_in_dst_chunk,
            lam_in_chunk,
            reset_chunk,
            valid_chunk,
            pin_chunk,
            unpin_chunk,
            force_return_post,
        )
        return (
            s_seq,
            e_seq,
            o_seq,
            nxt.slots,
            nxt.edges,
            nxt.occ,
            nxt.slot0_pinned,
            ew_seq,
            et_seq,
            ew_num,
            ew_den,
        )

    def forward_scan(
        self,
        x_seq: torch.Tensor,
        seg_reset: torch.Tensor,
        seg_valid: torch.Tensor,
        init_state: Optional[CarrierGraphState] = None,
        seg_pin_trig: Optional[torch.Tensor] = None,
        seg_unpin_trig: Optional[torch.Tensor] = None,
        hip_inject: Optional[torch.Tensor] = None,
        chunk_size: Optional[int] = None,
        use_checkpoint: bool = False,
        force_return_post: bool = False,
    ) -> CarrierScanOut:
        """Chunked outer loop over `S // c_scan` static chunks returning frozen `CarrierScanOut`."""
        P, S, _ = x_seq.shape
        c_sz = int(self.c_scan if chunk_size is None else chunk_size)
        if S % c_sz != 0:
            raise ValueError(f"Sequence length S={S} must be divisible by chunk_size={c_sz}")

        n_chunks = S // c_sz
        cur = (
            self.init_state(P, device=x_seq.device, dtype=x_seq.dtype)
            if init_state is None
            else init_state
        )
        # Keep chunk-0 state `requires_grad` flags identical to chunk-1..N outputs so `torch.compile`
        # compiles `forward_chunk` strictly ONCE per carrier instance instead of twice.
        if torch.is_grad_enabled() and (
            x_seq.requires_grad or self.init_slots_raw.requires_grad or self.w_in.weight.requires_grad
        ):
            cur = CarrierGraphState(
                slots=cur.slots if cur.slots.requires_grad else cur.slots.detach().requires_grad_(True),
                edges=cur.edges if cur.edges.requires_grad else cur.edges.detach().requires_grad_(True),
                occ=cur.occ if cur.occ.requires_grad else cur.occ.detach().requires_grad_(True),
                slot0_pinned=cur.slot0_pinned,
            )

        slots_chunks: list[Optional[torch.Tensor]] = [None] * n_chunks
        edges_chunks: list[Optional[torch.Tensor]] = [None] * n_chunks
        occ_chunks: list[Optional[torch.Tensor]] = [None] * n_chunks
        ew_chunks: list[Optional[torch.Tensor]] = [None] * n_chunks
        et_chunks: list[Optional[torch.Tensor]] = [None] * n_chunks
        total_ew_num = torch.zeros((), device=x_seq.device, dtype=torch.float32)
        total_ew_den = torch.zeros((), device=x_seq.device, dtype=torch.float32)

        # Hoist all recurrent-state-independent input projections ONCE across the full [P, S, D] grid
        u_in_seq, e_in_src_seq, e_in_dst_seq, lam_in_seq = self._preproject_inputs(x_seq, hip_inject=hip_inject)

        # Allow activation checkpointing whenever gradients are enabled (including frozen-base eval plugin training)
        do_ckpt = bool(use_checkpoint and torch.is_grad_enabled())
        chunk_fn = (
            self._compiled_forward_chunk_preproj
            if self._compiled_forward_chunk_preproj is not None
            else self._forward_chunk_preproj
        )

        for ci in range(n_chunks):
            s0 = ci * c_sz
            s1 = s0 + c_sz
            u_c = u_in_seq[:, s0:s1]
            es_c = e_in_src_seq[:, s0:s1]
            ed_c = e_in_dst_seq[:, s0:s1]
            lm_c = lam_in_seq[:, s0:s1]
            rc = seg_reset[:, s0:s1]
            vc = seg_valid[:, s0:s1]
            pc = None if seg_pin_trig is None else seg_pin_trig[:, s0:s1]
            uc = None if seg_unpin_trig is None else seg_unpin_trig[:, s0:s1]

            if do_ckpt:
                (
                    s_seq,
                    e_seq,
                    o_seq,
                    ns,
                    ne,
                    no,
                    npin,
                    ew_seq,
                    et_seq,
                    ew_num,
                    ew_den,
                ) = torch_checkpoint(
                    self._chunk_preproj_ckpt_wrapper,
                    cur.slots,
                    cur.edges,
                    cur.occ,
                    cur.slot0_pinned,
                    u_c,
                    es_c,
                    ed_c,
                    lm_c,
                    rc,
                    vc,
                    pc,
                    uc,
                    force_return_post,
                    use_reentrant=False,
                )
                cur = CarrierGraphState(slots=ns, edges=ne, occ=no, slot0_pinned=npin)
            else:
                s_seq, e_seq, o_seq, cur, ew_seq, et_seq, ew_num, ew_den = chunk_fn(
                    cur, u_c, es_c, ed_c, lm_c, rc, vc, pc, uc, force_return_post
                )

            slots_chunks[ci] = s_seq
            edges_chunks[ci] = e_seq
            occ_chunks[ci] = o_seq
            ew_chunks[ci] = ew_seq
            et_chunks[ci] = et_seq
            total_ew_num = total_ew_num + ew_num
            total_ew_den = total_ew_den + ew_den

        slots_all = torch.cat(slots_chunks, dim=1)  # type: ignore[arg-type]
        edges_all = torch.cat(edges_chunks, dim=1)  # type: ignore[arg-type]
        occ_all = torch.cat(occ_chunks, dim=1)      # type: ignore[arg-type]
        empty_write_rate = total_ew_num / total_ew_den.clamp_min(1.0)

        emit_evict = self.pin_enabled or self.return_prior
        evict_weight = torch.cat(ew_chunks, dim=1) if emit_evict else None  # type: ignore[arg-type]
        evict_target = torch.cat(et_chunks, dim=1) if emit_evict else None  # type: ignore[arg-type]

        return CarrierScanOut(
            slots_seq=slots_all,
            edges_seq=edges_all,
            occ_seq=occ_all,
            final_state=cur,
            evict_weight=evict_weight,
            evict_target=evict_target,
            empty_write_rate=empty_write_rate,
        )

    # ------------------------------------------------------------------
    # DCPA v4.0 Hierarchical Clause-Stride Carrier (`carrier_stride > 1`)
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_clause_chunk_size(s_clauses: int, max_chunk: int) -> int:
        c = min(int(s_clauses), int(max_chunk))
        while c > 1 and (s_clauses % c) != 0:
            c -= 1
        return max(1, c)

    def forward_scan_strided(
        self,
        x_seq: torch.Tensor,
        seg_reset: torch.Tensor,
        seg_valid: torch.Tensor,
        *,
        stride: int,
        init_state: Optional[CarrierGraphState] = None,
        seg_pin_trig: Optional[torch.Tensor] = None,
        seg_unpin_trig: Optional[torch.Tensor] = None,
        chunk_size: Optional[int] = None,
        use_checkpoint: bool = False,
    ) -> CarrierScanOut:
        """Strictly causal Clause-Stride Carrier scan: cuts serial depth by `stride` (e.g. 8x).

        Every segment `(c, r)` in clause `c` reads the carrier state from the end of clause `c - 1`
        (or clean `init_state` if `c == 0` or a document reset occurred at/before `r` in clause `c`),
        guaranteeing ZERO future leakage and exact parity with O(1) streaming `step_streaming_strided_*`.
        """
        R = int(stride)
        if R <= 1:
            return self.forward_scan(
                x_seq=x_seq,
                seg_reset=seg_reset,
                seg_valid=seg_valid,
                init_state=init_state,
                seg_pin_trig=seg_pin_trig,
                seg_unpin_trig=seg_unpin_trig,
                chunk_size=chunk_size,
                use_checkpoint=use_checkpoint,
            )

        P, S, D = x_seq.shape
        if S % R != 0:
            raise ValueError(f"Sequence length S={S} must be divisible by carrier_stride={R}")
        S_c = S // R
        dev = x_seq.device
        orig_dtype = x_seq.dtype
        K = self.k_slots
        d_r = self.d_r

        valid_c = seg_valid.view(P, S_c, R)
        reset_c = (seg_reset & seg_valid).view(P, S_c, R)
        doc_grp = reset_c.to(torch.int32).cumsum(dim=2)  # [P, S_c, R]
        final_grp = doc_grp[:, :, -1:]                   # [P, S_c, 1]
        pool_mask = valid_c & (doc_grp == final_grp)     # [P, S_c, R] only pool final active doc in clause

        clause_valid = pool_mask.any(dim=2)              # [P, S_c]
        clause_reset = reset_c.any(dim=2)                # [P, S_c]
        pool_f = pool_mask.to(torch.float32)
        clause_x = (
            (x_seq.view(P, S_c, R, D).float() * pool_f.unsqueeze(-1)).sum(dim=2)
            / pool_f.sum(dim=2, keepdim=True).clamp_min(1.0)
        ).to(orig_dtype)

        clause_pin = (
            None
            if seg_pin_trig is None
            else (seg_pin_trig.view(P, S_c, R) & pool_mask).any(dim=2)
        )
        clause_unpin = (
            None
            if seg_unpin_trig is None
            else (seg_unpin_trig.view(P, S_c, R) & pool_mask).any(dim=2)
        )

        eff_c = self._resolve_clause_chunk_size(S_c, self.c_scan if chunk_size is None else int(chunk_size))
        clause_scan = self.forward_scan(
            x_seq=clause_x,
            seg_reset=clause_reset,
            seg_valid=clause_valid,
            init_state=init_state,
            seg_pin_trig=clause_pin,
            seg_unpin_trig=clause_unpin,
            chunk_size=eff_c,
            use_checkpoint=use_checkpoint,
            force_return_post=True,
        )

        # Build strictly causal pre-clause state `[init, post_0, post_1, ..., post_{S_c-2}]`
        init_st = self.init_state(P, device=dev, dtype=orig_dtype) if init_state is None else init_state
        prev_slots = torch.cat([init_st.slots.unsqueeze(1), clause_scan.slots_seq[:, :-1]], dim=1)  # [P, S_c, K, D]
        prev_edges = torch.cat([init_st.edges.unsqueeze(1), clause_scan.edges_seq[:, :-1]], dim=1)  # [P, S_c, K, K, d_r]
        prev_occ = torch.cat([init_st.occ.unsqueeze(1), clause_scan.occ_seq[:, :-1]], dim=1)        # [P, S_c, K]

        # Broadcast [P, S_c, ...] -> [P, S_c, R, ...] via zero-copy expand (zero repeat_interleave)
        # Segments at/after a mid-clause doc reset (`doc_grp > 0`) see clean `init_st`!
        use_prev = doc_grp == 0  # [P, S_c, R]
        init_s_b = init_st.slots.view(P, 1, 1, K, D).expand(P, S_c, R, K, D)
        init_e_b = init_st.edges.view(P, 1, 1, K, K, d_r).expand(P, S_c, R, K, K, d_r)
        init_o_b = init_st.occ.view(P, 1, 1, K).expand(P, S_c, R, K)

        slots_exp = torch.where(
            use_prev.view(P, S_c, R, 1, 1),
            prev_slots.unsqueeze(2).expand(P, S_c, R, K, D),
            init_s_b,
        ).reshape(P, S, K, D)
        edges_exp = torch.where(
            use_prev.view(P, S_c, R, 1, 1, 1),
            prev_edges.unsqueeze(2).expand(P, S_c, R, K, K, d_r),
            init_e_b,
        ).reshape(P, S, K, K, d_r)
        occ_exp = torch.where(
            use_prev.view(P, S_c, R, 1),
            prev_occ.unsqueeze(2).expand(P, S_c, R, K),
            init_o_b,
        ).reshape(P, S, K)

        return CarrierScanOut(
            slots_seq=slots_exp,
            edges_seq=edges_exp,
            occ_seq=occ_exp,
            final_state=clause_scan.final_state,
            evict_weight=None,
            evict_target=None,
            empty_write_rate=clause_scan.empty_write_rate,
        )

    @torch.no_grad()
    def init_clause_stream_state(
        self,
        P: int,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> ClauseCarrierStreamState:
        dev = self.init_slots_raw.device if device is None else device
        return ClauseCarrierStreamState(
            carrier_state=self.init_state(P, device=dev, dtype=dtype),
            clause_sum=torch.zeros((P, self.d_concept), device=dev, dtype=torch.float32),
            clause_count=torch.zeros((P,), device=dev, dtype=torch.int32),
            clause_pin_any=torch.zeros((P,), device=dev, dtype=torch.bool),
            clause_unpin_any=torch.zeros((P,), device=dev, dtype=torch.bool),
            clause_reset_any=torch.zeros((P,), device=dev, dtype=torch.bool),
            seg_in_clause=0,
        )

    @torch.no_grad()
    def get_strided_read_state(
        self,
        stream_state: ClauseCarrierStreamState,
        seg_reset: torch.Tensor,  # [P] bool
    ) -> CarrierGraphState:
        """Return exact strictly-causal carrier state visible to current segment `s` (branchless, zero `.item()`)."""
        cur = stream_state.carrier_state
        P = int(cur.slots.shape[0])
        has_reset = stream_state.clause_reset_any | seg_reset.bool()
        init_st = self.init_state(P, device=cur.slots.device, dtype=cur.slots.dtype)
        m_s = has_reset.view(P, 1, 1)
        m_e = has_reset.view(P, 1, 1, 1)
        m_o = has_reset.view(P, 1)
        return CarrierGraphState(
            slots=torch.where(m_s, init_st.slots, cur.slots),
            edges=torch.where(m_e, init_st.edges, cur.edges),
            occ=torch.where(m_o, init_st.occ, cur.occ),
            slot0_pinned=torch.where(has_reset, init_st.slot0_pinned, cur.slot0_pinned),
        )

    @torch.no_grad()
    def step_streaming_strided_absorb(
        self,
        stream_state: ClauseCarrierStreamState,
        x_in: torch.Tensor,
        seg_reset: torch.Tensor,
        seg_valid: torch.Tensor,
        *,
        stride: int,
        pin_trig: Optional[torch.Tensor] = None,
        unpin_trig: Optional[torch.Tensor] = None,
    ) -> ClauseCarrierStreamState:
        """Absorb one segment into the O(1) clause accumulator and step carrier once every `stride` segments."""
        P = int(x_in.shape[0])
        dev = x_in.device
        R = max(1, int(stride))
        valid_b = seg_valid.bool()
        reset_b = seg_reset.bool() & valid_b
        pin_b = torch.zeros((P,), device=dev, dtype=torch.bool) if pin_trig is None else (pin_trig.bool() & valid_b)
        unpin_b = torch.zeros((P,), device=dev, dtype=torch.bool) if unpin_trig is None else (unpin_trig.bool() & valid_b)

        # Reset clause accumulator if a new document starts at this segment
        c_sum = torch.where(reset_b.unsqueeze(-1), torch.zeros_like(stream_state.clause_sum), stream_state.clause_sum)
        c_cnt = torch.where(reset_b, torch.zeros_like(stream_state.clause_count), stream_state.clause_count)
        c_pin = torch.where(reset_b, torch.zeros_like(stream_state.clause_pin_any), stream_state.clause_pin_any)
        c_unp = torch.where(reset_b, torch.zeros_like(stream_state.clause_unpin_any), stream_state.clause_unpin_any)
        c_rst = stream_state.clause_reset_any | reset_b

        c_sum = torch.where(valid_b.unsqueeze(-1), c_sum + x_in.float(), c_sum)
        c_cnt = torch.where(valid_b, c_cnt + 1, c_cnt)
        c_pin = c_pin | pin_b
        c_unp = c_unp | unpin_b

        next_pos = stream_state.seg_in_clause + 1
        if next_pos < R:
            return ClauseCarrierStreamState(
                carrier_state=stream_state.carrier_state,
                clause_sum=c_sum,
                clause_count=c_cnt,
                clause_pin_any=c_pin,
                clause_unpin_any=c_unp,
                clause_reset_any=c_rst,
                seg_in_clause=next_pos,
            )

        # Clause boundary reached: run ONE carrier step on pooled proposition mean!
        clause_valid = c_cnt > 0
        clause_x = (c_sum / c_cnt.to(torch.float32).clamp_min(1.0).unsqueeze(-1)).to(x_in.dtype)
        next_carrier, _, _, _, _, _ = self.step_single(
            state=stream_state.carrier_state,
            x_in=clause_x,
            seg_reset=c_rst,
            seg_valid=clause_valid,
            pin_trig=c_pin if self.pin_enabled else None,
            unpin_trig=c_unp if self.pin_enabled else None,
        )
        return ClauseCarrierStreamState(
            carrier_state=next_carrier,
            clause_sum=torch.zeros_like(c_sum),
            clause_count=torch.zeros_like(c_cnt),
            clause_pin_any=torch.zeros_like(c_pin),
            clause_unpin_any=torch.zeros_like(c_unp),
            clause_reset_any=torch.zeros_like(c_rst),
            seg_in_clause=0,
        )


__all__ = [
    "ContractiveGraphCarrier",
]
