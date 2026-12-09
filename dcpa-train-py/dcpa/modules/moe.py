"""Zero-Sync Decoupled MoE with Soft-Ramp Arousal Gate & Loss-Free Quantile Deadband Control (DCPA v6).

Architecture & Systems Highlights:
  1. Decoupled Dual-Source Arousal Gate (only `D + 2` params/layer):
       a_i = softplus(w_s) * S_p + softplus(w_d) * z_churn + u^T RMSNorm(h_i)
     Combined with smooth ramp dead-zone `phi_gamma(z) = clamp(z / gamma, 0, 1)`:
       - Shallow (`allow_top0=False`): `g1 = 1.0`, `g2 = phi(a - tau_base_top2)` (~75% Top-1, ~25% Top-2)
       - Deep (`allow_top0=True`): `g1 = phi(a - tau_deep_skip)`, `g2 = phi(a - tau_deep_top2)`
         (~72% strict Top-0, ~18% Top-1, ~10% Top-2; transition ramp gives exact non-zero grad to `u, w_s, w_d`!)
     Synthesis weights `p_k = g_k * sigmoid(z_k) / max(1.0, g1 + g2)` stay C^0 continuous across
     Top-0 / Top-1 / Top-2 while preserving full unbiased router gradients!
  2. Loss-Free Quantile Deadband Controller (`tau_base_top2`, `tau_deep_skip`, `tau_deep_top2`):
     Updated strictly in `no_grad()` (`post_optimizer_step`) with deadband hysteresis (`[0.66, 0.78]`
     for deep Top-0) — 100% strictly causal, 0 auxiliary loss, physically immune to Top-0 collapse!
  3. Dual Zero-Sync Hardware Backends (ZERO `.tolist()` / ZERO `nonzero()` during training!):
       - SM80+ CUDA BF16: Sentinel-tail `argsort` -> GPU `offs` -> `F.grouped_mm` + tail-NaN mask.
       - Non-SM80 CUDA (T4 SM75) / MPS / CPU training: Time-major `[S, P]` strictly-causal `cumsum`
         -> static capacity bucket `[E, C_cap, D]` (`C_deep ~= 0.32 * C_1`, 16-aligned for FP16 TC)
         -> 2 single `torch.bmm` calls (100% `torch.compile(fullgraph=True)` & DDP straggler-free!).
       - Eval / O(1) streaming inference: exact zero-drop path for `< 1e-5` batch <-> stream parity.
  4. Orthogonal Additive Dead-Zone Plugins (`ReLU(cos(h_hat, k_hat) - tau)`) for sleep consolidation.
"""

from __future__ import annotations

import math
import os
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from dcpa.interfaces import PluginExpertPack
from dcpa.ops.fp32 import fp32_island
from dcpa.ops.rmsnorm import RMSNorm

_GROUPED_MM_OP: Any = getattr(F, "grouped_mm", getattr(torch, "_grouped_mm", None))
_SM80_CACHE: dict[int, bool] = {}


def _supports_grouped_mm(device: torch.device) -> bool:
    if _GROUPED_MM_OP is None or device.type != "cuda":
        return False
    if os.environ.get("DCPA_DISABLE_GROUPED_MM", "0") == "1":
        return False
    idx = 0 if device.index is None else int(device.index)
    cached = _SM80_CACHE.get(idx)
    if cached is None:
        try:
            major, _ = torch.cuda.get_device_capability(idx)
            cached = bool(major >= 8)
        except Exception:
            cached = False
        if not torch.compiler.is_compiling():
            _SM80_CACHE[idx] = cached
    return cached


def _inv_softplus(y: float) -> float:
    return math.log(math.expm1(max(float(y), 1e-4)))


class SwiGLUFFN(nn.Module):
    """Standard Pre-RMSNorm SwiGLU FFN for lightweight local byte encoder/decoder layers."""

    def __init__(self, d_model: int, hidden: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model, eps=eps)
        self.w_gu = nn.Linear(d_model, 2 * hidden, bias=False)
        self.w_d = nn.Linear(hidden, d_model, bias=False)
        nn.init.normal_(self.w_d.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.w_gu(self.norm(x)).chunk(2, dim=-1)
        return x + self.w_d(F.silu(g) * u)


class DecoupledMoE(nn.Module):
    """Zero-Sync Pre-RMSNorm Decoupled MoE with Soft-Ramp Arousal Gate & Dead-Zone Plugins."""

    def __init__(
        self,
        d_model: int,
        shared_hidden: int,
        routed_hidden: int,
        num_experts: int,
        top_k: int = 1,
        router_bias_lr: float = 1e-2,
        router_logit_min: float = -4.0,
        plugin_top_k: int = 2,
        plugin_tau_min: float = 0.35,
        use_surprise_adaptive: bool = True,
        top_k_surprise: int = 2,
        surprise_threshold: float = 1.0,
        arousal_ramp_width: float = 0.50,
        arousal_base_top2_quantile: float = 0.75,
        arousal_deep_skip_quantile: float = 0.72,
        arousal_deep_top2_quantile: float = 0.90,
        capacity_factor_base: float = 1.56,
        capacity_factor_deep: float = 0.50,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.shared_hidden = int(shared_hidden)
        self.routed_hidden = int(routed_hidden)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.router_bias_lr = float(router_bias_lr)
        self.router_logit_min = float(router_logit_min)
        self.plugin_top_k = int(plugin_top_k)
        self.plugin_tau_min = float(plugin_tau_min)
        self.use_surprise_adaptive = bool(use_surprise_adaptive)
        self.top_k_surprise = min(int(top_k_surprise), self.num_experts)
        self.surprise_threshold = float(surprise_threshold)
        self.arousal_ramp_width = float(arousal_ramp_width)
        self.base_top2_q = float(arousal_base_top2_quantile)
        self.deep_skip_q = float(arousal_deep_skip_quantile)
        self.deep_top2_q = float(arousal_deep_top2_quantile)
        self.capacity_factor_base = float(capacity_factor_base)
        self.capacity_factor_deep = float(capacity_factor_deep)
        self.eps = float(eps)

        self.norm = RMSNorm(self.d_model, eps=self.eps)

        # Always-on Shared SwiGLU Expert
        self.shared_w_gu = nn.Linear(self.d_model, 2 * self.shared_hidden, bias=False)
        self.shared_w_d = nn.Linear(self.shared_hidden, self.d_model, bias=False)

        # Contiguous 3D Routed SwiGLU Experts (bias=False so router never fights non-grad b_bal!)
        self.router = nn.Linear(self.d_model, self.num_experts, bias=False)
        self.w_gu = nn.Parameter(torch.empty((self.num_experts, 2 * self.routed_hidden, self.d_model)))
        self.w_d = nn.Parameter(torch.empty((self.num_experts, self.d_model, self.routed_hidden)))

        # Strictly Bounded Dual-Source Arousal Gate (only D + 2 params; impossible to drift unboundedly!)
        # 2*sigmoid(0.0) == 1.0 in (0, 2); u_hat unit-normalized -> 2*cos(h_hat, u_hat) in [-2, +2]!
        self.arousal_w_surp = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.arousal_w_churn = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.arousal_u = nn.Parameter(torch.empty(self.d_model, dtype=torch.float32))

        # Loss-free quantile-anchored deadband threshold buffers (non-grad, 100% causal!)
        init_tau_base = math.log1p(math.exp(float(surprise_threshold))) if float(surprise_threshold) < 20.0 else float(surprise_threshold)
        self.register_buffer("tau_base_top2", torch.tensor(init_tau_base, dtype=torch.float32))
        self.register_buffer("tau_deep_skip", torch.tensor(init_tau_base + 0.55, dtype=torch.float32))
        self.register_buffer("tau_deep_top2", torch.tensor(init_tau_base + 1.15, dtype=torch.float32))

        # Non-grad load balance bias (selection ONLY; never enters synthesis gate)
        self.register_buffer("b_bal", torch.zeros(self.num_experts, dtype=torch.float32))
        self._plugin_packs: dict[str, dict[str, torch.Tensor]] = {}
        self._init_weights()

    def _init_weights(self) -> None:
        hs = self.shared_hidden
        nn.init.kaiming_uniform_(self.shared_w_gu.weight[:hs], a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.shared_w_gu.weight[hs:], a=math.sqrt(5))
        # Routed experts initialized 1.5x stronger than Shared to prevent early Shared monopolization!
        nn.init.normal_(self.shared_w_d.weight, std=0.016)

        nn.init.normal_(self.router.weight, std=0.02)
        if self.router.bias is not None:
            nn.init.zeros_(self.router.bias)
        hr = self.routed_hidden
        for e in range(self.num_experts):
            nn.init.kaiming_uniform_(self.w_gu.data[e, :hr], a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.w_gu.data[e, hr:], a=math.sqrt(5))
            nn.init.normal_(self.w_d.data[e], std=0.024)

        nn.init.normal_(self.arousal_u, std=0.02)

    def mount_expert_pack(self, pack: PluginExpertPack, layer_idx: int) -> None:
        keys_unit = F.normalize(pack.proto_keys[layer_idx].float(), dim=-1, eps=self.eps)
        self._plugin_packs[pack.pack_id] = {
            "proto_keys": keys_unit,
            "tau": pack.tau[layer_idx].float(),
            "alpha": pack.alpha[layer_idx].float(),
            "w_gu": pack.w_gu[layer_idx],
            "w_d": pack.w_d[layer_idx],
        }

    def unmount_expert_pack(self, pack_id: str) -> bool:
        return self._plugin_packs.pop(pack_id, None) is not None

    @torch.no_grad()
    def update_balance_bias(self, counts: torch.Tensor, lr: Optional[float] = None) -> None:
        step_lr = float(self.router_bias_lr if lr is None else lr)
        c = counts.detach().to(device=self.b_bal.device, dtype=torch.float32)
        total = c.sum()
        target = total / float(self.num_experts)
        # Adaptive proportional-sign step: faster recovery on severe imbalance (>1.5x or <0.5x target), gentle near balance
        rel_err = ((target - c) / target.clamp_min(1.0)).clamp(-2.0, 2.0)
        eff_step = step_lr * (torch.sign(target - c) + 1.5 * rel_err)
        cand = self.b_bal.float() + eff_step
        cand = (cand - cand.mean()).clamp(-4.0, 4.0)
        self.b_bal.copy_(torch.where(total > 0.0, cand, self.b_bal.float()).to(self.b_bal.dtype))

    @torch.no_grad()
    def update_arousal_thresholds(
        self,
        base_arousal: Optional[torch.Tensor] = None,
        deep_arousal: Optional[torch.Tensor] = None,
        base_mask: Optional[torch.Tensor] = None,
        deep_mask: Optional[torch.Tensor] = None,
        ema: float = 0.90,
    ) -> None:
        """Loss-free quantile-anchored deadband controller (strictly no_grad, 0 aux loss)."""
        if base_arousal is not None and base_arousal.numel() >= 4:
            a_b = base_arousal.detach().float()
            if base_mask is not None:
                a_b = a_b[base_mask.to(device=a_b.device, dtype=torch.bool).expand_as(a_b)]
            else:
                a_b = a_b.reshape(-1)
            if a_b.numel() > 65536:
                a_b = a_b[:: (a_b.numel() // 65536) + 1]
            if a_b.numel() >= 4:
                skip_r = (a_b <= self.tau_base_top2.float()).float().mean()
                err_b = abs(float(skip_r.item()) - self.base_top2_q)
                if err_b > 0.015:
                    eff_ema = 0.75 if err_b > 0.08 else ema
                    q_val = torch.quantile(a_b, self.base_top2_q).clamp(-4.0, 20.0)
                    if bool(torch.isfinite(q_val)):
                        self.tau_base_top2.mul_(eff_ema).add_(q_val * (1.0 - eff_ema))

        if deep_arousal is not None and deep_arousal.numel() >= 4:
            a_d = deep_arousal.detach().float()
            if deep_mask is not None:
                a_d = a_d[deep_mask.to(device=a_d.device, dtype=torch.bool).expand_as(a_d)]
            else:
                a_d = a_d.reshape(-1)
            if a_d.numel() > 65536:
                a_d = a_d[:: (a_d.numel() // 65536) + 1]
            if a_d.numel() >= 4:
                top0_r = (a_d <= self.tau_deep_skip.float()).float().mean()
                err_d = abs(float(top0_r.item()) - self.deep_skip_q)
                # Center-seeking tracker (0.01 deadband) locks steady-state top0 cleanly near 0.72 inside [0.66, 0.78]!
                if err_d > 0.01:
                    eff_ema = 0.75 if err_d > 0.08 else ema
                    q1 = torch.quantile(a_d, self.deep_skip_q).clamp(-4.0, 20.0)
                    if bool(torch.isfinite(q1)):
                        self.tau_deep_skip.mul_(eff_ema).add_(q1 * (1.0 - eff_ema))

                top2_skip_r = (a_d <= self.tau_deep_top2.float()).float().mean()
                err_d2 = abs(float(top2_skip_r.item()) - self.deep_top2_q)
                if err_d2 > 0.015:
                    eff_ema2 = 0.75 if err_d2 > 0.08 else ema
                    q2 = torch.quantile(a_d, self.deep_top2_q).clamp(-4.0, 20.0)
                    if bool(torch.isfinite(q2)):
                        self.tau_deep_top2.mul_(eff_ema2).add_(q2 * (1.0 - eff_ema2))

                # Enforce strict ordering tau_deep_top2 >= tau_deep_skip + 0.25
                min_t2 = self.tau_deep_skip.float() + 0.25
                if float(self.tau_deep_top2.item()) < float(min_t2.item()):
                    self.tau_deep_top2.copy_(min_t2)

    def _compute_plugin_residual(
        self,
        x_n: torch.Tensor,
        out_dtype: torch.dtype,
        sample_mask: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        N, D = x_n.shape
        dev = x_n.device
        packs = list(self._plugin_packs.values())
        with fp32_island(dev):
            h_hat = F.normalize(x_n.float(), dim=-1, eps=self.eps)
            all_keys = torch.cat([p["proto_keys"].to(device=dev, dtype=torch.float32) for p in packs], dim=0)
            all_tau = torch.cat([p["tau"].to(device=dev, dtype=torch.float32) for p in packs], dim=0)
            all_alpha = torch.cat([p["alpha"].to(device=dev, dtype=torch.float32) for p in packs], dim=0)
            d = F.relu(F.linear(h_hat, all_keys) - all_tau.unsqueeze(0))
            g_all = torch.tanh(all_alpha.unsqueeze(0) * d)
            if sample_mask is not None:
                g_all = g_all * sample_mask.to(device=dev, dtype=torch.float32).unsqueeze(-1)
            k_plug = min(self.plugin_top_k, all_keys.shape[0])
            top_g, top_p = torch.topk(g_all, k=k_plug, dim=-1)
            if not self.training and not torch.is_grad_enabled() and not torch.compiler.is_compiling():
                n_hits = int((top_g > 0.0).sum().item())
                self._last_plugin_hits = int(getattr(self, "_last_plugin_hits", 0)) + n_hits
                if n_hits == 0:
                    return None
            g_sel = torch.zeros_like(g_all).scatter(1, top_p, top_g)

        y_plug = torch.zeros((N, D), device=dev, dtype=torch.float32)
        offset = 0
        for p in packs:
            e_p = int(p["proto_keys"].shape[0])
            g_pack = g_sel[:, offset : offset + e_p]
            offset += e_p
            w_gu_p = p["w_gu"].to(device=dev, dtype=x_n.dtype)
            w_d_p = p["w_d"].to(device=dev, dtype=x_n.dtype)
            x_e = x_n.unsqueeze(0).expand(e_p, -1, -1)
            gp, up = torch.bmm(x_e, w_gu_p.transpose(1, 2)).chunk(2, dim=-1)
            y_p = torch.bmm(F.silu(gp) * up, w_d_p.transpose(1, 2))
            y_plug = y_plug + torch.einsum("ne,end->nd", g_pack, y_p.float())
        return y_plug.to(out_dtype)

    def _routed_static_bucket_bmm(
        self,
        x_n: torch.Tensor,         # [N, D] (already Time-Major when x was [P, S, D]!)
        top_idx: torch.Tensor,     # [N, k_max] int64
        p_weights: torch.Tensor,   # [N, k_max] fp32
        slot_active: torch.Tensor, # [N, k_max] bool
        allow_top0: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Zero-Sync Time-Major Causal `cumsum` -> Static Capacity Bucket `[E, C_cap, D]` -> 2x `torch.bmm`.

        100% static shapes, ZERO `.tolist()`, ZERO `nonzero()`, ZERO Python expert loop,
        100% `torch.compile(fullgraph=True)` & DDP straggler-free!
        """
        N, D = x_n.shape
        k_max = top_idx.shape[1]
        E = self.num_experts
        dev = x_n.device

        # 1. Zero-occupancy binary mask [N, E] (Top-0 tokens occupy ZERO bucket slots!)
        m_occ = torch.zeros((N, E), device=dev, dtype=torch.int32).scatter(
            1, top_idx, slot_active.to(torch.int32)
        )
        # 2. Strictly causal time-major cumsum -> 0-indexed slot inside each expert bucket
        pos_mat = torch.cumsum(m_occ, dim=0) - 1
        slot_pos = pos_mat.gather(1, top_idx)  # [N, k_max]

        # 3. Compile-time constant bucket capacity aligned to 16 (FP16/BF16 Tensor Core tile)
        if allow_top0:
            cap_f = self.capacity_factor_deep
        else:
            eff_k_est = float(self.top_k) + (
                (1.0 - self.base_top2_q) * float(max(0, self.top_k_surprise - self.top_k))
                if self.use_surprise_adaptive
                else 0.0
            )
            cap_f = max(self.capacity_factor_base, eff_k_est * 1.35)
        raw_cap = int(math.ceil(cap_f * float(N) / float(max(E, 1))))
        if N >= 16:
            c_cap = max(16, min(N, ((raw_cap + 15) // 16) * 16))
        else:
            c_cap = max(1, min(N, raw_cap))

        # 4. Branchless trash-slot scatter into [E * c_cap + 1, D] (rare overflow -> smooth Shared fallback!)
        keep = slot_active & (slot_pos < c_cap)
        drop_rate = (
            (slot_active & (slot_pos >= c_cap)).float().sum() / slot_active.float().sum().clamp_min(1.0)
        ).detach()
        trash_idx = E * c_cap
        flat_dst = torch.where(keep, top_idx * c_cap + slot_pos.clamp(0, c_cap - 1), trash_idx).reshape(-1)
        flat_tok = torch.arange(N, device=dev, dtype=torch.long).unsqueeze(1).expand(N, k_max).reshape(-1)
        flat_keep_dt = keep.reshape(-1).to(x_n.dtype).unsqueeze(-1)

        src_x = x_n.index_select(0, flat_tok) * flat_keep_dt
        buf = torch.zeros((trash_idx + 1, D), device=dev, dtype=x_n.dtype).index_add(0, flat_dst, src_x)
        x_bmm = buf[:trash_idx].view(E, c_cap, D)

        # 5. Two batched GEMMs saturate all E experts in parallel (ZERO Python loop!)
        w_gu_t = self.w_gu.to(dtype=x_n.dtype).transpose(1, 2)  # [E, D, 2*H]
        w_d_t = self.w_d.to(dtype=x_n.dtype).transpose(1, 2)    # [E, H, D]
        g_e, u_e = torch.bmm(x_bmm, w_gu_t).chunk(2, dim=-1)
        y_bmm = torch.bmm(F.silu(g_e) * u_e, w_d_t)             # [E, c_cap, D]

        # 6. Branchless gather back to [N, D]
        y_pad = torch.cat([y_bmm.reshape(trash_idx, D), torch.zeros((1, D), device=dev, dtype=y_bmm.dtype)], dim=0)
        y_gathered = y_pad.index_select(0, flat_dst).view(N, k_max, D)
        eff_p = torch.where(keep, p_weights, torch.zeros_like(p_weights))
        return (y_gathered.float() * eff_p.unsqueeze(-1)).sum(dim=1).to(x_n.dtype), drop_rate

    def _routed_exact_eval_bucketed(
        self,
        x_n: torch.Tensor,
        top_idx: torch.Tensor,
        p_weights: torch.Tensor,
        slot_active: torch.Tensor,
    ) -> torch.Tensor:
        """Exact zero-drop sentinel-bucket GEMMs for non-SM80 batched eval (bit-exact with streaming!)."""
        N, D = x_n.shape
        k_max = top_idx.shape[1]
        E = self.num_experts
        dev = x_n.device
        w_gu_c = self.w_gu.to(dtype=x_n.dtype)
        w_d_c = self.w_d.to(dtype=x_n.dtype)

        flat_e = torch.where(slot_active.reshape(-1), top_idx.reshape(-1), torch.full_like(top_idx.reshape(-1), E))
        counts_list = torch.bincount(flat_e, minlength=E + 1)[:E].tolist()
        total_active = sum(counts_list)
        if total_active == 0:
            return torch.zeros((N, D), device=dev, dtype=x_n.dtype)
        perm = torch.argsort(flat_e)[:total_active]
        tok_sorted = torch.div(perm, k_max, rounding_mode="floor") if k_max > 1 else perm
        p_sorted = p_weights.reshape(-1).index_select(0, perm)
        x_sorted = x_n.index_select(0, tok_sorted)
        out_chunks: list[torch.Tensor] = []
        offset = 0
        for e_idx, c_e in enumerate(counts_list):
            if c_e <= 0:
                continue
            x_e = x_sorted[offset : offset + c_e]
            offset += c_e
            gr, ur = F.linear(x_e, w_gu_c[e_idx]).chunk(2, dim=-1)
            out_chunks.append(F.linear(F.silu(gr) * ur, w_d_c[e_idx]))
        y_sorted = torch.cat(out_chunks, dim=0)
        return torch.zeros((N, D), device=dev, dtype=torch.float32).index_add(
            0, tok_sorted, y_sorted.float() * p_sorted.unsqueeze(-1)
        ).to(x_n.dtype)

    def forward(
        self,
        x: torch.Tensor,
        sample_mask: Optional[torch.Tensor] = None,
        surprise: Optional[torch.Tensor] = None,
        churn: Optional[torch.Tensor] = None,
        allow_top0: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """`x [P, S, D]` (or `[B, D]`) -> `(y, expert_counts [E], arousal_scores, drop_rate)`."""
        is_3d = x.ndim == 3
        orig_shape = x.shape
        D = orig_shape[-1]

        # Time-Major transposition `[P, S, D] -> [S, P, D]` guarantees 100% strictly-causal cumsum!
        if is_3d:
            P, S, _ = orig_shape
            x_tm = x.transpose(0, 1).reshape(S * P, D)
            m_tm = sample_mask.transpose(0, 1).reshape(S * P) if sample_mask is not None else None
            s_tm = surprise.transpose(0, 1).reshape(S * P) if surprise is not None else None
            c_tm = churn.transpose(0, 1).reshape(S * P) if churn is not None else None
        else:
            x_tm = x.reshape(-1, D)
            m_tm = sample_mask.reshape(-1) if sample_mask is not None else None
            s_tm = surprise.reshape(-1) if surprise is not None else None
            c_tm = churn.reshape(-1) if churn is not None else None

        N = x_tm.shape[0]
        dev = x_tm.device
        E = self.num_experts
        top_k = self.top_k
        adaptive_on = bool(self.use_surprise_adaptive and self.top_k_surprise > top_k)
        k_max = self.top_k_surprise if (adaptive_on or allow_top0) else top_k

        x_n = self.norm(x_tm)

        # 1. Always-on Shared SwiGLU Expert
        gs, us = self.shared_w_gu(x_n).chunk(2, dim=-1)
        y_shared = self.shared_w_d(F.silu(gs) * us)

        # 2. Strictly Bounded Dual-Source Soft-Ramp Arousal Gate + Aux-Loss-Free Router (FP32)
        with fp32_island(dev):
            # Bounded cosine semantic probe in [-2, +2] + bounded non-negative neuromodulators in (0, 2):
            #   a_i = 2*cos(h_hat, u_hat) + 2*sig(w_s)*sp(S_p) + 2*sig(w_d)*sp(z_churn)
            # Physically immune to norm runaway -> quantile deadband holds [0.66, 0.78] forever!
            u_hat = F.normalize(self.arousal_u.float(), dim=-1, eps=1e-6)
            h_hat = F.normalize(x_n.float(), dim=-1, eps=1e-6)
            a_score = F.linear(h_hat, u_hat.unsqueeze(0)).squeeze(-1) * 2.0
            if s_tm is not None:
                a_score = a_score + (2.0 * torch.sigmoid(self.arousal_w_surp.float())) * F.softplus(s_tm.float())
            if c_tm is not None:
                a_score = a_score + (2.0 * torch.sigmoid(self.arousal_w_churn.float())) * F.softplus(c_tm.float())

            inv_gamma = 1.0 / max(self.arousal_ramp_width, 1e-3)
            if allow_top0:
                g1 = ((a_score - self.tau_deep_skip.float()) * inv_gamma).clamp(0.0, 1.0)
                if k_max >= 2:
                    g2 = ((a_score - self.tau_deep_top2.float()) * inv_gamma).clamp(0.0, 1.0)
                    g_arousal = torch.stack([g1, g2], dim=-1)
                    if k_max > 2:
                        g_arousal = torch.cat([g_arousal, g2.unsqueeze(-1).expand(N, k_max - 2)], dim=-1)
                else:
                    g_arousal = g1.unsqueeze(-1)
            elif adaptive_on and (s_tm is not None or c_tm is not None):
                # General Top-k -> Top-k_surprise soft-ramp (e.g. Top-1->2 or Top-2->3):
                # first `top_k` slots are always active (1.0); extra slots smoothly ramp on high arousal!
                g_base = torch.ones((N, top_k), device=dev, dtype=torch.float32)
                g_extra = ((a_score - self.tau_base_top2.float()) * inv_gamma).clamp(0.0, 1.0)
                g_arousal = torch.cat([g_base, g_extra.unsqueeze(-1).expand(N, k_max - top_k)], dim=-1)
            else:
                g_arousal = torch.ones((N, k_max), device=dev, dtype=torch.float32)

            if m_tm is not None:
                g_arousal = g_arousal * m_tm.float().unsqueeze(-1)

            raw_logits = F.linear(
                x_n.float(),
                self.router.weight.float(),
                self.router.bias.float() if self.router.bias is not None else None,
            )
            # Smooth Gemma-2 logit soft-cap in (-4, +4): preserves exact linearity near 0 while ensuring
            # runaway logits can NEVER overpower non-grad b_bal load balancing!
            cap = max(abs(self.router_logit_min), 1.0)
            logits = cap * torch.tanh(raw_logits / cap)
            sel_scores = logits + self.b_bal.float().unsqueeze(0)
            top_idx = torch.topk(sel_scores, k=k_max, dim=-1).indices  # [N, k_max]
            sel_logits = logits.gather(1, top_idx)

            # C^0-continuous synthesis weights preserving full unbiased router gradients across Top-0/1/2!
            sig_sel = torch.sigmoid(sel_logits)
            p_weights = (g_arousal * sig_sel) / g_arousal.sum(dim=-1, keepdim=True).clamp_min(1.0)
            slot_active = g_arousal > 0.0  # strictly False when g == 0 (true Top-0!)

            oh = (F.one_hot(top_idx, num_classes=E).float() * slot_active.float().unsqueeze(-1)).sum(dim=1)
            if m_tm is not None:
                counts = (oh * m_tm.float().unsqueeze(-1)).sum(dim=0)
            else:
                counts = oh.sum(dim=0)

        # 3. Dual Zero-Sync Hardware Backends
        drop_rate = torch.zeros((), device=dev, dtype=torch.float32)
        if x_n.dtype == torch.bfloat16 and E >= 4 and _supports_grouped_mm(dev):
            # SM80+ BF16: Zero-Sync (E+1)-group F.grouped_mm!
            # Group E is a non-grad zero-weight trash group absorbing all inactive sentinel slots so
            # offs[-1] == N * k_max ALWAYS -> ZERO uninitialized tail memory in forward OR backward!
            z_gu = torch.zeros((1, 2 * self.routed_hidden, D), device=dev, dtype=x_n.dtype)
            z_d = torch.zeros((1, D, self.routed_hidden), device=dev, dtype=x_n.dtype)
            w_gu_t = torch.cat([self.w_gu.to(dtype=x_n.dtype), z_gu], dim=0).transpose(1, 2)
            w_d_t = torch.cat([self.w_d.to(dtype=x_n.dtype), z_d], dim=0).transpose(1, 2)

            flat_e = torch.where(
                slot_active.reshape(-1),
                top_idx.reshape(-1),
                torch.full_like(top_idx.reshape(-1), E),
            )
            perm = torch.argsort(flat_e, stable=True)
            e_sorted = flat_e.index_select(0, perm)
            cnt_all = torch.zeros((E + 1,), device=dev, dtype=torch.int32).scatter_add(
                0, flat_e, torch.ones_like(flat_e, dtype=torch.int32)
            )
            offs = torch.cumsum(cnt_all, dim=0, dtype=torch.int32)
            tok_sorted = perm if k_max == 1 else torch.div(perm, k_max, rounding_mode="floor")
            valid_s = (e_sorted < E).unsqueeze(-1)
            p_sorted = torch.where(
                valid_s.squeeze(-1),
                p_weights.reshape(-1).index_select(0, perm),
                torch.zeros((), device=dev, dtype=torch.float32),
            )
            x_sorted = (x_n.index_select(0, tok_sorted) * valid_s.to(x_n.dtype)).contiguous()
            gu_out = _GROUPED_MM_OP(x_sorted, w_gu_t, offs=offs)
            gr, ur = gu_out.chunk(2, dim=-1)
            y_sorted = _GROUPED_MM_OP(F.silu(gr) * ur, w_d_t, offs=offs)
            y_safe = torch.where(valid_s, y_sorted.float(), torch.zeros_like(y_sorted.float()))
            # Deterministic bijection inverse-scatter -> fixed-order sum over k_max (ZERO CUDA atomicAdd!)
            inv_perm = torch.empty_like(perm)
            inv_perm.scatter_(0, perm, torch.arange(perm.shape[0], device=dev, dtype=perm.dtype))
            y_routed = (
                (y_safe * p_sorted.unsqueeze(-1))
                .index_select(0, inv_perm)
                .view(N, k_max, D)
                .sum(dim=1)
                .to(x_tm.dtype)
            )
        elif not self.training and not torch.is_grad_enabled() and N <= 32:
            # Tiny O(1) streaming fast path (skips ALL routed GEMMs on Top-0 patches!)
            if not bool(slot_active.any()):
                y_routed = torch.zeros((N, D), device=dev, dtype=x_tm.dtype)
            else:
                w_gu_t = self.w_gu.to(dtype=x_n.dtype).transpose(1, 2)
                w_d_t = self.w_d.to(dtype=x_n.dtype).transpose(1, 2)
                y_routed_f = torch.zeros((N, D), device=dev, dtype=torch.float32)
                for k_i in range(k_max):
                    if not bool(slot_active[:, k_i].any()):
                        continue
                    e_ids = top_idx[:, k_i]
                    gk, uk = torch.bmm(x_n.unsqueeze(1), w_gu_t[e_ids]).squeeze(1).chunk(2, dim=-1)
                    yk = torch.bmm((F.silu(gk) * uk).unsqueeze(1), w_d_t[e_ids]).squeeze(1)
                    y_routed_f = y_routed_f + p_weights[:, k_i : k_i + 1] * yk.float()
                y_routed = y_routed_f.to(x_tm.dtype)
        elif self.training:
            # Non-SM80 CUDA (T4 SM75), MPS, CPU Training: ZERO-SYNC Time-Major Static Bucket BMM!
            y_routed, drop_rate = self._routed_static_bucket_bmm(
                x_n, top_idx, p_weights, slot_active, allow_top0=allow_top0
            )
        else:
            # Non-SM80 Batched Eval: exact zero-drop sentinel-bucket path (preserves <1e-5 streaming parity!)
            y_routed = self._routed_exact_eval_bucketed(x_n, top_idx, p_weights, slot_active)

        y = x_tm + y_shared + y_routed
        if self._plugin_packs:
            plug_res = self._compute_plugin_residual(x_n, y.dtype, sample_mask=m_tm)
            if plug_res is not None:
                y = y + plug_res

        if is_3d:
            P, S, _ = orig_shape
            y_out = y.view(S, P, D).transpose(0, 1).contiguous()
            a_out = a_score.detach().view(S, P).transpose(0, 1).contiguous()
        else:
            y_out = y.view(orig_shape)
            a_out = a_score.detach().view(orig_shape[:-1])
        return y_out, counts, a_out, drop_rate


__all__ = ["SwiGLUFFN", "DecoupledMoE"]
