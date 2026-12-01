"""Clean SwiGLU FFN and Decoupled MoE (Shared + Routed + aux-loss-free b_bal + optional plugins)."""

from __future__ import annotations

import math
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
    """Pre-RMSNorm Decoupled MoE: 1 Shared SwiGLU + E Routed Top-K SwiGLU + Optional Dead-Zone Plugins.

    Pure PyTorch + native `F.grouped_mm` (SM80+ CUDA BF16) — ZERO custom Triton kernels.
    """

    def __init__(
        self,
        d_model: int,
        shared_hidden: int,
        routed_hidden: int,
        num_experts: int,
        top_k: int = 1,
        router_bias_lr: float = 1e-3,
        router_logit_min: float = -4.0,
        plugin_top_k: int = 2,
        plugin_tau_min: float = 0.35,
        use_surprise_adaptive: bool = False,
        top_k_surprise: int = 2,
        surprise_threshold: float = 1.0,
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
        self.eps = float(eps)

        self.norm = RMSNorm(self.d_model, eps=self.eps)

        # Always-on Shared SwiGLU Expert
        self.shared_w_gu = nn.Linear(self.d_model, 2 * self.shared_hidden, bias=False)
        self.shared_w_d = nn.Linear(self.shared_hidden, self.d_model, bias=False)

        # Contiguous 3D Routed SwiGLU Experts
        self.router = nn.Linear(self.d_model, self.num_experts, bias=True)
        self.w_gu = nn.Parameter(torch.empty((self.num_experts, 2 * self.routed_hidden, self.d_model)))
        self.w_d = nn.Parameter(torch.empty((self.num_experts, self.d_model, self.routed_hidden)))

        # Non-grad load balance bias (selection ONLY; never enters synthesis gate)
        self.register_buffer("b_bal", torch.zeros(self.num_experts, dtype=torch.float32))
        self._plugin_packs: dict[str, dict[str, torch.Tensor]] = {}
        self._init_weights()

    def _init_weights(self) -> None:
        hs = self.shared_hidden
        nn.init.kaiming_uniform_(self.shared_w_gu.weight[:hs], a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.shared_w_gu.weight[hs:], a=math.sqrt(5))
        nn.init.normal_(self.shared_w_d.weight, std=0.02)

        nn.init.normal_(self.router.weight, std=0.02)
        nn.init.zeros_(self.router.bias)
        hr = self.routed_hidden
        for e in range(self.num_experts):
            nn.init.kaiming_uniform_(self.w_gu.data[e, :hr], a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.w_gu.data[e, hr:], a=math.sqrt(5))
            nn.init.normal_(self.w_d.data[e], std=0.02)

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
        cand = self.b_bal.float() + step_lr * torch.sign(target - c)
        cand = (cand - cand.mean()).clamp(-2.0, 2.0)
        self.b_bal.copy_(torch.where(total > 0.0, cand, self.b_bal.float()).to(self.b_bal.dtype))

    def _compute_plugin_residual(self, x_n: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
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
            k_plug = min(self.plugin_top_k, all_keys.shape[0])
            top_g, top_p = torch.topk(g_all, k=k_plug, dim=-1)
            if not self.training and not torch.is_grad_enabled() and not torch.compiler.is_compiling():
                if not bool((top_g > 0.0).any()):
                    return torch.zeros((N, D), device=dev, dtype=out_dtype)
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

    def forward(
        self,
        x: torch.Tensor,
        sample_mask: Optional[torch.Tensor] = None,
        surprise: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`x [..., D]` -> `(y [..., D], expert_counts [E] fp32)`.

        When `use_surprise_adaptive=True` and `surprise [...]` is provided, tokens with
        `surprise > surprise_threshold` dynamically upgrade from `top_k` to `top_k_surprise`
        routed experts with zero wasted FLOPs on normal low-surprise tokens.
        """
        orig_shape = x.shape
        D = orig_shape[-1]
        x_flat = x.reshape(-1, D)
        N = x_flat.shape[0]
        dev = x_flat.device
        E = self.num_experts
        top_k = self.top_k
        adaptive_on = bool(self.use_surprise_adaptive and surprise is not None and self.top_k_surprise > top_k)
        k_max = self.top_k_surprise if adaptive_on else top_k

        x_n = self.norm(x_flat)

        # 1. Always-on Shared SwiGLU Expert
        gs, us = self.shared_w_gu(x_n).chunk(2, dim=-1)
        y_shared = self.shared_w_d(F.silu(gs) * us)

        # 2. Aux-loss-free Router (FP32) + Optional Surprise-Adaptive Top-K Upgrade
        slot_active: Optional[torch.Tensor] = None
        with fp32_island(dev):
            raw_logits = F.linear(
                x_n.float(),
                self.router.weight.float(),
                self.router.bias.float() if self.router.bias is not None else None,
            )
            logits = raw_logits.clamp_min(self.router_logit_min)
            sel_scores = logits + self.b_bal.float().unsqueeze(0)
            top_idx = torch.topk(sel_scores, k=k_max, dim=-1).indices  # [N, k_max]
            sel_logits = logits.gather(1, top_idx)

            if adaptive_on:
                assert surprise is not None
                is_high = surprise.reshape(N).float() > self.surprise_threshold  # [N] bool
                g_lo_head = (
                    torch.sigmoid(sel_logits[:, :top_k])
                    if top_k == 1
                    else F.softmax(sel_logits[:, :top_k], dim=-1)
                )
                g_lo = torch.cat(
                    [g_lo_head, torch.zeros((N, k_max - top_k), device=dev, dtype=torch.float32)], dim=-1
                )
                g_hi = F.softmax(sel_logits, dim=-1)
                g_base = torch.where(is_high.unsqueeze(-1), g_hi, g_lo)  # [N, k_max]
                slot_active = torch.cat(
                    [
                        torch.ones((N, top_k), device=dev, dtype=torch.bool),
                        is_high.unsqueeze(-1).expand(N, k_max - top_k),
                    ],
                    dim=-1,
                )
                oh = (F.one_hot(top_idx, num_classes=E).float() * slot_active.float().unsqueeze(-1)).sum(dim=1)
            else:
                g_base = torch.sigmoid(sel_logits) if top_k == 1 else F.softmax(sel_logits, dim=-1)
                oh = F.one_hot(top_idx, num_classes=E).float().sum(dim=1)

            if sample_mask is not None:
                m_flat = sample_mask.reshape(N).float().unsqueeze(-1)
                counts = (oh * m_flat).sum(dim=0)
            else:
                counts = oh.sum(dim=0)

        # 3. Routed SwiGLU Experts:
        #    (a) SM80+ BF16 native `F.grouped_mm` (skipping inactive adaptive slots!)
        #    (b) Tiny streaming inference fast path (N <= 32, skipping k>=top_k when low-surprise!)
        #    (c) True sparse per-expert GEMMs (T4 FP16/FP32, MPS, CPU -> zero wasted FLOPs!)
        #    (d) Static dense BMM fallback only when `torch.compile` traces non-SM80 graphs
        if x_n.dtype == torch.bfloat16 and E >= 4 and E > top_k and _supports_grouped_mm(dev):
            w_gu_t = self.w_gu.to(dtype=x_n.dtype).transpose(1, 2)  # [E, D, 2*H]
            w_d_t = self.w_d.to(dtype=x_n.dtype).transpose(1, 2)    # [E, H, D]
            if adaptive_on and slot_active is not None:
                flat_e = top_idx.reshape(-1)
                flat_tok = torch.arange(N, device=dev, dtype=torch.long).repeat_interleave(k_max)
                flat_g = g_base.reshape(-1)
                act_mask = slot_active.reshape(-1)
                act_e = flat_e[act_mask]
                act_tok = flat_tok[act_mask]
                act_g = flat_g[act_mask]
                perm = torch.argsort(act_e)
                e_sorted = act_e[perm]
                tok_sorted = act_tok[perm]
                g_sorted = act_g[perm]
                x_sorted = x_n.index_select(0, tok_sorted).contiguous()
                cnt = torch.zeros((E,), device=dev, dtype=torch.int32).scatter_add(
                    0, e_sorted, torch.ones_like(e_sorted, dtype=torch.int32)
                )
                offs = torch.cumsum(cnt, dim=0, dtype=torch.int32)
                gu_out = _GROUPED_MM_OP(x_sorted, w_gu_t, offs=offs)
                gr, ur = gu_out.chunk(2, dim=-1)
                y_sorted = _GROUPED_MM_OP(F.silu(gr) * ur, w_d_t, offs=offs)
                y_routed = torch.zeros((N, D), device=dev, dtype=torch.float32).index_add(
                    0, tok_sorted, y_sorted.float() * g_sorted.unsqueeze(-1)
                ).to(x_flat.dtype)
            else:
                M = N * top_k
                flat_e = top_idx.reshape(M)
                perm = torch.argsort(flat_e)
                e_sorted = flat_e[perm]
                tok_sorted = perm if top_k == 1 else torch.div(perm, top_k, rounding_mode="floor")
                x_sorted = x_n.index_select(0, tok_sorted).contiguous()
                cnt = torch.zeros((E,), device=dev, dtype=torch.int32).scatter_add(
                    0, e_sorted, torch.ones_like(e_sorted, dtype=torch.int32)
                )
                offs = torch.cumsum(cnt, dim=0, dtype=torch.int32)
                gu_out = _GROUPED_MM_OP(x_sorted, w_gu_t, offs=offs)
                gr, ur = gu_out.chunk(2, dim=-1)
                y_sorted = _GROUPED_MM_OP(F.silu(gr) * ur, w_d_t, offs=offs)
                inv_perm = torch.empty_like(perm)
                inv_perm.scatter_(0, perm, torch.arange(M, device=dev, dtype=perm.dtype))
                y_pairs = y_sorted.index_select(0, inv_perm).view(N, top_k, D)
                y_routed = (y_pairs.float() * g_base.unsqueeze(-1)).sum(dim=1).to(x_flat.dtype)
        elif not self.training and not torch.is_grad_enabled() and N <= 32:
            # Tiny streaming fast path (at B=1, skips extra expert GEMM completely on low-surprise patches!)
            w_gu_t = self.w_gu.to(dtype=x_n.dtype).transpose(1, 2)
            w_d_t = self.w_d.to(dtype=x_n.dtype).transpose(1, 2)
            y_routed_f = torch.zeros((N, D), device=dev, dtype=torch.float32)
            for k_i in range(k_max):
                if adaptive_on and slot_active is not None and k_i >= top_k:
                    if not bool(slot_active[:, k_i].any()):
                        continue
                e_ids = top_idx[:, k_i]
                gk, uk = torch.bmm(x_n.unsqueeze(1), w_gu_t[e_ids]).squeeze(1).chunk(2, dim=-1)
                yk = torch.bmm((F.silu(gk) * uk).unsqueeze(1), w_d_t[e_ids]).squeeze(1)
                y_routed_f = y_routed_f + g_base[:, k_i : k_i + 1] * yk.float()
            y_routed = y_routed_f.to(x_flat.dtype)
        elif (E > top_k or adaptive_on) and not torch.compiler.is_compiling():
            # Sparse bucketed cuBLAS/MPS GEMMs: each token computes ONLY its active experts!
            w_gu_c = self.w_gu.to(dtype=x_n.dtype)
            w_d_c = self.w_d.to(dtype=x_n.dtype)
            if adaptive_on and slot_active is not None:
                flat_e = top_idx.reshape(-1)
                flat_tok = torch.arange(N, device=dev, dtype=torch.long).repeat_interleave(k_max)
                flat_g = g_base.reshape(-1)
                act_mask = slot_active.reshape(-1)
                act_e = flat_e[act_mask]
                act_tok = flat_tok[act_mask]
                act_g = flat_g[act_mask]
                perm = torch.argsort(act_e)
                e_sorted = act_e[perm]
                tok_sorted = act_tok[perm]
                g_sorted = act_g[perm]
                x_sorted = x_n.index_select(0, tok_sorted)
                counts_list = torch.bincount(e_sorted, minlength=E).tolist()
                out_chunks: list[torch.Tensor] = []
                offset = 0
                for e_idx, c_e in enumerate(counts_list):
                    if c_e <= 0:
                        continue
                    x_e = x_sorted[offset : offset + c_e]
                    offset += c_e
                    gr, ur = F.linear(x_e, w_gu_c[e_idx]).chunk(2, dim=-1)
                    out_chunks.append(F.linear(F.silu(gr) * ur, w_d_c[e_idx]))
                y_sorted = torch.cat(out_chunks, dim=0) if out_chunks else x_sorted.new_empty((0, D))
                y_routed = torch.zeros((N, D), device=dev, dtype=torch.float32).index_add(
                    0, tok_sorted, y_sorted.float() * g_sorted.unsqueeze(-1)
                ).to(x_flat.dtype)
            else:
                M = N * top_k
                flat_e = top_idx.reshape(M)
                perm = torch.argsort(flat_e)
                e_sorted = flat_e[perm]
                tok_sorted = perm if top_k == 1 else torch.div(perm, top_k, rounding_mode="floor")
                x_sorted = x_n.index_select(0, tok_sorted)
                counts_list = torch.bincount(e_sorted, minlength=E).tolist()
                out_chunks = []
                offset = 0
                for e_idx, c_e in enumerate(counts_list):
                    if c_e <= 0:
                        continue
                    x_e = x_sorted[offset : offset + c_e]
                    offset += c_e
                    gr, ur = F.linear(x_e, w_gu_c[e_idx]).chunk(2, dim=-1)
                    out_chunks.append(F.linear(F.silu(gr) * ur, w_d_c[e_idx]))
                y_sorted = torch.cat(out_chunks, dim=0) if out_chunks else x_sorted.new_empty((0, D))
                inv_perm = torch.empty_like(perm)
                inv_perm.scatter_(0, perm, torch.arange(M, device=dev, dtype=perm.dtype))
                y_pairs = y_sorted.index_select(0, inv_perm).view(N, top_k, D)
                y_routed = (y_pairs.float() * g_base.unsqueeze(-1)).sum(dim=1).to(x_flat.dtype)
        else:
            w_gu_t = self.w_gu.to(dtype=x_n.dtype).transpose(1, 2)
            w_d_t = self.w_d.to(dtype=x_n.dtype).transpose(1, 2)
            gate_full = torch.zeros((N, E), device=dev, dtype=torch.float32).scatter_add(1, top_idx, g_base)
            x_e = x_n.unsqueeze(0).expand(E, -1, -1)
            g_all, u_all = torch.bmm(x_e, w_gu_t).chunk(2, dim=-1)
            y_all = torch.bmm(F.silu(g_all) * u_all, w_d_t)
            y_routed = torch.einsum("ne,end->nd", gate_full, y_all.float()).to(x_flat.dtype)

        y = x_flat + y_shared + y_routed
        if self._plugin_packs:
            y = y + self._compute_plugin_residual(x_n, y.dtype)
        return y.view(orig_shape), counts


__all__ = ["SwiGLUFFN", "DecoupledMoE"]
