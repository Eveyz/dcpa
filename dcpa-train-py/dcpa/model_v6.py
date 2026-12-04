"""Top-Level DCPA v6 Brain-Native Model (`DCPAModelV6`).

Four hardware-native, strictly O(1)-state cognitive primitives:
  1. `LocalByteEncoder` / `LocalByteDecoder` (`W_byte=32` SDPA) + Unified Causal Reflex Surprise (`s_t`)
  2. Three-Band Loop Hybrid Backbone:
       - `Prelude` (fixed 1x temporal integration -> anchor `x_pre`)
       - `SharedCore x R` (Huginn random depth + last-k TBPTT + anchor input injection, no fixed step_emb,
         per-loop O(1) state, deep-loop `r >= 1` low-surprise `Top-0` Shared-Only MoE!)
       - `Coda` (fixed 1x output synthesis before LocalByteDecoder)
  3. Shared Lightweight `EpisodicSlotBank` (written once after Prelude at `C_ep=64, m=2` with cosine
     conflict overwrite; read-only multi-hop queried inside EVERY loop of `SharedCore`)
  4. Hot-mountable Additive Dead-Zone Plugins on all unique MoE layers (ready for Milestone 2 sleep loop)

Zero custom Triton kernels. Strictly causal. Bit-exact O(1) streaming parity.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Optional

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from dcpa.interfaces import (
    DCPAV6Config,
    DCPAV6StreamState,
    DeltaNetState,
    EpisodicBankState,
    PatcherStreamState,
    PluginExpertPack,
    SlidingWindowState,
    StaticGridBatch,
)
from dcpa.modules.byte_patcher import DynamicBytePatcher, LocalByteDecoder, LocalByteEncoder
from dcpa.modules.episodic_bank import EpisodicBankTrace, EpisodicSlotBank
from dcpa.modules.gated_deltanet import GatedDeltaNetLayer
from dcpa.modules.sliding_window import SlidingWindowBackboneLayer
from dcpa.ops.rmsnorm import RMSNorm
from dcpa.ops.static_grid import StaticSegmentMap


def _build_backbone_layer(kind: str, cfg: DCPAV6Config) -> GatedDeltaNetLayer | SlidingWindowBackboneLayer:
    if kind == "delta":
        return GatedDeltaNetLayer(cfg)
    if kind == "swa":
        return SlidingWindowBackboneLayer(cfg)
    raise ValueError(f"Unknown backbone layer kind: {kind!r}")


def sample_loop_steps_for_step(cfg: DCPAV6Config, seed: int, step: int, micro: int = 0) -> int:
    """Deterministic DDP-synced heavy-tailed random loop depth `R` from `cfg.loop_step_choices`."""
    if not cfg.has_loop_core:
        return 0
    if len(cfg.loop_step_choices) == 1:
        return int(cfg.loop_step_choices[0])
    rng = random.Random((int(seed) * 1000003) ^ (int(step) * 9176) ^ (int(micro) * 131))
    return int(rng.choices(list(cfg.loop_step_choices), weights=list(cfg.loop_step_probs), k=1)[0])


def sample_aux_exit_for_step(
    cfg: DCPAV6Config, seed: int, step: int, micro: int, r_steps: int
) -> Optional[int]:
    """Deterministic DDP-synced 1-indexed intermediate exit depth in `[1..r_steps-1]` for Ouro supervision."""
    if not cfg.has_loop_core or r_steps < 2 or float(cfg.lambda_deep_sup) <= 0.0:
        return None
    if cfg.loop_aux_exit_mode == "penult":
        return int(r_steps - 1)
    if cfg.loop_aux_exit_mode == "random":
        rng = random.Random((int(seed) * 2000003) ^ (int(step) * 18149) ^ (int(micro) * 257) ^ int(r_steps))
        return int(rng.randint(1, int(r_steps) - 1))
    return None  # "all" supervises every intermediate depth 1..r_steps-1


@dataclass
class DCPAV6ForwardOutput:
    """Structured forward output of `DCPAModelV6` (100% on-device, zero host syncs)."""

    loss_total: torch.Tensor
    loss_lang: torch.Tensor
    loss_ratio: torch.Tensor
    loss_fast_ce: torch.Tensor
    loss_ep_ortho: torch.Tensor
    byte_logits: torch.Tensor
    byte_surprise: torch.Tensor
    patch_surp: torch.Tensor
    surp_mean_batch: torch.Tensor
    surp_std_batch: torch.Tensor
    churn_mean_batch: torch.Tensor
    churn_std_batch: torch.Tensor
    churn_count_batch: torch.Tensor
    has_churn_stats: bool
    seg_map: StaticSegmentMap
    loop_steps_used: int
    expert_counts: list[torch.Tensor] = field(default_factory=list)
    arousal_base: list[Optional[torch.Tensor]] = field(default_factory=list)
    arousal_deep: list[Optional[torch.Tensor]] = field(default_factory=list)
    metrics_tensors: dict[str, torch.Tensor] = field(default_factory=dict)

    def materialize_metrics(self) -> dict[str, float]:
        keys = list(self.metrics_tensors.keys())
        if not keys:
            return {}
        vec = torch.stack([self.metrics_tensors[k].detach().float().reshape(()) for k in keys], dim=0)
        return {k: float(v) for k, v in zip(keys, vec.to("cpu").tolist())}


class DCPAModelV6(nn.Module):
    """DCPA v6 Brain-Native Architecture (Loop Hybrid + EpisodicSlotBank + Unified Surprise)."""

    def __init__(self, cfg: DCPAV6Config) -> None:
        super().__init__()
        self.cfg = cfg

        # Shared raw UTF-8 byte embedding (tied with LocalByteDecoder & Fast Reflex Surprise head)
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_byte)
        nn.init.normal_(self.embed.weight, std=1.0 / (cfg.d_byte ** 0.5))

        # 1. Local Byte Encoder + Unified Causal Reflex Surprise Dynamic Byte Patcher
        self.byte_encoder = LocalByteEncoder(cfg, shared_embed=self.embed)
        self.patcher = DynamicBytePatcher(cfg, shared_embed=self.embed)

        # Strictly causal document-start patch seed
        self.bos_patch = nn.Parameter(torch.zeros(cfg.d_model))
        nn.init.normal_(self.bos_patch, std=0.02)

        # 2. Three-Band Loop Hybrid Cortex (`Prelude` -> `SharedCore x R` -> `Coda`)
        self.prelude = nn.ModuleList([_build_backbone_layer(k, cfg) for k in cfg.prelude_layers])
        self.core = nn.ModuleList([_build_backbone_layer(k, cfg) for k in cfg.core_layers])
        self.coda = nn.ModuleList([_build_backbone_layer(k, cfg) for k in cfg.coda_layers])

        # Anchor input injection + Ouro damped residual gate + detached running EMA for latent churn
        if cfg.has_loop_core:
            self.core_in_norm: Optional[RMSNorm] = RMSNorm(cfg.d_model, eps=cfg.eps)
            self.core_inj_alpha: Optional[nn.Parameter] = nn.Parameter(torch.zeros(cfg.d_model))
            # tanh(0.55) ~= 0.50 damped residual step -> contractive fixed-point extrapolation R=1..16!
            self.core_out_scale: Optional[nn.Parameter] = nn.Parameter(torch.full((cfg.d_model,), 0.55, dtype=torch.float32))
        else:
            self.core_in_norm = None
            self.core_inj_alpha = None
            self.core_out_scale = None
        # Per-depth running EMA (8 slots for r=1..8+) so deep contraction never starves r>=2 or overloads r=1!
        self.register_buffer("churn_ema", torch.full((8,), 0.25, dtype=torch.float32))
        self.register_buffer("churn_std_ema", torch.full((8,), 0.10, dtype=torch.float32))

        # 3. Shared Lightweight EpisodicSlotBank (write once after Prelude; read-only in every Core loop)
        self.episodic_bank: Optional[EpisodicSlotBank] = (
            EpisodicSlotBank(cfg) if cfg.use_episodic_bank else None
        )

        self.norm_out = RMSNorm(cfg.d_model, eps=cfg.eps)

        # 4. Local Byte Decoder (weight-tied with `self.embed`)
        self.byte_decoder = LocalByteDecoder(cfg, shared_embed=self.embed)

    @property
    def all_unique_layers(self) -> list[GatedDeltaNetLayer | SlidingWindowBackboneLayer]:
        return list(self.prelude) + list(self.core) + list(self.coda)  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Plugin Hot-Mount & Load Balancing
    # ------------------------------------------------------------------

    def mount_expert_pack(self, pack: PluginExpertPack) -> None:
        pack.validate(self.cfg.n_unique_layers, self.cfg.d_model, tau_min=self.cfg.plugin_tau_min)
        for idx, layer in enumerate(self.all_unique_layers):
            layer.mount_expert_pack(pack, idx)

    def unmount_expert_pack(self, pack_id: str) -> bool:
        return any(layer.unmount_expert_pack(pack_id) for layer in self.all_unique_layers)

    def freeze_base_for_plugin_training(self) -> None:
        """Freeze 100% of base model parameters read-only so only mounted plugins receive gradients."""
        for p in self.parameters():
            p.requires_grad_(False)

    def list_mounted_plugins(self) -> list[str]:
        if not self.all_unique_layers:
            return []
        return list(self.all_unique_layers[0].moe._plugin_packs.keys())

    def mounted_plugin_count(self) -> int:
        return len(self.list_mounted_plugins())

    def get_mounted_plugin_summary(self) -> list[dict[str, Any]]:
        """Inspect mounted Additive Dead-Zone plugin packs across all unique MoE layers."""
        out: list[dict[str, Any]] = []
        layers = self.all_unique_layers
        for pid in self.list_mounted_plugins():
            taus: list[torch.Tensor] = []
            alphas: list[torch.Tensor] = []
            params = 0
            e_p = 0
            h_p = 0
            for layer in layers:
                entry = layer.moe._plugin_packs.get(pid)
                if entry is None:
                    continue
                taus.append(entry["tau"].detach().float().cpu())
                alphas.append(entry["alpha"].detach().float().cpu())
                e_p = int(entry["proto_keys"].shape[0])
                h_p = int(entry["w_d"].shape[2])
                params += int(
                    entry["proto_keys"].numel()
                    + entry["tau"].numel()
                    + entry["alpha"].numel()
                    + entry["w_gu"].numel()
                    + entry["w_d"].numel()
                )
            tau_cat = torch.cat(taus, dim=0) if taus else torch.zeros(1)
            alpha_cat = torch.cat(alphas, dim=0) if alphas else torch.zeros(1)
            out.append(
                {
                    "pack_id": pid,
                    "n_layers": len(taus),
                    "experts_per_layer": e_p,
                    "hidden_dim": h_p,
                    "params": params,
                    "tau_min": float(tau_cat.min().item()),
                    "tau_mean": float(tau_cat.mean().item()),
                    "tau_max": float(tau_cat.max().item()),
                    "alpha_mean": float(alpha_cat.mean().item()),
                }
            )
        return out

    @torch.no_grad()
    def update_churn_stats(
        self,
        churn_mean: torch.Tensor,
        churn_std: torch.Tensor,
        churn_count: Optional[torch.Tensor] = None,
        decay: float = 0.92,
    ) -> None:
        """Update per-depth running EMA mean/std of latent state churn (synced across DDP ranks)."""
        if not self.cfg.has_loop_core:
            return
        m = churn_mean.detach().to(device=self.churn_ema.device, dtype=torch.float32).reshape(self.churn_ema.shape)
        s = churn_std.detach().to(device=self.churn_std_ema.device, dtype=torch.float32).reshape(
            self.churn_std_ema.shape
        ).clamp_min(1e-2)
        if churn_count is not None:
            upd = (churn_count.detach().to(device=self.churn_ema.device, dtype=torch.float32).reshape(self.churn_ema.shape) > 0.0)
        else:
            upd = torch.ones_like(self.churn_ema, dtype=torch.bool)
        upd = upd & torch.isfinite(m) & torch.isfinite(s)
        new_m = self.churn_ema.float() * decay + m * (1.0 - decay)
        new_s = (self.churn_std_ema.float() * decay + s * (1.0 - decay)).clamp(1e-2, 5.0)
        self.churn_ema.copy_(torch.where(upd, new_m, self.churn_ema.float()).to(self.churn_ema.dtype))
        self.churn_std_ema.copy_(torch.where(upd, new_s, self.churn_std_ema.float()).to(self.churn_std_ema.dtype))

    def _standardize_churn(self, churn_raw: torch.Tensor, loop_idx: int = 1) -> torch.Tensor:
        """Strictly detached per-depth z-score of per-patch latent state churn."""
        slot = min(max(int(loop_idx) - 1, 0), self.churn_ema.shape[0] - 1)
        mu = self.churn_ema[slot].float()
        sd = self.churn_std_ema[slot].float().clamp_min(1e-2)
        return ((churn_raw.detach().float() - mu) / sd).clamp(-4.0, 4.0)

    @torch.no_grad()
    def post_optimizer_step(
        self,
        out: DCPAV6ForwardOutput,
        expert_counts_override: Optional[list[torch.Tensor]] = None,
        boundary_rate_override: Optional[torch.Tensor] = None,
        surp_mean_override: Optional[torch.Tensor] = None,
        surp_std_override: Optional[torch.Tensor] = None,
        churn_mean_override: Optional[torch.Tensor] = None,
        churn_std_override: Optional[torch.Tensor] = None,
        churn_count_override: Optional[torch.Tensor] = None,
        arousal_deep_override: Optional[list[Optional[torch.Tensor]]] = None,
        arousal_deep_mask_override: Optional[torch.Tensor] = None,
        freeze_patcher_stats: bool = False,
    ) -> None:
        counts = out.expert_counts if expert_counts_override is None else expert_counts_override
        a_base_list = out.arousal_base
        a_deep_list = out.arousal_deep if arousal_deep_override is None else arousal_deep_override
        base_mask = out.seg_map.seg_valid
        deep_mask = out.seg_map.seg_valid if arousal_deep_mask_override is None else arousal_deep_mask_override

        for idx, (layer, c) in enumerate(zip(self.all_unique_layers, counts)):
            if c.numel() > 0:
                layer.moe.update_balance_bias(c)
            if not freeze_patcher_stats:
                a_b = a_base_list[idx] if idx < len(a_base_list) else None
                a_d = a_deep_list[idx] if idx < len(a_deep_list) else None
                if a_b is not None or a_d is not None:
                    layer.moe.update_arousal_thresholds(
                        base_arousal=a_b,
                        deep_arousal=a_d,
                        base_mask=base_mask,
                        deep_mask=deep_mask,
                    )
        if freeze_patcher_stats:
            return
        b_rate = (
            out.metrics_tensors.get("boundary_rate")
            if boundary_rate_override is None
            else boundary_rate_override
        )
        if b_rate is not None:
            self.patcher.update_rate_bias(b_rate)
        if self.cfg.uses_reflex_surprise:
            sm = out.surp_mean_batch if surp_mean_override is None else surp_mean_override
            ss = out.surp_std_batch if surp_std_override is None else surp_std_override
            self.patcher.update_surprise_stats(sm, ss)
        if self.cfg.has_loop_core:
            cm = out.churn_mean_batch if churn_mean_override is None else churn_mean_override
            cs = out.churn_std_batch if churn_std_override is None else churn_std_override
            cc = out.churn_count_batch if churn_count_override is None else churn_count_override
            if churn_mean_override is not None or out.has_churn_stats:
                self.update_churn_stats(cm, cs, cc)

    # ------------------------------------------------------------------
    # Parameter Accounting & Optimizer Groups
    # ------------------------------------------------------------------

    def count_parameters(self) -> dict[str, int]:
        tied_id = id(self.embed.weight)
        emb_n = self.embed.weight.numel()
        enc_n = sum(p.numel() for p in self.byte_encoder.parameters() if id(p) != tied_id)
        patch_n = sum(p.numel() for p in self.patcher.parameters() if id(p) != tied_id) + self.bos_patch.numel()
        dec_n = sum(p.numel() for p in self.byte_decoder.parameters() if id(p) != tied_id)
        ep_n = sum(p.numel() for p in self.episodic_bank.parameters()) if self.episodic_bank is not None else 0

        pre_n = sum(p.numel() for p in self.prelude.parameters())
        core_n = sum(p.numel() for p in self.core.parameters())
        if self.core_in_norm is not None:
            core_n += sum(p.numel() for p in self.core_in_norm.parameters())
        if self.core_inj_alpha is not None:
            core_n += self.core_inj_alpha.numel()
        if self.core_out_scale is not None:
            core_n += self.core_out_scale.numel()
        coda_n = sum(p.numel() for p in self.coda.parameters())

        # Compute expected active parameters per patch (single pass across unique layers)
        inactive_routed = 0.0
        for layer in self.all_unique_layers:
            moe = layer.moe
            routed_n = moe.w_gu.numel() + moe.w_d.numel()
            eff_k = float(moe.top_k)
            if moe.use_surprise_adaptive and moe.top_k_surprise > moe.top_k:
                eff_k = eff_k + (1.0 - moe.base_top2_q) * float(moe.top_k_surprise - moe.top_k)
            inactive_routed += routed_n * max(0.0, 1.0 - eff_k / max(moe.num_experts, 1))

        total = sum(p.numel() for p in self.parameters())
        active_avg = int(round(total - inactive_routed))
        return {
            "embed_tied": emb_n,
            "byte_encoder": enc_n,
            "patcher": patch_n,
            "prelude": pre_n,
            "shared_core": core_n,
            "coda": coda_n,
            "episodic_bank": ep_n,
            "norm_out": self.norm_out.weight.numel(),
            "byte_decoder": dec_n,
            "trainable_total": total,
            "active_avg_per_patch": active_avg,
        }

    def parameter_groups(self) -> list[dict[str, Any]]:
        decay: list[nn.Parameter] = []
        no_decay: list[nn.Parameter] = []
        patch_router: list[nn.Parameter] = []
        no_decay_ids = {id(self.embed.weight), id(self.byte_decoder.intra_pos_embed.weight)}
        for layer in self.all_unique_layers:
            if hasattr(layer, "conv_w"):
                no_decay_ids.add(id(layer.conv_w))
        router_ids: set[int] = set()
        if self.patcher.w_q_b is not None:
            router_ids.add(id(self.patcher.w_q_b.weight))
        if self.patcher.w_k_b is not None:
            router_ids.add(id(self.patcher.w_k_b.weight))
        for p in self.parameters():
            if not p.requires_grad:
                continue
            if id(p) in router_ids:
                patch_router.append(p)
            elif p.ndim < 2 or id(p) in no_decay_ids:
                no_decay.append(p)
            else:
                decay.append(p)
        router_lr = float(self.cfg.lr) * 0.3
        groups = [
            {"name": "decay", "params": decay, "lr": self.cfg.lr, "base_lr": self.cfg.lr, "weight_decay": self.cfg.weight_decay},
            {"name": "no_decay", "params": no_decay, "lr": self.cfg.lr, "base_lr": self.cfg.lr, "weight_decay": 0.0},
            {"name": "patch_router", "params": patch_router, "lr": router_lr, "base_lr": router_lr, "weight_decay": self.cfg.weight_decay},
        ]
        return [g for g in groups if g["params"]]

    # ------------------------------------------------------------------
    # SharedCore Step Helper (Parallel Batched Forward)
    # ------------------------------------------------------------------

    def _run_core_iteration(
        self,
        h_prev: torch.Tensor,
        x_pre: torch.Tensor,
        seg_doc_id: torch.Tensor,
        seg_reset: torch.Tensor,
        seg_valid: torch.Tensor,
        surp_arg: Optional[torch.Tensor],
        churn_arg: Optional[torch.Tensor],
        ep_keys: Optional[torch.Tensor],
        ep_vals: Optional[torch.Tensor],
        ep_valid: Optional[torch.Tensor],
        ep_doc_id: Optional[torch.Tensor],
        *,
        allow_top0: bool,
        use_checkpoint: bool,
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
        assert self.core_in_norm is not None and self.core_inj_alpha is not None and self.core_out_scale is not None
        g_inj = torch.sigmoid(self.core_inj_alpha).to(dtype=x_pre.dtype).view(1, 1, -1)
        h_in = self.core_in_norm(h_prev + g_inj * x_pre)
        h_in = torch.where(seg_valid.unsqueeze(-1), h_in, torch.zeros_like(h_in))
        h = h_in

        step_counts: list[torch.Tensor] = []
        step_arousals: list[torch.Tensor] = []
        step_drops: list[torch.Tensor] = []
        ep_mass = torch.zeros((), device=h.device, dtype=torch.float32)

        for idx, layer in enumerate(self.core):
            if use_checkpoint and torch.is_grad_enabled():
                h, c_l, a_l, d_l = torch_checkpoint(
                    layer,
                    h,
                    seg_doc_id,
                    seg_reset,
                    seg_valid,
                    surp_arg,
                    churn_arg,
                    allow_top0,
                    use_reentrant=False,
                )
            else:
                h, c_l, a_l, d_l = layer(
                    h, seg_doc_id, seg_reset, seg_valid, surp_arg, churn_arg, allow_top0=allow_top0
                )
            step_counts.append(c_l)
            step_arousals.append(a_l)
            step_drops.append(d_l)

            # Multi-hop read-only EpisodicSlotBank query right after Core layer 0 (DeltaNet -> Episodic -> SWA!)
            if idx == 0 and self.episodic_bank is not None and ep_keys is not None:
                assert ep_vals is not None and ep_valid is not None and ep_doc_id is not None
                if use_checkpoint and torch.is_grad_enabled():
                    ep_delta, ep_mass = torch_checkpoint(
                        self.episodic_bank.read_sequence,
                        h,
                        seg_doc_id,
                        seg_valid,
                        ep_keys,
                        ep_vals,
                        ep_valid,
                        ep_doc_id,
                        use_reentrant=False,
                    )
                else:
                    ep_delta, ep_mass = self.episodic_bank.read_sequence(
                        h, seg_doc_id, seg_valid, ep_keys, ep_vals, ep_valid, ep_doc_id
                    )
                h = h + ep_delta

        # Ouro Damped Residual Refinement: additive contractive step preserves Coda manifold across R=1..16!
        s_out = torch.tanh(self.core_out_scale).to(dtype=h_prev.dtype).view(1, 1, -1)
        h_next = h_prev + s_out * (h - h_in)
        h_next = torch.where(seg_valid.unsqueeze(-1), h_next, torch.zeros_like(h_next))
        return h_next, step_counts, step_arousals, step_drops, ep_mass

    # ------------------------------------------------------------------
    # Batched Parallel Forward Pass
    # ------------------------------------------------------------------

    def forward(
        self,
        batch: StaticGridBatch,
        *,
        use_checkpoint: bool = False,
        forced_boundaries: Optional[torch.Tensor] = None,
        loop_steps: Optional[int] = None,
        aux_exit_step: Optional[int] = None,
    ) -> DCPAV6ForwardOutput:
        cfg = self.cfg
        P, T = batch.x_bytes.shape
        S = cfg.grid_segs
        dev = batch.x_bytes.device
        byte_valid = batch.doc_id_byte >= 0
        do_ckpt = bool(use_checkpoint and torch.is_grad_enabled())

        # 1. Local Byte Encoder (`W_byte=32` native SDPA)
        h_enc = self.byte_encoder(batch.x_bytes, batch.doc_id_byte, byte_valid)

        # 2. Dynamic Byte Patching (`[P, T, d_byte] -> [P, S, D]`)
        p_out = self.patcher(
            h_enc=h_enc,
            x_bytes=batch.x_bytes,
            doc_id_byte=batch.doc_id_byte,
            doc_start_byte=batch.doc_start_byte,
            doc_end_byte=batch.doc_end_byte,
            grid_segs=S,
            forced_boundaries=forced_boundaries,
        )
        seg_map = p_out.seg_map

        # 3. Strictly causal 1-patch shift before backbone (BOTH patch_h AND patch_surp!)
        patch_prev = torch.cat([torch.zeros_like(p_out.patch_h[:, :1]), p_out.patch_h[:, :-1]], dim=1)
        bos = self.bos_patch.to(device=dev, dtype=p_out.patch_h.dtype).view(1, 1, cfg.d_model)
        x = torch.where(seg_map.seg_reset.unsqueeze(-1), bos.expand(P, S, -1), patch_prev)
        x = torch.where(seg_map.seg_valid.unsqueeze(-1), x, torch.zeros_like(x))

        surp_prev = torch.cat([torch.zeros_like(p_out.patch_surp[:, :1]), p_out.patch_surp[:, :-1]], dim=1)
        surp_in = torch.where(seg_map.seg_reset | (~seg_map.seg_valid), torch.zeros_like(surp_prev), surp_prev)
        surp_arg = surp_in if cfg.uses_reflex_surprise else None

        # 4. Band A: Prelude (1x fixed pass -> anchor x_pre)
        pre_counts: list[torch.Tensor] = []
        pre_arousal_base: list[Optional[torch.Tensor]] = []
        pre_arousal_deep: list[Optional[torch.Tensor]] = []
        drop_rates: list[torch.Tensor] = []
        for layer in self.prelude:
            if do_ckpt:
                x, c_l, a_l, d_l = torch_checkpoint(
                    layer,
                    x,
                    seg_map.seg_doc_id,
                    seg_map.seg_reset,
                    seg_map.seg_valid,
                    surp_arg,
                    None,
                    False,
                    use_reentrant=False,
                )
            else:
                x, c_l, a_l, d_l = layer(
                    x, seg_map.seg_doc_id, seg_map.seg_reset, seg_map.seg_valid, surp_arg, None, allow_top0=False
                )
            pre_counts.append(c_l)
            pre_arousal_base.append(a_l)
            pre_arousal_deep.append(None)
            drop_rates.append(d_l)
        x_pre = x

        # 5. Lightweight Shared EpisodicSlotBank write ONCE after Prelude
        ep_trace: Optional[EpisodicBankTrace] = None
        ep_keys = ep_vals = ep_valid = ep_doc_id = None
        loss_ep_ortho = torch.zeros((), device=dev, dtype=torch.float32)
        ep_mean_sal = torch.zeros((), device=dev, dtype=torch.float32)
        ep_ow_rate = torch.zeros((), device=dev, dtype=torch.float32)
        ep_attn_mass = torch.zeros((), device=dev, dtype=torch.float32)

        if self.episodic_bank is not None:
            ep_trace = self.episodic_bank.write_sequence(
                x_pre=x_pre,
                patch_surp=surp_in,
                seg_doc_id=seg_map.seg_doc_id,
                seg_valid=seg_map.seg_valid,
            )
            ep_keys = ep_trace.slot_keys
            ep_vals = ep_trace.slot_vals
            ep_valid = ep_trace.slot_valid
            ep_doc_id = ep_trace.slot_doc_id
            loss_ep_ortho = ep_trace.ortho_loss
            ep_mean_sal = ep_trace.mean_salience
            ep_ow_rate = ep_trace.overwrite_rate

        # 6. Band B: Iterative SharedCore x R (Ouro damped residual + Full/Truncated BPTT + multi-depth supervision!)
        core_counts: list[torch.Tensor] = [
            torch.zeros((cfg.num_experts,), device=dev, dtype=torch.float32) for _ in self.core
        ]
        core_arousal_base_steps: list[list[torch.Tensor]] = [[] for _ in self.core]
        core_arousal_deep_steps: list[list[torch.Tensor]] = [[] for _ in self.core]
        R = 0
        aux_states: list[tuple[int, torch.Tensor]] = []
        n_cslots = int(self.churn_ema.shape[0])
        churn_mean_b = torch.zeros((n_cslots,), device=dev, dtype=torch.float32)
        churn_std_b = torch.ones((n_cslots,), device=dev, dtype=torch.float32)
        churn_count_b = torch.zeros((n_cslots,), device=dev, dtype=torch.float32)
        has_churn_stats = False
        deep_top0_ratio = torch.zeros((), device=dev, dtype=torch.float32)
        deep_wake_ratio = torch.zeros((), device=dev, dtype=torch.float32)
        seg_val_f = seg_map.seg_valid.float()
        seg_val_denom = seg_val_f.sum().clamp_min(1.0)

        if cfg.has_loop_core:
            if loop_steps is not None:
                R = max(1, int(loop_steps))
            elif self.training:
                R = int(random.choices(list(cfg.loop_step_choices), weights=list(cfg.loop_step_probs), k=1)[0])
            else:
                R = int(cfg.loop_default_eval_steps)

            grad_on = torch.is_grad_enabled()
            grad_start = max(0, R - int(cfg.loop_bptt_steps)) if (self.training and grad_on) else 0

            aux_targets: set[int] = set()
            if self.training and grad_on and R >= 2 and float(cfg.lambda_deep_sup) > 0.0:
                if cfg.loop_aux_exit_mode == "all":
                    aux_targets = set(range(1, R))
                elif cfg.loop_aux_exit_mode == "random":
                    chosen_aux = (
                        max(1, min(R - 1, int(aux_exit_step)))
                        if aux_exit_step is not None
                        else random.randint(1, R - 1)
                    )
                    aux_targets = {chosen_aux}
                else:
                    aux_targets = {R - 1}

            # Start additive refinement directly from Prelude anchor `x_pre`
            h_loop = x_pre
            h_churn_ref = x_pre
            mass_sum = torch.zeros((), device=dev, dtype=torch.float32)
            churn_slot_means: list[list[torch.Tensor]] = [[] for _ in range(n_cslots)]
            churn_slot_stds: list[list[torch.Tensor]] = [[] for _ in range(n_cslots)]
            top0_ratios: list[torch.Tensor] = []

            for r in range(R):
                is_deep_top0 = bool((r >= 1) and cfg.loop_deep_top0_moe)
                in_grad = bool((r >= grad_start) and grad_on)

                # Decoupled Dual-Source Arousal inputs: lexical surprise `surp_arg` + per-depth standardized churn
                if r >= 1:
                    churn_raw = (h_loop.detach().float() - h_churn_ref.detach().float()).norm(dim=-1) / (
                        h_loop.detach().float().norm(dim=-1).clamp_min(1e-6)
                    )
                    churn_raw = torch.where(seg_map.seg_valid, churn_raw, torch.zeros_like(churn_raw))
                    c_slot = min(r - 1, n_cslots - 1)
                    c_mu = (churn_raw * seg_val_f).sum() / seg_val_denom
                    c_var = (((churn_raw - c_mu) ** 2) * seg_val_f).sum() / seg_val_denom
                    churn_slot_means[c_slot].append(c_mu)
                    churn_slot_stds[c_slot].append(torch.sqrt(c_var.clamp_min(1e-4)))
                    churn_arg: Optional[torch.Tensor] = torch.where(
                        seg_map.seg_valid, self._standardize_churn(churn_raw, loop_idx=r), torch.zeros_like(churn_raw)
                    )
                else:
                    churn_arg = None

                h_prev_before_r = h_loop
                if not in_grad:
                    with torch.no_grad():
                        h_loop, step_c, step_a, step_d, step_mass = self._run_core_iteration(
                            h_loop,
                            x_pre,
                            seg_map.seg_doc_id,
                            seg_map.seg_reset,
                            seg_map.seg_valid,
                            surp_arg,
                            churn_arg,
                            ep_keys,
                            ep_vals,
                            ep_valid,
                            ep_doc_id,
                            allow_top0=is_deep_top0,
                            use_checkpoint=False,
                        )
                else:
                    if r == grad_start and grad_start > 0:
                        h_loop = h_loop.detach()
                    h_loop, step_c, step_a, step_d, step_mass = self._run_core_iteration(
                        h_loop,
                        x_pre,
                        seg_map.seg_doc_id,
                        seg_map.seg_reset,
                        seg_map.seg_valid,
                        surp_arg,
                        churn_arg,
                        ep_keys,
                        ep_vals,
                        ep_valid,
                        ep_doc_id,
                        allow_top0=is_deep_top0,
                        use_checkpoint=do_ckpt,
                    )
                h_churn_ref = h_prev_before_r.detach()

                # Capture requested intermediate depths (1-indexed `r + 1`) for Ouro multi-depth supervision!
                if (r + 1) in aux_targets:
                    aux_states.append((r + 1, h_loop))

                for idx, (c_l, a_l, d_l) in enumerate(zip(step_c, step_a, step_d)):
                    core_counts[idx] = core_counts[idx] + c_l.detach()
                    drop_rates.append(d_l)
                    if not is_deep_top0:
                        core_arousal_base_steps[idx].append(a_l)
                    else:
                        core_arousal_deep_steps[idx].append(a_l)
                        is_top0_l = (a_l <= self.core[idx].moe.tau_deep_skip.float()).float()
                        top0_ratios.append((is_top0_l * seg_val_f).sum() / seg_val_denom)
                mass_sum = mass_sum + step_mass.detach()

            ep_attn_mass = mass_sum / float(R)
            c_mu_list: list[torch.Tensor] = []
            c_sd_list: list[torch.Tensor] = []
            c_cnt_list: list[torch.Tensor] = []
            for s_i in range(n_cslots):
                if churn_slot_means[s_i]:
                    has_churn_stats = True
                    c_mu_list.append(torch.stack(churn_slot_means[s_i]).mean())
                    c_sd_list.append(torch.stack(churn_slot_stds[s_i]).mean())
                    c_cnt_list.append(torch.ones((), device=dev, dtype=torch.float32))
                else:
                    c_mu_list.append(torch.zeros((), device=dev, dtype=torch.float32))
                    c_sd_list.append(torch.ones((), device=dev, dtype=torch.float32))
                    c_cnt_list.append(torch.zeros((), device=dev, dtype=torch.float32))
            churn_mean_b = torch.stack(c_mu_list, dim=0)
            churn_std_b = torch.stack(c_sd_list, dim=0)
            churn_count_b = torch.stack(c_cnt_list, dim=0)
            if top0_ratios:
                deep_top0_ratio = torch.stack(top0_ratios).mean()
                deep_wake_ratio = 1.0 - deep_top0_ratio

            x = torch.where(seg_map.seg_valid.unsqueeze(-1), h_loop, torch.zeros_like(h_loop))
        elif self.episodic_bank is not None and ep_keys is not None:
            # Flat mode with midpoint EpisodicSlotBank enabled (canonical `v6_48m`: 4L Pre -> Ep -> 4L Coda!)
            assert ep_vals is not None and ep_valid is not None and ep_doc_id is not None
            ep_delta, ep_attn_mass = self.episodic_bank.read_sequence(
                x_pre, seg_map.seg_doc_id, seg_map.seg_valid, ep_keys, ep_vals, ep_valid, ep_doc_id
            )
            x = torch.where(seg_map.seg_valid.unsqueeze(-1), x_pre + ep_delta, torch.zeros_like(x_pre))

        core_arousal_base: list[Optional[torch.Tensor]] = [
            torch.stack(lst, dim=0) if lst else None for lst in core_arousal_base_steps
        ]
        core_arousal_deep: list[Optional[torch.Tensor]] = [
            torch.stack(lst, dim=0) if lst else None for lst in core_arousal_deep_steps
        ]

        # 7. Band C: Coda (1x final pass before LocalByteDecoder)
        coda_counts: list[torch.Tensor] = []
        coda_arousal_base: list[Optional[torch.Tensor]] = []
        coda_arousal_deep: list[Optional[torch.Tensor]] = []
        for layer in self.coda:
            if do_ckpt:
                x, c_l, a_l, d_l = torch_checkpoint(
                    layer,
                    x,
                    seg_map.seg_doc_id,
                    seg_map.seg_reset,
                    seg_map.seg_valid,
                    surp_arg,
                    None,
                    False,
                    use_reentrant=False,
                )
            else:
                x, c_l, a_l, d_l = layer(
                    x, seg_map.seg_doc_id, seg_map.seg_reset, seg_map.seg_valid, surp_arg, None, allow_top0=False
                )
            coda_counts.append(c_l)
            coda_arousal_base.append(a_l)
            coda_arousal_deep.append(None)
            drop_rates.append(d_l)

        expert_counts = pre_counts + core_counts + coda_counts
        arousal_base = pre_arousal_base + core_arousal_base + coda_arousal_base
        arousal_deep = pre_arousal_deep + core_arousal_deep + coda_arousal_deep
        z_hat = torch.where(seg_map.seg_valid.unsqueeze(-1), self.norm_out(x), torch.zeros_like(x))

        # 8. Local Byte Decoder (`W_byte=32` native SDPA, weight-tied output head)
        byte_logits, loss_lang = self.byte_decoder(
            x_bytes=batch.x_bytes,
            z_hat=z_hat,
            seg_map=seg_map,
            doc_id_byte=batch.doc_id_byte,
            doc_start_byte=batch.doc_start_byte,
            doc_end_byte=batch.doc_end_byte,
            loss_weight=batch.loss_weight,
        )

        # Optional Ouro auxiliary early-exit supervision ("penult", unbiased "random" 1..R-1, or exact "all" 1..R-1)
        if aux_states and self.training and torch.is_grad_enabled() and float(cfg.lambda_deep_sup) > 0.0:
            aux_losses: list[torch.Tensor] = []
            aux_weights: list[float] = []
            for depth_i, h_mid in aux_states:
                x_aux = h_mid
                for layer in self.coda:
                    if do_ckpt:
                        x_aux, _, _, _ = torch_checkpoint(
                            layer,
                            x_aux,
                            seg_map.seg_doc_id,
                            seg_map.seg_reset,
                            seg_map.seg_valid,
                            surp_arg,
                            None,
                            False,
                            use_reentrant=False,
                        )
                    else:
                        x_aux, _, _, _ = layer(
                            x_aux, seg_map.seg_doc_id, seg_map.seg_reset, seg_map.seg_valid, surp_arg, None, allow_top0=False
                        )
                z_aux = torch.where(seg_map.seg_valid.unsqueeze(-1), self.norm_out(x_aux), torch.zeros_like(x_aux))
                _, loss_lang_aux = self.byte_decoder(
                    x_bytes=batch.x_bytes,
                    z_hat=z_aux,
                    seg_map=seg_map,
                    doc_id_byte=batch.doc_id_byte,
                    doc_start_byte=batch.doc_start_byte,
                    doc_end_byte=batch.doc_end_byte,
                    loss_weight=batch.loss_weight,
                )
                aux_losses.append(loss_lang_aux)
                aux_weights.append(float(depth_i))
            w_sum = sum(aux_weights)
            loss_aux_comb = sum((w / w_sum) * l for w, l in zip(aux_weights, aux_losses))
            w_aux = float(cfg.lambda_deep_sup)
            loss_lang_eff = (1.0 - w_aux) * loss_lang + w_aux * loss_aux_comb
        else:
            loss_lang_eff = loss_lang

        loss_total = loss_lang_eff + float(cfg.lambda_ratio) * p_out.loss_ratio
        if cfg.uses_reflex_surprise and float(cfg.lambda_fast_ce) > 0.0:
            loss_total = loss_total + float(cfg.lambda_fast_ce) * p_out.loss_fast_ce
        if self.episodic_bank is not None and float(cfg.lambda_ep_ortho) > 0.0:
            loss_total = loss_total + float(cfg.lambda_ep_ortho) * loss_ep_ortho

        overflow_ratio = seg_map.byte_overflow.float().mean()
        moe_drop_rate = (
            torch.stack(drop_rates).mean() if drop_rates else torch.zeros((), device=dev, dtype=torch.float32)
        )
        high_surp_ratio = (
            ((surp_in > float(cfg.surprise_moe_threshold)).float() * seg_val_f).sum() / seg_val_denom
            if cfg.uses_reflex_surprise
            else torch.zeros((), device=dev, dtype=torch.float32)
        )

        metrics = {
            "loss_total": loss_total,
            "loss_lang": loss_lang,
            "loss_ratio": p_out.loss_ratio,
            "loss_fast_ce": p_out.loss_fast_ce,
            "loss_ep_ortho": loss_ep_ortho,
            "bpb": loss_lang / 0.6931471805599453,
            "fast_bpb": p_out.loss_fast_ce / 0.6931471805599453,
            "boundary_rate": p_out.boundary_rate,
            "overflow_byte_ratio": overflow_ratio,
            "moe_drop_rate": moe_drop_rate,
            "high_surp_ratio": high_surp_ratio,
            "deep_top0_ratio": deep_top0_ratio,
            "deep_wake_ratio": deep_wake_ratio,
            "loop_steps": torch.tensor(float(R), device=dev, dtype=torch.float32),
            "ep_mean_sal": ep_mean_sal,
            "ep_overwrite_rate": ep_ow_rate,
            "ep_attn_mass": ep_attn_mass,
        }
        return DCPAV6ForwardOutput(
            loss_total=loss_total,
            loss_lang=loss_lang,
            loss_ratio=p_out.loss_ratio,
            loss_fast_ce=p_out.loss_fast_ce,
            loss_ep_ortho=loss_ep_ortho,
            byte_logits=byte_logits,
            byte_surprise=p_out.byte_surprise,
            patch_surp=surp_in.detach(),
            surp_mean_batch=p_out.surp_mean_batch,
            surp_std_batch=p_out.surp_std_batch,
            churn_mean_batch=churn_mean_b,
            churn_std_batch=churn_std_b,
            churn_count_batch=churn_count_b,
            has_churn_stats=has_churn_stats,
            seg_map=seg_map,
            loop_steps_used=R,
            expert_counts=expert_counts,
            arousal_base=arousal_base,
            arousal_deep=arousal_deep,
            metrics_tensors=metrics,
        )

    # ------------------------------------------------------------------
    # Strictly O(1) Single-Byte Streaming Inference (Bit-Exact Parity + Auto-Ponder!)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _step_core_readonly(
        self,
        h_prev: torch.Tensor,
        x_pre: torch.Tensor,
        doc_id: torch.Tensor,
        ref_core_states: list[DeltaNetState | SlidingWindowState],
        pre_ep_state: Optional[EpisodicBankState],
        surp_arg: Optional[torch.Tensor],
        churn_arg: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """One read-only Ouro damped deliberation loop for `--auto-ponder` (ZERO state mutation!)."""
        assert self.core_in_norm is not None and self.core_inj_alpha is not None and self.core_out_scale is not None
        g_inj = torch.sigmoid(self.core_inj_alpha).to(dtype=x_pre.dtype).unsqueeze(0)
        h_in = self.core_in_norm(h_prev + g_inj * x_pre)
        h = h_in
        for idx, (layer, st) in enumerate(zip(self.core, ref_core_states)):
            h = layer.step_streaming_readonly(  # type: ignore[union-attr]
                h,
                doc_id,
                st,
                patch_surp=surp_arg,
                churn=churn_arg,
                allow_top0=self.cfg.loop_deep_top0_moe,
            )
            if idx == 0 and self.episodic_bank is not None and pre_ep_state is not None:
                h = h + self.episodic_bank.step_streaming_read(h, doc_id, pre_ep_state)
        s_out = torch.tanh(self.core_out_scale).to(dtype=h_prev.dtype).unsqueeze(0)
        return h_prev + s_out * (h - h_in)

    @torch.no_grad()
    def _step_backbone(
        self,
        x_step: torch.Tensor,
        doc_id: torch.Tensor,
        doc_reset: torch.Tensor,
        prelude_states: list[DeltaNetState | SlidingWindowState],
        core_states: list[list[DeltaNetState | SlidingWindowState]],
        coda_states: list[DeltaNetState | SlidingWindowState],
        episodic_state: Optional[EpisodicBankState],
        *,
        patch_surp: Optional[torch.Tensor] = None,
        think_steps: Optional[int] = None,
        auto_ponder: bool = False,
        ponder_max_steps: int = 8,
        ponder_eps: float = 0.05,
    ) -> tuple[
        torch.Tensor,
        list[DeltaNetState | SlidingWindowState],
        list[list[DeltaNetState | SlidingWindowState]],
        list[DeltaNetState | SlidingWindowState],
        Optional[EpisodicBankState],
    ]:
        cfg = self.cfg
        B = x_step.shape[0]
        dev, dt = x_step.device, x_step.dtype
        surp_arg = patch_surp if cfg.uses_reflex_surprise else None

        # 1. Prelude (1x)
        h = x_step
        next_pre: list[DeltaNetState | SlidingWindowState] = []
        for layer, st in zip(self.prelude, prelude_states):
            h, nst = layer.step_streaming(h, doc_id, doc_reset, st, patch_surp=surp_arg, allow_top0=False)  # type: ignore[union-attr]
            next_pre.append(nst)
        x_pre = h

        # Snapshot pre-absorb EpisodicSlotBank state (strictly causal: chunks < current chunk!)
        pre_ep_state = episodic_state
        next_ep_state = episodic_state
        if self.episodic_bank is not None and episodic_state is not None:
            s_for_ep = torch.zeros((B,), device=dev, dtype=torch.float32) if patch_surp is None else patch_surp
            next_ep_state = self.episodic_bank.step_streaming_absorb(
                x_pre, s_for_ep, doc_id, doc_reset, episodic_state
            )

        # 2. Iterative SharedCore x R_base (+ optional read-only --auto-ponder!)
        next_core: list[list[DeltaNetState | SlidingWindowState]] = []
        if cfg.has_loop_core:
            assert self.core_in_norm is not None and self.core_inj_alpha is not None and self.core_out_scale is not None
            R_base = int(cfg.loop_default_eval_steps if think_steps is None else max(1, think_steps))
            # Dynamically extend per-loop state slots if user increases think_steps at test time
            avail_core = list(core_states)
            while len(avail_core) < R_base:
                avail_core.append([layer.init_state(B, device=dev, dtype=dt) for layer in self.core])  # type: ignore[union-attr]

            g_inj = torch.sigmoid(self.core_inj_alpha).to(dtype=dt).unsqueeze(0)
            s_out = torch.tanh(self.core_out_scale).to(dtype=dt).unsqueeze(0)
            h_loop = x_pre
            h_churn_ref = x_pre
            for r in range(R_base):
                is_deep_top0 = bool((r >= 1) and cfg.loop_deep_top0_moe)
                if r >= 1:
                    churn_raw = (h_loop.float() - h_churn_ref.float()).norm(dim=-1) / h_loop.float().norm(dim=-1).clamp_min(1e-6)
                    churn_arg: Optional[torch.Tensor] = self._standardize_churn(churn_raw, loop_idx=r)
                else:
                    churn_arg = None

                h_prev_r = h_loop
                h_in_r = self.core_in_norm(h_loop + g_inj * x_pre)
                h_cur = h_in_r
                r_next: list[DeltaNetState | SlidingWindowState] = []
                for idx, (layer, st) in enumerate(zip(self.core, avail_core[r])):
                    h_cur, nst = layer.step_streaming(  # type: ignore[union-attr]
                        h_cur,
                        doc_id,
                        doc_reset,
                        st,
                        patch_surp=surp_arg,
                        churn=churn_arg,
                        allow_top0=is_deep_top0,
                    )
                    r_next.append(nst)
                    if idx == 0 and self.episodic_bank is not None and pre_ep_state is not None:
                        h_cur = h_cur + self.episodic_bank.step_streaming_read(h_cur, doc_id, pre_ep_state)
                h_loop = h_prev_r + s_out * (h_cur - h_in_r)
                h_churn_ref = h_prev_r
                next_core.append(r_next)
            # Keep any pre-allocated deeper states beyond R_base intact if user temporarily lowered R
            if len(avail_core) > R_base:
                next_core.extend(avail_core[R_base:])

            # Optional read-only extra deliberation loops triggered by EITHER lexical surprise OR semantic churn!
            if auto_ponder and ponder_max_steps > R_base:
                ref_states = next_core[R_base - 1]
                for p_step in range(R_base, int(ponder_max_steps)):
                    rel_delta = (h_loop.float() - h_churn_ref.float()).norm(dim=-1) / h_loop.float().norm(dim=-1).clamp_min(1e-6)
                    churn_z = self._standardize_churn(rel_delta, loop_idx=p_step)
                    ponder_wake = torch.maximum(surp_arg.float(), churn_z) if surp_arg is not None else churn_z
                    is_awake = ponder_wake > float(cfg.deep_wake_threshold)
                    need_more = is_awake & (rel_delta > float(ponder_eps))
                    if not bool(need_more.any()):
                        break
                    h_cand = self._step_core_readonly(
                        h_loop, x_pre, doc_id, ref_states, pre_ep_state, surp_arg, churn_z
                    )
                    h_churn_ref = h_loop
                    h_loop = torch.where(need_more.unsqueeze(-1), h_cand, h_loop)

            h = h_loop
        elif self.episodic_bank is not None and pre_ep_state is not None:
            h = x_pre + self.episodic_bank.step_streaming_read(x_pre, doc_id, pre_ep_state)
        else:
            h = x_pre

        # 3. Coda (1x)
        next_coda: list[DeltaNetState | SlidingWindowState] = []
        for layer, st in zip(self.coda, coda_states):
            h, nst = layer.step_streaming(h, doc_id, doc_reset, st, patch_surp=surp_arg, allow_top0=False)  # type: ignore[union-attr]
            next_coda.append(nst)

        return self.norm_out(h), next_pre, next_core, next_coda, next_ep_state

    @torch.no_grad()
    def init_stream_state(
        self,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        think_steps: Optional[int] = None,
    ) -> DCPAV6StreamState:
        """Allocate strictly O(1) streaming state and precompute initial `bos_patch` context."""
        dev = self.embed.weight.device if device is None else device
        dt = self.embed.weight.dtype if dtype is None else dtype
        R_init = int(self.cfg.loop_default_eval_steps if think_steps is None else max(1, think_steps)) if self.cfg.has_loop_core else 0

        doc_id = torch.zeros((batch_size,), device=dev, dtype=torch.int32)
        rst_true = torch.ones((batch_size,), device=dev, dtype=torch.bool)

        enc_states = self.byte_encoder.init_states(batch_size, device=dev, dtype=dt)
        dec_states = self.byte_decoder.init_states(batch_size, device=dev, dtype=dt)
        pre_states = [layer.init_state(batch_size, device=dev, dtype=dt) for layer in self.prelude]  # type: ignore[union-attr]
        core_states = [
            [layer.init_state(batch_size, device=dev, dtype=dt) for layer in self.core]  # type: ignore[union-attr]
            for _ in range(R_init)
        ]
        coda_states = [layer.init_state(batch_size, device=dev, dtype=dt) for layer in self.coda]  # type: ignore[union-attr]
        ep_state = self.episodic_bank.init_state(batch_size, device=dev) if self.episodic_bank is not None else None

        bos = self.bos_patch.to(device=dev, dtype=dt).unsqueeze(0).expand(batch_size, -1)
        zero_surp = torch.zeros((batch_size,), device=dev, dtype=torch.float32)
        z_hat_0, pre_states, core_states, coda_states, ep_state = self._step_backbone(
            bos,
            doc_id,
            rst_true,
            pre_states,
            core_states,
            coda_states,
            ep_state,
            patch_surp=zero_surp,
            think_steps=R_init if self.cfg.has_loop_core else None,
        )

        patcher_state = PatcherStreamState(
            prev_h_enc=torch.zeros((batch_size, self.cfg.d_byte), device=dev, dtype=dt),
            has_prev=torch.zeros((batch_size,), device=dev, dtype=torch.bool),
            patch_sum=torch.zeros((batch_size, self.cfg.d_byte), device=dev, dtype=torch.float32),
            patch_w_sum=torch.zeros((batch_size,), device=dev, dtype=torch.float32),
            patch_surp_sum=torch.zeros((batch_size,), device=dev, dtype=torch.float32),
            patch_count=torch.zeros((batch_size,), device=dev, dtype=torch.int32),
            doc_pos=torch.zeros((batch_size,), device=dev, dtype=torch.int32),
            steps_since_raw_fire=torch.zeros((batch_size,), device=dev, dtype=torch.int32),
            prev2_bytes=torch.full((batch_size, 2), -1, device=dev, dtype=torch.int32),
            intra_pos=torch.zeros((batch_size,), device=dev, dtype=torch.int32),
            cur_z_hat=z_hat_0,
        )
        return DCPAV6StreamState(
            enc_states=enc_states,
            prelude_states=pre_states,
            core_states=core_states,
            coda_states=coda_states,
            episodic_state=ep_state,
            dec_states=dec_states,
            patcher=patcher_state,
            prev_byte=torch.zeros((batch_size,), device=dev, dtype=torch.long),
            doc_id=doc_id,
            think_steps=R_init,
        )

    @staticmethod
    def _select_layer_state(
        mask: torch.Tensor,
        new_s: DeltaNetState | SlidingWindowState,
        old_s: DeltaNetState | SlidingWindowState,
    ) -> DeltaNetState | SlidingWindowState:
        B = mask.shape[0]
        if isinstance(old_s, DeltaNetState) and isinstance(new_s, DeltaNetState):
            return DeltaNetState(
                m=torch.where(mask.view(B, 1, 1, 1), new_s.m, old_s.m),
                conv_buf=torch.where(mask.view(B, 1, 1), new_s.conv_buf, old_s.conv_buf),
                base_doc_id=torch.where(mask, new_s.base_doc_id, old_s.base_doc_id),
            )
        assert isinstance(old_s, SlidingWindowState) and isinstance(new_s, SlidingWindowState)
        return SlidingWindowState(
            k_buf=torch.where(mask.view(B, 1, 1, 1), new_s.k_buf, old_s.k_buf),
            v_buf=torch.where(mask.view(B, 1, 1, 1), new_s.v_buf, old_s.v_buf),
            pos_buf=torch.where(mask.view(B, 1), new_s.pos_buf, old_s.pos_buf),
            valid_buf=torch.where(mask.view(B, 1), new_s.valid_buf, old_s.valid_buf),
            step_pos=torch.where(mask, new_s.step_pos, old_s.step_pos),
            write_ptr=new_s.write_ptr,
        )

    @staticmethod
    def _select_ep_state(
        mask: torch.Tensor,
        new_s: Optional[EpisodicBankState],
        old_s: Optional[EpisodicBankState],
    ) -> Optional[EpisodicBankState]:
        if new_s is None or old_s is None:
            return new_s
        B = mask.shape[0]
        return EpisodicBankState(
            slot_keys=torch.where(mask.view(B, 1, 1), new_s.slot_keys, old_s.slot_keys),
            slot_vals=torch.where(mask.view(B, 1, 1), new_s.slot_vals, old_s.slot_vals),
            slot_imp=torch.where(mask.view(B, 1), new_s.slot_imp, old_s.slot_imp),
            slot_valid=torch.where(mask.view(B, 1), new_s.slot_valid, old_s.slot_valid),
            slot_doc_id=torch.where(mask.view(B, 1), new_s.slot_doc_id, old_s.slot_doc_id),
            buf_keys=torch.where(mask.view(B, 1, 1), new_s.buf_keys, old_s.buf_keys),
            buf_vals=torch.where(mask.view(B, 1, 1), new_s.buf_vals, old_s.buf_vals),
            buf_q_hit=torch.where(mask.view(B, 1, 1), new_s.buf_q_hit, old_s.buf_q_hit),
            buf_sal=torch.where(mask.view(B, 1), new_s.buf_sal, old_s.buf_sal),
            buf_valid=torch.where(mask.view(B, 1), new_s.buf_valid, old_s.buf_valid),
            buf_doc_id=torch.where(mask.view(B, 1), new_s.buf_doc_id, old_s.buf_doc_id),
            buf_pos=new_s.buf_pos,
        )

    @torch.no_grad()
    def step_streaming_predict(
        self,
        state: DCPAV6StreamState,
    ) -> tuple[torch.Tensor, DCPAV6StreamState]:
        """Predict logits `[B, 256]` for the next byte given current O(1) state."""
        rst_false = torch.zeros_like(state.doc_id, dtype=torch.bool)
        logits, next_dec = self.byte_decoder.step_streaming(
            prev_byte=state.prev_byte,
            z_hat_cur=state.patcher.cur_z_hat,
            intra_pos=state.patcher.intra_pos,
            doc_reset=rst_false,
            states=state.dec_states,
        )
        next_state = DCPAV6StreamState(
            enc_states=state.enc_states,
            prelude_states=state.prelude_states,
            core_states=state.core_states,
            coda_states=state.coda_states,
            episodic_state=state.episodic_state,
            dec_states=next_dec,
            patcher=state.patcher,
            prev_byte=state.prev_byte,
            doc_id=state.doc_id,
            think_steps=state.think_steps,
        )
        return logits, next_state

    @torch.no_grad()
    def step_streaming_absorb(
        self,
        observed_byte: torch.Tensor,
        state: DCPAV6StreamState,
        *,
        think_steps: Optional[int] = None,
        auto_ponder: bool = False,
        ponder_max_steps: int = 8,
        ponder_eps: float = 0.05,
    ) -> tuple[torch.Tensor, DCPAV6StreamState]:
        """Absorb one observed/emitted byte; step Loop Hybrid + Episodic backbone ONLY on patch boundary!"""
        B = observed_byte.shape[0]
        rst_false = torch.zeros((B,), device=observed_byte.device, dtype=torch.bool)
        eff_think = state.think_steps if think_steps is None else int(think_steps)

        h_enc_t, next_enc = self.byte_encoder.step_streaming(observed_byte, rst_false, state.enc_states)
        is_boundary, patch_h, patch_surp, _, next_patcher = self.patcher.step_streaming(
            h_enc_t, observed_byte, rst_false, state.patcher
        )

        if bool(is_boundary.any()):
            z_new, pre_cand, core_cand, coda_cand, ep_cand = self._step_backbone(
                patch_h,
                state.doc_id,
                rst_false,
                state.prelude_states,
                state.core_states,
                state.coda_states,
                state.episodic_state,
                patch_surp=patch_surp,
                think_steps=eff_think if self.cfg.has_loop_core else None,
                auto_ponder=auto_ponder,
                ponder_max_steps=ponder_max_steps,
                ponder_eps=ponder_eps,
            )
            if bool(is_boundary.all()):
                next_pre, next_core, next_coda, next_ep = pre_cand, core_cand, coda_cand, ep_cand
                next_z = z_new
            else:
                next_z = torch.where(is_boundary.unsqueeze(-1), z_new, state.patcher.cur_z_hat)
                next_pre = [self._select_layer_state(is_boundary, ns, os) for ns, os in zip(pre_cand, state.prelude_states)]
                next_core = []
                for r_idx, ns_list in enumerate(core_cand):
                    if r_idx < len(state.core_states):
                        next_core.append(
                            [self._select_layer_state(is_boundary, ns, os) for ns, os in zip(ns_list, state.core_states[r_idx])]
                        )
                    else:
                        next_core.append(ns_list)
                next_coda = [self._select_layer_state(is_boundary, ns, os) for ns, os in zip(coda_cand, state.coda_states)]
                next_ep = self._select_ep_state(is_boundary, ep_cand, state.episodic_state)

            next_patcher = PatcherStreamState(
                prev_h_enc=next_patcher.prev_h_enc,
                has_prev=next_patcher.has_prev,
                patch_sum=next_patcher.patch_sum,
                patch_w_sum=next_patcher.patch_w_sum,
                patch_surp_sum=next_patcher.patch_surp_sum,
                patch_count=next_patcher.patch_count,
                doc_pos=next_patcher.doc_pos,
                steps_since_raw_fire=next_patcher.steps_since_raw_fire,
                prev2_bytes=next_patcher.prev2_bytes,
                intra_pos=next_patcher.intra_pos,
                cur_z_hat=next_z,
            )
        else:
            next_pre = state.prelude_states
            next_core = state.core_states
            next_coda = state.coda_states
            next_ep = state.episodic_state

        return is_boundary, DCPAV6StreamState(
            enc_states=next_enc,
            prelude_states=next_pre,
            core_states=next_core,
            coda_states=next_coda,
            episodic_state=next_ep,
            dec_states=state.dec_states,
            patcher=next_patcher,
            prev_byte=observed_byte.to(torch.long),
            doc_id=state.doc_id,
            think_steps=eff_think,
        )

    @torch.no_grad()
    def inspect_surprise_patches(self, text_bytes: bytes) -> dict[str, Any]:
        """Inspect causal per-byte Shannon surprise (nats), patch splits, and high-surprise MoE triggers."""
        dev = self.embed.weight.device
        T = len(text_bytes)
        if T == 0:
            return {"patches": [], "byte_surprises": [], "patch_surprises": [], "high_surp_flags": []}
        x = torch.tensor(list(text_bytes), dtype=torch.uint8, device=dev).unsqueeze(0)
        doc_id = torch.zeros((1, T), dtype=torch.int32, device=dev)
        ds = torch.zeros((1, T), dtype=torch.bool, device=dev)
        ds[:, 0] = True
        de = torch.zeros((1, T), dtype=torch.bool, device=dev)
        de[:, -1] = True
        lw = torch.ones((1, T), dtype=torch.float32, device=dev)
        batch = StaticGridBatch(x, doc_id, ds, de, lw, torch.zeros((1, 3), dtype=torch.int32, device=dev))
        was_train = self.training
        self.eval()
        h_enc = self.byte_encoder(batch.x_bytes, batch.doc_id_byte, batch.doc_id_byte >= 0)
        S = max(T, self.cfg.grid_segs)
        p_out = self.patcher(h_enc, batch.x_bytes, batch.doc_id_byte, batch.doc_start_byte, batch.doc_end_byte, grid_segs=S)
        if was_train:
            self.train()

        bounds = p_out.boundaries[0].to("cpu").tolist()
        b_surp = p_out.byte_surprise[0].to("cpu").tolist()
        p_surp_all = p_out.patch_surp[0].to("cpu").tolist()

        patches: list[bytes] = []
        p_surps: list[float] = []
        high_flags: list[bool] = []
        start = 0
        seg_idx = 0
        for i, is_b in enumerate(bounds):
            if is_b or i == T - 1:
                patches.append(text_bytes[start : i + 1])
                sp = float(p_surp_all[seg_idx]) if seg_idx < len(p_surp_all) else 0.0
                p_surps.append(sp)
                high_flags.append(sp > float(self.cfg.surprise_moe_threshold))
                start = i + 1
                seg_idx += 1
        return {
            "patches": patches,
            "byte_surprises": [float(v) for v in b_surp],
            "patch_surprises": p_surps,
            "high_surp_flags": high_flags,
            "boundary_rate": float(len(patches)) / float(T),
        }

    @torch.no_grad()
    def generate(
        self,
        prompt_bytes: bytes,
        max_new_bytes: int = 128,
        temperature: float = 0.8,
        top_p: float = 0.9,
        stop_byte: Optional[int] = 0x04,
        think_steps: Optional[int] = None,
        auto_ponder: bool = False,
        ponder_max_steps: int = 8,
    ) -> bytes:
        """O(1)-state streaming UTF-8 byte generation with configurable test-time thinking depth."""
        dev = self.embed.weight.device
        st = self.init_stream_state(batch_size=1, device=dev, think_steps=think_steps)
        for b in prompt_bytes:
            _, st = self.step_streaming_predict(st)
            _, st = self.step_streaming_absorb(
                torch.tensor([b], device=dev, dtype=torch.long),
                st,
                think_steps=think_steps,
                auto_ponder=auto_ponder,
                ponder_max_steps=ponder_max_steps,
            )

        out = bytearray()
        for _ in range(max_new_bytes):
            logits, st = self.step_streaming_predict(st)
            if temperature <= 0.0:
                nxt = int(logits[0].argmax().item())
            else:
                probs = torch.softmax(logits[0] / float(temperature), dim=-1)
                if 0.0 < top_p < 1.0:
                    sorted_p, sorted_idx = torch.sort(probs, descending=True)
                    cdf = torch.cumsum(sorted_p, dim=-1)
                    keep = cdf - sorted_p <= top_p
                    filtered = torch.where(keep, sorted_p, torch.zeros_like(sorted_p))
                    filtered = filtered / filtered.sum().clamp_min(1e-8)
                    nxt = int(sorted_idx[torch.multinomial(filtered, 1)].item())
                else:
                    nxt = int(torch.multinomial(probs, 1).item())
            if stop_byte is not None and nxt == stop_byte:
                break
            out.append(nxt)
            _, st = self.step_streaming_absorb(
                torch.tensor([nxt], device=dev, dtype=torch.long),
                st,
                think_steps=think_steps,
                auto_ponder=auto_ponder,
                ponder_max_steps=ponder_max_steps,
            )
        return bytes(out)


__all__ = ["DCPAV6ForwardOutput", "DCPAModelV6", "sample_loop_steps_for_step", "sample_aux_exit_for_step"]
