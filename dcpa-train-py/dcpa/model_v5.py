"""Top-Level DCPA v5 Minimalist Parallel Model (`DCPAModelV5`).

Three clean, hardware-native, strictly O(1)-state primitives:
  1. `LocalByteEncoder` (`W_byte=32` native SDPA) + `DynamicBytePatcher` (H-Net ~6x compression)
  2. Uniform Hybrid Parallel Backbone (`3:1` Chunk-Parallel Gated DeltaNet + Causal SWA + DecoupledMoE)
  3. `LocalByteDecoder` (`W_byte=32` native SDPA, weight-tied with raw UTF-8 byte embedding)

One end-to-end training stage. Two losses (`loss_lang + lambda_ratio * loss_ratio`).
Zero custom Triton kernels. Strictly causal. Bit-exact O(1) streaming parity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from dcpa.interfaces import (
    DCPAV5Config,
    DCPAV5StreamState,
    PatcherStreamState,
    PluginExpertPack,
    StaticGridBatch,
)
from dcpa.modules.byte_patcher import DynamicBytePatcher, LocalByteDecoder, LocalByteEncoder
from dcpa.modules.gated_deltanet import GatedDeltaNetLayer
from dcpa.modules.sliding_window import SlidingWindowBackboneLayer
from dcpa.ops.rmsnorm import RMSNorm
from dcpa.ops.static_grid import StaticSegmentMap


@dataclass
class DCPAV5ForwardOutput:
    """Structured forward output of `DCPAModelV5` (100% on-device, zero host syncs)."""

    loss_total: torch.Tensor
    loss_lang: torch.Tensor
    loss_ratio: torch.Tensor
    byte_logits: torch.Tensor
    seg_map: StaticSegmentMap
    expert_counts: list[torch.Tensor] = field(default_factory=list)
    metrics_tensors: dict[str, torch.Tensor] = field(default_factory=dict)

    def materialize_metrics(self) -> dict[str, float]:
        keys = list(self.metrics_tensors.keys())
        if not keys:
            return {}
        vec = torch.stack([self.metrics_tensors[k].detach().float().reshape(()) for k in keys], dim=0)
        return {k: float(v) for k, v in zip(keys, vec.to("cpu").tolist())}


class DCPAModelV5(nn.Module):
    """DCPA v5 Minimalist Parallel: Byte-Native Dynamic Patching + O(1) DeltaNet/SWA Hybrid MoE."""

    def __init__(self, cfg: DCPAV5Config) -> None:
        super().__init__()
        self.cfg = cfg

        # Shared raw UTF-8 byte embedding (tied with LocalByteDecoder output head)
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_byte)
        nn.init.normal_(self.embed.weight, std=1.0 / (cfg.d_byte ** 0.5))

        # 1. Local Byte Encoder + Dynamic Byte Patcher
        self.byte_encoder = LocalByteEncoder(cfg, shared_embed=self.embed)
        self.patcher = DynamicBytePatcher(cfg)

        # Strictly causal document-start patch seed
        self.bos_patch = nn.Parameter(torch.zeros(cfg.d_model))
        nn.init.normal_(self.bos_patch, std=0.02)

        # 2. Uniform Hybrid Parallel Backbone (3:1 Gated DeltaNet + SWA, each with DecoupledMoE)
        self.layers = nn.ModuleList(
            [
                SlidingWindowBackboneLayer(cfg) if cfg.is_swa_layer(i) else GatedDeltaNetLayer(cfg)
                for i in range(cfg.n_layers)
            ]
        )
        self.norm_out = RMSNorm(cfg.d_model, eps=cfg.eps)

        # 3. Local Byte Decoder (weight-tied with `self.embed`)
        self.byte_decoder = LocalByteDecoder(cfg, shared_embed=self.embed)

    # ------------------------------------------------------------------
    # Plugin Hot-Mount & Load Balancing
    # ------------------------------------------------------------------

    def mount_expert_pack(self, pack: PluginExpertPack) -> None:
        pack.validate(self.cfg.n_layers, self.cfg.d_model, tau_min=self.cfg.plugin_tau_min)
        for idx, layer in enumerate(self.layers):
            layer.mount_expert_pack(pack, idx)  # type: ignore[union-attr]

    def unmount_expert_pack(self, pack_id: str) -> bool:
        return any(layer.unmount_expert_pack(pack_id) for layer in self.layers)  # type: ignore[union-attr]

    @torch.no_grad()
    def post_optimizer_step(
        self,
        out: DCPAV5ForwardOutput,
        expert_counts_override: Optional[list[torch.Tensor]] = None,
        boundary_rate_override: Optional[torch.Tensor] = None,
    ) -> None:
        counts = out.expert_counts if expert_counts_override is None else expert_counts_override
        for layer, c in zip(self.layers, counts):
            layer.moe.update_balance_bias(c)  # type: ignore[union-attr]
        b_rate = (
            out.metrics_tensors.get("boundary_rate")
            if boundary_rate_override is None
            else boundary_rate_override
        )
        if b_rate is not None:
            self.patcher.update_rate_bias(b_rate)

    # ------------------------------------------------------------------
    # Parameter Accounting & Optimizer Groups
    # ------------------------------------------------------------------

    def count_parameters(self) -> dict[str, int]:
        tied_id = id(self.embed.weight)
        emb_n = self.embed.weight.numel()
        enc_n = sum(p.numel() for p in self.byte_encoder.parameters() if id(p) != tied_id)
        patch_n = sum(p.numel() for p in self.patcher.parameters()) + self.bos_patch.numel()
        dec_n = sum(p.numel() for p in self.byte_decoder.parameters() if id(p) != tied_id)

        delta_n = 0
        swa_n = 0
        inactive_routed = 0.0
        for layer in self.layers:
            ln = sum(p.numel() for p in layer.parameters())
            if getattr(layer, "is_swa", False):
                swa_n += ln
            else:
                delta_n += ln
            moe = layer.moe  # type: ignore[union-attr]
            routed_n = moe.w_gu.numel() + moe.w_d.numel()
            inactive_routed += routed_n * (1.0 - float(moe.top_k) / max(moe.num_experts, 1))

        total = sum(p.numel() for p in self.parameters())
        active_avg = int(round(total - inactive_routed))
        return {
            "embed_tied": emb_n,
            "byte_encoder": enc_n,
            "patcher": patch_n,
            "backbone_deltanet": delta_n,
            "backbone_swa": swa_n,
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
        router_ids = {id(self.patcher.w_q_b.weight), id(self.patcher.w_k_b.weight)}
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
    # Batched Parallel Forward Pass
    # ------------------------------------------------------------------

    def forward(
        self,
        batch: StaticGridBatch,
        *,
        use_checkpoint: bool = False,
        forced_boundaries: Optional[torch.Tensor] = None,
    ) -> DCPAV5ForwardOutput:
        cfg = self.cfg
        P, T = batch.x_bytes.shape
        S = cfg.grid_segs
        byte_valid = batch.doc_id_byte >= 0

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

        # 3. Strictly causal 1-patch shift before backbone:
        #    x_in[s] = bos_patch on doc start else patch_h[s - 1]
        patch_prev = torch.cat([torch.zeros_like(p_out.patch_h[:, :1]), p_out.patch_h[:, :-1]], dim=1)
        bos = self.bos_patch.to(device=p_out.patch_h.device, dtype=p_out.patch_h.dtype).view(1, 1, cfg.d_model)
        x = torch.where(seg_map.seg_reset.unsqueeze(-1), bos.expand(P, S, -1), patch_prev)
        x = torch.where(seg_map.seg_valid.unsqueeze(-1), x, torch.zeros_like(x))

        # 4. Uniform Hybrid Parallel Backbone (6 DeltaNet + 2 SWA, each with DecoupledMoE)
        expert_counts: list[torch.Tensor] = []
        do_ckpt = bool(use_checkpoint and torch.is_grad_enabled())
        for layer in self.layers:
            if do_ckpt:
                x, c_l = torch_checkpoint(
                    layer, x, seg_map.seg_doc_id, seg_map.seg_reset, seg_map.seg_valid, use_reentrant=False
                )
            else:
                x, c_l = layer(x, seg_map.seg_doc_id, seg_map.seg_reset, seg_map.seg_valid)
            expert_counts.append(c_l)

        z_hat = torch.where(seg_map.seg_valid.unsqueeze(-1), self.norm_out(x), torch.zeros_like(x))

        # 5. Local Byte Decoder (`W_byte=32` native SDPA, weight-tied output head)
        byte_logits, loss_lang = self.byte_decoder(
            x_bytes=batch.x_bytes,
            z_hat=z_hat,
            seg_map=seg_map,
            doc_id_byte=batch.doc_id_byte,
            doc_start_byte=batch.doc_start_byte,
            doc_end_byte=batch.doc_end_byte,
            loss_weight=batch.loss_weight,
        )

        loss_total = loss_lang + float(cfg.lambda_ratio) * p_out.loss_ratio
        overflow_ratio = seg_map.byte_overflow.float().mean()
        metrics = {
            "loss_total": loss_total,
            "loss_lang": loss_lang,
            "loss_ratio": p_out.loss_ratio,
            "bpb": loss_lang / 0.6931471805599453,
            "boundary_rate": p_out.boundary_rate,
            "overflow_byte_ratio": overflow_ratio,
        }
        return DCPAV5ForwardOutput(
            loss_total=loss_total,
            loss_lang=loss_lang,
            loss_ratio=p_out.loss_ratio,
            byte_logits=byte_logits,
            seg_map=seg_map,
            expert_counts=expert_counts,
            metrics_tensors=metrics,
        )

    # ------------------------------------------------------------------
    # Strictly O(1) Single-Byte Streaming Inference (Exact Parity!)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _step_backbone(
        self,
        x_step: torch.Tensor,
        doc_id: torch.Tensor,
        doc_reset: torch.Tensor,
        states: list[Any],
    ) -> tuple[torch.Tensor, list[Any]]:
        h = x_step
        next_states: list[Any] = []
        for layer, st in zip(self.layers, states):
            h, nst = layer.step_streaming(h, doc_id, doc_reset, st)  # type: ignore[union-attr]
            next_states.append(nst)
        return self.norm_out(h), next_states

    @torch.no_grad()
    def init_stream_state(
        self,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> DCPAV5StreamState:
        """Allocate strictly O(1) streaming state and precompute initial `bos_patch` context."""
        dev = self.embed.weight.device if device is None else device
        dt = self.embed.weight.dtype if dtype is None else dtype
        doc_id = torch.zeros((batch_size,), device=dev, dtype=torch.int32)
        rst_true = torch.ones((batch_size,), device=dev, dtype=torch.bool)

        enc_states = self.byte_encoder.init_states(batch_size, device=dev, dtype=dt)
        dec_states = self.byte_decoder.init_states(batch_size, device=dev, dtype=dt)
        bb_states = [layer.init_state(batch_size, device=dev, dtype=dt) for layer in self.layers]  # type: ignore[union-attr]

        bos = self.bos_patch.to(device=dev, dtype=dt).unsqueeze(0).expand(batch_size, -1)
        z_hat_0, bb_states = self._step_backbone(bos, doc_id, rst_true, bb_states)

        patcher_state = PatcherStreamState(
            prev_h_enc=torch.zeros((batch_size, self.cfg.d_byte), device=dev, dtype=dt),
            has_prev=torch.zeros((batch_size,), device=dev, dtype=torch.bool),
            patch_sum=torch.zeros((batch_size, self.cfg.d_byte), device=dev, dtype=torch.float32),
            patch_count=torch.zeros((batch_size,), device=dev, dtype=torch.int32),
            doc_pos=torch.zeros((batch_size,), device=dev, dtype=torch.int32),
            steps_since_raw_fire=torch.zeros((batch_size,), device=dev, dtype=torch.int32),
            prev2_bytes=torch.full((batch_size, 2), -1, device=dev, dtype=torch.int32),
            intra_pos=torch.zeros((batch_size,), device=dev, dtype=torch.int32),
            cur_z_hat=z_hat_0,
        )
        return DCPAV5StreamState(
            enc_states=enc_states,
            backbone_states=bb_states,
            dec_states=dec_states,
            patcher=patcher_state,
            prev_byte=torch.zeros((batch_size,), device=dev, dtype=torch.long),
            doc_id=doc_id,
        )

    @torch.no_grad()
    def step_streaming_predict(
        self,
        state: DCPAV5StreamState,
    ) -> tuple[torch.Tensor, DCPAV5StreamState]:
        """Predict logits `[B, 256]` for the next byte given current O(1) state."""
        rst_false = torch.zeros_like(state.doc_id, dtype=torch.bool)
        logits, next_dec = self.byte_decoder.step_streaming(
            prev_byte=state.prev_byte,
            z_hat_cur=state.patcher.cur_z_hat,
            intra_pos=state.patcher.intra_pos,
            doc_reset=rst_false,
            states=state.dec_states,
        )
        next_state = DCPAV5StreamState(
            enc_states=state.enc_states,
            backbone_states=state.backbone_states,
            dec_states=next_dec,
            patcher=state.patcher,
            prev_byte=state.prev_byte,
            doc_id=state.doc_id,
        )
        return logits, next_state

    @torch.no_grad()
    def step_streaming_absorb(
        self,
        observed_byte: torch.Tensor,  # [B] int64
        state: DCPAV5StreamState,
    ) -> tuple[torch.Tensor, DCPAV5StreamState]:
        """Absorb one observed/emitted byte into LocalByteEncoder; step backbone ONLY on patch boundary!

        Returns `(is_boundary [B] bool, next_state)`.
        """
        B = observed_byte.shape[0]
        rst_false = torch.zeros((B,), device=observed_byte.device, dtype=torch.bool)
        h_enc_t, next_enc = self.byte_encoder.step_streaming(observed_byte, rst_false, state.enc_states)
        is_boundary, patch_h, next_patcher = self.patcher.step_streaming(h_enc_t, observed_byte, rst_false, state.patcher)

        # Only step the heavyweight backbone on lanes that emitted a patch boundary!
        if bool(is_boundary.any()):
            z_new, bb_cand = self._step_backbone(patch_h, state.doc_id, rst_false, state.backbone_states)
            if bool(is_boundary.all()):
                next_bb = bb_cand
                next_z = z_new
            else:
                # Per-lane selective state update when batch size B > 1 has mixed boundaries
                next_z = torch.where(is_boundary.unsqueeze(-1), z_new, state.patcher.cur_z_hat)
                next_bb = []
                for old_s, new_s in zip(state.backbone_states, bb_cand):
                    if hasattr(old_s, "m"):
                        next_bb.append(
                            type(old_s)(
                                m=torch.where(is_boundary.view(B, 1, 1, 1), new_s.m, old_s.m),
                                conv_buf=torch.where(is_boundary.view(B, 1, 1), new_s.conv_buf, old_s.conv_buf),
                                base_doc_id=torch.where(is_boundary, new_s.base_doc_id, old_s.base_doc_id),
                            )
                        )
                    else:
                        next_bb.append(
                            type(old_s)(
                                k_buf=torch.where(is_boundary.view(B, 1, 1, 1), new_s.k_buf, old_s.k_buf),
                                v_buf=torch.where(is_boundary.view(B, 1, 1, 1), new_s.v_buf, old_s.v_buf),
                                pos_buf=torch.where(is_boundary.view(B, 1), new_s.pos_buf, old_s.pos_buf),
                                valid_buf=torch.where(is_boundary.view(B, 1), new_s.valid_buf, old_s.valid_buf),
                                step_pos=torch.where(is_boundary, new_s.step_pos, old_s.step_pos),
                                write_ptr=new_s.write_ptr,
                            )
                        )
            next_patcher = PatcherStreamState(
                prev_h_enc=next_patcher.prev_h_enc,
                has_prev=next_patcher.has_prev,
                patch_sum=next_patcher.patch_sum,
                patch_count=next_patcher.patch_count,
                doc_pos=next_patcher.doc_pos,
                steps_since_raw_fire=next_patcher.steps_since_raw_fire,
                prev2_bytes=next_patcher.prev2_bytes,
                intra_pos=next_patcher.intra_pos,
                cur_z_hat=next_z,
            )
        else:
            next_bb = state.backbone_states

        return is_boundary, DCPAV5StreamState(
            enc_states=next_enc,
            backbone_states=next_bb,
            dec_states=state.dec_states,
            patcher=next_patcher,
            prev_byte=observed_byte.to(torch.long),
            doc_id=state.doc_id,
        )

    @torch.no_grad()
    def generate(
        self,
        prompt_bytes: bytes,
        max_new_bytes: int = 128,
        temperature: float = 0.8,
        top_p: float = 0.9,
        stop_byte: Optional[int] = 0x04,
    ) -> bytes:
        """Simple O(1)-state streaming UTF-8 byte generation."""
        dev = self.embed.weight.device
        st = self.init_stream_state(batch_size=1, device=dev)
        # Prefill prompt byte-by-byte through O(1) streaming path
        for b in prompt_bytes:
            _, st = self.step_streaming_predict(st)
            _, st = self.step_streaming_absorb(torch.tensor([b], device=dev, dtype=torch.long), st)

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
            _, st = self.step_streaming_absorb(torch.tensor([nxt], device=dev, dtype=torch.long), st)
        return bytes(out)


__all__ = ["DCPAV5ForwardOutput", "DCPAModelV5"]
