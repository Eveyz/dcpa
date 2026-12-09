"""Lightweight Shared EpisodicSlotBank for DCPA v6 (O(1) Exact Recall + Cosine Conflict Overwrite).

First-principles redesign of v4's Episodic Slot Bank for maximum GPU throughput (<4% overhead)
and multi-hop latent deliberation:
  - Written ONCE per sequence right after Prelude using hoisted Tensor-Core projections and
    chunk-aligned Top-m (`C_ep = 64, m = 2`) writes — aligned 1:1 with `swa_window = 64` and
    `delta_chunk_size = 64` (so local 64 patches live in SWA; anything older lives in the Bank!).
  - Cosine conflict detection (`sim >= ep_overwrite_sim`) overwrites matching existing slots
    in-place for true one-shot user corrections and dynamic rule updates.
  - Read-only queried inside EVERY iteration of `SharedCore` via a single batched matmul across
    all `P * N_c` chunks (ZERO Python loops on read!) with bounded learnable attention sink
    (`b_sink <= ep_sink_max`) so the bank stays silent on empty/irrelevant queries without ever
    collapsing permanently.
  - Strictly causal (`chunk c` reads only snapshots written by chunks `< c`), strictly
    document-isolated (`slot_doc_id == doc_id`), and bit-equivalent (`< 1e-5` fp32) between
    batched parallel forward and O(1) streaming inference.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from dcpa.interfaces import DCPAV6Config, EpisodicBankState
from dcpa.ops.fp32 import fp32_island
from dcpa.ops.rmsnorm import RMSNorm

EMPTY_DOC_SENTINEL: int = -999999


def _safe_l2_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Zero-safe L2 normalization with smooth bounded gradient at 0."""
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).sum(dim=-1, keepdim=True) + float(eps))


@dataclass(frozen=True)
class EpisodicBankTrace:
    """Pre-chunk bank snapshots written once after Prelude and reused read-only across all Core loops."""

    slot_keys: torch.Tensor     # [P, N_c, N_slots, d_k] float32
    slot_vals: torch.Tensor     # [P, N_c, N_slots, d_v] float32
    slot_valid: torch.Tensor    # [P, N_c, N_slots] bool
    slot_doc_id: torch.Tensor   # [P, N_c, N_slots] int32
    chunk_size: int
    final_state: EpisodicBankState
    mean_salience: torch.Tensor   # scalar float32
    overwrite_rate: torch.Tensor  # scalar float32
    ortho_loss: torch.Tensor      # scalar float32


class EpisodicSlotBank(nn.Module):
    """Lightweight O(1) Hippocampal Episodic Slot Bank (Write Once, Multi-Hop Read in Loop Core)."""

    def __init__(self, cfg: DCPAV6Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.D = int(cfg.d_model)
        self.n_slots = int(cfg.ep_num_slots)
        self.d_k = int(cfg.ep_dk)
        self.d_v = int(cfg.ep_dv)
        self.chunk_size = int(cfg.ep_chunk_size)
        self.writes_per_chunk = int(cfg.ep_writes_per_chunk)
        self.overwrite_sim = float(cfg.ep_overwrite_sim)
        self.hit_sim = float(cfg.ep_hit_sim)
        self.slot_decay = float(cfg.ep_slot_decay)
        self.write_threshold = float(cfg.ep_write_threshold)
        self.sink_max = float(cfg.ep_sink_max)
        self.eps = float(cfg.eps)

        # Write projections (hoisted once over [P, S, D] in native BF16/FP16 Tensor Cores)
        self.norm_write = RMSNorm(self.D, eps=self.eps)
        self.w_k = nn.Linear(self.D, self.d_k, bias=False)
        self.w_v = nn.Linear(self.D, self.d_v, bias=False)
        self.w_sal = nn.Linear(self.D, 1, bias=True)
        # Surprise modulation scalar: drives high-surprise patches to win Top-m immediately
        self.alpha_surp = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

        # Read projections (called read-only inside every SharedCore iteration)
        self.norm_query = RMSNorm(self.D, eps=self.eps)
        self.w_q = nn.Linear(self.D, self.d_k, bias=False)
        self.norm_out = RMSNorm(self.d_v, eps=self.eps)
        self.w_o = nn.Linear(self.d_v, self.D, bias=False)

        # Sharp cosine attention temperature & bounded learnable silence sink
        self.log_temp = nn.Parameter(torch.tensor(math.log(10.0), dtype=torch.float32))
        self.b_sink = nn.Parameter(torch.tensor(3.0, dtype=torch.float32))
        self.gate_out = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

        self.register_buffer("_eye_c", torch.eye(self.chunk_size, dtype=torch.float32), persistent=False)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.w_sal.weight, std=0.02)
        nn.init.zeros_(self.w_sal.bias)
        nn.init.normal_(self.w_o.weight, std=0.02)

    def init_state(self, batch_size: int, device: Optional[torch.device] = None) -> EpisodicBankState:
        """Allocate strictly O(1) fp32 EpisodicSlotBank state (slots + C_ep staging buffer)."""
        dev = self.w_k.weight.device if device is None else device
        B = int(batch_size)
        return EpisodicBankState(
            slot_keys=torch.zeros((B, self.n_slots, self.d_k), device=dev, dtype=torch.float32),
            slot_vals=torch.zeros((B, self.n_slots, self.d_v), device=dev, dtype=torch.float32),
            slot_imp=torch.zeros((B, self.n_slots), device=dev, dtype=torch.float32),
            slot_valid=torch.zeros((B, self.n_slots), device=dev, dtype=torch.bool),
            slot_doc_id=torch.full((B, self.n_slots), EMPTY_DOC_SENTINEL, device=dev, dtype=torch.int32),
            buf_keys=torch.zeros((B, self.chunk_size, self.d_k), device=dev, dtype=torch.float32),
            buf_vals=torch.zeros((B, self.chunk_size, self.d_v), device=dev, dtype=torch.float32),
            buf_q_hit=torch.zeros((B, self.chunk_size, self.d_k), device=dev, dtype=torch.float32),
            buf_sal=torch.zeros((B, self.chunk_size), device=dev, dtype=torch.float32),
            buf_valid=torch.zeros((B, self.chunk_size), device=dev, dtype=torch.bool),
            buf_doc_id=torch.full((B, self.chunk_size), EMPTY_DOC_SENTINEL, device=dev, dtype=torch.int32),
            buf_pos=0,
        )

    def _chunk_write_step(
        self,
        cand_keys_c: torch.Tensor,   # [P, C, d_k] fp32 unit-norm
        cand_vals_c: torch.Tensor,   # [P, C, d_v] fp32
        sal_c: torch.Tensor,         # [P, C] fp32 in [0, 1]
        valid_c: torch.Tensor,       # [P, C] bool
        doc_id_c: torch.Tensor,      # [P, C] int32
        slot_keys: torch.Tensor,     # [P, N_s, d_k] fp32
        slot_vals: torch.Tensor,     # [P, N_s, d_v] fp32
        slot_imp: torch.Tensor,      # [P, N_s] fp32
        slot_valid: torch.Tensor,    # [P, N_s] bool
        slot_doc_id: torch.Tensor,   # [P, N_s] int32
        q_hit_c: Optional[torch.Tensor] = None,  # [P, C, d_k] fp32 unit-norm for zero-sandwich LRU hit refresh
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Chunk-boundary Top-m write with access-based LRU hit refresh & cosine conflict overwrite."""
        P, C, _ = cand_keys_c.shape
        N_s = self.n_slots
        m = min(self.writes_per_chunk, C)
        dev = cand_keys_c.device

        # Find each lane's final active document entering the next chunk
        pos_c = torch.arange(C, device=dev, dtype=torch.int64).unsqueeze(0)
        any_valid = valid_c.any(dim=1)  # [P]
        last_idx = torch.where(valid_c, pos_c, torch.zeros_like(pos_c)).max(dim=1).values
        next_doc = doc_id_c.gather(1, last_idx.unsqueeze(1)).squeeze(1)

        # Decay surviving slots of active doc; invalidate slots belonging to obsolete docs
        same_as_next = slot_valid & (slot_doc_id == next_doc.unsqueeze(1))
        cur_valid = torch.where(any_valid.unsqueeze(1), same_as_next, slot_valid)
        cur_imp = torch.where(
            any_valid.unsqueeze(1),
            torch.where(same_as_next, slot_imp * self.slot_decay, torch.zeros_like(slot_imp)),
            slot_imp,
        )
        cur_keys = slot_keys
        cur_vals = slot_vals
        cur_doc = slot_doc_id

        # Select Top-m salient segments belonging to active doc; sort chronologically so later overwrites earlier
        elig = valid_c & (doc_id_c == next_doc.unsqueeze(1))

        # Zero-sandwich Access-Based LRU Refresh: protect frequently referenced slots against eviction!
        if q_hit_c is not None:
            hit_sims = torch.matmul(q_hit_c.detach(), cur_keys.detach().transpose(-1, -2))  # [P, C, N_s]
            hit_elig = elig.unsqueeze(-1) & cur_valid.unsqueeze(1)
            hit_masked = torch.where(hit_elig, hit_sims, torch.full_like(hit_sims, -2.0))
            max_hit = hit_masked.max(dim=1).values  # [P, N_s]
            hit_refresh = torch.where(
                max_hit >= self.hit_sim, max_hit.clamp(0.0, 1.0), torch.zeros_like(max_hit)
            )
            cur_imp = torch.maximum(cur_imp, hit_refresh)
        score_topk = torch.where(elig, sal_c, torch.full_like(sal_c, -1.0))
        top_sal, top_idx = torch.topk(score_topk, k=m, dim=1)
        order = torch.argsort(top_idx, dim=1)
        top_idx = top_idx.gather(1, order)
        top_sal = top_sal.gather(1, order)

        cand_k = cand_keys_c.gather(1, top_idx.unsqueeze(-1).expand(P, m, self.d_k))
        cand_v = cand_vals_c.gather(1, top_idx.unsqueeze(-1).expand(P, m, self.d_v))
        cand_ok = (top_sal > self.write_threshold) & any_valid.unsqueeze(1)

        ow_count = torch.zeros((), device=dev, dtype=torch.float32)
        wr_count = torch.zeros((), device=dev, dtype=torch.float32)

        for j in range(m):
            k_j = cand_k[:, j, :]
            v_j = cand_v[:, j, :]
            s_j = top_sal[:, j].clamp(0.0, 1.0)
            ok_j = cand_ok[:, j]

            # Cosine conflict detection -> in-place overwrite matching slot; else evict empty / lowest imp
            sims = (cur_keys * k_j.unsqueeze(1)).sum(dim=-1)  # [P, N_s]
            sims_masked = torch.where(cur_valid, sims, torch.full_like(sims, -2.0))
            max_sim, match_idx = sims_masked.max(dim=1)
            is_ow = (max_sim >= self.overwrite_sim) & ok_j

            evict_score = torch.where(cur_valid, cur_imp, torch.full_like(cur_imp, -1.0))
            evict_idx = evict_score.argmin(dim=1)
            tgt_idx = torch.where(is_ow, match_idx, evict_idx)

            w_oh = F.one_hot(tgt_idx, num_classes=N_s).to(torch.float32) * ok_j.to(torch.float32).unsqueeze(1)
            w_u = w_oh.unsqueeze(-1)
            cur_keys = (1.0 - w_u) * cur_keys + w_u * k_j.unsqueeze(1)
            cur_vals = (1.0 - w_u) * cur_vals + w_u * (s_j.view(P, 1, 1) * v_j.unsqueeze(1))
            cur_imp = (1.0 - w_oh) * cur_imp + w_oh * s_j.unsqueeze(1)
            cur_valid = cur_valid | (w_oh > 0.5)
            cur_doc = torch.where(w_oh > 0.5, next_doc.unsqueeze(1).expand(P, N_s), cur_doc)

            ow_count = ow_count + is_ow.to(torch.float32).sum()
            wr_count = wr_count + ok_j.to(torch.float32).sum()

        ow_rate = ow_count / wr_count.clamp_min(1.0)
        return cur_keys, cur_vals, cur_imp, cur_valid, cur_doc, ow_rate

    def write_sequence(
        self,
        x_pre: torch.Tensor,          # [P, S, D]
        patch_surp: torch.Tensor,     # [P, S] fp32 strictly causal patch surprise
        seg_doc_id: torch.Tensor,     # [P, S] int32
        seg_valid: torch.Tensor,      # [P, S] bool
        init_state: Optional[EpisodicBankState] = None,
    ) -> EpisodicBankTrace:
        """Hoisted write pass executed ONCE after Prelude; produces read-only chunk snapshots."""
        P, S, _ = x_pre.shape
        dev = x_pre.device

        C = self.chunk_size if (S % self.chunk_size == 0) else min(self.chunk_size, S)
        while C > 1 and (S % C) != 0:
            C -= 1
        N_c = S // C

        # Hoisted Tensor-Core projections across entire [P, S, D]
        x_n = self.norm_write(x_pre)
        k_raw = self.w_k(x_n)
        v_raw = self.w_v(x_n)
        sal_raw = self.w_sal(x_n).squeeze(-1)
        q_hit_raw = self.w_q(self.norm_query(x_pre))

        st = self.init_state(P, device=dev) if init_state is None else init_state

        with fp32_island(dev):
            k_f = _safe_l2_normalize(F.silu(k_raw.float()), eps=self.eps)
            v_f = v_raw.float()
            q_hit_f = _safe_l2_normalize(F.silu(q_hit_raw.float()), eps=self.eps)
            sal_f = torch.sigmoid(sal_raw.float() + self.alpha_surp.float() * patch_surp.float()) * seg_valid.float()

            k_ch = k_f.view(P, N_c, C, self.d_k)
            v_ch = v_f.view(P, N_c, C, self.d_v)
            q_hit_ch = q_hit_f.view(P, N_c, C, self.d_k)
            sal_ch = sal_f.view(P, N_c, C)
            val_ch = seg_valid.view(P, N_c, C)
            doc_ch = seg_doc_id.view(P, N_c, C)

            s_keys = st.slot_keys.float()
            s_vals = st.slot_vals.float()
            s_imp = st.slot_imp.float()
            s_val = st.slot_valid
            s_doc = st.slot_doc_id

            snap_k: list[torch.Tensor] = []
            snap_v: list[torch.Tensor] = []
            snap_val: list[torch.Tensor] = []
            snap_doc: list[torch.Tensor] = []
            ow_rates: list[torch.Tensor] = []

            for c_idx in range(N_c):
                # Record STRICTLY CAUSAL pre-chunk snapshot (only chunks < c_idx)
                snap_k.append(s_keys)
                snap_v.append(s_vals)
                snap_val.append(s_val)
                snap_doc.append(s_doc)

                s_keys, s_vals, s_imp, s_val, s_doc, ow_r = self._chunk_write_step(
                    cand_keys_c=k_ch[:, c_idx],
                    cand_vals_c=v_ch[:, c_idx],
                    sal_c=sal_ch[:, c_idx],
                    valid_c=val_ch[:, c_idx],
                    doc_id_c=doc_ch[:, c_idx],
                    slot_keys=s_keys,
                    slot_vals=s_vals,
                    slot_imp=s_imp,
                    slot_valid=s_val,
                    slot_doc_id=s_doc,
                    q_hit_c=q_hit_ch[:, c_idx],
                )
                ow_rates.append(ow_r)

            valid_denom = seg_valid.float().sum().clamp_min(1.0)
            mean_sal = (sal_f * seg_valid.float()).sum() / valid_denom
            ow_mean = torch.stack(ow_rates).mean() if ow_rates else torch.zeros((), device=dev, dtype=torch.float32)

            # Lightweight intra-chunk key orthogonality hinge prevents slot key collapse
            eye_c = self._eye_c.to(device=dev) if C == self.chunk_size else torch.eye(C, device=dev, dtype=torch.float32)
            off_diag = (1.0 - eye_c).view(1, 1, C, C)
            pair_val = (val_ch.unsqueeze(-1) & val_ch.unsqueeze(-2)).float() * off_diag
            kk = torch.matmul(k_ch, k_ch.transpose(-1, -2))
            ortho_loss = (F.relu(kk.abs() - 0.35).pow(2) * pair_val).sum() / pair_val.sum().clamp_min(1.0)

        final_state = EpisodicBankState(
            slot_keys=s_keys.detach(),
            slot_vals=s_vals.detach(),
            slot_imp=s_imp.detach(),
            slot_valid=s_val.detach(),
            slot_doc_id=s_doc.detach(),
            buf_keys=st.buf_keys,
            buf_vals=st.buf_vals,
            buf_q_hit=st.buf_q_hit,
            buf_sal=st.buf_sal,
            buf_valid=st.buf_valid,
            buf_doc_id=st.buf_doc_id,
            buf_pos=0,
        )
        return EpisodicBankTrace(
            slot_keys=torch.stack(snap_k, dim=1),
            slot_vals=torch.stack(snap_v, dim=1),
            slot_valid=torch.stack(snap_val, dim=1),
            slot_doc_id=torch.stack(snap_doc, dim=1),
            chunk_size=C,
            final_state=final_state,
            mean_salience=mean_sal,
            overwrite_rate=ow_mean,
            ortho_loss=ortho_loss,
        )

    def read_sequence(
        self,
        q_seq: torch.Tensor,        # [P, S, D]
        seg_doc_id: torch.Tensor,   # [P, S] int32
        seg_valid: torch.Tensor,    # [P, S] bool
        slot_keys: torch.Tensor,    # [P, N_c, N_slots, d_k] fp32
        slot_vals: torch.Tensor,    # [P, N_c, N_slots, d_v] fp32
        slot_valid: torch.Tensor,   # [P, N_c, N_slots] bool
        slot_doc_id: torch.Tensor,  # [P, N_c, N_slots] int32
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-shot batched read-only lookup across all chunks (ZERO Python loops!).

        Returns `(delta_out [P, S, D], mean_attn_mass scalar fp32)` where `mean_attn_mass`
        measures average probability mass on real episodic slots (1 - sink_prob).
        """
        P, S, _ = q_seq.shape
        N_c = slot_keys.shape[1]
        C = S // N_c
        dev = q_seq.device
        orig_dtype = q_seq.dtype

        q_raw = self.w_q(self.norm_query(q_seq))
        with fp32_island(dev):
            q_f = _safe_l2_normalize(F.silu(q_raw.float()), eps=self.eps).view(P, N_c, C, self.d_k)
            doc_ch = seg_doc_id.view(P, N_c, C)

            temp = torch.exp(self.log_temp.float().clamp(-2.0, 4.0))
            b_sink = self.b_sink.float().clamp(-2.0, self.sink_max)

            sims = torch.matmul(q_f, slot_keys.transpose(-1, -2))  # [P, N_c, C, N_slots]
            mask = slot_valid.unsqueeze(2) & (slot_doc_id.unsqueeze(2) == doc_ch.unsqueeze(-1))
            logits = torch.where(mask, temp * sims, torch.full_like(sims, -1.0e4))
            sink = b_sink.view(1, 1, 1, 1).expand(P, N_c, C, 1)
            probs = F.softmax(torch.cat([logits, sink], dim=-1), dim=-1)[..., :-1]  # [P, N_c, C, N_slots]

            o_f = torch.matmul(probs, slot_vals).reshape(P, S, self.d_v)
            slot_mass = probs.sum(dim=-1).reshape(P, S)
            mean_mass = (slot_mass * seg_valid.float()).sum() / seg_valid.float().sum().clamp_min(1.0)

        delta = torch.tanh(self.gate_out).to(orig_dtype) * self.w_o(self.norm_out(o_f.to(orig_dtype)))
        delta = torch.where(seg_valid.unsqueeze(-1), delta, torch.zeros_like(delta))
        return delta, mean_mass

    # ------------------------------------------------------------------
    # Strictly O(1) Streaming Inference (Bit-Exact Parity with Batch)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def step_streaming_read(
        self,
        q_step: torch.Tensor,      # [B, D]
        doc_id: torch.Tensor,      # [B] int32
        state: EpisodicBankState,
    ) -> torch.Tensor:
        """Read-only O(1) slot lookup against committed slots (can be called multiple times per patch!)."""
        B = q_step.shape[0]
        orig_dtype = q_step.dtype
        q_raw = self.w_q(self.norm_query(q_step))
        with fp32_island(q_step.device):
            q_f = _safe_l2_normalize(F.silu(q_raw.float()), eps=self.eps)  # [B, d_k]
            temp = torch.exp(self.log_temp.float().clamp(-2.0, 4.0))
            b_sink = self.b_sink.float().clamp(-2.0, self.sink_max)

            sims = (state.slot_keys.float() * q_f.unsqueeze(1)).sum(dim=-1)  # [B, N_slots]
            mask = state.slot_valid & (state.slot_doc_id == doc_id.unsqueeze(1))
            logits = torch.where(mask, temp * sims, torch.full_like(sims, -1.0e4))
            sink = b_sink.view(1, 1).expand(B, 1)
            probs = F.softmax(torch.cat([logits, sink], dim=-1), dim=-1)[..., :-1]  # [B, N_slots]
            o_f = torch.einsum("bs,bsv->bv", probs, state.slot_vals.float())

        return torch.tanh(self.gate_out).to(orig_dtype) * self.w_o(self.norm_out(o_f.to(orig_dtype)))

    @torch.no_grad()
    def step_streaming_absorb(
        self,
        x_pre_step: torch.Tensor,  # [B, D]
        patch_surp: torch.Tensor,  # [B] fp32
        doc_id: torch.Tensor,      # [B] int32
        doc_reset: torch.Tensor,   # [B] bool
        state: EpisodicBankState,
    ) -> EpisodicBankState:
        """Buffer one Prelude patch and flush Top-m into committed slots every `C_ep` patches."""
        x_n = self.norm_write(x_pre_step)
        k_raw = self.w_k(x_n)
        v_raw = self.w_v(x_n)
        sal_raw = self.w_sal(x_n).squeeze(-1)
        q_hit_raw = self.w_q(self.norm_query(x_pre_step))

        with fp32_island(x_pre_step.device):
            k_f = _safe_l2_normalize(F.silu(k_raw.float()), eps=self.eps)
            v_f = v_raw.float()
            q_hit_f = _safe_l2_normalize(F.silu(q_hit_raw.float()), eps=self.eps)
            sal_f = torch.sigmoid(sal_raw.float() + self.alpha_surp.float() * patch_surp.float())

            rst = doc_reset.bool()
            s_keys = state.slot_keys.clone()
            s_vals = state.slot_vals.clone()
            s_imp = torch.where(rst.unsqueeze(1), torch.zeros_like(state.slot_imp), state.slot_imp)
            s_val = torch.where(rst.unsqueeze(1), torch.zeros_like(state.slot_valid), state.slot_valid)
            s_doc = torch.where(
                rst.unsqueeze(1),
                torch.full_like(state.slot_doc_id, EMPTY_DOC_SENTINEL),
                state.slot_doc_id,
            )

            buf_k = state.buf_keys.clone()
            buf_v = state.buf_vals.clone()
            buf_qh = state.buf_q_hit.clone()
            buf_s = state.buf_sal.clone()
            buf_val = torch.where(rst.unsqueeze(1), torch.zeros_like(state.buf_valid), state.buf_valid)
            buf_doc = torch.where(
                rst.unsqueeze(1),
                torch.full_like(state.buf_doc_id, EMPTY_DOC_SENTINEL),
                state.buf_doc_id,
            )

            pos = int(state.buf_pos)
            buf_k[:, pos] = k_f
            buf_v[:, pos] = v_f
            buf_qh[:, pos] = q_hit_f
            buf_s[:, pos] = sal_f
            buf_val[:, pos] = True
            buf_doc[:, pos] = doc_id.to(torch.int32)
            pos += 1

            if pos >= self.chunk_size:
                s_keys, s_vals, s_imp, s_val, s_doc, _ = self._chunk_write_step(
                    cand_keys_c=buf_k,
                    cand_vals_c=buf_v,
                    sal_c=buf_s,
                    valid_c=buf_val,
                    doc_id_c=buf_doc,
                    slot_keys=s_keys,
                    slot_vals=s_vals,
                    slot_imp=s_imp,
                    slot_valid=s_val,
                    slot_doc_id=s_doc,
                    q_hit_c=buf_qh,
                )
                buf_val.zero_()
                buf_doc.fill_(EMPTY_DOC_SENTINEL)
                pos = 0

        return EpisodicBankState(
            slot_keys=s_keys,
            slot_vals=s_vals,
            slot_imp=s_imp,
            slot_valid=s_val,
            slot_doc_id=s_doc,
            buf_keys=buf_k,
            buf_vals=buf_v,
            buf_q_hit=buf_qh,
            buf_sal=buf_s,
            buf_valid=buf_val,
            buf_doc_id=buf_doc,
            buf_pos=pos,
        )

    @torch.no_grad()
    def flush_staging_buffer(self, state: EpisodicBankState) -> EpisodicBankState:
        """Immediately commit buffered patches to episodic slots (useful at interactive turn boundaries)."""
        if state.buf_pos <= 0:
            return state
        p = int(state.buf_pos)
        with fp32_island(state.slot_keys.device):
            s_keys, s_vals, s_imp, s_val, s_doc, _ = self._chunk_write_step(
                cand_keys_c=state.buf_keys[:, :p],
                cand_vals_c=state.buf_vals[:, :p],
                sal_c=state.buf_sal[:, :p],
                valid_c=state.buf_valid[:, :p],
                doc_id_c=state.buf_doc_id[:, :p],
                slot_keys=state.slot_keys,
                slot_vals=state.slot_vals,
                slot_imp=state.slot_imp,
                slot_valid=state.slot_valid,
                slot_doc_id=state.slot_doc_id,
                q_hit_c=state.buf_q_hit[:, :p],
            )
        buf_val = torch.zeros_like(state.buf_valid)
        buf_doc = torch.full_like(state.buf_doc_id, EMPTY_DOC_SENTINEL)
        return EpisodicBankState(
            slot_keys=s_keys,
            slot_vals=s_vals,
            slot_imp=s_imp,
            slot_valid=s_val,
            slot_doc_id=s_doc,
            buf_keys=state.buf_keys,
            buf_vals=state.buf_vals,
            buf_q_hit=state.buf_q_hit,
            buf_sal=state.buf_sal,
            buf_valid=buf_val,
            buf_doc_id=buf_doc,
            buf_pos=0,
        )


__all__ = ["EpisodicBankTrace", "EpisodicSlotBank"]
