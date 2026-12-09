"""DCPA v6 Milestone 2 — Brain-Native Offline Sleep Consolidation & Additive Dead-Zone Plugins.

Implements the complete continual-learning sleep cycle for `DCPAModelV6`:
  1. Awake High-Surprise Episode Capture & Bounded Replay Ring (`AwakeEpisode`, `SleepReplayRing`):
     - Crash-safe JSONL ring (default 4 MB cap) protecting pinned user teachings & high-surprise turns.
     - Single-plugin compaction: mixes new awake episodes with previously consolidated archive episodes
       so Night 1 + Night 2 + ... compact cleanly into ONE `personal_sleep.dcpa_expert.safetensors`.
     - Zero-cheating document isolation: each episode packs with its own `doc_id` so the plugin must
       internalize recall into neocortical weights rather than relying on short-term EpisodicSlotBank.
  2. Whitened-LDA Prototype Calibration & Dual-Precision Hard Dead-Zone Lock:
     - Hooks normalized post-`moe.norm` hidden states across ALL `n_unique_layers` AND ALL Ouro Core loops.
     - Solves regularized whitened LDA directions `(M_a + lambda I)^-1 mu_c` with spherical k-means++
       sub-clustering and automatic margin selection against general anchor hidden states.
     - Trains ONLY the mounted `TrainablePluginModule` (`DCPAModelV6` weights & buffers 100% frozen!)
       with anchor cosine repulsion + target attraction + cross-expert diversity losses.
     - Locks `tau >= max(tau_min, max_anchor_cos_all_precisions + safety_margin)` across all verified
       Ouro loop depths (`R`), auto-sealing any inseparable slot, then runs a locked-tau polish pass so
       target BPB drops maximally while anchor logit drift is guaranteed exact `0.0` (`< 1e-6`).
  3. Atomic `.dcpa_expert.safetensors` Serialization & Unified Sleep/Domain Support:
     - Atomic temp-file + `os.replace` writes with architectural `arch_fingerprint` verification.
     - Shared format for both personal sleep consolidation (`--mode sleep`) and vertical domain expert
       packs (`--mode domain`).
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import math
import os
import struct
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from dcpa.interfaces import (
    IDX_RECORD_FMT,
    DCPAV6Config,
    PluginExpertPack,
    StaticGridBatch,
)
from dcpa.model_v6 import DCPAModelV6

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from utils.chat_protocol import (
    TURN_ASST_PREFIX,
    TURN_EOT_SUFFIX,
    TURN_USER_PREFIX,
    detect_lang_id,
    encode_dialogue_turns,
    sanitize_raw_text,
)

try:
    from utils.device import amp_autocast, is_bf16_enabled
except Exception:  # pragma: no cover - fallback when imported outside repo root
    def is_bf16_enabled(device: torch.device, enabled: bool = True) -> bool:  # type: ignore[misc]
        return False

    def amp_autocast(device: torch.device, *, dtype: torch.dtype = torch.bfloat16, enabled: bool = True):  # type: ignore[misc]
        return contextlib.nullcontext()


PLUGIN_FORMAT_V6: str = "dcpa_v6_plugin"
DEFAULT_SLEEP_PACK_ID: str = "personal_sleep"
DEFAULT_RING_MAX_BYTES: int = 4 * 1024 * 1024  # 4 MB bounded replay ring


# ---------------------------------------------------------------------------
# 1. Awake Episode Capture & Bounded Replay Ring (Compaction-Ready)
# ---------------------------------------------------------------------------


@dataclass
class AwakeEpisode:
    """Single captured awake episode (high-surprise chat turn, explicit teaching, or document)."""

    episode_id: str
    text: str
    raw_bytes_b64: str
    loss_mask_b64: str
    peak_surprise: float
    mean_surprise: float
    pinned: bool = False
    source: str = "chat_surprise"  # chat_surprise | explicit_remember | correction | document
    created_at: float = 0.0
    consolidated_nights: int = 0
    domain_id: int = 0

    def raw_bytes(self) -> bytes:
        return base64.b64decode(self.raw_bytes_b64.encode("ascii"))

    def loss_mask(self) -> bytes:
        return base64.b64decode(self.loss_mask_b64.encode("ascii"))

    def num_bytes(self) -> int:
        return len(self.raw_bytes())

    def to_json_line(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def from_json_line(cls, line: str) -> AwakeEpisode:
        data = json.loads(line)
        return cls(**data)


def _make_episode_id(raw_bytes: bytes, source: str) -> str:
    h = hashlib.sha256(source.encode("utf-8") + b"\x00" + raw_bytes).hexdigest()[:12]
    return f"ep_{h}"


class SleepReplayRing:
    """Bounded crash-safe awake episode ring supporting Night-1 + Night-2 mixed-replay compaction."""

    def __init__(
        self,
        ring_dir: Optional[str | Path] = None,
        *,
        max_bytes: int = DEFAULT_RING_MAX_BYTES,
    ) -> None:
        self.ring_dir = Path(ring_dir) if ring_dir is not None else None
        self.max_bytes = max(4096, int(max_bytes))
        self.episodes: list[AwakeEpisode] = []
        if self.ring_dir is not None:
            self.load()

    @property
    def episodes_path(self) -> Optional[Path]:
        return (self.ring_dir / "episodes.jsonl") if self.ring_dir is not None else None

    def total_bytes(self) -> int:
        return sum(ep.num_bytes() for ep in self.episodes)

    def stats(self) -> dict[str, Any]:
        unconsolidated = sum(1 for ep in self.episodes if ep.consolidated_nights == 0)
        pinned = sum(1 for ep in self.episodes if ep.pinned)
        peak = max((ep.peak_surprise for ep in self.episodes), default=0.0)
        return {
            "count": len(self.episodes),
            "unconsolidated": unconsolidated,
            "consolidated": len(self.episodes) - unconsolidated,
            "pinned": pinned,
            "total_bytes": self.total_bytes(),
            "max_bytes": self.max_bytes,
            "peak_surprise": peak,
            "ring_dir": str(self.ring_dir) if self.ring_dir is not None else None,
        }

    def load(self) -> int:
        p = self.episodes_path
        if p is None or not p.is_file():
            return 0
        loaded: list[AwakeEpisode] = []
        for raw_line in p.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                loaded.append(AwakeEpisode.from_json_line(line))
            except Exception:
                continue
        self.episodes = loaded
        return len(self.episodes)

    def save(self) -> Optional[Path]:
        p = self.episodes_path
        if p is None:
            return None
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = "".join(ep.to_json_line() + "\n" for ep in self.episodes)
        if str(p).startswith(("/content/drive", "/mnt/gdrive")):
            p.write_text(payload, encoding="utf-8")
        else:
            tmp = p.with_suffix(".jsonl.tmp")
            tmp.write_text(payload, encoding="utf-8")
            os.replace(tmp, p)
        return p

    def _evict_if_needed(self) -> int:
        evicted = 0
        while self.total_bytes() > self.max_bytes and len(self.episodes) > 1:
            # Protect pinned episodes first; among unpinned, evict lowest-surprise oldest first.
            unpinned_idxs = [i for i, ep in enumerate(self.episodes) if not ep.pinned]
            if unpinned_idxs:
                victim = min(
                    unpinned_idxs,
                    key=lambda i: (self.episodes[i].peak_surprise, self.episodes[i].created_at),
                )
            else:
                victim = min(range(len(self.episodes)), key=lambda i: self.episodes[i].created_at)
            self.episodes.pop(victim)
            evicted += 1
        return evicted

    def _upsert_episode(self, ep: AwakeEpisode, *, persist: bool = True) -> AwakeEpisode:
        for idx, existing in enumerate(self.episodes):
            if existing.episode_id == ep.episode_id:
                ep.pinned = bool(ep.pinned or existing.pinned)
                ep.peak_surprise = max(float(ep.peak_surprise), float(existing.peak_surprise))
                ep.consolidated_nights = min(int(existing.consolidated_nights), int(ep.consolidated_nights))
                self.episodes[idx] = ep
                break
        else:
            self.episodes.append(ep)
        self._evict_if_needed()
        if persist:
            self.save()
        return ep

    def add_chat_turn(
        self,
        user_text: str,
        asst_text: str,
        *,
        peak_surprise: float = 2.0,
        mean_surprise: float = 1.0,
        pinned: bool = False,
        source: str = "chat_surprise",
        persist: bool = True,
    ) -> AwakeEpisode:
        """Capture a framed `(user, assistant)` dialogue turn with exact SFT supervision mask."""
        lang_id = detect_lang_id(f"{user_text}\n{asst_text}")
        enc = encode_dialogue_turns([(user_text, asst_text)], lang_id=lang_id)
        ep = AwakeEpisode(
            episode_id=_make_episode_id(enc.raw_bytes, source),
            text=f"U: {sanitize_raw_text(user_text).strip()}\nA: {sanitize_raw_text(asst_text).strip()}",
            raw_bytes_b64=base64.b64encode(enc.raw_bytes).decode("ascii"),
            loss_mask_b64=base64.b64encode(enc.loss_mask_bytes).decode("ascii"),
            peak_surprise=float(peak_surprise),
            mean_surprise=float(mean_surprise),
            pinned=bool(pinned),
            source=str(source),
            created_at=time.time(),
            consolidated_nights=0,
            domain_id=int(lang_id),
        )
        return self._upsert_episode(ep, persist=persist)

    def add_fact(
        self,
        fact_text: str,
        *,
        cue_question: Optional[str] = None,
        pinned: bool = True,
        peak_surprise: float = 4.0,
        source: str = "explicit_remember",
        persist: bool = True,
    ) -> AwakeEpisode:
        """Pin a personal fact or Q&A teaching into the awake ring for offline sleep consolidation."""
        clean_fact = sanitize_raw_text(fact_text).strip()
        if not clean_fact:
            raise ValueError("Fact text must be non-empty.")
        if cue_question is not None and sanitize_raw_text(cue_question).strip():
            return self.add_chat_turn(
                cue_question,
                clean_fact,
                peak_surprise=peak_surprise,
                mean_surprise=peak_surprise * 0.6,
                pinned=pinned,
                source=source,
                persist=persist,
            )
        # Declarative memory: supervise the full statement bytes so completion & recall both strengthen
        raw = clean_fact.encode("utf-8", errors="strict") + b"\n"
        mask = b"\x01" * len(raw)
        ep = AwakeEpisode(
            episode_id=_make_episode_id(raw, source),
            text=clean_fact,
            raw_bytes_b64=base64.b64encode(raw).decode("ascii"),
            loss_mask_b64=base64.b64encode(mask).decode("ascii"),
            peak_surprise=float(peak_surprise),
            mean_surprise=float(peak_surprise * 0.6),
            pinned=bool(pinned),
            source=str(source),
            created_at=time.time(),
            consolidated_nights=0,
            domain_id=int(detect_lang_id(clean_fact)),
        )
        return self._upsert_episode(ep, persist=persist)

    def add_document(
        self,
        raw_bytes: bytes,
        *,
        loss_mask: Optional[bytes] = None,
        pinned: bool = False,
        peak_surprise: float = 2.0,
        mean_surprise: float = 1.0,
        source: str = "document",
        persist: bool = True,
    ) -> AwakeEpisode:
        """Add an arbitrary raw UTF-8 byte document with optional 1:1 loss mask."""
        if not raw_bytes:
            raise ValueError("Document raw_bytes must be non-empty.")
        mask = (b"\x01" * len(raw_bytes)) if loss_mask is None else bytes(loss_mask)
        if len(mask) != len(raw_bytes):
            raise ValueError(f"loss_mask length {len(mask)} != raw_bytes length {len(raw_bytes)}")
        preview = raw_bytes[:240].decode("utf-8", errors="replace").replace("\n", " ")
        ep = AwakeEpisode(
            episode_id=_make_episode_id(raw_bytes, source),
            text=preview,
            raw_bytes_b64=base64.b64encode(raw_bytes).decode("ascii"),
            loss_mask_b64=base64.b64encode(mask).decode("ascii"),
            peak_surprise=float(peak_surprise),
            mean_surprise=float(mean_surprise),
            pinned=bool(pinned),
            source=str(source),
            created_at=time.time(),
            consolidated_nights=0,
            domain_id=int(detect_lang_id(preview)),
        )
        return self._upsert_episode(ep, persist=persist)

    def mark_consolidated(self, episode_ids: Optional[Sequence[str]] = None, *, persist: bool = True) -> int:
        target_set = None if episode_ids is None else set(episode_ids)
        n_marked = 0
        for ep in self.episodes:
            if target_set is None or ep.episode_id in target_set:
                ep.consolidated_nights += 1
                n_marked += 1
        if persist:
            self.save()
        return n_marked

    def export_shards(self, out_dir: str | Path, prefix: str = "sleep_replay") -> dict[str, Path]:
        """Export ring episodes to standard DCPA `<QIBBBB` `.bin` / `.idx` / `.loss_mask.bin` shards."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        bin_p = out / f"{prefix}.bin"
        idx_p = out / f"{prefix}.idx"
        mask_p = out / f"{prefix}.loss_mask.bin"

        offset = 0
        with bin_p.open("wb") as fb, idx_p.open("wb") as fi, mask_p.open("wb") as fm:
            for ep in self.episodes:
                raw = ep.raw_bytes()
                mask = ep.loss_mask()
                if not raw:
                    continue
                fb.write(raw)
                fm.write(mask)
                fi.write(struct.pack(IDX_RECORD_FMT, offset, len(raw), ep.domain_id & 0xFF, 0, 1, 0))
                offset += len(raw)
        return {"bin": bin_p, "idx": idx_p, "loss_mask": mask_p}

    def select_compaction_episodes(self, max_episodes: int = 128) -> list[AwakeEpisode]:
        """Select mixed replay set: all new unconsolidated episodes + archived consolidated memories."""
        new_eps = [ep for ep in self.episodes if ep.consolidated_nights == 0]
        old_eps = [ep for ep in self.episodes if ep.consolidated_nights > 0]
        # Prioritize pinned + high surprise + recency among archived memories so Night 1 stays sharp!
        old_eps.sort(key=lambda e: (int(e.pinned), e.peak_surprise, e.created_at), reverse=True)
        selected = list(new_eps)
        rem = max(0, int(max_episodes) - len(selected))
        selected.extend(old_eps[:rem])
        return selected if selected else list(self.episodes[:max_episodes])


def pack_episodes_to_batches(
    episodes: Sequence[AwakeEpisode | tuple[bytes, bytes]],
    cfg: DCPAV6Config,
    *,
    device: Optional[torch.device] = None,
    grid_lanes: Optional[int] = None,
    grid_bytes: Optional[int] = None,
    max_batches: int = 16,
    repeat_small_to_fill: bool = False,
) -> list[StaticGridBatch]:
    """Pack raw `(bytes, loss_mask)` episodes into strictly document-isolated `StaticGridBatch` tensors.

    Zero mid-document truncation: each episode gets a unique `doc_id` and never crosses lane bounds.
    Uses compact `(P, T)` bounds `<= (cfg.grid_lanes, cfg.grid_bytes)` so sleep consolidation runs fast
    even on CPU/MPS without padding 200-byte memories into 4096-byte lanes.
    """
    items: list[tuple[bytes, bytes, int]] = []
    for entry in episodes:
        if isinstance(entry, AwakeEpisode):
            raw, msk, did = entry.raw_bytes(), entry.loss_mask(), entry.domain_id
        else:
            raw, msk = entry
            did = 0
        if not raw:
            continue
        items.append((raw, msk, did))
    if not items:
        raise ValueError("Cannot pack empty episode list into StaticGridBatch.")

    max_ep_len = max(len(r) for r, _, _ in items)
    max_T_cap = int(cfg.grid_bytes if grid_bytes is None else min(cfg.grid_bytes, grid_bytes))
    # Keep T compact (multiple of 64, >= 128) while comfortably holding the longest episode
    if grid_bytes is None:
        T = min(max_T_cap, max(128, ((max_ep_len + 63) // 64) * 64))
    else:
        T = max(64, int(grid_bytes))
    P = int(min(cfg.grid_lanes, max(1, len(items))) if grid_lanes is None else max(1, min(cfg.grid_lanes, grid_lanes)))

    # Truncate only if a single raw episode exceeds T (safe UTF-8 boundary)
    norm_items: list[tuple[bytes, bytes, int]] = []
    for raw, msk, did in items:
        if len(raw) > T:
            cut = T
            while cut > 1 and (raw[cut - 1] & 0xC0) == 0x80:
                cut -= 1
            raw = raw[:cut]
            msk = msk[:cut]
        norm_items.append((raw, msk, did))

    batches: list[StaticGridBatch] = []
    idx = 0
    total = len(norm_items)
    while idx < total and len(batches) < int(max_batches):
        x = torch.zeros((P, T), dtype=torch.uint8)
        doc_id = torch.full((P, T), -1, dtype=torch.int32)
        doc_start = torch.zeros((P, T), dtype=torch.bool)
        doc_end = torch.zeros((P, T), dtype=torch.bool)
        loss_w = torch.zeros((P, T), dtype=torch.float32)
        doc_meta_rows: list[list[int]] = []
        cur_doc = 0

        for lane in range(P):
            pos = 0
            lane_filled = False
            while pos < T:
                if idx >= total:
                    if not repeat_small_to_fill or lane_filled:
                        break
                    raw, msk, did = norm_items[(lane + cur_doc) % total]
                else:
                    raw, msk, did = norm_items[idx]
                L = len(raw)
                if pos + L > T:
                    break
                x[lane, pos : pos + L] = torch.tensor(list(raw), dtype=torch.uint8)
                doc_id[lane, pos : pos + L] = cur_doc
                doc_start[lane, pos] = True
                doc_end[lane, pos + L - 1] = True
                w_vec = torch.tensor([1.0 if b > 0 else 0.0 for b in msk], dtype=torch.float32)
                if float(w_vec.sum().item()) <= 0.0:
                    w_vec.fill_(1.0)
                loss_w[lane, pos : pos + L] = w_vec
                doc_meta_rows.append([int(did), 0, 1])
                cur_doc += 1
                pos += L
                lane_filled = True
                if idx < total:
                    idx += 1
                else:
                    break

        if cur_doc == 0:
            break
        doc_meta = torch.tensor(doc_meta_rows, dtype=torch.int32)
        batch = StaticGridBatch(
            x_bytes=x,
            doc_id_byte=doc_id,
            doc_start_byte=doc_start,
            doc_end_byte=doc_end,
            loss_weight=loss_w,
            doc_meta=doc_meta,
        )
        batches.append(batch.to(device) if device is not None else batch)
    return batches


# ---------------------------------------------------------------------------
# 2. Default Multi-Domain Anchor Suite (for Zero-Drift Dead-Zone Calibration)
# ---------------------------------------------------------------------------

_DEFAULT_ANCHOR_PROBES: tuple[tuple[int, bytes], ...] = (
    (
        0,
        b"The history of marine cartography demonstrates how celestial navigation evolved alongside "
        b"mechanical chronometers, enabling ships to determine longitude with reliable precision.\n",
    ),
    (
        0,
        b"In botanical taxonomy, alpine conifers adapt to harsh winters through needle-like foliage, "
        b"resinous bark, and flexible branches that shed heavy snowfall without fracturing.\n",
    ),
    (
        2,
        b"Theorem: For any finite group G and subgroup H of G, the order of H divides the order of G. "
        b"Proof: Left cosets gH partition G into disjoint blocks of equal cardinality |H|.\n",
    ),
    (
        3,
        b"def binary_search(nums: list[int], target: int) -> int:\n"
        b"    lo, hi = 0, len(nums) - 1\n"
        b"    while lo <= hi:\n"
        b"        mid = (lo + hi) // 2\n"
        b"        if nums[mid] == target:\n"
        b"            return mid\n"
        b"        if nums[mid] < target:\n"
        b"            lo = mid + 1\n"
        b"        else:\n"
        b"            hi = mid - 1\n"
        b"    return -1\n",
    ),
    (
        0,
        TURN_USER_PREFIX
        + b"Explain briefly how photosynthesis converts light energy into chemical energy.\n"
        + TURN_ASST_PREFIX
        + b"Chlorophyll absorbs sunlight in chloroplasts, driving reactions that convert water and carbon dioxide "
        + b"into glucose and oxygen."
        + TURN_EOT_SUFFIX,
    ),
    (
        3,
        TURN_USER_PREFIX
        + b"Write a Python function that computes the greatest common divisor of two positive integers.\n"
        + TURN_ASST_PREFIX
        + b"def gcd(a: int, b: int) -> int:\n    while b:\n        a, b = b, a % b\n    return a"
        + TURN_EOT_SUFFIX,
    ),
)


def build_default_anchor_batches(
    cfg: DCPAV6Config,
    *,
    device: Optional[torch.device] = None,
    grid_lanes: Optional[int] = None,
    grid_bytes: Optional[int] = None,
    num_batches: int = 2,
) -> list[StaticGridBatch]:
    """Build deterministic multi-domain non-target anchor batches for dead-zone calibration & Gate 5."""
    P = int(min(cfg.grid_lanes, 4) if grid_lanes is None else max(1, min(cfg.grid_lanes, grid_lanes)))
    T = int(min(cfg.grid_bytes, 384) if grid_bytes is None else max(128, min(cfg.grid_bytes, grid_bytes)))
    out: list[StaticGridBatch] = []
    for b_idx in range(max(1, int(num_batches))):
        x = torch.zeros((P, T), dtype=torch.uint8)
        doc_id = torch.full((P, T), -1, dtype=torch.int32)
        doc_start = torch.zeros((P, T), dtype=torch.bool)
        doc_end = torch.zeros((P, T), dtype=torch.bool)
        loss_w = torch.zeros((P, T), dtype=torch.float32)
        meta_rows: list[list[int]] = []
        cur = 0
        for p in range(P):
            did, payload = _DEFAULT_ANCHOR_PROBES[(p + b_idx * P) % len(_DEFAULT_ANCHOR_PROBES)]
            pos = 0
            while pos + len(payload) <= T:
                L = len(payload)
                x[p, pos : pos + L] = torch.tensor(list(payload), dtype=torch.uint8)
                doc_id[p, pos : pos + L] = cur
                doc_start[p, pos] = True
                doc_end[p, pos + L - 1] = True
                loss_w[p, pos : pos + L] = 1.0
                meta_rows.append([did, 0, 1])
                cur += 1
                pos += L
        batch = StaticGridBatch(
            x_bytes=x,
            doc_id_byte=doc_id,
            doc_start_byte=doc_start,
            doc_end_byte=doc_end,
            loss_weight=loss_w,
            doc_meta=torch.tensor(meta_rows, dtype=torch.int32),
        )
        out.append(batch.to(device) if device is not None else batch)
    return out


def load_batches_from_shards(
    bin_path: str | Path,
    idx_path: str | Path,
    cfg: DCPAV6Config,
    *,
    num_batches: int = 4,
    grid_lanes: Optional[int] = None,
    grid_bytes: Optional[int] = None,
    seed: int = 1234,
    device: Optional[torch.device] = None,
) -> list[StaticGridBatch]:
    """Load real `StaticGridBatch` batches from standard DCPA `.bin`/`.idx` shards."""
    from data.ragged_dataloader import StaticGridByteDataset

    P = int(cfg.grid_lanes if grid_lanes is None else min(cfg.grid_lanes, grid_lanes))
    T = int(cfg.grid_bytes if grid_bytes is None else min(cfg.grid_bytes, grid_bytes))
    ds = StaticGridByteDataset(
        bin_path=str(bin_path),
        idx_path=str(idx_path),
        grid_lanes=P,
        grid_bytes=T,
        num_batches=max(1, int(num_batches)),
        seed=int(seed),
    )
    return [b.to(device) if device is not None else b for b in ds]


# ---------------------------------------------------------------------------
# 3. Trainable Additive Dead-Zone Plugin Module & Prototype Calibration
# ---------------------------------------------------------------------------


@dataclass
class SleepConsolidationReport:
    """Gate 5 diagnostic report produced by offline sleep / domain plugin consolidation."""

    pack_id: str
    mode: str
    steps: int
    polish_steps: int
    n_unique_layers: int
    experts_per_layer: int
    hidden_dim: int
    plugin_params: int
    active_layers: int
    target_bpb_before: float
    target_bpb_after: float
    bpb_gain: float
    target_plugin_active_rate: float
    anchor_max_logit_drift: float
    anchor_plugin_active_rate: float
    verified_loop_depths: list[int] = field(default_factory=list)
    passed_zero_drift: bool = False
    passed_recall_gain: bool = False
    base_arch_fingerprint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TrainablePluginModule(nn.Module):
    """Trainable parameter wrapper yielding differentiable `PluginExpertPack` tensors."""

    def __init__(
        self,
        pack_id: str,
        n_layers: int,
        d_model: int,
        experts_per_layer: int,
        hidden_dim: int,
        *,
        tau_min: float = 0.35,
        init_proto_keys: Optional[torch.Tensor] = None,
        init_tau: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.pack_id = str(pack_id)
        self.n_layers = int(n_layers)
        self.d_model = int(d_model)
        self.experts_per_layer = int(experts_per_layer)
        self.hidden_dim = int(hidden_dim)
        self.tau_min = float(tau_min)

        if init_proto_keys is not None:
            k0 = F.normalize(init_proto_keys.detach().float(), dim=-1, eps=1e-6)
        else:
            k0 = F.normalize(torch.randn((n_layers, experts_per_layer, d_model)), dim=-1, eps=1e-6)
        self.proto_keys_raw = nn.Parameter(k0.clone())

        tau0 = (
            torch.clamp(init_tau.detach().float(), min=self.tau_min, max=0.995)
            if init_tau is not None
            else torch.full((n_layers, experts_per_layer), self.tau_min, dtype=torch.float32)
        )
        self.register_buffer("tau_floor", tau0)
        # alpha = softplus(alpha_raw) + 0.1 -> smooth positive gain slope (~2.1 at init)
        self.alpha_raw = nn.Parameter(torch.full((n_layers, experts_per_layer), 2.0, dtype=torch.float32))

        self.w_gu = nn.Parameter(torch.empty((n_layers, experts_per_layer, 2 * hidden_dim, d_model)))
        # Exact zero-init w_d guarantees step-0 residual == 0.0 everywhere!
        self.w_d = nn.Parameter(torch.zeros((n_layers, experts_per_layer, d_model, hidden_dim)))
        for l_idx in range(n_layers):
            for e_idx in range(experts_per_layer):
                nn.init.kaiming_uniform_(self.w_gu.data[l_idx, e_idx, :hidden_dim], a=math.sqrt(5))
                nn.init.kaiming_uniform_(self.w_gu.data[l_idx, e_idx, hidden_dim:], a=math.sqrt(5))

    def to_pack(self) -> PluginExpertPack:
        proto = F.normalize(self.proto_keys_raw, dim=-1, eps=1e-6)
        alpha = F.softplus(self.alpha_raw) + 0.1
        return PluginExpertPack(
            pack_id=self.pack_id,
            proto_keys=proto,
            tau=self.tau_floor,
            alpha=alpha,
            w_gu=self.w_gu,
            w_d=self.w_d,
        )


def _spherical_kmeans(x_hat: torch.Tensor, k: int, iters: int = 8) -> torch.Tensor:
    """Deterministic cosine k-means++ returning `[k, D]` unit centroids."""
    N, D = x_hat.shape
    if N == 0:
        return F.normalize(torch.ones((k, D), device=x_hat.device, dtype=torch.float32), dim=-1, eps=1e-6)
    if k <= 1 or N <= 1:
        c0 = F.normalize(x_hat.mean(dim=0, keepdim=True), dim=-1, eps=1e-6)
        return c0.expand(k, -1).clone()

    # Deterministic farthest-cosine seeding starting from sample closest to global mean
    mean_dir = F.normalize(x_hat.mean(dim=0), dim=-1, eps=1e-6)
    first_idx = int((x_hat @ mean_dir).argmax().item())
    centers = [x_hat[first_idx]]
    for _ in range(1, k):
        c_mat = torch.stack(centers, dim=0)  # [m, D]
        max_sim = (x_hat @ c_mat.t()).max(dim=-1).values
        next_idx = int(max_sim.argmin().item())
        centers.append(x_hat[next_idx])
    centroids = F.normalize(torch.stack(centers, dim=0), dim=-1, eps=1e-6)

    for _ in range(max(1, int(iters))):
        assign = (x_hat @ centroids.t()).argmax(dim=-1)
        new_c: list[torch.Tensor] = []
        for j in range(k):
            mask = assign == j
            if bool(mask.any()):
                new_c.append(F.normalize(x_hat[mask].mean(dim=0), dim=-1, eps=1e-6))
            else:
                new_c.append(centroids[j])
        centroids = torch.stack(new_c, dim=0)
    return centroids


@torch.no_grad()
def collect_v6_layer_hidden_samples(
    model: DCPAModelV6,
    batches: Sequence[StaticGridBatch],
    *,
    loop_depths: Sequence[int],
    max_per_layer: int = 2048,
    use_bf16: bool = False,
) -> list[torch.Tensor]:
    """Capture normalized post-`moe.norm` hidden vectors `[N_l, D]` across all unique v6 layers & loops.

    Aligns 1:1 with `DecoupledMoE._compute_plugin_residual`, which evaluates cosine similarity on
    `h_hat = normalize(moe.norm(x))`. Because Core layers execute `R` times per pass, hooking each
    unique layer automatically captures anchor/target distributions across ALL loop depths `r=0..R-1`.
    """
    n_layers = model.cfg.n_unique_layers
    dev = model.embed.weight.device
    buckets: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
    hooks: list[Any] = []
    n_calls_est = max(len(batches) * max(len(loop_depths), 1), 1)
    quota = max(1, max_per_layer // n_calls_est) if max_per_layer > 0 else 0

    def _make_hook(layer_idx: int):
        def _hook(mod: nn.Module, inp: tuple[torch.Tensor, ...], kw: dict[str, Any]) -> None:
            raw_x = inp[0].detach()
            norm_fn = getattr(mod, "norm", None)
            x = (norm_fn(raw_x) if callable(norm_fn) else raw_x).float()
            x_flat = x.reshape(-1, x.shape[-1])
            mask = kw.get("sample_mask", inp[1] if len(inp) > 1 else None)
            if mask is not None and isinstance(mask, torch.Tensor):
                m_flat = mask.detach().reshape(-1).bool()
                if m_flat.shape[0] == x_flat.shape[0]:
                    x_flat = x_flat[m_flat]
            if x_flat.shape[0] == 0:
                return
            x_hat = F.normalize(x_flat, dim=-1, eps=1e-6)
            if quota > 0 and x_hat.shape[0] > quota:
                stride = max(1, x_hat.shape[0] // quota)
                x_hat = x_hat[::stride][:quota]
            buckets[layer_idx].append(x_hat)

        return _hook

    for idx, layer in enumerate(model.all_unique_layers):
        hooks.append(layer.moe.register_forward_pre_hook(_make_hook(idx), with_kwargs=True))

    was_training = model.training
    model.eval()
    try:
        for r_depth in loop_depths:
            r_arg = int(r_depth) if model.cfg.has_loop_core else None
            for b in batches:
                with amp_autocast(dev, enabled=use_bf16):
                    model(b, loop_steps=r_arg)
    finally:
        for h in hooks:
            h.remove()
        model.train(was_training)

    out: list[torch.Tensor] = []
    for idx in range(n_layers):
        if buckets[idx]:
            cat = torch.cat(buckets[idx], dim=0)
            if max_per_layer > 0 and cat.shape[0] > max_per_layer:
                stride = max(1, cat.shape[0] // max_per_layer)
                cat = cat[::stride][:max_per_layer]
            out.append(cat.to(device=dev, dtype=torch.float32))
        else:
            out.append(torch.zeros((1, model.cfg.d_model), device=dev, dtype=torch.float32))
    return out


@torch.no_grad()
def calibrate_v6_plugin_initialization(
    model: DCPAModelV6,
    target_batches: Sequence[StaticGridBatch],
    anchor_batches: Sequence[StaticGridBatch],
    *,
    experts_per_layer: int = 1,
    loop_depths: Sequence[int] = (4,),
    tau_min: Optional[float] = None,
    safety_margin: float = 0.025,
    lda_ridge: float = 0.08,
    use_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
    """Compute whitened-LDA discriminative prototype keys + training/target dead-zone thresholds.

    Returns `(proto_keys [L, E_p, D], tau_train [L, E_p], tau_target [L, E_p], target_h, anchor_h)`.
    """
    n_layers = model.cfg.n_unique_layers
    D = model.cfg.d_model
    t_min = float(model.cfg.plugin_tau_min if tau_min is None else tau_min)
    dev = model.embed.weight.device
    train_depth = (int(loop_depths[-1]),) if model.cfg.has_loop_core else (0,)
    anchor_depths = tuple(int(r) for r in loop_depths) if model.cfg.has_loop_core else (0,)

    target_h = collect_v6_layer_hidden_samples(
        model, target_batches, loop_depths=train_depth, max_per_layer=2048, use_bf16=use_bf16
    )
    anchor_h = collect_v6_layer_hidden_samples(
        model, anchor_batches, loop_depths=anchor_depths, max_per_layer=0, use_bf16=use_bf16
    )

    proto_keys = torch.zeros((n_layers, experts_per_layer, D), device=dev, dtype=torch.float32)
    tau_train = torch.full((n_layers, experts_per_layer), t_min, device=dev, dtype=torch.float32)
    tau_target = torch.full((n_layers, experts_per_layer), t_min, device=dev, dtype=torch.float32)

    eye_d = torch.eye(D, device=dev, dtype=torch.float32)
    for l_idx in range(n_layers):
        th = target_h[l_idx]  # [Nt, D]
        ah = anchor_h[l_idx]  # [Na, D]
        a_mean = F.normalize(ah.mean(dim=0), dim=-1, eps=1e-6)
        # Regularized anchor covariance/second-moment matrix for whitened-LDA projection
        m_a = (ah.t() @ ah) / float(max(ah.shape[0], 1)) + float(lda_ridge) * eye_d

        # Cluster target hidden states into `experts_per_layer` prototypes
        centroids = _spherical_kmeans(th, k=experts_per_layer, iters=8)  # [E_p, D]

        for e_idx in range(experts_per_layer):
            mu_e = centroids[e_idx]
            candidates: list[torch.Tensor] = [F.normalize(mu_e, dim=-1, eps=1e-6)]
            # Candidate 2: rank-1 anchor-mean subtraction
            sub_dir = mu_e - torch.dot(mu_e, a_mean) * a_mean
            if float(sub_dir.norm().item()) > 1e-5:
                candidates.append(F.normalize(sub_dir, dim=-1, eps=1e-6))
            # Candidate 3: whitened-LDA `(M_a + ridge*I)^-1 mu_e` suppressing full anchor subspace
            try:
                lda_dir = torch.linalg.solve(m_a, mu_e.unsqueeze(-1)).squeeze(-1)
                if bool(torch.isfinite(lda_dir).all()) and float(lda_dir.norm().item()) > 1e-5:
                    candidates.append(F.normalize(lda_dir, dim=-1, eps=1e-6))
            except RuntimeError:
                pass

            # Select candidate maximizing target-q90 vs anchor-max separation margin
            best_k = candidates[0]
            best_margin = -1e9
            best_a_max = 1.0
            best_t_q90 = 0.0
            best_t_q75 = 0.0
            for cand in candidates:
                a_cos = (ah @ cand).clamp(-1.0, 1.0)
                t_cos = (th @ cand).clamp(-1.0, 1.0)
                a_max = float(a_cos.max().item()) if a_cos.numel() > 0 else 0.0
                t_q90 = float(torch.quantile(t_cos, 0.90).item()) if t_cos.numel() > 0 else 0.0
                t_q75 = float(torch.quantile(t_cos, 0.75).item()) if t_cos.numel() > 0 else 0.0
                margin = t_q90 - a_max
                if margin > best_margin:
                    best_margin = margin
                    best_k = cand
                    best_a_max = a_max
                    best_t_q90 = t_q90
                    best_t_q75 = t_q75

            proto_keys[l_idx, e_idx] = best_k
            # Hard target dead-zone sits strictly above anchor max
            hard_tau = min(0.985, max(t_min, best_a_max + float(safety_margin)))
            tau_target[l_idx, e_idx] = hard_tau
            # During initial training, keep tau_train below target q90 (when feasible) so gradients flow
            # while anchor repulsion pushes anchor_cos downward and target attraction pulls target_cos up!
            if best_t_q90 > hard_tau + 0.02:
                tau_train[l_idx, e_idx] = hard_tau
            else:
                soft_t = max(t_min, min(hard_tau, best_t_q75 - 0.04))
                tau_train[l_idx, e_idx] = min(0.95, soft_t)

    return proto_keys, tau_train, tau_target, target_h, anchor_h


@torch.no_grad()
def _eval_weighted_bpb(
    model: DCPAModelV6,
    batches: Sequence[StaticGridBatch],
    *,
    loop_steps: Optional[int],
    use_bf16: bool,
) -> float:
    dev = model.embed.weight.device
    ce_num = 0.0
    ce_den = 0.0
    for tb in batches:
        with amp_autocast(dev, enabled=use_bf16):
            out = model(tb, loop_steps=loop_steps)
        valid_non_ovf = (tb.doc_id_byte >= 0) & (~out.seg_map.byte_overflow)
        eff_w = float((tb.loss_weight.float() * valid_non_ovf.float()).sum().item())
        ce_num += float(out.loss_lang.item()) * eff_w
        ce_den += eff_w
    return (ce_num / max(ce_den, 1.0)) / math.log(2.0)


# ---------------------------------------------------------------------------
# 4. End-to-End Frozen-Base Offline Sleep Consolidation Trainer
# ---------------------------------------------------------------------------


def train_v6_sleep_plugin(
    model: DCPAModelV6,
    pack_id: str,
    target_batches: Sequence[StaticGridBatch],
    anchor_batches: Sequence[StaticGridBatch],
    *,
    mode: str = "sleep",
    steps: int = 60,
    polish_steps: Optional[int] = None,
    experts_per_layer: int = 2,
    hidden_dim: Optional[int] = None,
    lr: float = 4e-3,
    anchor_repulsion_weight: float = 4.0,
    target_attraction_weight: float = 0.4,
    diversity_weight: float = 0.1,
    safety_margin: float = 0.02,
    loop_steps: Optional[int] = None,
    verify_loop_depths: Optional[Sequence[int]] = None,
    use_bf16: Optional[bool] = None,
) -> tuple[PluginExpertPack, SleepConsolidationReport]:
    """Freeze base `DCPAModelV6`, train a zero-drift Additive Dead-Zone plugin, and verify Gate 5.

    Phases:
      1. Baseline measurement (frozen base target BPB + anchor logits across all verified Ouro depths).
      2. Whitened-LDA prototype & dead-zone calibration over post-`moe.norm` hidden states.
      3. Joint optimization of `(proto_keys, alpha, w_gu, w_d)` with anchor repulsion & target attraction.
      4. Hard dual-precision dead-zone lock (`tau_final >= max(anchor_cos) + safety_margin` in BOTH AMP
         and FP32 across ALL verified loop depths), auto-sealing any inseparable slot, followed by
         locked-tau polish (`proto_keys` & `tau_final` frozen, optimizing `w_gu, w_d, alpha` only!).
      5. Gate 5 verification: exact `0.0` anchor drift (`< 1e-6`) + cleared-EpisodicBank BPB drop!
    """
    device = model.embed.weight.device
    cfg = model.cfg
    h_dim = int(max(64, min(cfg.routed_hidden, cfg.d_model // 2)) if hidden_dim is None else hidden_dim)
    eff_bf16 = (
        is_bf16_enabled(device, enabled=True)
        if use_bf16 is None
        else bool(use_bf16 and is_bf16_enabled(device, enabled=True))
    )
    eff_loop = (
        int(cfg.loop_default_eval_steps if loop_steps is None else max(1, loop_steps))
        if cfg.has_loop_core
        else None
    )
    if cfg.has_loop_core:
        if verify_loop_depths is None:
            v_depths = [int(eff_loop)]  # type: ignore[arg-type]
        else:
            v_depths = sorted({max(1, int(r)) for r in verify_loop_depths})
            if eff_loop is not None and eff_loop not in v_depths:
                v_depths.append(int(eff_loop))
                v_depths.sort()
    else:
        v_depths = [0]

    # Save exact original training/grad state & freeze 100% of base model parameters read-only
    was_training = model.training
    model.freeze_base_for_plugin_training()
    model.unmount_expert_pack(pack_id)
    model.eval()

    # 1. Measure baseline anchor logits in deterministic FP32 (immune to cuBLASLt/Blackwell BF16 split-K jitter!)
    #    & baseline target BPB
    base_anchor_logits: dict[int, list[torch.Tensor]] = {r: [] for r in v_depths}
    with torch.no_grad():
        for r_d in v_depths:
            r_arg = r_d if cfg.has_loop_core else None
            for ab in anchor_batches:
                with amp_autocast(device, enabled=False):
                    ab_out = model(ab, loop_steps=r_arg)
                base_anchor_logits[r_d].append(ab_out.byte_logits.detach().float().cpu().clone())

        target_bpb_before = _eval_weighted_bpb(model, target_batches, loop_steps=eff_loop, use_bf16=eff_bf16)

    # 2. Whitened-LDA prototype & dead-zone calibration
    init_keys, tau_train, tau_target, target_h, anchor_h = calibrate_v6_plugin_initialization(
        model,
        target_batches,
        anchor_batches,
        experts_per_layer=experts_per_layer,
        loop_depths=v_depths,
        tau_min=cfg.plugin_tau_min,
        safety_margin=safety_margin,
        use_bf16=eff_bf16,
    )

    plugin_mod = TrainablePluginModule(
        pack_id=pack_id,
        n_layers=cfg.n_unique_layers,
        d_model=cfg.d_model,
        experts_per_layer=experts_per_layer,
        hidden_dim=h_dim,
        tau_min=cfg.plugin_tau_min,
        init_proto_keys=init_keys,
        init_tau=tau_train,
    ).to(device=device)

    n_main_steps = max(1, int(steps))
    n_polish_steps = (
        max(6, min(25, n_main_steps // 4)) if polish_steps is None else max(0, int(polish_steps))
    )
    opt = torch.optim.AdamW(
        [
            {"params": [plugin_mod.w_gu, plugin_mod.w_d], "lr": float(lr), "weight_decay": 0.01},
            {"params": [plugin_mod.proto_keys_raw, plugin_mod.alpha_raw], "lr": float(lr) * 0.5, "weight_decay": 0.0},
        ]
    )

    # 3. Main frozen-base optimization with cosine schedule, anchor repulsion & target attraction
    for step_i in range(n_main_steps):
        opt.zero_grad(set_to_none=True)
        pack = plugin_mod.to_pack()
        model.mount_expert_pack(pack)
        tb = target_batches[step_i % len(target_batches)]
        with amp_autocast(device, enabled=eff_bf16):
            out = model(
                tb,
                loop_steps=eff_loop,
                use_checkpoint=(device.type == "cuda"),
            )

        rep_loss = torch.zeros((), device=device, dtype=torch.float32)
        att_loss = torch.zeros((), device=device, dtype=torch.float32)
        div_loss = torch.zeros((), device=device, dtype=torch.float32)
        for l_idx in range(cfg.n_unique_layers):
            k_l = pack.proto_keys[l_idx]  # [E_p, D]
            cos_a = anchor_h[l_idx] @ k_l.t()  # [Na, E_p]
            # Repel anchor cosines strictly below tau_floor - margin
            rep_margin = torch.minimum(pack.tau[l_idx], tau_target[l_idx]).unsqueeze(0) - 0.03
            rep_loss = rep_loss + F.relu(cos_a - rep_margin).pow(2).mean()

            # Gently pull each prototype toward its top-quartile target hidden states
            cos_t = target_h[l_idx] @ k_l.t()  # [Nt, E_p]
            k_top = max(1, cos_t.shape[0] // 4)
            top_t = torch.topk(cos_t, k=k_top, dim=0).values
            att_goal = (pack.tau[l_idx] + 0.08).clamp(max=0.95).unsqueeze(0)
            att_loss = att_loss + F.relu(att_goal - top_t).pow(2).mean()

            if experts_per_layer > 1 and float(diversity_weight) > 0.0:
                gram = k_l @ k_l.t()
                off = gram - torch.eye(experts_per_layer, device=device, dtype=torch.float32)
                div_loss = div_loss + F.relu(off - 0.35).pow(2).mean()

        n_l_f = float(max(cfg.n_unique_layers, 1))
        loss = (
            out.loss_lang
            + float(anchor_repulsion_weight) * (rep_loss / n_l_f)
            + float(target_attraction_weight) * (att_loss / n_l_f)
            + float(diversity_weight) * (div_loss / n_l_f)
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(plugin_mod.parameters(), 1.0)
        opt.step()

    # 4. Hard Dual-Precision Dead-Zone Lock (strict envelope over AMP + pure FP32 across ALL verified depths!)
    with torch.no_grad():
        anchor_h_fp32: Optional[list[torch.Tensor]] = None
        if eff_bf16:
            model.unmount_expert_pack(pack_id)
            anchor_h_fp32 = collect_v6_layer_hidden_samples(
                model, anchor_batches, loop_depths=v_depths, max_per_layer=0, use_bf16=False
            )

        final_proto = F.normalize(plugin_mod.proto_keys_raw, dim=-1, eps=1e-6)
        plugin_mod.proto_keys_raw.copy_(final_proto)
        sealed_mask = torch.zeros((cfg.n_unique_layers, experts_per_layer), device=device, dtype=torch.bool)

        for l_idx in range(cfg.n_unique_layers):
            cos_a = anchor_h[l_idx] @ final_proto[l_idx].t()  # [Na, E_p]
            a_max_vec = (
                cos_a.max(dim=0).values
                if cos_a.numel() > 0
                else torch.zeros((experts_per_layer,), device=device, dtype=torch.float32)
            )
            if anchor_h_fp32 is not None and anchor_h_fp32[l_idx].numel() > 0:
                cos_a_f32 = anchor_h_fp32[l_idx] @ final_proto[l_idx].t()
                a_max_vec = torch.maximum(a_max_vec, cos_a_f32.max(dim=0).values)

            # Strict floor above max observed anchor cosine (+ safety margin)
            locked_tau = torch.clamp(a_max_vec + float(safety_margin), min=float(cfg.plugin_tau_min))
            # If an individual slot cannot separate from anchors (a_max + margin >= 0.995), seal it cleanly!
            inseparable = locked_tau >= 0.995
            sealed_mask[l_idx] = inseparable
            locked_tau = torch.where(inseparable, torch.full_like(locked_tau, 0.9999), locked_tau)
            plugin_mod.tau_floor[l_idx].copy_(locked_tau)
            if bool(inseparable.any()):
                plugin_mod.w_d.data[l_idx, inseparable] = 0.0

    # 4b. Locked-Tau Polish: freeze `proto_keys` & `tau_floor`, adapt `w_gu, w_d, alpha` to exact locked gate!
    if n_polish_steps > 0:
        plugin_mod.proto_keys_raw.requires_grad_(False)
        opt_polish = torch.optim.AdamW(
            [
                {"params": [plugin_mod.w_gu, plugin_mod.w_d], "lr": float(lr) * 0.75, "weight_decay": 0.01},
                {"params": [plugin_mod.alpha_raw], "lr": float(lr) * 0.5, "weight_decay": 0.0},
            ]
        )
        for p_i in range(n_polish_steps):
            opt_polish.zero_grad(set_to_none=True)
            pack = plugin_mod.to_pack()
            model.mount_expert_pack(pack)
            tb = target_batches[p_i % len(target_batches)]
            with amp_autocast(device, enabled=eff_bf16):
                out = model(tb, loop_steps=eff_loop, use_checkpoint=(device.type == "cuda"))
            out.loss_lang.backward()
            torch.nn.utils.clip_grad_norm_([plugin_mod.w_gu, plugin_mod.w_d, plugin_mod.alpha_raw], 1.0)
            opt_polish.step()
            # Keep sealed inseparable slots strictly zeroed
            with torch.no_grad():
                for l_idx in range(cfg.n_unique_layers):
                    if bool(sealed_mask[l_idx].any()):
                        plugin_mod.w_d.data[l_idx, sealed_mask[l_idx]] = 0.0

    # 5. Final Gate 5 Verification (Target BPB drop + Exact 0.0 Anchor Drift across ALL verified depths!)
    with torch.no_grad():
        final_pack = PluginExpertPack(
            pack_id=pack_id,
            proto_keys=F.normalize(plugin_mod.proto_keys_raw, dim=-1, eps=1e-6).detach().clone(),
            tau=plugin_mod.tau_floor.detach().clone(),
            alpha=(F.softplus(plugin_mod.alpha_raw) + 0.1).detach().clone(),
            w_gu=plugin_mod.w_gu.detach().clone(),
            w_d=plugin_mod.w_d.detach().clone(),
        )
        # Measure unmounted hardware repeat-call jitter (e.g. CUDA scatter_add FP32 atomicAdd ~3e-5; 0.0 on CPU)
        model.unmount_expert_pack(pack_id)
        base_self_jitter = 0.0
        for r_d in v_depths:
            r_arg = r_d if cfg.has_loop_core else None
            for ab, base_log in zip(anchor_batches, base_anchor_logits[r_d]):
                with amp_autocast(device, enabled=False):
                    ref_log = model(ab, loop_steps=r_arg).byte_logits.detach().float().cpu()
                j = float((ref_log - base_log).abs().max().item())
                if j > base_self_jitter:
                    base_self_jitter = j

        model.mount_expert_pack(final_pack)

        target_bpb_after = _eval_weighted_bpb(model, target_batches, loop_steps=eff_loop, use_bf16=eff_bf16)

        max_drift = 0.0
        live_anchor_hits = 0
        for r_d in v_depths:
            r_arg = r_d if cfg.has_loop_core else None
            for ab, base_log in zip(anchor_batches, base_anchor_logits[r_d]):
                # Deterministic FP32 exact logit-drift check (eliminates cuBLASLt/SM120 BF16 split-K false alarms)
                for _l in model.all_unique_layers:
                    _l.moe._last_plugin_hits = 0
                with amp_autocast(device, enabled=False):
                    cur_log = model(ab, loop_steps=r_arg).byte_logits.detach().float().cpu()
                live_anchor_hits += sum(int(getattr(_l.moe, "_last_plugin_hits", 0)) for _l in model.all_unique_layers)
                drift = float((cur_log - base_log).abs().max().item())
                if drift > max_drift:
                    max_drift = drift
                # Also verify ZERO live plugin activations under live BF16 autocast!
                if eff_bf16:
                    for _l in model.all_unique_layers:
                        _l.moe._last_plugin_hits = 0
                    with amp_autocast(device, enabled=True):
                        _ = model(ab, loop_steps=r_arg)
                    live_anchor_hits += sum(int(getattr(_l.moe, "_last_plugin_hits", 0)) for _l in model.all_unique_layers)

        # Compute exact anchor & target gate activation rates across layers
        anchor_hits = int(live_anchor_hits)
        anchor_total = 0
        target_hits = 0
        target_total = 0
        active_layers = 0
        for l_idx in range(cfg.n_unique_layers):
            k_l = final_pack.proto_keys[l_idx]
            tau_l = final_pack.tau[l_idx].unsqueeze(0)
            cos_a = anchor_h[l_idx] @ k_l.t()
            anchor_hits += int((cos_a > tau_l).sum().item())
            anchor_total += int(cos_a.numel())
            if anchor_h_fp32 is not None and anchor_h_fp32[l_idx].numel() > 0:
                cos_a32 = anchor_h_fp32[l_idx] @ k_l.t()
                anchor_hits += int((cos_a32 > tau_l).sum().item())
                anchor_total += int(cos_a32.numel())

            cos_t = target_h[l_idx] @ k_l.t()
            t_active = int((cos_t > tau_l).sum().item())
            target_hits += t_active
            target_total += int(cos_t.numel())
            if t_active > 0 and float(final_pack.w_d[l_idx].abs().max().item()) > 0.0:
                active_layers += 1

    model.train(was_training)

    # Strict integer-zero live+cached plugin activations (0 hits -> plugin returns None / exact 0.0 contribution),
    # with CUDA FP32 scatter_add atomicAdd hardware-jitter tolerance (exact <1e-6 on CPU; calibrated floor on CUDA).
    drift_tol = max(1e-6, 4.0 * base_self_jitter + 1e-5) if device.type == "cuda" else 1e-6
    bpb_gain = float(target_bpb_before - target_bpb_after)
    report = SleepConsolidationReport(
        pack_id=pack_id,
        mode=str(mode),
        steps=n_main_steps,
        polish_steps=n_polish_steps,
        n_unique_layers=cfg.n_unique_layers,
        experts_per_layer=int(experts_per_layer),
        hidden_dim=h_dim,
        plugin_params=final_pack.num_parameters(),
        active_layers=active_layers,
        target_bpb_before=float(target_bpb_before),
        target_bpb_after=float(target_bpb_after),
        bpb_gain=bpb_gain,
        target_plugin_active_rate=float(target_hits) / float(max(target_total, 1)),
        anchor_max_logit_drift=float(max_drift),
        anchor_plugin_active_rate=float(anchor_hits) / float(max(anchor_total, 1)),
        verified_loop_depths=v_depths,
        passed_zero_drift=bool(max_drift <= drift_tol and anchor_hits == 0),
        passed_recall_gain=bool(bpb_gain > 0.0),
        base_arch_fingerprint=cfg.arch_fingerprint(),
    )
    return final_pack, report


# ---------------------------------------------------------------------------
# 5. Atomic `.dcpa_expert.safetensors` Serialization & Verification
# ---------------------------------------------------------------------------


def save_plugin_pack_safetensors(
    pack: PluginExpertPack,
    out_path: str | Path,
    *,
    cfg: Optional[DCPAV6Config] = None,
    metadata: Optional[dict[str, str]] = None,
    save_dtype: torch.dtype = torch.float32,
) -> Path:
    """Atomically write `PluginExpertPack` to `.dcpa_expert.safetensors` via temp-file + `os.replace`."""
    from safetensors.torch import save_file

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    # Keep routing geometry (`proto_keys`, `tau`, `alpha`) strictly FP32 for exact zero-drift parity;
    # FFN weights (`w_gu`, `w_d`) honor `save_dtype` (default FP32; FP16/BF16 optional for compact transfer).
    tensors = {
        "proto_keys": pack.proto_keys.detach().to(device="cpu", dtype=torch.float32).contiguous(),
        "tau": pack.tau.detach().to(device="cpu", dtype=torch.float32).contiguous(),
        "alpha": pack.alpha.detach().to(device="cpu", dtype=torch.float32).contiguous(),
        "w_gu": pack.w_gu.detach().to(device="cpu", dtype=save_dtype).contiguous(),
        "w_d": pack.w_d.detach().to(device="cpu", dtype=save_dtype).contiguous(),
    }
    meta: dict[str, str] = {
        "format": PLUGIN_FORMAT_V6,
        "pack_id": str(pack.pack_id),
        "n_unique_layers": str(pack.proto_keys.shape[0]),
        "experts_per_layer": str(pack.proto_keys.shape[1]),
        "d_model": str(pack.proto_keys.shape[2]),
        "hidden_dim": str(pack.w_d.shape[3]),
        "tau_min": f"{float(pack.tau.min().item()):.6f}",
        "saved_at_unix": f"{time.time():.3f}",
    }
    if cfg is not None:
        meta["base_arch_fingerprint"] = cfg.arch_fingerprint()
        meta["base_preset_layers"] = (
            f"{len(cfg.prelude_layers)}+{len(cfg.core_layers)}+{len(cfg.coda_layers)}"
        )
    if metadata:
        meta.update({str(k): str(v) for k, v in metadata.items()})

    if str(out_p).startswith(("/content/drive", "/mnt/gdrive")):
        import shutil
        import tempfile

        stage_p = Path(tempfile.gettempdir()) / f".{out_p.name}.stage.{os.getpid()}"
        try:
            save_file(tensors, str(stage_p), metadata=meta)
            with stage_p.open("rb") as f_in, out_p.open("wb") as f_out:
                shutil.copyfileobj(f_in, f_out, length=4 * 1024 * 1024)
                f_out.flush()
                os.fsync(f_out.fileno())
        finally:
            stage_p.unlink(missing_ok=True)
    else:
        tmp_p = out_p.with_name(f".{out_p.name}.tmp.{os.getpid()}")
        try:
            save_file(tensors, str(tmp_p), metadata=meta)
            os.replace(tmp_p, out_p)
        except Exception:
            if tmp_p.exists():
                tmp_p.unlink(missing_ok=True)
            raise
    return out_p


def load_plugin_pack_safetensors(
    path: str | Path,
    *,
    device: Optional[torch.device] = None,
    expected_cfg: Optional[DCPAV6Config] = None,
    strict_fingerprint: bool = False,
) -> tuple[PluginExpertPack, dict[str, str]]:
    """Load `PluginExpertPack` + metadata from `.dcpa_expert.safetensors` with compatibility validation."""
    from safetensors import safe_open

    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Plugin file not found: {p}")
    dev_s = "cpu" if device is None else str(device)
    with safe_open(str(p), framework="pt", device=dev_s) as f:
        meta = dict(f.metadata() or {})
        pack_id = str(meta.get("pack_id") or p.stem.replace(".dcpa_expert", ""))
        pack = PluginExpertPack(
            pack_id=pack_id,
            proto_keys=f.get_tensor("proto_keys"),
            tau=f.get_tensor("tau"),
            alpha=f.get_tensor("alpha"),
            w_gu=f.get_tensor("w_gu"),
            w_d=f.get_tensor("w_d"),
        )

    if expected_cfg is not None:
        pack.validate(expected_cfg.n_unique_layers, expected_cfg.d_model, tau_min=expected_cfg.plugin_tau_min)
        saved_fp = meta.get("base_arch_fingerprint")
        if strict_fingerprint and saved_fp and saved_fp != expected_cfg.arch_fingerprint():
            raise ValueError(
                f"Plugin {p.name!r} arch_fingerprint={saved_fp!r} does not match "
                f"base model arch_fingerprint={expected_cfg.arch_fingerprint()!r}"
            )
    return pack, meta


__all__ = [
    "PLUGIN_FORMAT_V6",
    "DEFAULT_SLEEP_PACK_ID",
    "DEFAULT_RING_MAX_BYTES",
    "AwakeEpisode",
    "SleepReplayRing",
    "SleepConsolidationReport",
    "TrainablePluginModule",
    "pack_episodes_to_batches",
    "build_default_anchor_batches",
    "load_batches_from_shards",
    "collect_v6_layer_hidden_samples",
    "calibrate_v6_plugin_initialization",
    "train_v6_sleep_plugin",
    "save_plugin_pack_safetensors",
    "load_plugin_pack_safetensors",
]
