"""Online Zero-Network Long-Range Binding & Conflict-Overwrite Episode Synthesizer for DCPA v6.

Provides genuine long-horizon gradient pressure (> swa_window=128 patches, i.e., > 780-1350 bytes
between definition/update and query on T=2048) so `EpisodicSlotBank` actively learns sharp one-shot
storage, cosine conflict overwrite correction, and exact retrieval instead of collapsing to `b_sink`.

Generates two balanced episode families packed directly into `StaticGridBatch` (either full-batch
for Gate 3 evaluation or smooth lane-level injection via `inject_episodic_lanes` during training):
  1. Long-Range Exact Binding: defines fresh OOV codenames/identifiers/rules (`mask=0`), inserts
     long realistic prose/code filler exceeding SWA W=128, then queries exact recall (`mask=1`,
     `3.0x` anchor weight on target bytes).
  2. Mid-Stream Conflict Overwrite: defines v1 (`mask=0`) -> long filler -> explicit UPDATE to v2
     (`mask=0`, triggers in-place slot overwrite!) -> long filler (> W=128) -> queries updated v2
     (`mask=1`, `3.0x` anchor weight on v2 target bytes).
"""

from __future__ import annotations

import random
from typing import Optional

import torch

from dcpa.interfaces import StaticGridBatch

_KEYS = (
    "codename",
    "passkey",
    "endpoint",
    "vault_id",
    "protocol",
    "cipher_tag",
    "route_key",
    "module_fn",
    "token_ref",
    "grid_node",
)

_SYLLABLES = (
    "zel", "vor", "kax", "min", "tor", "plu", "qen", "dra", "syl", "fex",
    "nar", "bov", "cly", "tuv", "wex", "jol", "rax", "piz", "mox", "ven",
    "kor", "tal", "zun", "heb", "lym", "cro", "dus", "gax", "niv", "pol",
)

_FILLER_SENTENCES = (
    "The telemetry pipeline aggregates streaming packets across regional nodes before archiving checksums to cold storage. ",
    "During peak load, background schedulers rebalance worker queues while keeping memory allocation strictly bounded. ",
    "Researchers observed that sparse predictive gating minimizes redundant cortical updates on predictable patterns. ",
    "def normalize_window(xs, eps=1e-6):\n    scale = sum(v * v for v in xs) / max(len(xs), 1)\n    return [v / ((scale + eps) ** 0.5) for v in xs]\n",
    "Each validation run measures wall-clock throughput, peak accelerator memory, and causal multi-document isolation. ",
    "When local attention windows slide past earlier definitions, associative episodic slots bridge long-range dependencies. ",
    "class RingBuffer:\n    def __init__(self, cap):\n        self.cap = cap\n        self.buf = []\n    def push(self, item):\n        if len(self.buf) >= self.cap: self.buf.pop(0)\n        self.buf.append(item)\n",
    "In empirical benchmarks, iterative latent refinement allocates extra compute selectively to high-uncertainty transitions. ",
)


def _fresh_codeword(rng: random.Random) -> str:
    s1 = rng.choice(_SYLLABLES).upper()
    s2 = rng.choice(_SYLLABLES).upper()
    num = rng.randint(1000, 9999)
    return f"{s1}-{s2}-{num}"


def _make_filler(rng: random.Random, min_bytes: int) -> bytes:
    parts: list[str] = []
    tot = 0
    while tot < min_bytes:
        s = rng.choice(_FILLER_SENTENCES)
        parts.append(s)
        tot += len(s.encode("utf-8"))
    return "".join(parts).encode("utf-8")


def synthesize_episodic_document(
    rng: random.Random,
    max_bytes: int,
    *,
    force_overwrite: Optional[bool] = None,
) -> tuple[bytes, list[float]]:
    """Synthesize one long-range binding or overwrite episode `(raw_bytes, per_byte_loss_weight)`."""
    is_overwrite = (rng.random() < 0.5) if force_overwrite is None else bool(force_overwrite)

    k1 = rng.choice(_KEYS)
    other_keys = [k for k in _KEYS if k != k1]
    k2 = rng.choice(other_keys)
    v1_old = _fresh_codeword(rng)
    v1_new = _fresh_codeword(rng)
    while v1_new == v1_old:
        v1_new = _fresh_codeword(rng)
    v2 = _fresh_codeword(rng)

    buf = bytearray()
    weights: list[float] = []

    def _append(chunk: bytes, w: float) -> None:
        buf.extend(chunk)
        weights.extend([w] * len(chunk))

    if is_overwrite:
        hdr = f"[MEM] Initial {k1} = {v1_old}; auxiliary {k2} = {v2}.\n".encode("utf-8")
        upd = f"[UPDATE] Correction: {k1} is now {v1_new} (replaces {v1_old}).\n".encode("utf-8")
        qry = f"[QUERY] What is the latest {k1}?\n[ANS] The latest {k1} is ".encode("utf-8")
        ans = v1_new.encode("utf-8")
        tail = b".\n\x04"
        fixed_len = len(hdr) + len(upd) + len(qry) + len(ans) + len(tail) + 2
        avail_filler = max(0, max_bytes - fixed_len)
        if avail_filler >= 40:
            # Place v1_new -> query gap strictly beyond W_swa=128 (~768B) on T=2048 so
            # EpisodicSlotBank (not local SWA) must solve conflict-overwrite recall!
            hi2 = min(int(avail_filler * 0.56), 920)
            lo2 = 780 if hi2 >= 780 else min(hi2, max(0, int(hi2 * 0.75)))
            gap2 = rng.randint(lo2, hi2) if hi2 > 0 else 0
            rem1 = max(0, avail_filler - gap2)
            hi1 = min(rem1, 740)
            lo1 = 460 if hi1 >= 460 else min(hi1, max(0, int(hi1 * 0.65)))
            gap1 = rng.randint(lo1, hi1) if hi1 > 0 else 0
        else:
            gap1 = avail_filler // 2
            gap2 = avail_filler - gap1
        _append(hdr, 0.0)
        if gap1 > 0:
            _append(_make_filler(rng, gap1)[:gap1] + b"\n", 0.0)
        _append(upd, 0.0)
        if gap2 > 0:
            _append(_make_filler(rng, gap2)[:gap2] + b"\n", 0.0)
        _append(qry, 0.0)
        _append(ans, 3.0)
        _append(tail, 1.0)
    else:
        hdr = f"[MEM] Active {k1} = {v1_old}; auxiliary {k2} = {v2}.\n".encode("utf-8")
        target_k, target_v = (k1, v1_old) if rng.random() < 0.7 else (k2, v2)
        qry = f"[QUERY] Recall exact {target_k}.\n[ANS] The {target_k} is ".encode("utf-8")
        ans = target_v.encode("utf-8")
        tail = b".\n\x04"
        fixed_len = len(hdr) + len(qry) + len(ans) + len(tail) + 1
        avail_filler = max(0, max_bytes - fixed_len)
        hi = min(avail_filler, 1300)
        lo = 820 if hi >= 920 else max(0, int(hi * 0.65))
        gap = rng.randint(lo, hi) if hi > 0 else 0
        _append(hdr, 0.0)
        if gap > 0:
            _append(_make_filler(rng, gap)[:gap] + b"\n", 0.0)
        _append(qry, 0.0)
        _append(ans, 3.0)
        _append(tail, 1.0)

    if len(buf) > max_bytes:
        buf = buf[:max_bytes]
        weights = weights[:max_bytes]
    return bytes(buf), weights


def make_episodic_batch(
    grid_lanes: int,
    grid_bytes: int,
    seed: int,
    *,
    force_overwrite: Optional[bool] = None,
) -> StaticGridBatch:
    """Pack `grid_lanes` independent long-range episodic binding/overwrite documents into `StaticGridBatch`."""
    rng = random.Random(int(seed))
    P, T = int(grid_lanes), int(grid_bytes)

    x = torch.zeros((P, T), dtype=torch.uint8)
    doc_id = torch.full((P, T), -1, dtype=torch.int32)
    doc_start = torch.zeros((P, T), dtype=torch.bool)
    doc_end = torch.zeros((P, T), dtype=torch.bool)
    lw = torch.zeros((P, T), dtype=torch.float32)

    cur_doc = 0
    for p in range(P):
        pos = 0
        while pos + 220 <= T:
            rem = T - pos
            doc_budget = min(rem, max(256, T))
            raw, w_list = synthesize_episodic_document(rng, doc_budget, force_overwrite=force_overwrite)
            n = len(raw)
            if n == 0 or pos + n > T:
                break
            x[p, pos : pos + n] = torch.tensor(list(raw), dtype=torch.uint8)
            doc_id[p, pos : pos + n] = cur_doc
            doc_start[p, pos] = True
            doc_end[p, pos + n - 1] = True
            lw[p, pos : pos + n] = torch.tensor(w_list, dtype=torch.float32)
            cur_doc += 1
            pos += n
            # Pack 1 full-span episode per lane when T <= 2048 to maximize distance beyond SWA W=128
            if T <= 2048:
                break

    meta = torch.zeros((max(cur_doc, 1), 3), dtype=torch.int32)
    return StaticGridBatch(x, doc_id, doc_start, doc_end, lw, meta)


def inject_episodic_lanes(
    batch: StaticGridBatch,
    mix_prob: float,
    seed: int,
    *,
    force_overwrite: Optional[bool] = None,
) -> StaticGridBatch:
    """Smoothly inject episodic episodes into a small random subset of lanes (`<= 1` lane at `P=16, p=0.03`).

    Replaces whole-batch synthetic shocks (which caused 2x grad-norm spikes and EMA patch-rate jolts)
    with low-variance lane-level mixing while preserving the exact expected episodic lane fraction.
    Uninjected lanes remain bit-identical natural language, and injected doc IDs are offset past the
    batch max to guarantee strict multi-document isolation.
    """
    p_mix = float(mix_prob)
    if p_mix <= 0.0:
        return batch

    P, T = int(batch.x_bytes.shape[0]), int(batch.x_bytes.shape[1])
    if P <= 0 or T <= 0:
        return batch

    rng = random.Random(int(seed))
    if p_mix >= 1.0:
        n_rep = P
    else:
        expected = float(P) * p_mix
        base_n = int(expected)
        frac = expected - float(base_n)
        n_rep = base_n + (1 if rng.random() < frac else 0)
        if p_mix <= 0.25:
            n_rep = min(n_rep, max(1, P // 4))
        else:
            n_rep = min(n_rep, P)

    if n_rep <= 0:
        return batch

    ep = make_episodic_batch(n_rep, T, seed=int(seed) + 17, force_overwrite=force_overwrite)
    if batch.x_bytes.device.type != "cpu":
        ep = ep.to(batch.x_bytes.device)

    x = batch.x_bytes.clone()
    doc_id = batch.doc_id_byte.clone()
    doc_start = batch.doc_start_byte.clone()
    doc_end = batch.doc_end_byte.clone()
    lw = batch.loss_weight.clone()

    max_existing_id = int(doc_id.max().item()) if doc_id.numel() > 0 else -1
    id_offset = max(max_existing_id + 1, 0)
    ep_doc_id = torch.where(ep.doc_id_byte >= 0, ep.doc_id_byte + id_offset, ep.doc_id_byte)

    chosen_lanes = rng.sample(range(P), n_rep)
    for src_i, dst_lane in enumerate(chosen_lanes):
        x[dst_lane] = ep.x_bytes[src_i]
        doc_id[dst_lane] = ep_doc_id[src_i]
        doc_start[dst_lane] = ep.doc_start_byte[src_i]
        doc_end[dst_lane] = ep.doc_end_byte[src_i]
        lw[dst_lane] = ep.loss_weight[src_i]

    return StaticGridBatch(
        x_bytes=x,
        doc_id_byte=doc_id,
        doc_start_byte=doc_start,
        doc_end_byte=doc_end,
        loss_weight=lw,
        doc_meta=batch.doc_meta,
    )


__all__ = ["synthesize_episodic_document", "make_episodic_batch", "inject_episodic_lanes"]
