"""Online Zero-Network Long-Range Binding & Conflict-Overwrite Episode Synthesizer for DCPA v6.

Provides genuine long-horizon gradient pressure (> swa_window=128 patches, i.e., > 780-2400+ bytes
between definition/update and query on T=2048..16384) so `EpisodicSlotBank` actively learns sharp
one-shot storage, cosine conflict overwrite correction, and exact retrieval across BOTH structured
tags AND everyday natural language instead of collapsing to `b_sink` or overfitting to `[MEM]` tags.

Generates three complementary episode styles packed directly into `StaticGridBatch`:
  1. `structured` (40% in `mixed`, default for Gate 3 `make_episodic_batch`):
     Canonical `[MEM]` / `[UPDATE]` / `[QUERY]` / `[ANS]` binding & conflict-overwrite format.
  2. `chat` (40% in `mixed`):
     Natural multi-turn English user/assistant dialogues (`\\x1eU\\n...\\x1fA\\n...\\x04\\n`) with
     varied phrasing, diverse multi-turn distractors strictly exceeding `W_swa=128` (~800-2400B),
     mid-conversation value corrections/overwrites, and natural recall queries.
  3. `prose` (20% in `mixed`):
     Plain engineering notes / memos / changelogs with ZERO special markers, forcing
     `EpisodicSlotBank` salience (`w_sal`) and overwrite gates to fire on natural prose entities.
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

_PROJECTS = (
    "Aurora",
    "Meridian",
    "Solstice",
    "Harbor",
    "Vertex",
    "Cinder",
    "Helios",
    "Kestrel",
    "Cobalt",
    "Vanguard",
    "Nimbus",
    "Zephyr",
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
    "Coastal observatories track barometric pressure gradients every fifteen minutes to forecast sudden offshore gusts. ",
    "Modern compilers hoist loop-invariant loads out of hot inner kernels to reduce cache misses and register pressure. ",
    "Archival librarians catalogue parchment manuscripts by provenance, watermark geometry, and mineral ink composition. ",
    "def merge_sorted(a, b):\n    i = j = 0\n    out = []\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]: out.append(a[i]); i += 1\n        else: out.append(b[j]); j += 1\n    return out + a[i:] + b[j:]\n",
    "Botanical surveys across alpine meadows recorded earlier flowering dates following mild spring snowmelt periods. ",
    "Load balancers drain idle HTTP connections gracefully so rolling deployments complete without dropping active clients. ",
    "Acoustic engineers line studio walls with perforated timber panels to damp mid-frequency standing wave resonances. ",
    "Financial clearinghouses reconcile multi-currency ledger batches overnight using deterministic Merkle audit trees. ",
    "High-altitude weather balloons relay humidity profiles back to ground stations over narrowband telemetry links. ",
    "def moving_avg(xs, k):\n    acc = 0.0\n    res = []\n    for i, x in enumerate(xs):\n        acc += x\n        if i >= k: acc -= xs[i - k]\n        if i + 1 >= k: res.append(acc / k)\n    return res\n",
    "Maritime navigation charts mark submerged shoals, tidal currents, and buoy light intervals along busy straits. ",
    "Database query planners estimate join cardinalities from column histograms before selecting hash or merge paths. ",
)

_CHAT_DISTRACTOR_TURNS: tuple[tuple[str, str], ...] = (
    (
        "Quick side question: why does binary search require a sorted array?",
        "Binary search halves the candidate range by comparing with the midpoint; without sorted order, discarding half could drop the target.",
    ),
    (
        "Briefly, what is the practical difference between TCP and UDP?",
        "TCP provides ordered, retransmitted byte streams with congestion control, while UDP sends lightweight connectionless datagrams with lower latency.",
    ),
    (
        "In Python, why is `dict.get(key, default)` often preferred over `dict[key]`?",
        "It returns `default` cleanly when `key` is absent instead of raising a `KeyError`, keeping lookup code concise.",
    ),
    (
        "How does a bloom filter save memory compared to a hash set?",
        "It stores a compact bit array updated by multiple hash functions, trading a small false-positive rate for zero false negatives and tiny RAM.",
    ),
    (
        "Why do solid-state drives need wear leveling?",
        "Flash cells withstand a finite number of program-erase cycles, so spreading writes evenly across blocks extends drive lifespan.",
    ),
    (
        "What does `git rebase` do compared to `git merge`?",
        "Rebase replays commits linearly onto a new base commit for a cleaner history, whereas merge preserves both branches with a merge commit.",
    ),
    (
        "Why is cosine similarity insensitive to vector magnitude?",
        "It divides the dot product by the product of L2 norms, measuring only the angle between two directions.",
    ),
    (
        "In SQL, what is the difference between `WHERE` and `HAVING`?",
        "`WHERE` filters individual rows before grouping, whereas `HAVING` filters aggregated groups after `GROUP BY`.",
    ),
    (
        "What is the advantage of memory-mapping a large binary file?",
        "The OS pages only accessed blocks on demand without copying the entire file into heap RAM up front.",
    ),
    (
        "Why do airplanes cruise at high altitudes around 35,000 feet?",
        "Thinner air reduces aerodynamic drag and fuel burn while keeping aircraft above most low-altitude weather turbulence.",
    ),
)

_CHAT_BIND_TEMPLATES = (
    "Please remember this for our session: Project {proj} uses {k1} `{v1}` (backup {k2}: `{v2}`). Just acknowledge briefly.",
    "Keep these details handy for later in our chat — for {proj}, the active {k1} is `{v1}` and secondary {k2} is `{v2}`.",
    "Note for our workspace: {proj} is currently configured with {k1} = `{v1}` and auxiliary {k2} = `{v2}`. Got it?",
    "Store this in working memory: {proj}'s {k1} is `{v1}`, while its {k2} is `{v2}`. Confirm in one short line.",
)

_CHAT_UPDATE_TEMPLATES = (
    "Correction for {proj}: update the {k1} from `{v_old}` to `{v_new}` (keep {k2} unchanged). Confirm briefly.",
    "Actually, we just rotated {proj}'s {k1} — replace `{v_old}` with `{v_new}` right away.",
    "Quick update: {proj} no longer uses `{v_old}`; the new {k1} is `{v_new}`. Please note the change.",
    "My earlier note was outdated: change {proj}'s {k1} to `{v_new}` instead of `{v_old}`.",
)

_CHAT_QUERY_OW_TEMPLATES = (
    ("Back to {proj}: what is the current {k1}?", "The current {k1} for {proj} is "),
    ("Can you remind me of the latest {k1} for {proj}?", "The latest {k1} for {proj} is "),
    ("What {k1} should I use for {proj} now?", "For {proj}, the updated {k1} is "),
    ("Quick check — what is {proj}'s active {k1} right now?", "{proj}'s active {k1} is "),
)

_CHAT_QUERY_BIND_TEMPLATES = (
    ("Back to {proj}: what {tk} did I give you earlier?", "Earlier you gave me {tk} "),
    ("Remind me of the exact {tk} for {proj}.", "The exact {tk} for {proj} is "),
    ("What is {proj}'s {tk} from the start of our session?", "For {proj}, the {tk} is "),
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


def _make_chat_distractors(rng: random.Random, target_bytes: int) -> bytes:
    """Build realistic multi-turn chat distractors + optional log snippet hitting `~target_bytes`."""
    if target_bytes <= 0:
        return b""
    chunks: list[bytes] = []
    tot = 0
    order = list(range(len(_CHAT_DISTRACTOR_TURNS)))
    rng.shuffle(order)
    idx = 0
    while tot < target_bytes:
        rem = target_bytes - tot
        if idx < len(order) and rem >= 180:
            du, da = _CHAT_DISTRACTOR_TURNS[order[idx]]
            idx += 1
            turn = f"\x1eU\n{du}\n\x1fA\n{da}\x04\n".encode("utf-8")
            if len(turn) <= rem:
                chunks.append(turn)
                tot += len(turn)
                continue
        # Top off remaining budget with a natural engineering-log / prose review turn (strictly <= rem)
        prefix = b"\x1eU\nHere is a status excerpt to file away:\n"
        suffix = b"\n\x1fA\nNoted.\x04\n"
        need = rem - len(prefix) - len(suffix)
        if need >= 40:
            body_raw = _make_filler(rng, need)[:need]
            cut = len(body_raw)
            while cut > 1 and (body_raw[cut - 1] & 0xC0) == 0x80:
                cut -= 1
            body = body_raw[:cut].decode("utf-8", "ignore").rstrip()
            chunks.append(prefix + body.encode("utf-8") + suffix)
        break
    return b"".join(chunks)


def _compute_gaps(rng: random.Random, avail_filler: int, max_bytes: int, is_overwrite: bool) -> tuple[int, int]:
    """Choose filler gaps strictly exceeding SWA (`W=128` ~768B on T<4KB; `W=256` ~1536B on T>=4KB)."""
    if avail_filler < 40:
        if is_overwrite:
            g1 = avail_filler // 2
            return g1, avail_filler - g1
        return avail_filler, 0

    if is_overwrite:
        # Scale post-update gap so T=2048 stays >800B (W=128) and T>=4096 stays >=1720B (strictly > W=256 ~1536B)
        if max_bytes >= 4096:
            max_hi2 = min(4096, max(1800, int(max_bytes * 0.58)))
            hi2 = min(int(avail_filler * 0.64), max_hi2)
            lo2 = 1720 if hi2 >= 1720 else min(hi2, max(0, int(hi2 * 0.75)))
        else:
            max_hi2 = min(4096, max(920, max_bytes // 2))
            hi2 = min(int(avail_filler * 0.58), max_hi2)
            lo2 = 800 if hi2 >= 800 else min(hi2, max(0, int(hi2 * 0.75)))
        gap2 = rng.randint(lo2, hi2) if hi2 > 0 else 0
        rem1 = max(0, avail_filler - gap2)
        max_hi1 = min(2048, max(740, max_bytes // 3))
        hi1 = min(rem1, max_hi1)
        lo1 = 460 if hi1 >= 460 else min(hi1, max(0, int(hi1 * 0.65)))
        gap1 = rng.randint(lo1, hi1) if hi1 > 0 else 0
        return gap1, gap2

    if max_bytes >= 4096:
        max_hi = min(6144, max(1900, int(max_bytes * 0.78)))
        hi = min(avail_filler, max_hi)
        lo = 1720 if hi >= 1820 else max(0, int(hi * 0.65))
    else:
        max_hi = min(6144, max(1300, int(max_bytes * 0.75)))
        hi = min(avail_filler, max_hi)
        lo = 820 if hi >= 920 else max(0, int(hi * 0.65))
    gap = rng.randint(lo, hi) if hi > 0 else 0
    return gap, 0


def synthesize_episodic_document(
    rng: random.Random,
    max_bytes: int,
    *,
    force_overwrite: Optional[bool] = None,
    style: str = "structured",
) -> tuple[bytes, list[float]]:
    """Synthesize one long-range binding or overwrite episode `(raw_bytes, per_byte_loss_weight)`.

    `style`:
      - `"structured"`: canonical `[MEM]`/`[UPDATE]`/`[QUERY]`/`[ANS]` format (used by Gate 3 eval).
      - `"chat"`: natural multi-turn English dialogue (`\\x1eU\\n...\\x1fA\\n...\\x04\\n`).
      - `"prose"`: plain natural engineering memo/note with zero special markup.
      - `"mixed"`: 40% structured + 40% natural chat + 20% plain prose (default for online training).
    """
    eff_style = style
    if eff_style == "mixed":
        r_s = rng.random()
        if r_s < 0.40:
            eff_style = "structured"
        elif r_s < 0.80:
            eff_style = "chat"
        else:
            eff_style = "prose"

    is_overwrite = (rng.random() < 0.5) if force_overwrite is None else bool(force_overwrite)

    k1 = rng.choice(_KEYS)
    other_keys = [k for k in _KEYS if k != k1]
    k2 = rng.choice(other_keys)
    proj = rng.choice(_PROJECTS)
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

    if eff_style == "chat":
        if is_overwrite:
            if max_bytes < 512:
                hdr = f"\x1eU\n{proj} {k1}: `{v1_old}`.\n\x1fA\nSaved.\x04\n".encode("utf-8")
                upd = f"\x1eU\nUpdate {proj} {k1} to `{v1_new}`.\n\x1fA\nUpdated.\x04\n".encode("utf-8")
                qry = f"\x1eU\nLatest {proj} {k1}?\n\x1fA\n".encode("utf-8")
            else:
                u1 = rng.choice(_CHAT_BIND_TEMPLATES).format(proj=proj, k1=k1, v1=v1_old, k2=k2, v2=v2)
                a1 = f"Noted: {proj} {k1} is `{v1_old}` and {k2} is `{v2}`."
                hdr = f"\x1eU\n{u1}\n\x1fA\n{a1}\x04\n".encode("utf-8")

                u2 = rng.choice(_CHAT_UPDATE_TEMPLATES).format(proj=proj, k1=k1, v_old=v1_old, v_new=v1_new, k2=k2)
                a2 = f"Updated: {proj}'s {k1} is now `{v1_new}`."
                upd = f"\x1eU\n{u2}\n\x1fA\n{a2}\x04\n".encode("utf-8")

                q_tmpl, a_pref_tmpl = rng.choice(_CHAT_QUERY_OW_TEMPLATES)
                u3 = q_tmpl.format(proj=proj, k1=k1)
                a_pref = a_pref_tmpl.format(proj=proj, k1=k1)
                qry = f"\x1eU\n{u3}\n\x1fA\n{a_pref}".encode("utf-8")
            ans = f"`{v1_new}`".encode("utf-8")
            tail = b".\x04\n"

            fixed_len = len(hdr) + len(upd) + len(qry) + len(ans) + len(tail) + 32
            gap1, gap2 = _compute_gaps(rng, max(0, max_bytes - fixed_len), max_bytes, is_overwrite=True)
            _append(hdr, 0.0)
            if gap1 > 0:
                _append(_make_chat_distractors(rng, gap1), 0.0)
            _append(upd, 0.0)
            if gap2 > 0:
                _append(_make_chat_distractors(rng, gap2), 0.0)
            _append(qry, 0.0)
            _append(ans, 3.0)
            _append(tail, 1.0)
        else:
            if max_bytes < 512:
                hdr = f"\x1eU\n{proj} {k1}: `{v1_old}`; {k2}: `{v2}`.\n\x1fA\nSaved.\x04\n".encode("utf-8")
                target_k, target_v = (k1, v1_old) if rng.random() < 0.7 else (k2, v2)
                qry = f"\x1eU\nRecall {proj} {target_k}?\n\x1fA\n".encode("utf-8")
            else:
                u1 = rng.choice(_CHAT_BIND_TEMPLATES).format(proj=proj, k1=k1, v1=v1_old, k2=k2, v2=v2)
                a1 = f"Got it — saved {proj} {k1} `{v1_old}` and {k2} `{v2}`."
                hdr = f"\x1eU\n{u1}\n\x1fA\n{a1}\x04\n".encode("utf-8")

                target_k, target_v = (k1, v1_old) if rng.random() < 0.7 else (k2, v2)
                q_tmpl, a_pref_tmpl = rng.choice(_CHAT_QUERY_BIND_TEMPLATES)
                u2 = q_tmpl.format(proj=proj, tk=target_k)
                a_pref = a_pref_tmpl.format(proj=proj, tk=target_k)
                qry = f"\x1eU\n{u2}\n\x1fA\n{a_pref}".encode("utf-8")
            ans = f"`{target_v}`".encode("utf-8")
            tail = b".\x04\n"

            fixed_len = len(hdr) + len(qry) + len(ans) + len(tail) + 32
            gap, _ = _compute_gaps(rng, max(0, max_bytes - fixed_len), max_bytes, is_overwrite=False)
            _append(hdr, 0.0)
            if gap > 0:
                _append(_make_chat_distractors(rng, gap), 0.0)
            _append(qry, 0.0)
            _append(ans, 3.0)
            _append(tail, 1.0)
    elif eff_style == "prose":
        if is_overwrite:
            hdr = f"Deployment memo: service {proj} initially set {k1} to {v1_old} alongside backup {k2} {v2}.\n".encode("utf-8")
            upd = f"Revision notice: engineers changed {proj}'s {k1} from {v1_old} to {v1_new} before rollout.\n".encode("utf-8")
            qry = f"Final checklist: the active {k1} for service {proj} is ".encode("utf-8")
            ans = v1_new.encode("utf-8")
            tail = b".\n\x04"

            fixed_len = len(hdr) + len(upd) + len(qry) + len(ans) + len(tail) + 2
            gap1, gap2 = _compute_gaps(rng, max(0, max_bytes - fixed_len), max_bytes, is_overwrite=True)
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
            hdr = f"Release record: service {proj} registered {k1} {v1_old} and backup {k2} {v2}.\n".encode("utf-8")
            target_k, target_v = (k1, v1_old) if rng.random() < 0.7 else (k2, v2)
            qry = f"Audit summary: the recorded {target_k} for service {proj} is ".encode("utf-8")
            ans = target_v.encode("utf-8")
            tail = b".\n\x04"

            fixed_len = len(hdr) + len(qry) + len(ans) + len(tail) + 1
            gap, _ = _compute_gaps(rng, max(0, max_bytes - fixed_len), max_bytes, is_overwrite=False)
            _append(hdr, 0.0)
            if gap > 0:
                _append(_make_filler(rng, gap)[:gap] + b"\n", 0.0)
            _append(qry, 0.0)
            _append(ans, 3.0)
            _append(tail, 1.0)
    else:
        # Canonical structured `[MEM]` / `[UPDATE]` / `[QUERY]` / `[ANS]` format
        if is_overwrite:
            hdr = f"[MEM] Initial {k1} = {v1_old}; auxiliary {k2} = {v2}.\n".encode("utf-8")
            upd = f"[UPDATE] Correction: {k1} is now {v1_new} (replaces {v1_old}).\n".encode("utf-8")
            qry = f"[QUERY] What is the latest {k1}?\n[ANS] The latest {k1} is ".encode("utf-8")
            ans = v1_new.encode("utf-8")
            tail = b".\n\x04"
            fixed_len = len(hdr) + len(upd) + len(qry) + len(ans) + len(tail) + 2
            gap1, gap2 = _compute_gaps(rng, max(0, max_bytes - fixed_len), max_bytes, is_overwrite=True)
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
            gap, _ = _compute_gaps(rng, max(0, max_bytes - fixed_len), max_bytes, is_overwrite=False)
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
    style: str = "structured",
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
            raw, w_list = synthesize_episodic_document(
                rng, doc_budget, force_overwrite=force_overwrite, style=style
            )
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
            # Pack 1 full-span episode per lane when T <= 4096 to maximize distance beyond SWA W=128
            if T <= 4096:
                break

    meta = torch.zeros((max(cur_doc, 1), 3), dtype=torch.int32)
    return StaticGridBatch(x, doc_id, doc_start, doc_end, lw, meta)


def inject_episodic_lanes(
    batch: StaticGridBatch,
    mix_prob: float,
    seed: int,
    *,
    force_overwrite: Optional[bool] = None,
    style: str = "mixed",
) -> StaticGridBatch:
    """Smoothly inject episodic episodes into a small random subset of lanes (`<= 1` lane at `P=16, p=0.03`).

    Defaults to `style="mixed"` (40% structured `[MEM]/[UPDATE]` + 40% natural multi-turn English
    chat + 20% plain engineering prose) so `EpisodicSlotBank` salience & overwrite gates generalize
    directly to everyday natural-language conversation without relying on `[MEM]` tags.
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

    ep = make_episodic_batch(n_rep, T, seed=int(seed) + 17, force_overwrite=force_overwrite, style=style)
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
