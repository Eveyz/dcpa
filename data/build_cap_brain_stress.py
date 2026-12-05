#!/usr/bin/env python3
"""Zero-API-Cost Brain-Native Stress Capability Shard Builder (`cap_brain_stress`).

Specifically engineered for DCPA v6's 500M Flagship WSD annealing cooldown (`cap_brain_stress_train.*` +
`cap_brain_stress_val.*`, automatically picked up by `train/train_v6.py --anneal-cap-dir`):
  1. Natural Implicit Conflict Overwrite (30%):
     Casual Slack/RFC/meeting updates WITHOUT rigid `[UPDATE]` tags, spaced strictly beyond
     `W_swa = 128` (~768 B) so `EpisodicSlotBank` learns real-world conversational overwrite.
  2. True 2-Hop & 3-Hop Long-Range Associative Chains (30%):
     Scatters `A -> B -> C (-> D)` links across 1,500-2,800 B documents beyond `W_swa = 128`,
     training `True Ouro SharedCore x 4` + `EpisodicSlotBank` to execute multi-hop O(1) retrieval.
  3. High-Surprise Adversarial Noise Immunity (20%):
     Injects high-entropy distractors (UUIDv4, SHA-256 digests, hex dumps, base64 nonces) alongside
     real semantic facts so `EpisodicSlotBank.w_sal` learns to ignore meaningless surprise spikes.
  4. Unanswerable / Honest Refusal (20%):
     Queries an attribute strictly absent from the provided multi-fact note, training crisp
     anti-hallucination refusal.

100% pure English (`lang_id = 0`), strict `verify_mask_alignment` + `validate_framed_record` parity,
strictly `<= 3800` UTF-8 bytes per record (zero mid-doc truncation on `T = 4096`), and 100% offline/free.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import struct
import sys
import time
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.ragged_dataloader import IDX_RECORD_FMT, assert_not_drive_mmap
from utils.chat_protocol import (
    SCRATCH_END,
    SCRATCH_START,
    SOURCE_ID_REASONING_EXPLICIT,
    SOURCE_ID_REASONING_LATENT,
    TURN_ASST_PREFIX,
    TURN_EOT_SUFFIX,
    TURN_USER_PREFIX,
    sanitize_raw_text,
    validate_framed_record,
    verify_mask_alignment,
)

MAX_RECORD_BYTES = 3800

_FIRST_NAMES = (
    "Elena", "Marcus", "Priya", "Devon", "Hannah", "Kenji", "Nadia", "Owen",
    "Sofia", "Tariq", "Clara", "Liam", "Maya", "Victor", "Amara", "Felix",
)
_LAST_NAMES = (
    "Vance", "Okafor", "Lindqvist", "Patel", "Moreau", "Sato", "Reyes", "Kowalski",
    "Alvarez", "Chen", "Brooks", "Novak", "Haddad", "Kim", "Mercer", "Sinclair",
)
_SYLLABLES = (
    "kest", "vorn", "zelt", "mira", "torq", "plux", "qen", "drax", "syl", "fex",
    "naro", "bov", "clyx", "tuva", "wex", "jolt", "raxi", "pizo", "mox", "vena",
    "koro", "tali", "zuno", "heba", "lyma", "cron", "dusk", "gaxo", "niva", "pola",
)
_SERVICES = (
    "billing-gateway", "edge-ingress", "telemetry-router", "ledger-worker",
    "model-scheduler", "artifact-mirror", "auth-broker", "cache-coordinator",
    "search-indexer", "vector-relay", "audit-collector", "batch-orchestrator",
)
_CLUSTERS = (
    "us-west-aurora", "eu-central-fjord", "ap-east-lotus", "us-east-granite",
    "eu-north-borealis", "us-central-mesa", "ap-south-monsoon", "eu-west-thames",
)
_CHANNELS = (
    "#ops-crimson", "#sre-cobalt", "#infra-amber", "#release-jade",
    "#platform-onyx", "#core-silver", "#alerts-quartz", "#deploy-indigo",
)
_ATTR_KEYS = (
    ("deployment port", lambda r: str(r.randint(4100, 9899))),
    ("staging codename", lambda r: f"{r.choice(_SYLLABLES).upper()}-{r.choice(_SYLLABLES).upper()}-{r.randint(100, 999)}"),
    ("failover region", lambda r: r.choice(_CLUSTERS)),
    ("batch retry ceiling", lambda r: f"{r.randint(3, 18)} attempts"),
    ("maintenance window", lambda r: f"{r.choice(('Tue', 'Wed', 'Thu', 'Sat'))} {r.randint(1, 22):02d}:30 UTC"),
    ("checkpoint retention", lambda r: f"{r.randint(7, 90)} days"),
    ("rate limit quota", lambda r: f"{r.randint(120, 4800)} req/min"),
    ("primary shard prefix", lambda r: f"shd_{r.choice(_SYLLABLES)}_{r.randint(10, 99)}"),
)
_ABSENT_QUESTIONS = (
    ("the PostgreSQL read-replica password", "any PostgreSQL read-replica password"),
    ("the Q4 cloud procurement budget code", "any Q4 cloud procurement budget code"),
    ("the hardware security module serial number", "any hardware security module serial number"),
    ("the backup encryption passphrase", "any backup encryption passphrase"),
    ("the external vendor contract renewal date", "any external vendor contract renewal date"),
    ("the secondary DNS failover IP address", "any secondary DNS failover IP address"),
)

_FILLER_BLOCKS = (
    "During quarterly load testing, the observability team tracks p99 tail latency across regional edge proxies "
    "and correlates burst retries against upstream queue depth before adjusting autoscaling cooldowns. ",
    "In distributed storage engines, write-ahead logs are flushed in fixed-size segments so crash recovery replays "
    "committed transactions deterministically without scanning cold archival blocks. ",
    "When profiling memory-bound GPU kernels, engineers inspect HBM bandwidth utilization alongside tensor core "
    "occupancy to identify whether fusing normalization and activation steps removes intermediate reads. ",
    "Code review checklists verify strict input sanitization, deterministic seed handling in unit tests, and "
    "explicit resource cleanup whenever temporary staging files are written to local NVMe mounts. ",
    "def compute_moving_avg(values: list[float], window: int) -> list[float]:\n"
    "    if window <= 0:\n"
    "        raise ValueError('window must be positive')\n"
    "    acc, out = 0.0, []\n"
    "    for idx, val in enumerate(values):\n"
    "        acc += val\n"
    "        if idx >= window:\n"
    "            acc -= values[idx - window]\n"
    "        out.append(acc / min(idx + 1, window))\n"
    "    return out\n",
    "Network engineers periodically validate TLS certificate chains, verify BGP route convergence after planned "
    "failovers, and archive packet-loss histograms for capacity planning reviews. ",
    "Data pipelines enforce schema version pinning and byte-level checksum verification before publishing newly "
    "compacted shards so downstream readers never observe partial records. ",
    "In compiler optimization passes, dead-code elimination removes unreachable branches only after control-flow "
    "graph analysis proves no live side effects depend on the pruned instructions. ",
)


def _fresh_person(rng: random.Random) -> str:
    return f"{rng.choice(_FIRST_NAMES)} {rng.choice(_LAST_NAMES)}"


def _fresh_code(rng: random.Random) -> str:
    return f"{rng.choice(_SYLLABLES).upper()}-{rng.choice(_SYLLABLES).upper()}-{rng.randint(1000, 9999)}"


def _filler(rng: random.Random, min_bytes: int, max_bytes: int) -> str:
    target = rng.randint(min_bytes, max(min_bytes, max_bytes))
    chunks: list[str] = []
    tot = 0
    while tot < target:
        blk = rng.choice(_FILLER_BLOCKS)
        chunks.append(blk)
        tot += len(blk)
    return "".join(chunks)[:target].rstrip()


def _random_noise_block(rng: random.Random) -> str:
    kind = rng.randint(0, 3)
    if kind == 0:
        hx = "".join(rng.choices("0123456789abcdef", k=64))
        u1 = f"{hx[:8]}-{hx[8:12]}-4{hx[13:16]}-a{hx[17:20]}-{hx[20:32]}"
        return f"[trace_log] uuid={u1} sha256={hx} status=200 latency_us={rng.randint(120, 99800)}\n"
    if kind == 1:
        b64 = "".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/", k=72))
        return f"[wire_nonce] frame_id=0x{rng.randint(0x100000, 0xFFFFFF):06x} payload_b64={b64}==\n"
    if kind == 2:
        addrs = " ".join(f"0x7ff{rng.randint(0x10000000, 0xFFFFFFFF):08x}" for _ in range(5))
        return f"[mem_dump] stack_ptrs=[{addrs}] crc=0x{rng.randint(0, 0xFFFFFFFF):08x}\n"
    toks = " ".join(f"k{i}={rng.randint(100000, 999999):x}" for i in range(6))
    return f"[metrics_raw] seq={rng.randint(10000, 99999)} {toks} jitter={rng.random():.6f}\n"


def _frame_qa(
    user_prompt: str,
    asst_answer: str,
    *,
    scratch: Optional[str] = None,
    lang_id: int = 0,
    style_id: int = 1,
) -> tuple[bytes, bytes, int, int, int]:
    u_clean = sanitize_raw_text(user_prompt).strip()
    a_clean = sanitize_raw_text(asst_answer).strip()
    u_frame = TURN_USER_PREFIX + u_clean.encode("utf-8", errors="strict") + b"\n" + TURN_ASST_PREFIX
    if scratch:
        sk = sanitize_raw_text(scratch).strip().encode("utf-8", errors="strict")
        if len(sk) > 220:
            sk = sk[:220]
            while sk and (sk[-1] & 0xC0) == 0x80:
                sk = sk[:-1]
        a_frame = SCRATCH_START + sk + SCRATCH_END + a_clean.encode("utf-8", errors="strict") + TURN_EOT_SUFFIX
        src_id = SOURCE_ID_REASONING_EXPLICIT
    else:
        a_frame = a_clean.encode("utf-8", errors="strict") + TURN_EOT_SUFFIX
        src_id = SOURCE_ID_REASONING_LATENT
    raw_bytes = u_frame + a_frame
    mask_bytes = (b"\x00" * len(u_frame)) + (b"\x01" * len(a_frame))
    assert verify_mask_alignment(raw_bytes, mask_bytes)
    ok, msg = validate_framed_record(raw_bytes)
    assert ok, f"Invalid framed brain-stress record: {msg}"
    return raw_bytes, mask_bytes, int(lang_id), int(src_id), int(style_id)


def gen_implicit_overwrite_sample(rng: random.Random) -> tuple[bytes, bytes, int, int, int]:
    """Category 1 (30%): Natural conversational overwrite WITHOUT rigid `[UPDATE]` tags (> W_swa=128 gap)."""
    svc = rng.choice(_SERVICES)
    (k1, gen1), (k2, gen2) = rng.sample(_ATTR_KEYS, 2)
    v1_old = gen1(rng)
    v1_new = gen1(rng)
    while v1_new == v1_old:
        v1_new = gen1(rng)
    v2 = gen2(rng)
    p1 = _fresh_person(rng)
    p2 = _fresh_person(rng)

    open_templates = (
        f"Notes from {p1}: for `{svc}`, we initially set the {k1} to `{v1_old}` and the {k2} to `{v2}`.",
        f"RFC draft ({svc}): baseline config assigns {k1} = {v1_old}, while {k2} remains {v2}.",
        f"Standup log by {p1}: `{svc}` starts with {k1} `{v1_old}` (and {k2} `{v2}`).",
    )
    update_templates = (
        f"Quick correction from {p2}: scratch my earlier value for `{svc}` — we moved the {k1} from `{v1_old}` to `{v1_new}`.",
        f"Follow-up ({p2}): after dry-run testing, `{svc}` no longer uses `{v1_old}` for {k1}; the active setting is now `{v1_new}`.",
        f"Actually hold on, {p1} just confirmed we switched the {k1} of `{svc}` over to `{v1_new}` instead of `{v1_old}`.",
    )
    # Gap 1 (500..750 B) + Gap 2 (850..1180 B > W_swa=128 ~768 B) forces EpisodicSlotBank overwrite!
    f1 = _filler(rng, 500, 720)
    f2 = _filler(rng, 860, 1160)
    user_text = (
        f"{rng.choice(open_templates)}\n\n"
        f"{f1}\n\n"
        f"{rng.choice(update_templates)}\n\n"
        f"{f2}\n\n"
        f"Question: Based on the latest message above, what is the current {k1} for `{svc}`?"
    )
    ans = f"The current {k1} for `{svc}` is `{v1_new}` (superseding the earlier value `{v1_old}`)."
    return _frame_qa(user_text, ans, scratch=None, lang_id=0, style_id=1)


def gen_multihop_chain_sample(rng: random.Random) -> tuple[bytes, bytes, int, int, int]:
    """Category 2 (30%): True 2-Hop / 3-Hop associative chain spaced strictly beyond W_swa=128."""
    is_3hop = rng.random() < 0.45
    svc = f"{rng.choice(_SERVICES)}-{rng.randint(10, 99)}"
    cluster = f"{rng.choice(_CLUSTERS)}-{rng.randint(1, 9)}"
    owner = _fresh_person(rng)
    channel = rng.choice(_CHANNELS)
    # Distractor chain to prevent blind entity copying
    svc_d = f"{rng.choice(_SERVICES)}-{rng.randint(100, 199)}"
    cluster_d = f"{rng.choice(_CLUSTERS)}-{rng.randint(10, 19)}"
    owner_d = _fresh_person(rng)
    while owner_d == owner:
        owner_d = _fresh_person(rng)
    channel_d = rng.choice([c for c in _CHANNELS if c != channel])

    if is_3hop:
        s1 = f"Registry entry: service `{svc}` runs exclusively on cluster `{cluster}` (whereas `{svc_d}` runs on `{cluster_d}`)."
        s2 = f"Ownership ledger: cluster `{cluster}` is maintained by {owner}, while `{cluster_d}` is maintained by {owner_d}."
        s3 = f"Escalation directory: incidents owned by {owner} page `{channel}`, whereas {owner_d} monitors `{channel_d}`."
        f1 = _filler(rng, 520, 680)
        f2 = _filler(rng, 520, 680)
        f3 = _filler(rng, 580, 760)
        user_text = (
            f"{s1}\n\n{f1}\n\n{s2}\n\n{f2}\n\n{s3}\n\n{f3}\n\n"
            f"Question: Which escalation channel should be paged if service `{svc}` fails?"
        )
        scratch = f"{svc} -> cluster {cluster} -> owner {owner} -> channel {channel}" if rng.random() < 0.5 else None
        ans = (
            f"Page `{channel}`: service `{svc}` runs on cluster `{cluster}`, which is owned by {owner}, "
            f"whose escalation channel is `{channel}`."
        )
    else:
        s1 = f"Topology record: service `{svc}` is hosted on cluster `{cluster}` (while `{svc_d}` is hosted on `{cluster_d}`)."
        s2 = f"On-call roster: cluster `{cluster}` belongs to {owner}, and cluster `{cluster_d}` belongs to {owner_d}."
        f1 = _filler(rng, 680, 920)
        f2 = _filler(rng, 860, 1080)
        user_text = (
            f"{s1}\n\n{f1}\n\n{s2}\n\n{f2}\n\n"
            f"Question: Who is the on-call owner responsible for service `{svc}`?"
        )
        scratch = f"{svc} -> {cluster} -> {owner}" if rng.random() < 0.5 else None
        ans = f"{owner} is responsible for `{svc}` because `{svc}` is hosted on cluster `{cluster}`."
    return _frame_qa(user_text, ans, scratch=scratch, lang_id=0, style_id=0)


def gen_noise_immunity_sample(rng: random.Random) -> tuple[bytes, bytes, int, int, int]:
    """Category 3 (20%): High-surprise UUID/SHA256/hex noise distractors around a real factual needle."""
    svc = rng.choice(_SERVICES)
    tag = _fresh_code(rng)
    port = rng.randint(5000, 9999)
    n_pre = rng.randint(2, 4)
    n_post = rng.randint(4, 6)
    noise_pre = "".join(_random_noise_block(rng) for _ in range(n_pre))
    noise_post = "".join(_random_noise_block(rng) for _ in range(n_post))
    prose_post = _filler(rng, 620, 880)

    needle = f"Confirmed release manifest: `{svc}` uses release tag `{tag}` listening on port `{port}`."
    user_text = (
        f"{noise_pre}\n"
        f"{needle}\n\n"
        f"{noise_post}\n"
        f"{prose_post}\n\n"
        f"Question: Ignore the raw trace hashes above. What are the confirmed release tag and port for `{svc}`?"
    )
    ans = f"For `{svc}`, the confirmed release tag is `{tag}` and the listening port is `{port}`."
    return _frame_qa(user_text, ans, scratch=None, lang_id=0, style_id=1)


def gen_honest_refusal_sample(rng: random.Random) -> tuple[bytes, bytes, int, int, int]:
    """Category 4 (20%): Multi-fact context querying a strictly absent field -> honest refusal."""
    svc = rng.choice(_SERVICES)
    picked = rng.sample(_ATTR_KEYS, 3)
    facts = [(k, fn(rng)) for k, fn in picked]
    missing_q, missing_np = rng.choice(_ABSENT_QUESTIONS)
    fact_lines = "\n".join(f"- {k}: `{v}`" for k, v in facts)
    f1 = _filler(rng, 520, 820)
    user_text = (
        f"Service brief for `{svc}`:\n{fact_lines}\n\n"
        f"{f1}\n\n"
        f"Question: According to the service brief above, what is {missing_q} for `{svc}`?"
    )
    known_names = ", ".join(k for k, _ in facts)
    ans = (
        f"The provided brief does not mention {missing_np} for `{svc}`. "
        f"It only specifies the {known_names}."
    )
    return _frame_qa(user_text, ans, scratch=None, lang_id=0, style_id=1)


def build_cap_brain_stress(
    out_dir: str | Path,
    *,
    train_mb: float = 2500.0,
    val_mb: float = 16.0,
    smoke_quota: bool = False,
    seed: int = 202699,
) -> dict:
    """Build `cap_brain_stress_train.{bin,idx,loss_mask.bin}` and `cap_brain_stress_val.*`."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    assert_not_drive_mmap(out_path)

    train_target = int((1.0 if smoke_quota else float(train_mb)) * 1024 * 1024)
    val_target = int((0.125 if smoke_quota else float(val_mb)) * 1024 * 1024)
    rng = random.Random(int(seed))
    t0 = time.perf_counter()

    tr_bin = out_path / "cap_brain_stress_train.bin"
    tr_idx = out_path / "cap_brain_stress_train.idx"
    tr_msk = out_path / "cap_brain_stress_train.loss_mask.bin"
    va_bin = out_path / "cap_brain_stress_val.bin"
    va_idx = out_path / "cap_brain_stress_val.idx"
    va_msk = out_path / "cap_brain_stress_val.loss_mask.bin"

    seen: set[bytes] = set()
    tr_off = va_off = 0
    tr_docs = va_docs = 0
    cat_counts = {"implicit_overwrite": 0, "multihop_chain": 0, "noise_immunity": 0, "honest_refusal": 0}
    hash_person = f"brstr{seed}".encode("ascii")[:16]

    with (
        tr_bin.open("wb") as ftb,
        tr_idx.open("wb") as fti,
        tr_msk.open("wb") as ftm,
        va_bin.open("wb") as fvb,
        va_idx.open("wb") as fvi,
        va_msk.open("wb") as fvm,
    ):
        while tr_off < train_target or va_off < val_target:
            u = rng.random()
            if u < 0.30:
                cat = "implicit_overwrite"
                raw_b, msk_b, lid, sid, sty = gen_implicit_overwrite_sample(rng)
            elif u < 0.60:
                cat = "multihop_chain"
                raw_b, msk_b, lid, sid, sty = gen_multihop_chain_sample(rng)
            elif u < 0.80:
                cat = "noise_immunity"
                raw_b, msk_b, lid, sid, sty = gen_noise_immunity_sample(rng)
            else:
                cat = "honest_refusal"
                raw_b, msk_b, lid, sid, sty = gen_honest_refusal_sample(rng)

            if len(raw_b) > MAX_RECORD_BYTES:
                continue
            dig = hashlib.blake2b(raw_b, digest_size=8, person=hash_person).digest()
            if dig in seen:
                continue
            seen.add(dig)
            cat_counts[cat] += 1

            is_val = (int.from_bytes(dig[:4], "little") % 20) == 0
            if va_off < val_target and (is_val or tr_off >= train_target):
                fvb.write(raw_b)
                fvm.write(msk_b)
                fvi.write(struct.pack(IDX_RECORD_FMT, va_off, len(raw_b), lid, sid, 1, sty))
                va_off += len(raw_b)
                va_docs += 1
            elif tr_off < train_target:
                ftb.write(raw_b)
                ftm.write(msk_b)
                fti.write(struct.pack(IDX_RECORD_FMT, tr_off, len(raw_b), lid, sid, 1, sty))
                tr_off += len(raw_b)
                tr_docs += 1

    meta = {
        "builder": "cap_brain_stress",
        "seed": int(seed),
        "train_bytes": tr_off,
        "train_docs": tr_docs,
        "val_bytes": va_off,
        "val_docs": va_docs,
        "category_counts": cat_counts,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_path / "cap_brain_stress.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[cap_brain_stress] train={tr_off / (1024*1024):.1f} MB ({tr_docs:,} docs) | "
        f"val={va_off / (1024*1024):.1f} MB ({va_docs:,} docs) | cats={cat_counts} | {meta['elapsed_sec']}s",
        flush=True,
    )
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Build DCPA v6 zero-cost brain-stress capability shard (cap_brain_stress)")
    ap.add_argument("--out-dir", type=str, default="artifacts/cap_data")
    ap.add_argument("--train-mb", type=float, default=2500.0)
    ap.add_argument("--val-mb", type=float, default=16.0)
    ap.add_argument("--smoke-quota", action="store_true")
    ap.add_argument("--offline", action="store_true", help="Accepted for orchestrator CLI parity (always 100% offline)")
    ap.add_argument("--seed", type=int, default=202699)
    args = ap.parse_args()
    build_cap_brain_stress(
        args.out_dir,
        train_mb=args.train_mb,
        val_mb=args.val_mb,
        smoke_quota=args.smoke_quota,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
