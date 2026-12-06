#!/usr/bin/env python3
"""Zero-loss spool finalizer & fast python-edu top-up for `v6_500m_en_115g`.

Recovers already-completed `.tmp_spool_*/dom_{0,2,3}.{bin,rec}` files on Colab NVMe, merges them
into canonical `data/{train,val}.{bin,idx,meta.json}` while deleting each spool file immediately
after merging (halving peak disk usage on 225 GB NVMe!), optionally tops up Python (`lang_id=3`)
from fast `HuggingFaceTB/smollm-corpus:python-edu`, verifies ALL 9 shard groups, and packs the
final `.tar.zst` archive straight into Google Drive.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import time
from pathlib import Path
from typing import Any, Optional

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAIN_PY = _REPO_ROOT / "dcpa-train-py"
for _p in (str(_REPO_ROOT), str(_TRAIN_PY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data.build_corpus import CodeASTValidator, SOURCE_IDS
from data.cognitive_v2_sources import (
    COGNITIVE_V2_DOMAIN_NAMES,
    infer_corpus_style_id,
    stream_v3_flat_source,
)
from data.hf_auth import configure_hf_auth
from data.prepare_vast_corpus import _pack_archive, verify_all_shards
from data.ragged_dataloader import IDX_RECORD_FMT, IDX_RECORD_SIZE


def finalize_spool_to_archive(
    nvme_root: str | Path,
    *,
    spool_dir: Optional[str | Path] = None,
    pack_archive: Optional[str | Path] = None,
    python_topup_gb: float = 6.0,
    seed: int = 2026,
    offline: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    root = Path(nvme_root)
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    if spool_dir is None:
        cands = sorted(data_dir.glob(".tmp_spool_*"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not cands:
            raise FileNotFoundError(f"No .tmp_spool_* directory found under {data_dir}")
        sp_dir = cands[0]
    else:
        sp_dir = Path(spool_dir)
    if not sp_dir.is_dir():
        raise FileNotFoundError(f"Spool directory does not exist: {sp_dir}")

    if not offline:
        configure_hf_auth(None)

    train_bin_p = data_dir / "train.bin"
    train_idx_p = data_dir / "train.idx"
    val_bin_p = data_dir / "val.bin"
    val_idx_p = data_dir / "val.idx"

    val_targets = {0: 16 * 1024 * 1024, 2: 8 * 1024 * 1024, 3: 16 * 1024 * 1024}
    hash_person = f"dcpa{seed}".encode("ascii")[:16]
    val_mod = 20
    rec_struct = struct.Struct("<QIBB")
    seen_hashes: set[bytes] = set()
    sid_to_name = {v: k for k, v in SOURCE_IDS.items()}

    train_offset = 0
    val_offset = 0
    train_docs_total = 0
    val_docs_total = 0
    domain_stats: dict[str, dict[str, Any]] = {}

    with (
        train_bin_p.open("wb") as f_tb,
        train_idx_p.open("wb") as f_ti,
        val_bin_p.open("wb") as f_vb,
        val_idx_p.open("wb") as f_vi,
    ):
        def _emit(lid: int, doc_b: bytes, sid: int, depth: int, st: dict[str, Any]) -> bool:
            nonlocal train_offset, val_offset, train_docs_total, val_docs_total
            if not doc_b:
                return False
            dig = hashlib.blake2b(doc_b, digest_size=8, person=hash_person).digest()
            if dig in seen_hashes:
                st["dup_rejected"] += 1
                return False
            seen_hashes.add(dig)
            n = len(doc_b)
            style_id = infer_corpus_style_id(lid, doc_b, sid)
            bucket_hit = (int.from_bytes(dig[:4], "little") % val_mod) == 0
            v_tgt = val_targets.get(lid, 8 * 1024 * 1024)
            if st["val_bytes"] < v_tgt and bucket_hit:
                f_vb.write(doc_b)
                f_vi.write(struct.pack(IDX_RECORD_FMT, val_offset, n, lid, sid, min(depth, 255), style_id))
                val_offset += n
                val_docs_total += 1
                st["val_bytes"] += n
                st["val_docs"] += 1
            else:
                f_tb.write(doc_b)
                f_ti.write(struct.pack(IDX_RECORD_FMT, train_offset, n, lid, sid, min(depth, 255), style_id))
                train_offset += n
                train_docs_total += 1
                st["train_bytes"] += n
                st["train_docs"] += 1
            sname = sid_to_name.get(sid, f"src_{sid}")
            if sname not in st["sources_used"]:
                st["sources_used"].append(sname)
            return True

        # Merge dom_0 FIRST (frees 51 GB immediately!), then dom_2 (18 GB), then dom_3 (10 GB)
        for lid in (0, 2, 3):
            sp_bin = sp_dir / f"dom_{lid}.bin"
            sp_rec = sp_dir / f"dom_{lid}.rec"
            if not (sp_bin.is_file() and sp_rec.is_file()):
                print(f"[finalize] [WARN] Missing spool for lang_id={lid} in {sp_dir}; skipping.", flush=True)
                continue
            dname = COGNITIVE_V2_DOMAIN_NAMES[lid]
            st: dict[str, Any] = {
                "lang_id": lid,
                "name": dname,
                "train_docs": 0,
                "train_bytes": 0,
                "val_docs": 0,
                "val_bytes": 0,
                "dup_rejected": 0,
                "sources_used": [],
            }
            bin_size = sp_bin.stat().st_size
            t_d = time.perf_counter()
            print(
                f"[finalize] Merging {dname} (id={lid}, spool={bin_size / (1024**3):.2f} GB) -> train/val...",
                flush=True,
            )
            with sp_bin.open("rb") as fb, sp_rec.open("rb") as fr:
                while buf := fr.read(rec_struct.size):
                    if len(buf) < rec_struct.size:
                        break
                    off, rlen, sid, depth = rec_struct.unpack(buf)
                    if rlen <= 0 or (off + rlen) > bin_size:
                        break
                    fb.seek(off)
                    doc_b = fb.read(rlen)
                    if len(doc_b) != rlen:
                        break
                    _emit(lid, doc_b, int(sid), int(depth), st)

            # Immediately delete merged spool files to reclaim NVMe space before the next domain!
            sp_bin.unlink(missing_ok=True)
            sp_rec.unlink(missing_ok=True)
            (sp_dir / f"dom_{lid}.msk").unlink(missing_ok=True)
            print(
                f"  [OK] Merged & freed {dname}: train={st['train_bytes'] / (1024**3):.2f} GB "
                f"({st['train_docs']:,} docs), val={st['val_bytes'] / (1024**2):.2f} MB in {time.perf_counter() - t_d:.1f}s",
                flush=True,
            )
            domain_stats[dname] = st
            if lid in (0, 2):
                # Each domain was already intra-deduped by its worker; free set RAM before next domain
                # (keep dom_3 hashes alive so python-edu top-up deduplicates against dom_3!).
                seen_hashes.clear()

        # Optional fast Python top-up from HuggingFaceTB/smollm-corpus:python-edu (~10-15 min for +6 GB)
        if (not offline) and float(python_topup_gb) > 0.0:
            st_py = domain_stats.setdefault(
                "python",
                {
                    "lang_id": 3,
                    "name": "python",
                    "train_docs": 0,
                    "train_bytes": 0,
                    "val_docs": 0,
                    "val_bytes": 0,
                    "dup_rejected": 0,
                    "sources_used": [],
                },
            )
            target_add = int(float(python_topup_gb) * (1024**3))
            added = 0
            validator = CodeASTValidator()
            t_py = time.perf_counter()
            last_log = t_py
            print(
                f"[finalize] Fast Python top-up (+{python_topup_gb:.1f} GB) from HuggingFaceTB/smollm-corpus:python-edu...",
                flush=True,
            )
            for doc_b, _mask_b, sid, _depth in stream_v3_flat_source(
                "HuggingFaceTB/smollm-corpus:python-edu", max_chunk_bytes=3800
            ):
                ok, v_depth = validator.validate("python", doc_b)
                if not ok:
                    continue
                if _emit(3, doc_b, int(sid), int(v_depth), st_py):
                    added += len(doc_b)
                now = time.perf_counter()
                if (now - last_log) >= 30.0:
                    mb_s = (added / (1024 * 1024)) / max(now - t_py, 1e-3)
                    print(
                        f"  .. [python-edu] +{added / (1024**3):.2f} / {python_topup_gb:.1f} GB ({mb_s:.2f} MB/s)",
                        flush=True,
                    )
                    last_log = now
                if added >= target_add:
                    break
            print(
                f"  [OK] Python top-up done: +{added / (1024**3):.2f} GB -> total python="
                f"{st_py['train_bytes'] / (1024**3):.2f} GB in {time.perf_counter() - t_py:.1f}s",
                flush=True,
            )

    # Remove now-empty spool dir
    try:
        sp_dir.rmdir()
    except OSError:
        pass

    # Write canonical metadata JSONs (skip multi-minute whole-file blake2b if desired? Fast ~15s at 5GB/s NVMe!)
    print("[finalize] Computing checksums & writing metadata JSON...", flush=True)

    def _file_b2b(p: Path) -> str:
        h = hashlib.blake2b()
        with p.open("rb") as f:
            while ch := f.read(4 * 1024 * 1024):
                h.update(ch)
        return h.hexdigest()

    tb_hash, ti_hash = _file_b2b(train_bin_p), _file_b2b(train_idx_p)
    vb_hash, vi_hash = _file_b2b(val_bin_p), _file_b2b(val_idx_p)

    for split, off, docs, b_h, i_h in (
        ("train", train_offset, train_docs_total, tb_hash, ti_hash),
        ("val", val_offset, val_docs_total, vb_hash, vi_hash),
    ):
        meta = {
            "split": split,
            "mode": "v3_flat",
            "scale_factor": 400.0,
            "stem_upgrade": True,
            "seed": int(seed),
            "idx_format": IDX_RECORD_FMT,
            "idx_record_bytes": IDX_RECORD_SIZE,
            "total_bytes": off,
            "total_docs": docs,
            "bin_blake2b": b_h,
            "idx_blake2b": i_h,
            "domains": {
                k: {
                    "lang_id": v["lang_id"],
                    "docs": v[f"{split}_docs"],
                    "bytes": v[f"{split}_bytes"],
                    "sources": v["sources_used"],
                }
                for k, v in domain_stats.items()
            },
        }
        (data_dir / f"{split}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Verify all 9 shard groups before archiving
    status = verify_all_shards(
        root,
        include_cap_code=True,
        include_cap_brain_stress=True,
        include_cap_agent_long=True,
        corpus_has_loss_mask=False,
    )
    invalid = [k for k, v in status.items() if not v["valid"]]
    if invalid:
        raise RuntimeError(f"Shard verification failed for {invalid}: {json.dumps(status, indent=2)}")

    total_gb = sum(v["total_mb"] for v in status.values()) / 1024.0
    print(f"[finalize] ALL 9 SHARD GROUPS VERIFIED ({total_gb:.2f} GB unpacked)!", flush=True)

    if pack_archive:
        _pack_archive(root, Path(pack_archive))
        arc_gb = Path(pack_archive).stat().st_size / (1024**3)
        print(f"[finalize] ARCHIVE READY -> {pack_archive} ({arc_gb:.2f} GB)", flush=True)

    return {
        "train_gb": round(train_offset / (1024**3), 2),
        "val_mb": round(val_offset / (1024**2), 2),
        "total_verified_gb": round(total_gb, 2),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Finalize 500M spool files without re-downloading en/formal and pack archive.")
    ap.add_argument("--nvme-root", type=str, default="/content/nvme_cache/dcpa_v6_500m_data")
    ap.add_argument("--spool-dir", type=str, default=None)
    ap.add_argument(
        "--pack-archive",
        type=str,
        default="/content/drive/MyDrive/dcpa_v6/data_archive/dcpa_v6_500m_en_115g.tar.zst",
    )
    ap.add_argument("--python-topup-gb", type=float, default=6.0, help="Fast python-edu top-up GB (set 0 to merge immediately)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()

    res = finalize_spool_to_archive(
        args.nvme_root,
        spool_dir=args.spool_dir,
        pack_archive=args.pack_archive or None,
        python_topup_gb=float(args.python_topup_gb),
        seed=int(args.seed),
        offline=bool(args.offline),
    )
    print(f"[finalize] DONE: {json.dumps(res)}", flush=True)


if __name__ == "__main__":
    main()
