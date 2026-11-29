"""Build a compact ~40 MB high-purity DCPA-Flat v3.3 dataset for M3 Pro overnight training.

Outputs into gitignored `pocs/data/`:
  - `pocs/data/base/` : ~21 MB 6-domain v3_flat corpus (max chunk <= 960B to fit T=1024 cleanly)
  - `pocs/data/cap/`  : ~13 MB capability shards (writing, instruct, reasoning, code_v2)
  - `pocs/data/sft/`  : ~6.5 MB Stage-5 cognitive_v2 multi-turn SFT (<= 960B)

Usage:
  dcpa-train-py/.venv/bin/python pocs/prepare_mac_overnight_data.py
  dcpa-train-py/.venv/bin/python pocs/prepare_mac_overnight_data.py --offline
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "pocs" / "data"


def _run(cmd: list[str]) -> None:
    print(f"[Run] {' '.join(cmd)}", flush=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_ROOT}:{REPO_ROOT / 'dcpa-train-py'}"
    subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)


def _valid_pair(bin_p: Path, idx_p: Path) -> bool:
    return bin_p.is_file() and idx_p.is_file() and bin_p.stat().st_size > 0 and idx_p.stat().st_size >= 16


def main() -> None:
    ap = argparse.ArgumentParser(description="Build ~40 MB M3 Pro overnight dataset in pocs/data/")
    ap.add_argument("--offline", action="store_true", help="Skip HuggingFace network downloads (pure offline synthesis)")
    ap.add_argument("--force", action="store_true", help="Rebuild existing shards even if present")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    py = sys.executable
    base_dir = DATA_ROOT / "base"
    cap_dir = DATA_ROOT / "cap"
    sft_dir = DATA_ROOT / "sft"
    for d in (base_dir, cap_dir, sft_dir):
        d.mkdir(parents=True, exist_ok=True)

    off_flag = ["--offline"] if args.offline else []

    if args.force or not (_valid_pair(base_dir / "train.bin", base_dir / "train.idx") and _valid_pair(base_dir / "val.bin", base_dir / "val.idx")):
        _run([
            py, "data/build_corpus.py",
            "--out-dir", str(base_dir),
            "--v3-flat",
            "--write-loss-mask",
            "--scale-factor", "0.05",
            "--max-chunk-bytes", "960",
            "--workers", str(max(1, args.workers)),
            *off_flag,
        ])
    else:
        print(f"[Skip] Base corpus already present in {base_dir}", flush=True)

    cap_jobs = [
        ("cap_writing", "data/build_cap_writing.py", ["--target-mb", "3.0"]),
        ("cap_instruct", "data/build_cap_instruct.py", ["--target-mb", "4.0"]),
        ("cap_reasoning", "data/build_cap_reasoning.py", ["--target-mb", "3.0", "--cognitive-v2"]),
        ("cap_code", "data/build_cap_code_v2.py", ["--target-mb", "3.0"]),
    ]
    for prefix, script, extra in cap_jobs:
        if args.force or not _valid_pair(cap_dir / f"{prefix}_train.bin", cap_dir / f"{prefix}_train.idx"):
            _run([py, script, "--out-dir", str(cap_dir), *extra, *off_flag])
        else:
            print(f"[Skip] {prefix} already present in {cap_dir}", flush=True)

    if args.force or not _valid_pair(sft_dir / "sft_train.bin", sft_dir / "sft_train.idx"):
        _run([
            py, "data/build_sft_stage5.py",
            "--out-dir", str(sft_dir),
            "--cognitive-v2",
            "--train-mb", "6.0",
            "--val-mb", "0.5",
            "--max-doc-bytes", "960",
            *off_flag,
        ])
    else:
        print(f"[Skip] SFT shards already present in {sft_dir}", flush=True)

    print("\n=== pocs/data/ 准备完成 ===", flush=True)
    for sub in (base_dir, cap_dir, sft_dir):
        tot = sum(f.stat().st_size for f in sub.glob("*") if f.is_file())
        print(f"  {sub.relative_to(REPO_ROOT)}: {tot / (1024 * 1024):.1f} MB", flush=True)


if __name__ == "__main__":
    main()
