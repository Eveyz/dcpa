"""Build ~155 MB curated DCPA-Flat v3.3 dataset locally and pack to Google Drive `dcpa_flat/poc/data/`.

Directory layout created in `pocs/data/t4_22m/` (gitignored):
  - `data/`     : ~100 MB 6-domain v3_flat corpus (max_chunk_bytes=1920 <= T=2048)
  - `cap_data/` : ~36 MB capability shards (writing 8M, instruct 10M, reasoning 8M, code_v2 10M)
  - `sft_data/` : ~21 MB Stage-5 cognitive_v2 multi-turn SFT (train 20M + val 1M, <=1920B)

Packs directly into:
  `/Users/zniverse/Library/CloudStorage/GoogleDrive-saiop147@gmail.com/My Drive/dcpa_flat/poc/data/dcpa_flat_22m_t4_data.tar.zst`
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOCAL_ROOT = REPO_ROOT / "pocs" / "data" / "t4_22m"
DEFAULT_DRIVE_POC = (
    Path.home()
    / "Library"
    / "CloudStorage"
    / "GoogleDrive-saiop147@gmail.com"
    / "My Drive"
    / "dcpa_flat"
    / "poc"
)


def _run(cmd: list[str]) -> None:
    print(f"[Run] {' '.join(cmd)}", flush=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_ROOT}:{REPO_ROOT / 'dcpa-train-py'}"
    env["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    env["HF_XET_HIGH_PERFORMANCE"] = "1"
    # Use os._exit(0) after script completion to bypass macOS pyarrow/httpx teardown hang
    py_exe, script_path, *script_args = cmd
    wrapper = (
        "import os, runpy, sys; "
        f"sys.argv = {[script_path, *script_args]!r}; "
        f"runpy.run_path({script_path!r}, run_name='__main__'); "
        "sys.stdout.flush(); sys.stderr.flush(); os._exit(0)"
    )
    subprocess.run([py_exe, "-c", wrapper], cwd=str(REPO_ROOT), env=env, check=True)


def _valid_pair(bin_p: Path, idx_p: Path) -> bool:
    return bin_p.is_file() and idx_p.is_file() and bin_p.stat().st_size > 0 and idx_p.stat().st_size >= 16


def _pack_tar_zst(src_root: Path, out_archive: Path) -> None:
    out_archive.parent.mkdir(parents=True, exist_ok=True)
    tmp_archive = out_archive.with_suffix(".tar.zst.tmp")
    zstd_bin = shutil.which("zstd") or "/opt/anaconda3/bin/zstd"
    if not Path(zstd_bin).is_file() and shutil.which("zstd") is None:
        raise RuntimeError("zstd binary not found")

    tar_cmd = ["tar", "-C", str(src_root), "-cf", "-", "data", "cap_data", "sft_data"]
    zstd_cmd = [zstd_bin, "-T0", "-6", "-q", "-o", str(tmp_archive)]
    print(f"[Pack] Streaming {src_root} -> {out_archive} ...", flush=True)
    t0 = time.perf_counter()
    p_tar = subprocess.Popen(tar_cmd, stdout=subprocess.PIPE)
    p_zst = subprocess.Popen(zstd_cmd, stdin=p_tar.stdout)
    assert p_tar.stdout is not None
    p_tar.stdout.close()
    rc_zst = p_zst.wait()
    rc_tar = p_tar.wait()
    if rc_tar != 0 or rc_zst != 0:
        if tmp_archive.exists():
            tmp_archive.unlink()
        raise RuntimeError(f"Pack failed: tar={rc_tar}, zstd={rc_zst}")
    os.replace(tmp_archive, out_archive)
    dt = time.perf_counter() - t0
    mb = out_archive.stat().st_size / (1024 * 1024)
    print(f"[Pack] Done in {dt:.1f}s: {out_archive} ({mb:.1f} MB)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build ~155MB 22M T4 dataset locally & pack to Google Drive poc/")
    ap.add_argument("--local-root", default=str(DEFAULT_LOCAL_ROOT))
    ap.add_argument("--drive-poc-dir", default=str(DEFAULT_DRIVE_POC))
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-pack", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    py = sys.executable
    local_root = Path(args.local_root)
    data_dir = local_root / "data"
    cap_dir = local_root / "cap_data"
    sft_dir = local_root / "sft_data"
    for d in (data_dir, cap_dir, sft_dir):
        d.mkdir(parents=True, exist_ok=True)

    off_flag = ["--offline"] if args.offline else []

    if args.force or not (_valid_pair(data_dir / "train.bin", data_dir / "train.idx") and _valid_pair(data_dir / "val.bin", data_dir / "val.idx")):
        _run([
            py, "data/build_corpus.py",
            "--out-dir", str(data_dir),
            "--v3-flat",
            "--write-loss-mask",
            "--scale-factor", "0.24",
            "--max-chunk-bytes", "1920",
            "--workers", str(max(1, args.workers)),
            *off_flag,
        ])
    else:
        print(f"[Skip] Base corpus already built in {data_dir}", flush=True)

    cap_jobs = [
        ("cap_writing", "data/build_cap_writing.py", ["--target-mb", "8.0"]),
        ("cap_instruct", "data/build_cap_instruct.py", ["--target-mb", "10.0"]),
        ("cap_reasoning", "data/build_cap_reasoning.py", ["--target-mb", "8.0", "--cognitive-v2"]),
        ("cap_code", "data/build_cap_code_v2.py", ["--target-mb", "10.0"]),
    ]
    for prefix, script, extra in cap_jobs:
        if args.force or not _valid_pair(cap_dir / f"{prefix}_train.bin", cap_dir / f"{prefix}_train.idx"):
            _run([py, script, "--out-dir", str(cap_dir), *extra, *off_flag])
        else:
            print(f"[Skip] {prefix} already built in {cap_dir}", flush=True)

    if args.force or not _valid_pair(sft_dir / "sft_train.bin", sft_dir / "sft_train.idx"):
        _run([
            py, "data/build_sft_stage5.py",
            "--out-dir", str(sft_dir),
            "--cognitive-v2",
            "--train-mb", "20.0",
            "--val-mb", "1.0",
            "--max-doc-bytes", "1920",
            *off_flag,
        ])
    else:
        print(f"[Skip] SFT shards already built in {sft_dir}", flush=True)

    sizes = {}
    total_bytes = 0
    for name, d in (("data", data_dir), ("cap_data", cap_dir), ("sft_data", sft_dir)):
        b = sum(f.stat().st_size for f in d.glob("*") if f.is_file())
        sizes[name] = round(b / (1024 * 1024), 2)
        total_bytes += b
    print(f"\n[Summary] Local uncompressed dataset: {total_bytes / (1024 * 1024):.1f} MB -> {sizes}", flush=True)

    if not args.skip_pack:
        drive_poc = Path(args.drive_poc_dir)
        for sub in ("data", "checkpoints", "export", "logs"):
            (drive_poc / sub).mkdir(parents=True, exist_ok=True)
        archive_path = drive_poc / "data" / "dcpa_flat_22m_t4_data.tar.zst"
        _pack_tar_zst(local_root, archive_path)
        manifest = {
            "profile": "dcpa_flat_22m_t4_poc",
            "max_chunk_bytes": 1920,
            "uncompressed_mb": round(total_bytes / (1024 * 1024), 2),
            "compressed_mb": round(archive_path.stat().st_size / (1024 * 1024), 2),
            "sub_sizes_mb": sizes,
            "offline": bool(args.offline),
        }
        (drive_poc / "data" / "manifest_22m_t4.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"[Drive] Ready in {drive_poc / 'data'}", flush=True)


if __name__ == "__main__":
    main()
