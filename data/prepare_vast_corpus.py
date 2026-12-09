"""High-speed parallel corpus & capability shard orchestrator for Vast.ai / multi-GPU nodes.

Features:
  1. Concurrent execution: runs `build_corpus.py` (with 5 per-domain workers),
     `build_cap_reasoning.py`, `build_cap_writing.py`, `build_cap_toolcall.py`, and
     `build_sft_stage5.py` simultaneously to saturate 10 Gbps NICs and multi-core CPUs.
  2. High-speed HuggingFace Rust transport (`HF_HUB_ENABLE_HF_TRANSFER=1`,
     `HF_XET_HIGH_PERFORMANCE=1`) + NVMe FUSE/network-filesystem guardrails.
  3. Idempotent shard verification: checks exact 16-byte `<QIBBH` `.idx` alignment,
     `offset + length == .bin size`, and 1-to-1 `.loss_mask.bin` byte parity; skips
     already-valid targets automatically unless `--force` is passed.
  4. Fast `.tar.zst` snapshot restore (`--from-archive <url_or_path>`) via `aria2c`/`curl`
     + `zstd -T0`, and snapshot creation (`--pack-archive <path.tar.zst>`) for <30s cold
     starts across Vast.ai rentals.
  5. `--dry-run` mode for offline plan inspection without network traffic.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAIN_PY = _REPO_ROOT / "dcpa-train-py"
for _p in (str(_REPO_ROOT), str(_TRAIN_PY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data.cognitive_v2_sources import V3_FLAT_SOURCE_DESCRIPTORS, recommended_max_chunk_bytes
from data.ragged_dataloader import IDX_RECORD_FMT, IDX_RECORD_SIZE


@dataclass(frozen=True)
class DataProfileSpec:
    name: str
    description: str
    smoke_quota: bool
    corpus_scale_factor: float
    stem_upgrade: bool
    corpus_workers: int
    cap_reasoning_mb: float
    cap_instruct_mb: float
    cap_writing_mb: float
    cap_toolcall_mb: float
    sft_train_mb: float
    sft_val_mb: float
    min_free_gb: float
    cognitive_v2: bool = False
    cap_code_mb: float = 0.0
    v3_flat: bool = False
    domains: Optional[str] = None
    en_chat_sft: bool = False
    cap_brain_stress_mb: float = 0.0
    cap_agent_long_mb: float = 0.0
    corpus_loss_mask: Optional[bool] = None
    flagship_500m_mix: bool = False
    sota_scale_mix: bool = False
    grid_bytes: int = 4096
    max_chunk_bytes: Optional[int] = None

    @property
    def effective_corpus_loss_mask(self) -> bool:
        return bool(self.v3_flat) if self.corpus_loss_mask is None else bool(self.corpus_loss_mask)

    @property
    def effective_max_chunk_bytes(self) -> int:
        if self.max_chunk_bytes is not None:
            return int(self.max_chunk_bytes)
        return recommended_max_chunk_bytes(self.grid_bytes)


PROFILES: dict[str, DataProfileSpec] = {
    "smoke": DataProfileSpec(
        name="smoke",
        description="Fast ~18 MB smoke shards across all 6 builders (EN/ZH/Python/JS + Capabilities).",
        smoke_quota=True,
        corpus_scale_factor=1.0,
        stem_upgrade=False,
        corpus_workers=2,
        cap_reasoning_mb=2.0,
        cap_instruct_mb=2.0,
        cap_writing_mb=2.0,
        cap_toolcall_mb=2.0,
        sft_train_mb=1.0,
        sft_val_mb=0.125,
        min_free_gb=2.0,
    ),
    "v1_fast": DataProfileSpec(
        name="v1_fast",
        description="Standard ~820 MB EN/ZH/Python/JS corpus + Reasoning/Instruct/Toolcall/Writing + SFT.",
        smoke_quota=False,
        corpus_scale_factor=1.0,
        stem_upgrade=False,
        corpus_workers=4,
        cap_reasoning_mb=100.0,
        cap_instruct_mb=100.0,
        cap_writing_mb=80.0,
        cap_toolcall_mb=80.0,
        sft_train_mb=24.0,
        sft_val_mb=1.0,
        min_free_gb=5.0,
    ),
    "v2_stem_10g": DataProfileSpec(
        name="v2_stem_10g",
        description="Recommended 4x A100 80GB 1-week corpus (~12.6 GB EN/ZH STEM + Python/JS AST + Reasoning/Instruct/Toolcall).",
        smoke_quota=False,
        corpus_scale_factor=24.0,
        stem_upgrade=True,
        corpus_workers=4,
        cap_reasoning_mb=700.0,
        cap_instruct_mb=600.0,
        cap_writing_mb=350.0,
        cap_toolcall_mb=350.0,
        sft_train_mb=140.0,
        sft_val_mb=4.0,
        min_free_gb=32.0,
    ),
    "v2_full_40g": DataProfileSpec(
        name="v2_full_40g",
        description="Large multi-node / multi-week corpus (~44 GB EN/ZH/Python/JS + full capabilities).",
        smoke_quota=False,
        corpus_scale_factor=90.0,
        stem_upgrade=True,
        corpus_workers=4,
        cap_reasoning_mb=1600.0,
        cap_instruct_mb=1400.0,
        cap_writing_mb=800.0,
        cap_toolcall_mb=800.0,
        sft_train_mb=280.0,
        sft_val_mb=8.0,
        min_free_gb=95.0,
    ),
    "v2_cognitive_smoke": DataProfileSpec(
        name="v2_cognitive_smoke",
        description="DCPA v2 (moe_210m) ~22 MB holistic 35:35:30 smoke shards (6-domain staged + Logic/Writing/Code alchemy, zero Rust).",
        smoke_quota=True,
        corpus_scale_factor=1.0,
        stem_upgrade=False,
        corpus_workers=2,
        cap_reasoning_mb=2.0,
        cap_instruct_mb=2.0,
        cap_writing_mb=2.0,
        cap_toolcall_mb=2.0,
        sft_train_mb=1.0,
        sft_val_mb=0.125,
        min_free_gb=2.0,
        cognitive_v2=True,
        cap_code_mb=2.0,
    ),
    "v2_cognitive_3g": DataProfileSpec(
        name="v2_cognitive_3g",
        description="Recommended DCPA v2 48M (`proto_48m` 16E) ~3.25 GB holistic 35:35:30 corpus (6-domain staged + SYNTH/Writing/Code alchemy + Stage 5 multi-draft, zero Rust).",
        smoke_quota=False,
        corpus_scale_factor=6.5,
        stem_upgrade=False,
        corpus_workers=6,
        cap_reasoning_mb=100.0,
        cap_instruct_mb=25.0,
        cap_writing_mb=100.0,
        cap_toolcall_mb=25.0,
        sft_train_mb=50.0,
        sft_val_mb=2.0,
        min_free_gb=9.0,
        cognitive_v2=True,
        cap_code_mb=75.0,
    ),
    "v2_cognitive_5g": DataProfileSpec(
        name="v2_cognitive_5g",
        description="Recommended single-GPU DCPA v2 (moe_210m) ~5.9 GB holistic 35:35:30 corpus (6-domain staged + SYNTH/Writing/Code alchemy + Stage 5 multi-draft, zero Rust).",
        smoke_quota=False,
        corpus_scale_factor=12.0,
        stem_upgrade=False,
        corpus_workers=6,
        cap_reasoning_mb=160.0,
        cap_instruct_mb=40.0,
        cap_writing_mb=160.0,
        cap_toolcall_mb=40.0,
        sft_train_mb=80.0,
        sft_val_mb=4.0,
        min_free_gb=14.0,
        cognitive_v2=True,
        cap_code_mb=120.0,
    ),
    "v3_flat_5g": DataProfileSpec(
        name="v3_flat_5g",
        description=(
            "DCPA-Flat v3.3 ~5.5 GB rapid killgate corpus (for 48M 5,000-step 3-way killgate & quick Colab CPU forge; "
            "2025-2026 6-domain lossless pre-chunking + fixed-point x10 .loss_mask.bin + capability/SFT shards)."
        ),
        smoke_quota=False,
        corpus_scale_factor=10.0,
        stem_upgrade=True,
        corpus_workers=6,
        cap_reasoning_mb=180.0,
        cap_instruct_mb=60.0,
        cap_writing_mb=140.0,
        cap_toolcall_mb=80.0,
        sft_train_mb=80.0,
        sft_val_mb=4.0,
        min_free_gb=14.0,
        cognitive_v2=True,
        cap_code_mb=180.0,
        v3_flat=True,
    ),
    "v3_flat_18g": DataProfileSpec(
        name="v3_flat_18g",
        description=(
            "DCPA-Flat v3.3 18 GB edge-production corpus (for DCPA-Flat-48M ~32 GB stream / ~9.5B tokens; "
            "2025-2026 high-purity 6-domain lossless pre-chunking + fixed-point x10 .loss_mask.bin)."
        ),
        smoke_quota=False,
        corpus_scale_factor=36.0,
        stem_upgrade=True,
        corpus_workers=6,
        cap_reasoning_mb=550.0,
        cap_instruct_mb=220.0,
        cap_writing_mb=420.0,
        cap_toolcall_mb=220.0,
        sft_train_mb=200.0,
        sft_val_mb=8.0,
        min_free_gb=38.0,
        cognitive_v2=True,
        cap_code_mb=550.0,
        v3_flat=True,
    ),
    "v3_flat_45g": DataProfileSpec(
        name="v3_flat_45g",
        description=(
            "DCPA-Flat v3.3 45 GB golden corpus (2025-2026 high-purity 6-domain Nemotron-CC/FineWeb2-HQ/"
            "OpenCSG-ZH/CCI3-HQ/Swallow-Code-v2/OpenCodeReasoning + lossless pre-chunking + fixed-point x10 .loss_mask.bin)."
        ),
        smoke_quota=False,
        corpus_scale_factor=90.0,
        stem_upgrade=True,
        corpus_workers=6,
        cap_reasoning_mb=1400.0,
        cap_instruct_mb=600.0,
        cap_writing_mb=1000.0,
        cap_toolcall_mb=600.0,
        sft_train_mb=500.0,
        sft_val_mb=16.0,
        min_free_gb=90.0,
        cognitive_v2=True,
        cap_code_mb=1400.0,
        v3_flat=True,
    ),
    "v3_flat_90g": DataProfileSpec(
        name="v3_flat_90g",
        description=(
            "DCPA-Flat v3.3 90 GB flagship 206M golden corpus (full 2025-2026 high-purity 6-domain sources + "
            "lossless syntax/paragraph pre-chunking + fixed-point x10 .loss_mask.bin + full capability/SFT shards)."
        ),
        smoke_quota=False,
        corpus_scale_factor=180.0,
        stem_upgrade=True,
        corpus_workers=6,
        cap_reasoning_mb=2800.0,
        cap_instruct_mb=1200.0,
        cap_writing_mb=2000.0,
        cap_toolcall_mb=1200.0,
        sft_train_mb=800.0,
        sft_val_mb=32.0,
        min_free_gb=180.0,
        cognitive_v2=True,
        cap_code_mb=2800.0,
        v3_flat=True,
    ),
    "v3_flat_160g": DataProfileSpec(
        name="v3_flat_160g",
        description=(
            "DCPA-Flat v3.3 160 GB one-shot master corpus (covers 48M + 206M flagship + future 650M ~90B token runs "
            "without ever re-forging data; full 2025-2026 6-domain lossless pre-chunking + capability/SFT shards)."
        ),
        smoke_quota=False,
        corpus_scale_factor=320.0,
        stem_upgrade=True,
        corpus_workers=8,
        cap_reasoning_mb=4800.0,
        cap_instruct_mb=2000.0,
        cap_writing_mb=3600.0,
        cap_toolcall_mb=2000.0,
        sft_train_mb=1400.0,
        sft_val_mb=48.0,
        min_free_gb=320.0,
        cognitive_v2=True,
        cap_code_mb=4800.0,
        v3_flat=True,
    ),
    "v5_200m_20g": DataProfileSpec(
        name="v5_200m_20g",
        description=(
            "DCPA v5 200M Surprise ~20.1 GB bilingual 6-domain corpus (~17.6 GB pretrain + ~2.5 GB cap/SFT; "
            "~5.0B BPE-equiv tokens; 100% live-verified ungated HF sources + optional gated Nemotron/BAAI auto-upgrade)."
        ),
        smoke_quota=False,
        corpus_scale_factor=40.0,
        stem_upgrade=True,
        corpus_workers=6,
        cap_reasoning_mb=650.0,
        cap_instruct_mb=260.0,
        cap_writing_mb=480.0,
        cap_toolcall_mb=240.0,
        sft_train_mb=240.0,
        sft_val_mb=8.0,
        min_free_gb=44.0,
        cognitive_v2=True,
        cap_code_mb=650.0,
        v3_flat=True,
    ),
    "v5_500m_50g": DataProfileSpec(
        name="v5_500m_50g",
        description=(
            "DCPA v5 500M Flagship Surprise ~50.5 GB bilingual 6-domain corpus (~44.0 GB pretrain + ~6.5 GB cap/SFT; "
            "~12.6B BPE-equiv tokens; 100% live-verified ungated HF sources + optional gated Nemotron/BAAI auto-upgrade)."
        ),
        smoke_quota=False,
        corpus_scale_factor=100.0,
        stem_upgrade=True,
        corpus_workers=6,
        cap_reasoning_mb=1800.0,
        cap_instruct_mb=700.0,
        cap_writing_mb=1200.0,
        cap_toolcall_mb=600.0,
        sft_train_mb=600.0,
        sft_val_mb=16.0,
        min_free_gb=110.0,
        cognitive_v2=True,
        cap_code_mb=1600.0,
        v3_flat=True,
    ),
    "v3_flat_en_3g": DataProfileSpec(
        name="v3_flat_en_3g",
        description=(
            "DCPA-Flat-48M ~3.2 GB fast English Chat + Hippocampus Recall corpus "
            "(strictly EN + Formal Logic + Light Python `0,2,3`, zero ZH/SQL/JS download waste)."
        ),
        smoke_quota=False,
        corpus_scale_factor=9.0,
        stem_upgrade=True,
        corpus_workers=3,
        cap_reasoning_mb=160.0,
        cap_instruct_mb=100.0,
        cap_writing_mb=160.0,
        cap_toolcall_mb=60.0,
        sft_train_mb=120.0,
        sft_val_mb=6.0,
        min_free_gb=10.0,
        cognitive_v2=True,
        cap_code_mb=100.0,
        v3_flat=True,
        domains="0,2,3",
        en_chat_sft=True,
    ),
    "v3_flat_en_12g": DataProfileSpec(
        name="v3_flat_en_12g",
        description=(
            "Recommended DCPA-Flat-48M ~12.5 GB concentrated English Chat + Live Hippocampus corpus "
            "(EN + Formal Logic + Light Python `0,2,3` + 25% multi-turn passkey/novel-word/correction SFT; zero ZH/SQL/JS)."
        ),
        smoke_quota=False,
        corpus_scale_factor=38.0,
        stem_upgrade=True,
        corpus_workers=3,
        cap_reasoning_mb=500.0,
        cap_instruct_mb=320.0,
        cap_writing_mb=520.0,
        cap_toolcall_mb=180.0,
        sft_train_mb=320.0,
        sft_val_mb=12.0,
        min_free_gb=30.0,
        cognitive_v2=True,
        cap_code_mb=320.0,
        v3_flat=True,
        domains="0,2,3",
        en_chat_sft=True,
    ),
    "v6_200m_en_45g": DataProfileSpec(
        name="v6_200m_en_45g",
        description=(
            "DCPA v6 200M Flagship (~44.3 GB pure English + Formal Logic + Python: ~38.4 GB pretrain + "
            "~5.2 GB high-density WSD annealing cap_data + 700 MB natural EN chat/memory-overwrite SFT; "
            "~12B+ unique BPE-equiv tokens, zero ZH/SQL/JS dilution, fits 225 GB Colab High-RAM NVMe)."
        ),
        smoke_quota=False,
        corpus_scale_factor=160.0,
        stem_upgrade=True,
        corpus_workers=3,
        cap_reasoning_mb=1600.0,
        cap_instruct_mb=1000.0,
        cap_writing_mb=1200.0,
        cap_toolcall_mb=400.0,
        sft_train_mb=700.0,
        sft_val_mb=16.0,
        min_free_gb=110.0,
        cognitive_v2=True,
        cap_code_mb=1000.0,
        v3_flat=True,
        domains="0,2,3",
        en_chat_sft=True,
    ),
    "v6_500m_en_115g": DataProfileSpec(
        name="v6_500m_en_115g",
        description=(
            "DCPA v6 500M Flagship Pure-EN (~117 GB unique text: ~94 GiB pretrain [Wikipedia EN + Cosmopedia-v2 + "
            "StackExchange Q&A + FineWeb-Edu>=3 + OpenMathInstruct-2 + FineMath-4plus + OpenWebMath + CommitPackFT + "
            "OpenCodeReasoning-1/2 + Swallow-Code-v2 + python-edu] + ~13.6 GB 7-shard cap_data incl. cap_brain_stress & "
            "cap_agent_long + 2 GB EN chat/memory-overwrite SFT; pretrain omits .loss_mask.bin -> ~134 GB unpacked fits 225 GB Colab NVMe)."
        ),
        smoke_quota=False,
        corpus_scale_factor=400.0,
        stem_upgrade=True,
        corpus_workers=3,
        cap_reasoning_mb=2400.0,
        cap_instruct_mb=1800.0,
        cap_writing_mb=1800.0,
        cap_toolcall_mb=800.0,
        sft_train_mb=2000.0,
        sft_val_mb=32.0,
        min_free_gb=150.0,
        cognitive_v2=True,
        cap_code_mb=2400.0,
        cap_brain_stress_mb=2400.0,
        cap_agent_long_mb=2000.0,
        v3_flat=True,
        domains="0,2,3",
        en_chat_sft=True,
        corpus_loss_mask=False,
        flagship_500m_mix=True,
    ),
    "v6_500m_smoke": DataProfileSpec(
        name="v6_500m_smoke",
        description="Fast smoke test of the full v6_500m_en_115g pipeline (no pretrain loss_mask + cap_brain_stress + cap_agent_long + pure EN 0,2,3).",
        smoke_quota=True,
        corpus_scale_factor=1.0,
        stem_upgrade=True,
        corpus_workers=2,
        cap_reasoning_mb=2.0,
        cap_instruct_mb=2.0,
        cap_writing_mb=2.0,
        cap_toolcall_mb=2.0,
        sft_train_mb=1.0,
        sft_val_mb=0.125,
        min_free_gb=2.0,
        cognitive_v2=True,
        cap_code_mb=2.0,
        cap_brain_stress_mb=2.0,
        cap_agent_long_mb=2.0,
        v3_flat=True,
        domains="0,2,3",
        en_chat_sft=True,
        corpus_loss_mask=False,
        flagship_500m_mix=True,
    ),
    "v6_3b_bilingual_450g": DataProfileSpec(
        name="v6_3b_bilingual_450g",
        description=(
            "DCPA v6 3B (3.04B / 517M active) Lean-Production 6-domain bilingual SOTA corpus (~450 GB unique text, "
            "max_chunk_bytes=7680 matched to 8 KB grid: ~408 GB pretrain [DCLM + FineWeb-Edu full + FinePDFs EN/ZH + "
            "Dolmino + MegaMath + SmolTalk2/Nemotron + StarCoderData/OpenCodeInstruct] + ~36 GB 7-shard cap_data + 5 GB SFT)."
        ),
        smoke_quota=False,
        corpus_scale_factor=950.0,
        stem_upgrade=True,
        corpus_workers=6,
        cap_reasoning_mb=7200.0,
        cap_instruct_mb=5000.0,
        cap_writing_mb=4800.0,
        cap_toolcall_mb=2400.0,
        sft_train_mb=5000.0,
        sft_val_mb=64.0,
        min_free_gb=650.0,
        cognitive_v2=True,
        cap_code_mb=7200.0,
        cap_brain_stress_mb=5000.0,
        cap_agent_long_mb=4800.0,
        v3_flat=True,
        domains="0,1,2,3,4,5",
        en_chat_sft=False,
        corpus_loss_mask=False,
        flagship_500m_mix=True,
        sota_scale_mix=True,
        grid_bytes=8192,
    ),
    "v6_7b_bilingual_1t": DataProfileSpec(
        name="v6_7b_bilingual_1t",
        description=(
            "DCPA v6 7B (6.98B / 1.13B active) Cloud-Pro 6-domain bilingual SOTA corpus (~1.05 TB unique text, "
            "max_chunk_bytes=15360 matched to 16 KB grid: ~960 GB pretrain [DCLM + FineWeb-Edu full + FinePDFs EN/ZH + "
            "Dolmino + MegaMath + SmolTalk2/Nemotron + StarCoderData/OpenCodeInstruct] + ~78 GB 7-shard cap_data + 10 GB SFT)."
        ),
        smoke_quota=False,
        corpus_scale_factor=2240.0,
        stem_upgrade=True,
        corpus_workers=6,
        cap_reasoning_mb=16000.0,
        cap_instruct_mb=10000.0,
        cap_writing_mb=10000.0,
        cap_toolcall_mb=6000.0,
        sft_train_mb=10000.0,
        sft_val_mb=128.0,
        min_free_gb=1500.0,
        cognitive_v2=True,
        cap_code_mb=16000.0,
        cap_brain_stress_mb=10000.0,
        cap_agent_long_mb=10000.0,
        v3_flat=True,
        domains="0,1,2,3,4,5",
        en_chat_sft=False,
        corpus_loss_mask=False,
        flagship_500m_mix=True,
        sota_scale_mix=True,
        grid_bytes=16384,
    ),
    "v6_35b_bilingual_4t": DataProfileSpec(
        name="v6_35b_bilingual_4t",
        description=(
            "DCPA v6 35B (35.26B / 3.73B active) Frontier Ultra 6-domain bilingual SOTA corpus (~4.0 TB unique text, "
            "max_chunk_bytes=30720 matched to 32 KB grid: ~3.75 TB pretrain [DCLM + FineWeb-Edu full + FinePDFs EN/ZH + "
            "Dolmino + MegaMath + SmolTalk2/Nemotron + StarCoderData/OpenCodeInstruct] + ~210 GB 7-shard cap_data + 25 GB SFT)."
        ),
        smoke_quota=False,
        corpus_scale_factor=8750.0,
        stem_upgrade=True,
        corpus_workers=6,
        cap_reasoning_mb=44000.0,
        cap_instruct_mb=26000.0,
        cap_writing_mb=24000.0,
        cap_toolcall_mb=16000.0,
        sft_train_mb=25000.0,
        sft_val_mb=256.0,
        min_free_gb=5500.0,
        cognitive_v2=True,
        cap_code_mb=44000.0,
        cap_brain_stress_mb=28000.0,
        cap_agent_long_mb=28000.0,
        v3_flat=True,
        domains="0,1,2,3,4,5",
        en_chat_sft=False,
        corpus_loss_mask=False,
        flagship_500m_mix=True,
        sota_scale_mix=True,
        grid_bytes=32768,
    ),
}


def detect_default_nvme_root() -> Path:
    """Select the fastest local NVMe mount on Vast.ai / RunPod / Lambda / local workstations."""
    env_override = os.environ.get("DCPA_NVME_ROOT", "").strip()
    if env_override:
        return Path(env_override)
    for candidate in ("/workspace/nvme_cache", "/raid/dcpa_nvme", "/nvme/dcpa_cache"):
        parent = Path(candidate).parent
        if parent.exists() and os.access(parent, os.W_OK):
            return Path(candidate)
    return _REPO_ROOT / "artifacts"


def verify_shard_triplet(
    bin_path: Path,
    idx_path: Path,
    mask_path: Optional[Path] = None,
) -> tuple[bool, str]:
    """Verify `.bin`, `.idx` (`<QIBBH`), and optional `.loss_mask.bin` zero-copy invariants."""
    if not bin_path.is_file() or not idx_path.is_file():
        return False, f"missing {bin_path.name} or {idx_path.name}"
    bin_size = bin_path.stat().st_size
    idx_size = idx_path.stat().st_size
    if bin_size <= 0 or idx_size <= 0:
        return False, f"empty shard ({bin_path.name}={bin_size}B, {idx_path.name}={idx_size}B)"
    if idx_size % IDX_RECORD_SIZE != 0:
        return False, f"{idx_path.name} size {idx_size} not divisible by {IDX_RECORD_SIZE}"

    with idx_path.open("rb") as f:
        f.seek(idx_size - IDX_RECORD_SIZE)
        last_rec = f.read(IDX_RECORD_SIZE)
    last_off, last_len, _, _, _, _ = struct.unpack(IDX_RECORD_FMT, last_rec)
    if last_off + last_len != bin_size:
        return (
            False,
            f"tail mismatch in {idx_path.name}: offset({last_off})+len({last_len}) != bin({bin_size})",
        )

    if mask_path is not None:
        if not mask_path.is_file():
            return False, f"missing {mask_path.name}"
        mask_size = mask_path.stat().st_size
        if mask_size != bin_size:
            return False, f"mask size mismatch: {mask_path.name}({mask_size}) != {bin_path.name}({bin_size})"

    return True, f"ok ({idx_size // IDX_RECORD_SIZE} docs, {bin_size / (1024 * 1024):.2f} MB)"


def verify_all_shards(
    nvme_root: Path,
    *,
    include_cap_code: bool = False,
    include_cap_brain_stress: bool = False,
    include_cap_agent_long: bool = False,
    corpus_has_loss_mask: bool = False,
) -> dict[str, dict[str, Any]]:
    """Verify shard groups (`data`, `cap_reasoning`, `cap_instruct`, `cap_writing`, `cap_toolcall`, optional `cap_code`, `sft`)."""
    data_dir = nvme_root / "data"
    cap_dir = nvme_root / "cap_data"
    sft_dir = nvme_root / "sft_data"

    checks: dict[str, list[tuple[Path, Path, Optional[Path]]]] = {
        "corpus_5domain": [
            (
                data_dir / "train.bin",
                data_dir / "train.idx",
                (data_dir / "train.loss_mask.bin") if corpus_has_loss_mask else None,
            ),
            (
                data_dir / "val.bin",
                data_dir / "val.idx",
                (data_dir / "val.loss_mask.bin") if corpus_has_loss_mask else None,
            ),
        ],
        "cap_reasoning": [
            (
                cap_dir / "cap_reasoning_train.bin",
                cap_dir / "cap_reasoning_train.idx",
                cap_dir / "cap_reasoning_train.loss_mask.bin",
            ),
            (
                cap_dir / "cap_reasoning_val.bin",
                cap_dir / "cap_reasoning_val.idx",
                cap_dir / "cap_reasoning_val.loss_mask.bin",
            ),
        ],
        "cap_instruct": [
            (
                cap_dir / "cap_instruct_train.bin",
                cap_dir / "cap_instruct_train.idx",
                cap_dir / "cap_instruct_train.loss_mask.bin",
            ),
            (
                cap_dir / "cap_instruct_val.bin",
                cap_dir / "cap_instruct_val.idx",
                cap_dir / "cap_instruct_val.loss_mask.bin",
            ),
        ],
        "cap_writing": [
            (
                cap_dir / "cap_writing_train.bin",
                cap_dir / "cap_writing_train.idx",
                cap_dir / "cap_writing_train.loss_mask.bin",
            ),
            (
                cap_dir / "cap_writing_val.bin",
                cap_dir / "cap_writing_val.idx",
                cap_dir / "cap_writing_val.loss_mask.bin",
            ),
        ],
        "cap_toolcall": [
            (
                cap_dir / "cap_toolcall_train.bin",
                cap_dir / "cap_toolcall_train.idx",
                cap_dir / "cap_toolcall_train.loss_mask.bin",
            ),
            (
                cap_dir / "cap_toolcall_val.bin",
                cap_dir / "cap_toolcall_val.idx",
                cap_dir / "cap_toolcall_val.loss_mask.bin",
            ),
        ],
    }
    if include_cap_code:
        checks["cap_code"] = [
            (
                cap_dir / "cap_code_train.bin",
                cap_dir / "cap_code_train.idx",
                cap_dir / "cap_code_train.loss_mask.bin",
            ),
            (
                cap_dir / "cap_code_val.bin",
                cap_dir / "cap_code_val.idx",
                cap_dir / "cap_code_val.loss_mask.bin",
            ),
        ]
    if include_cap_brain_stress:
        checks["cap_brain_stress"] = [
            (
                cap_dir / "cap_brain_stress_train.bin",
                cap_dir / "cap_brain_stress_train.idx",
                cap_dir / "cap_brain_stress_train.loss_mask.bin",
            ),
            (
                cap_dir / "cap_brain_stress_val.bin",
                cap_dir / "cap_brain_stress_val.idx",
                cap_dir / "cap_brain_stress_val.loss_mask.bin",
            ),
        ]
    if include_cap_agent_long:
        checks["cap_agent_long"] = [
            (
                cap_dir / "cap_agent_long_train.bin",
                cap_dir / "cap_agent_long_train.idx",
                cap_dir / "cap_agent_long_train.loss_mask.bin",
            ),
            (
                cap_dir / "cap_agent_long_val.bin",
                cap_dir / "cap_agent_long_val.idx",
                cap_dir / "cap_agent_long_val.loss_mask.bin",
            ),
        ]
    checks["stage5_sft"] = [
        (
            sft_dir / "sft_train.bin",
            sft_dir / "sft_train.idx",
            sft_dir / "sft_train.loss_mask.bin",
        ),
        (
            sft_dir / "sft_val.bin",
            sft_dir / "sft_val.idx",
            sft_dir / "sft_val.loss_mask.bin",
        ),
    ]

    report: dict[str, dict[str, Any]] = {}
    for group_name, triplets in checks.items():
        group_ok = True
        details: list[str] = []
        total_bytes = 0
        for b_p, i_p, m_p in triplets:
            ok, msg = verify_shard_triplet(b_p, i_p, m_p)
            details.append(f"{b_p.name}: {msg}")
            if not ok:
                group_ok = False
            else:
                total_bytes += b_p.stat().st_size
        report[group_name] = {
            "valid": group_ok,
            "total_mb": round(total_bytes / (1024 * 1024), 2),
            "details": details,
        }
    return report


def build_job_plan(
    nvme_root: Path,
    spec: DataProfileSpec,
    *,
    python_bin: str = sys.executable,
    seed: int = 2026,
    offline_synthetic: bool = False,
    grid_bytes_override: Optional[int] = None,
) -> dict[str, list[str]]:
    """Construct the concurrent builder command lines."""
    data_dir = nvme_root / "data"
    cap_dir = nvme_root / "cap_data"
    sft_dir = nvme_root / "sft_data"
    eff_max_chunk = (
        recommended_max_chunk_bytes(grid_bytes_override)
        if grid_bytes_override is not None
        else spec.effective_max_chunk_bytes
    )

    corpus_cmd = [
        python_bin,
        str(_REPO_ROOT / "data" / "build_corpus.py"),
        "--out-dir",
        str(data_dir),
        "--scale-factor",
        str(spec.corpus_scale_factor),
        "--workers",
        str(spec.corpus_workers),
        "--seed",
        str(seed),
    ]
    if spec.smoke_quota:
        corpus_cmd.append("--smoke-quota")
    if spec.stem_upgrade:
        corpus_cmd.append("--stem-upgrade")
    if spec.cognitive_v2:
        corpus_cmd.append("--cognitive-v2")
    if spec.v3_flat:
        corpus_cmd.append("--v3-flat")
        corpus_cmd.append("--write-loss-mask" if spec.effective_corpus_loss_mask else "--no-loss-mask")
        corpus_cmd.extend(["--max-chunk-bytes", str(eff_max_chunk)])
    if spec.sota_scale_mix:
        corpus_cmd.append("--sota-scale-mix")
    elif spec.flagship_500m_mix:
        corpus_cmd.append("--flagship-500m-mix")
    if spec.domains:
        corpus_cmd.extend(["--domains", spec.domains])
    if offline_synthetic:
        corpus_cmd.append("--offline")

    def _cap_cmd(script_name: str, target_mb: float, sub_seed: int, *, extra_flags: tuple[str, ...] = ()) -> list[str]:
        cmd = [
            python_bin,
            str(_REPO_ROOT / "data" / script_name),
            "--out-dir",
            str(cap_dir),
            "--target-mb",
            str(target_mb),
            "--seed",
            str(sub_seed),
        ]
        if spec.smoke_quota:
            cmd.append("--smoke-quota")
        if offline_synthetic:
            cmd.append("--offline")
        cmd.extend(extra_flags)
        return cmd

    sft_cmd = [
        python_bin,
        str(_REPO_ROOT / "data" / "build_sft_stage5.py"),
        "--out-dir",
        str(sft_dir),
        "--train-mb",
        str(spec.sft_train_mb),
        "--val-mb",
        str(spec.sft_val_mb),
        "--seed",
        str(seed + 5),
    ]
    if spec.smoke_quota:
        sft_cmd.append("--smoke-quota")
    if spec.cognitive_v2:
        sft_cmd.append("--cognitive-v2")
    if spec.en_chat_sft:
        sft_cmd.append("--en-chat")
    if spec.domains:
        sft_cmd.extend(["--domains", spec.domains])
    if offline_synthetic:
        sft_cmd.append("--offline")

    reas_flags = ("--cognitive-v2",) if spec.cognitive_v2 else ()
    jobs: dict[str, list[str]] = {
        "corpus_5domain": corpus_cmd,
        "cap_reasoning": _cap_cmd("build_cap_reasoning.py", spec.cap_reasoning_mb, seed + 11, extra_flags=reas_flags),
        "cap_instruct": _cap_cmd("build_cap_instruct.py", spec.cap_instruct_mb, seed + 14),
        "cap_writing": _cap_cmd("build_cap_writing.py", spec.cap_writing_mb, seed + 12),
        "cap_toolcall": _cap_cmd("build_cap_toolcall.py", spec.cap_toolcall_mb, seed + 13),
    }
    if spec.cap_code_mb > 0.0:
        jobs["cap_code"] = _cap_cmd("build_cap_code_v2.py", spec.cap_code_mb, seed + 15)
    if spec.cap_brain_stress_mb > 0.0:
        bs_cmd = [
            python_bin,
            str(_REPO_ROOT / "data" / "build_cap_brain_stress.py"),
            "--out-dir",
            str(cap_dir),
            "--train-mb",
            str(spec.cap_brain_stress_mb),
            "--seed",
            str(seed + 16),
        ]
        if spec.smoke_quota:
            bs_cmd.append("--smoke-quota")
        if offline_synthetic:
            bs_cmd.append("--offline")
        jobs["cap_brain_stress"] = bs_cmd
    if spec.cap_agent_long_mb > 0.0:
        al_cmd = [
            python_bin,
            str(_REPO_ROOT / "data" / "build_cap_agent_long.py"),
            "--out-dir",
            str(cap_dir),
            "--train-mb",
            str(spec.cap_agent_long_mb),
            "--seed",
            str(seed + 17),
        ]
        if spec.smoke_quota:
            al_cmd.append("--smoke-quota")
        if offline_synthetic:
            al_cmd.append("--offline")
        jobs["cap_agent_long"] = al_cmd
    jobs["stage5_sft"] = sft_cmd
    return jobs


def _restore_from_archive(archive_src: str, nvme_root: Path) -> None:
    """Download (if URL) and extract `.tar.zst` / `.tar.gz` directly onto local NVMe."""
    nvme_root.mkdir(parents=True, exist_ok=True)
    local_archive = Path(archive_src)
    cleanup_after = False

    if archive_src.startswith(("http://", "https://")):
        local_archive = nvme_root / ("_download_" + archive_src.rsplit("/", 1)[-1].split("?")[0])
        cleanup_after = True
        print(f"[prepare_vast] Downloading archive {archive_src} -> {local_archive} ...", flush=True)
        if shutil.which("aria2c"):
            subprocess.run(
                [
                    "aria2c",
                    "-x",
                    "16",
                    "-s",
                    "16",
                    "-k",
                    "4M",
                    "--dir",
                    str(local_archive.parent),
                    "--out",
                    local_archive.name,
                    archive_src,
                ],
                check=True,
            )
        else:
            subprocess.run(["curl", "-fL", "--retry", "3", "-o", str(local_archive), archive_src], check=True)

    if not local_archive.is_file():
        raise FileNotFoundError(f"Archive not found: {local_archive}")

    print(f"[prepare_vast] Extracting {local_archive} into {nvme_root} ...", flush=True)
    if local_archive.name.endswith(".zst"):
        # Portable pipe works identically on both Linux GNU tar and macOS BSD tar
        p_zstd = subprocess.Popen(["zstd", "-dc", "-T0", str(local_archive)], stdout=subprocess.PIPE)
        p_tar = subprocess.Popen(["tar", "-xf", "-", "-C", str(nvme_root)], stdin=p_zstd.stdout)
        assert p_zstd.stdout is not None
        p_zstd.stdout.close()
        rc_tar = p_tar.wait()
        rc_zstd = p_zstd.wait()
        if rc_zstd != 0 or rc_tar != 0:
            raise RuntimeError(f"zstd/tar extract failed (zstd={rc_zstd}, tar={rc_tar}) for {local_archive}")
    else:
        subprocess.run(["tar", "-xzf", str(local_archive), "-C", str(nvme_root)], check=True)

    if cleanup_after:
        local_archive.unlink(missing_ok=True)


def _pack_archive(nvme_root: Path, out_archive: Path) -> None:
    """Compress `data/`, `cap_data/`, and `sft_data/` into a fast `.tar.zst` snapshot."""
    out_archive.parent.mkdir(parents=True, exist_ok=True)
    print(f"[prepare_vast] Packing shards into {out_archive} ...", flush=True)
    if out_archive.name.endswith(".zst") and shutil.which("zstd"):
        # Portable pipe works identically on both Linux GNU tar and macOS BSD tar
        p_tar = subprocess.Popen(
            ["tar", "-cf", "-", "-C", str(nvme_root), "data", "cap_data", "sft_data"],
            stdout=subprocess.PIPE,
        )
        p_zstd = subprocess.Popen(
            ["zstd", "-T0", "-3", "-f", "-o", str(out_archive)],
            stdin=p_tar.stdout,
        )
        assert p_tar.stdout is not None
        p_tar.stdout.close()
        rc_zstd = p_zstd.wait()
        rc_tar = p_tar.wait()
        if rc_tar != 0 or rc_zstd != 0:
            raise RuntimeError(f"tar/zstd pack failed (tar={rc_tar}, zstd={rc_zstd}) for {out_archive}")
    else:
        subprocess.run(
            ["tar", "-czf", str(out_archive), "-C", str(nvme_root), "data", "cap_data", "sft_data"],
            check=True,
        )
    sz_mb = out_archive.stat().st_size / (1024 * 1024)
    print(f"[prepare_vast] Archive ready: {out_archive} ({sz_mb:.1f} MB)", flush=True)


def compute_effective_min_free_gb(
    spec_min_free_gb: float,
    *,
    from_archive: Optional[str] = None,
    pack_archive: Optional[str | Path] = None,
) -> float:
    """Compute required free NVMe GB accounting for archive restore vs local tar.zst packing.

    - Local/Drive `--from-archive` restore without packing needs no HF cache or builder spools,
      so `0.78x` (e.g. `150 -> 117 GB` for 107 GiB unpacked 500M) avoids false failures on 235 GB Colab NVMe.
    - Packing `.tar.zst` onto the same local NVMe needs `+0.25x` extra headroom for the archive.
    """
    pack_off_nvme = bool(pack_archive) and str(pack_archive).startswith(("/content/drive", "/mnt/gdrive"))
    restore_local = bool(from_archive) and not str(from_archive).startswith(("http://", "https://"))
    local_pack = bool(pack_archive) and not pack_off_nvme
    if restore_local and not pack_archive:
        return round(float(spec_min_free_gb) * 0.78, 1)
    if local_pack and not restore_local:
        return round(float(spec_min_free_gb) * 1.25, 1)
    return float(spec_min_free_gb)


def prepare_vast_corpus(
    *,
    profile: str = "v2_stem_10g",
    nvme_root: Optional[str | Path] = None,
    from_archive: Optional[str] = None,
    pack_archive: Optional[str | Path] = None,
    force: bool = False,
    dry_run: bool = False,
    max_parallel_jobs: int = 6,
    seed: int = 2026,
    offline_synthetic: bool = False,
    grid_bytes: Optional[int] = None,
) -> dict[str, Any]:
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile {profile!r}; choose from {sorted(PROFILES)}")
    spec = PROFILES[profile]
    root = Path(nvme_root) if nvme_root is not None else detect_default_nvme_root()

    resolved_str = str(root.resolve()) if root.exists() else str(root)
    if resolved_str.startswith(("/content/drive", "/mnt/gdrive")):
        raise ValueError(f"Refusing to place Vast.ai NVMe shards on FUSE mount: {resolved_str}")

    eff_grid_bytes = int(grid_bytes) if grid_bytes is not None else int(spec.grid_bytes)
    eff_max_chunk = (
        recommended_max_chunk_bytes(grid_bytes)
        if grid_bytes is not None
        else spec.effective_max_chunk_bytes
    )
    plan = build_job_plan(
        root,
        spec,
        seed=seed,
        offline_synthetic=offline_synthetic,
        grid_bytes_override=grid_bytes,
    )
    env_overrides = {
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "HF_XET_HIGH_PERFORMANCE": "1",
        "HF_HOME": str(root / "hf_cache"),
        "TOKENIZERS_PARALLELISM": "false",
    }

    has_cap_code = spec.cap_code_mb > 0.0
    has_cap_brain_stress = spec.cap_brain_stress_mb > 0.0
    has_cap_agent_long = spec.cap_agent_long_mb > 0.0
    corpus_mask = spec.effective_corpus_loss_mask
    existing_status = (
        verify_all_shards(
            root,
            include_cap_code=has_cap_code,
            include_cap_brain_stress=has_cap_brain_stress,
            include_cap_agent_long=has_cap_agent_long,
            corpus_has_loss_mask=corpus_mask,
        )
        if root.exists()
        else {}
    )

    if dry_run:
        free_gb = None
        probe_dir = root if root.exists() else root.parent
        if probe_dir.exists():
            free_gb = round(shutil.disk_usage(probe_dir).free / (1024**3), 2)
        summary = {
            "dry_run": True,
            "profile": spec.name,
            "description": spec.description,
            "v3_flat": spec.v3_flat,
            "sota_scale_mix": spec.sota_scale_mix,
            "grid_bytes": eff_grid_bytes,
            "max_chunk_bytes": eff_max_chunk,
            "v3_sources": sorted(V3_FLAT_SOURCE_DESCRIPTORS.keys()) if spec.v3_flat else [],
            "nvme_root": str(root),
            "data_dir": str(root / "data"),
            "cap_data_dir": str(root / "cap_data"),
            "sft_data_dir": str(root / "sft_data"),
            "free_disk_gb": free_gb,
            "required_free_gb": spec.min_free_gb,
            "env": env_overrides,
            "existing_shards": existing_status,
            "commands": plan,
        }
        return summary

    for sub in ("data", "cap_data", "sft_data", "hf_cache", "build_logs"):
        (root / sub).mkdir(parents=True, exist_ok=True)

    free_gb = shutil.disk_usage(root).free / (1024**3)
    eff_min_free_gb = compute_effective_min_free_gb(
        spec.min_free_gb, from_archive=from_archive, pack_archive=pack_archive
    )
    if free_gb < eff_min_free_gb:
        raise RuntimeError(
            f"Insufficient free NVMe space in {root}: {free_gb:.1f} GB available, "
            f"profile '{spec.name}' requires >= {eff_min_free_gb:.1f} GB."
        )

    t0 = time.perf_counter()
    if from_archive:
        _restore_from_archive(from_archive, root)

    status = verify_all_shards(
        root,
        include_cap_code=has_cap_code,
        include_cap_brain_stress=has_cap_brain_stress,
        include_cap_agent_long=has_cap_agent_long,
        corpus_has_loss_mask=corpus_mask,
    )
    pending_jobs: list[tuple[str, list[str]]] = []
    for job_name, cmd in plan.items():
        if not force and status.get(job_name, {}).get("valid", False):
            print(
                f"[prepare_vast] [SKIP] {job_name} already valid ({status[job_name]['total_mb']:.2f} MB)",
                flush=True,
            )
        else:
            pending_jobs.append((job_name, cmd))

    if pending_jobs:
        print(
            f"[prepare_vast] Launching {len(pending_jobs)} builder(s) (max_parallel={max_parallel_jobs}) "
            f"for profile='{spec.name}' into {root} ...",
            flush=True,
        )
        child_env = os.environ.copy()
        child_env.update(env_overrides)
        existing_py = child_env.get("PYTHONPATH", "")
        py_parts = [str(_REPO_ROOT), str(_TRAIN_PY)] + ([existing_py] if existing_py else [])
        child_env["PYTHONPATH"] = os.pathsep.join(py_parts)

        active: list[tuple[str, subprocess.Popen[bytes], Any, Path, float]] = []
        queue = list(pending_jobs)
        failed: list[tuple[str, int, Path]] = []
        last_heartbeat = time.perf_counter()

        while queue or active:
            while queue and len(active) < max(1, int(max_parallel_jobs)):
                j_name, j_cmd = queue.pop(0)
                log_path = root / "build_logs" / f"{j_name}.log"
                log_f = log_path.open("wb")
                print(f"  -> [START] {j_name} (log: {log_path})", flush=True)
                proc = subprocess.Popen(
                    j_cmd,
                    cwd=str(_REPO_ROOT),
                    env=child_env,
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                )
                active.append((j_name, proc, log_f, log_path, time.perf_counter()))

            time.sleep(0.5)
            still_running = []
            for j_name, proc, log_f, log_path, j_t0 in active:
                rc = proc.poll()
                if rc is None:
                    still_running.append((j_name, proc, log_f, log_path, j_t0))
                else:
                    log_f.close()
                    dt = time.perf_counter() - j_t0
                    if rc == 0:
                        print(f"  <- [DONE]  {j_name} finished in {dt:.1f}s", flush=True)
                    else:
                        print(f"  <- [FAIL]  {j_name} exited with code {rc} after {dt:.1f}s!", flush=True)
                        failed.append((j_name, rc, log_path))
            active = still_running

            now = time.perf_counter()
            if active and (now - last_heartbeat) >= 15.0:
                names = ", ".join(f"{n}({now - jt:.0f}s)" for n, _, _, _, jt in active)
                print(f"  .. [PROGRESS] running: {names}", flush=True)
                last_heartbeat = now

        if failed:
            msg_lines = ["One or more dataset builders failed:"]
            for j_name, rc, log_path in failed:
                tail = ""
                if log_path.is_file():
                    tail_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
                    tail = "\n    ".join(tail_lines)
                msg_lines.append(f"  * {j_name} (exit={rc}, log={log_path}):\n    {tail}")
            raise RuntimeError("\n".join(msg_lines))

    final_status = verify_all_shards(
        root,
        include_cap_code=has_cap_code,
        include_cap_brain_stress=has_cap_brain_stress,
        include_cap_agent_long=has_cap_agent_long,
        corpus_has_loss_mask=corpus_mask,
    )
    invalid = [k for k, v in final_status.items() if not v["valid"]]
    if invalid:
        raise RuntimeError(f"Shard integrity verification failed for {invalid}: {json.dumps(final_status, indent=2)}")

    # Clean temporary HuggingFace streaming datasets/xet cache without deleting auth token files
    for cache_sub in ("datasets", "xet", "downloads"):
        shutil.rmtree(root / "hf_cache" / cache_sub, ignore_errors=True)

    if pack_archive:
        _pack_archive(root, Path(pack_archive))

    total_mb = round(sum(v["total_mb"] for v in final_status.values()), 2)
    elapsed = round(time.perf_counter() - t0, 2)
    result = {
        "dry_run": False,
        "profile": spec.name,
        "nvme_root": str(root),
        "data_dir": str(root / "data"),
        "cap_data_dir": str(root / "cap_data"),
        "sft_data_dir": str(root / "sft_data"),
        "total_verified_mb": total_mb,
        "elapsed_sec": elapsed,
        "shards": final_status,
    }
    (root / "vast_corpus_manifest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"[prepare_vast] ALL SHARDS VERIFIED: {total_mb:.2f} MB ready in {elapsed:.1f}s at {root}",
        flush=True,
    )
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Parallel NVMe corpus & capability shard orchestrator for Vast.ai")
    ap.add_argument(
        "--profile",
        type=str,
        default="v2_stem_10g",
        choices=sorted(PROFILES.keys()),
        help="Dataset scale profile (default: v2_stem_10g for 4x A100 80GB).",
    )
    ap.add_argument(
        "--nvme-root",
        type=str,
        default=None,
        help="Local NVMe root directory (auto-detects /workspace/nvme_cache if available).",
    )
    ap.add_argument(
        "--from-archive",
        type=str,
        default=None,
        help="Optional prebuilt .tar.zst / .tar.gz URL or local path for <30s cold start.",
    )
    ap.add_argument(
        "--pack-archive",
        type=str,
        default=None,
        help="Optional output .tar.zst path to snapshot all built shards.",
    )
    ap.add_argument("--max-parallel-jobs", type=int, default=6)
    ap.add_argument(
        "--grid-bytes",
        type=int,
        default=None,
        help="Optional model grid_bytes override (e.g. 8192/16384/32768) to auto-scale pretrain --max-chunk-bytes.",
    )
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--force", action="store_true", help="Rebuild even if valid shards already exist.")
    ap.add_argument("--offline-synthetic", action="store_true", help="Pass --offline to capability/SFT builders.")
    ap.add_argument("--hf-token", type=str, default=None, help="Optional HF Hub token (overrides HF_TOKEN/local.env/Colab Secrets).")
    ap.add_argument("--dry-run", action="store_true", help="Print execution plan JSON without downloading data.")
    args = ap.parse_args()
    if not args.dry_run and not args.offline_synthetic:
        from data.hf_auth import configure_hf_auth

        configure_hf_auth(args.hf_token)

    res = prepare_vast_corpus(
        profile=args.profile,
        nvme_root=args.nvme_root,
        from_archive=args.from_archive,
        pack_archive=args.pack_archive,
        force=args.force,
        dry_run=args.dry_run,
        max_parallel_jobs=args.max_parallel_jobs,
        seed=args.seed,
        offline_synthetic=args.offline_synthetic,
        grid_bytes=args.grid_bytes,
    )
    if args.dry_run:
        print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
