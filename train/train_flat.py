"""Production 5-Stage Developmental Trainer for DCPA-Flat v3.3 (`DCPAModelFlat`).

Features:
  - Reads `configs/v3/dcpa_flat_*.yaml` (48M / 206M / 650M / micro smoke).
  - Drives `StaticGridByteDataset` (zero mid-doc truncation, fixed-point x10 `.loss_mask.bin`)
    with automatic capability shard (`cap_*`) and Stage 5 SFT mixing.
  - 5-stage developmental progression (Stage 1 Sensory `[64, 2048, S=512]` -> Stages 2-3 Cortex
    `[32, 4096, S=640]` -> Stage 4 Hippocampus `HIPR <-> G2` -> Stage 5 Polish + Frozen DG Whitening).
  - Colab/Cloud anti-disconnect A/B Ping-Pong Google Drive sync (`ABDriveSyncManager`) with
    strict health gating (never overwrites healthy Drive slots with NaN/diverged gradients).
  - Weights & Biases (`WandbTracker`) run-ID continuity across Colab reconnects.
  - Strictly adheres to Iron Law #1 (`utils/device.py` abstraction, zero bare `torch.cuda.*`).
  - Automatic Rust-ready `model.safetensors` + `config.json` + `golden.safetensors` export on finish.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np
import torch
import torch.distributed as dist
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAIN_PY = _REPO_ROOT / "dcpa-train-py"
for _p in (str(_REPO_ROOT), str(_TRAIN_PY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data.ragged_dataloader import IDX_DTYPE, StaticGridByteDataset, build_static_grid_dataloader
from dcpa.compile_utils import get_clean_state_dict
from dcpa.export import export_flat_v3_and_golden
from dcpa.interfaces import DCPAFlatConfig, StaticGridBatch
from dcpa.model_flat import DCPAModelFlat, FlatStageMode
from gates.run_flat_killgate_5k import _make_synthetic_grid_batch
from train.colab_drive_sync import (
    ABDriveSyncManager,
    CheckpointTrigger,
    RunLogTee,
    sync_file_to_drive,
)
from utils.device import (
    AsyncBatchPrefetcher,
    amp_autocast,
    capture_rng_state,
    configure_cuda_tf32,
    detect_hardware_profile,
    get_device,
    is_bf16_enabled,
    resolve_amp_dtype,
    restore_rng_state,
    seed_everything,
    synchronize,
)
from utils.distributed import (
    DistContext,
    all_reduce_gradients_coalesced,
    all_reduce_metrics_dict,
    broadcast_model_state,
    cleanup_distributed_context,
    dist_barrier,
    init_distributed_context,
    maybe_relaunch_distributed,
    sync_bool_any,
    sync_tensor_avg_,
)
from utils.wandb_tracker import WandbTracker, resolve_wandb_settings


@dataclass(frozen=True)
class StageWindow:
    name: str
    mode: FlatStageMode
    start_step: int
    end_step: int
    grid_lanes: int
    grid_bytes: int
    grid_segs: int
    hip_enabled: bool
    cap_mix_prob: float


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def build_flat_config_from_yaml(raw: dict[str, Any], preset_override: Optional[str] = None) -> DCPAFlatConfig:
    preset_name = (preset_override or str(raw.get("preset", "flat_48m"))).strip()
    if preset_name == "flat_micro":
        base = DCPAFlatConfig.flat_micro()
    elif preset_name == "flat_micro_v4":
        base = DCPAFlatConfig.flat_micro_v4()
    elif preset_name == "flat_48m":
        base = DCPAFlatConfig.flat_48m()
    elif preset_name == "flat_48m_v4":
        base = DCPAFlatConfig.flat_48m_v4()
    elif preset_name == "flat_206m":
        base = DCPAFlatConfig.flat_206m()
    elif preset_name in ("flat_300m", "flat_300m_16l"):
        base = DCPAFlatConfig.flat_300m()
    elif preset_name in ("flat_650m", "flat_650m_20l"):
        base = DCPAFlatConfig.flat_650m()
    else:
        raise ValueError(f"Unknown DCPA-Flat preset: {preset_name!r}")

    if preset_override is None and isinstance(raw.get("model"), dict):
        d = base.to_dict()
        for k, v in raw["model"].items():
            if k in d:
                d[k] = tuple(int(x) for x in v) if k == "local_window_layers" else v
        if isinstance(d.get("local_window_layers"), list):
            d["local_window_layers"] = tuple(int(x) for x in d["local_window_layers"])
        return DCPAFlatConfig(**d)
    return base


def build_stage_schedule(
    raw: dict[str, Any],
    total_steps: int,
    cfg: DCPAFlatConfig,
    *,
    t4_fast_grid: bool = False,
) -> list[StageWindow]:
    t_cfg = raw.get("training", {})
    stages_cfg = t_cfg.get("stages", {})
    if not stages_cfg:
        return [
            StageWindow(
                name="stage1_cortex",
                mode="cortex",
                start_step=0,
                end_step=total_steps,
                grid_lanes=cfg.grid_lanes,
                grid_bytes=cfg.grid_bytes,
                grid_segs=cfg.grid_segs,
                hip_enabled=False,
                cap_mix_prob=0.0,
            )
        ]

    ordered = list(stages_cfg.items())
    frac_sum = sum(float(v.get("fraction", 0.0)) for _, v in ordered) or 1.0
    windows: list[StageWindow] = []
    cur = 0
    for idx, (name, sc) in enumerate(ordered):
        frac = float(sc.get("fraction", 0.0)) / frac_sum
        end = total_steps if idx == len(ordered) - 1 else min(total_steps, cur + max(1, int(round(total_steps * frac))))
        if end <= cur:
            end = min(total_steps, cur + 1)
        g = sc.get("grid", {})
        mode_raw = str(sc.get("mode", "cortex"))
        mode: FlatStageMode = mode_raw if mode_raw in ("sensory", "cortex", "hippocampus", "full") else "cortex"  # type: ignore[assignment]
        p_val = int(g.get("P", cfg.grid_lanes))
        t_val = int(g.get("T", cfg.grid_bytes))
        s_val = int(g.get("S", cfg.grid_segs))
        if t4_fast_grid:
            # Opt-in 16GB Turing T4 grid: keeps 32KB/microbatch safe in FP32 and cuts CarrierGraph serial depth
            # (S=256 in Stages 1-3 for ~1.5x faster steps, S=384 / 2KB long-context in Stages 4-5).
            if mode in ("sensory", "cortex"):
                p_val, t_val, s_val = 32, 1024, 256
            else:
                p_val, t_val, s_val = 16, 2048, 384
        windows.append(
            StageWindow(
                name=str(name),
                mode=mode,
                start_step=cur,
                end_step=end,
                grid_lanes=p_val,
                grid_bytes=t_val,
                grid_segs=s_val,
                hip_enabled=bool(sc.get("hip_enabled", mode in ("hippocampus", "full"))),
                cap_mix_prob=float(sc.get("cap_mix_prob", 0.0)),
            )
        )
        cur = end
    return windows


def resolve_stage_for_step(schedule: list[StageWindow], step: int) -> StageWindow:
    for w in schedule:
        if w.start_step <= step < w.end_step:
            return w
    return schedule[-1]


def cosine_lr_multiplier(step: int, warmup_steps: int, total_steps: int, min_ratio: float = 0.1) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    denom = max(total_steps - warmup_steps, 1)
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    return float(min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog)))


def wsd_lr_multiplier(
    step: int,
    warmup_steps: int,
    total_steps: int,
    min_ratio: float = 0.05,
    decay_fraction: float = 0.15,
) -> float:
    """Warmup-Stable-Decay (WSD) schedule: linear warmup -> constant peak -> cosine/sqrt gold decay."""
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    decay_steps = max(1, int(round(float(total_steps) * max(0.01, min(0.50, float(decay_fraction))))))
    decay_start = max(warmup_steps, total_steps - decay_steps)
    if step < decay_start:
        return 1.0
    prog = min(1.0, max(0.0, float(step - decay_start) / float(max(total_steps - decay_start, 1))))
    return float(min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog)))


def _resolve_wall_limit_hours(kaggle: bool, max_wall_hours: Optional[float]) -> float:
    """Resolve optional wall-clock stop limit (disabled unless --kaggle or --max-wall-hours is given)."""
    if max_wall_hours is not None:
        return max(0.0, float(max_wall_hours))
    return 10.5 if kaggle else 0.0


class _BatchStreamPool:
    """Manages StaticGridByteDataset iterators for base corpus, capability shards, and Stage 5 SFT."""

    def __init__(
        self,
        *,
        data_dir: Optional[Path],
        cap_data_dir: Optional[Path],
        sft_data_dir: Optional[Path],
        cfg: DCPAFlatConfig,
        domain_weights: Optional[dict[int, float]],
        seed: int,
        smoke: bool,
        resume_salt: int = 0,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        self.data_dir = data_dir
        self.cap_data_dir = cap_data_dir
        self.sft_data_dir = sft_data_dir
        self.cfg = cfg
        self.domain_weights = domain_weights
        self.seed = int(seed)
        self.resume_salt = int(resume_salt)
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.smoke = bool(smoke)
        self._rng = random.Random(self.seed + 1337 + self.resume_salt + self.rank * 7919)
        self._iter_cache: dict[tuple[str, int, int], Iterator[StaticGridBatch]] = {}
        self._active_grid: Optional[tuple[int, int]] = None

        self.cap_pairs: list[tuple[Path, Path, Optional[dict[int, float]]]] = []
        if cap_data_dir and cap_data_dir.is_dir():
            for name in (
                "cap_reasoning_train",
                "cap_writing_train",
                "cap_code_train",
                "cap_toolcall_train",
                "cap_instruct_train",
            ):
                bp = cap_data_dir / f"{name}.bin"
                ip = cap_data_dir / f"{name}.idx"
                if bp.is_file() and ip.is_file() and bp.stat().st_size > 0 and ip.stat().st_size >= 16:
                    has_ov, eff_dw = self._resolve_shard_domain_weights(ip)
                    if has_ov:
                        self.cap_pairs.append((bp, ip, eff_dw))

        self.sft_pair: Optional[tuple[Path, Path, Optional[dict[int, float]]]] = None
        if sft_data_dir and sft_data_dir.is_dir():
            bp = sft_data_dir / "sft_train.bin"
            ip = sft_data_dir / "sft_train.idx"
            if bp.is_file() and ip.is_file() and bp.stat().st_size > 0 and ip.stat().st_size >= 16:
                has_ov, eff_dw = self._resolve_shard_domain_weights(ip)
                if has_ov:
                    self.sft_pair = (bp, ip, eff_dw)

    def _resolve_shard_domain_weights(
        self,
        idx_p: Path,
    ) -> tuple[bool, Optional[dict[int, float]]]:
        """Return `(has_positive_overlap, effective_domain_weights)` for an `.idx` shard.

        Guarantees zero cross-language leakage (e.g. `zh=0, sql=0, js=0` in English-only runs)
        across `val`, `cap_*`, and `sft` shards while skipping pure zero-weight shards cleanly.
        """
        if self.domain_weights is None:
            return True, None
        idx_mm = np.memmap(idx_p, dtype=IDX_DTYPE, mode="r")
        if len(idx_mm) == 0:
            del idx_mm
            return False, None
        avail = {int(lid) for lid in np.unique(idx_mm["lang_id"]).tolist()}
        del idx_mm
        overlap = sum(max(0.0, float(self.domain_weights.get(lid, 0.0))) for lid in avail)
        if overlap <= 0.0:
            return False, None
        return True, self.domain_weights

    def _evict_grid_cache(self, keep_grid: Optional[tuple[int, int]] = None) -> None:
        """Shut down persistent DataLoader workers for stale `(P, T)` grids (prevents 32-worker / RAM leaks)."""
        for k in list(self._iter_cache.keys()):
            if keep_grid is not None and (k[1], k[2]) == keep_grid:
                continue
            it = self._iter_cache.pop(k, None)
            if it is not None:
                shutdown_fn = getattr(it, "_shutdown_workers", None)
                if callable(shutdown_fn):
                    try:
                        shutdown_fn()
                    except Exception:
                        pass

    def close(self) -> None:
        """Shut down all active DataLoader worker pools cleanly."""
        self._evict_grid_cache(keep_grid=None)

    def _make_iter(
        self,
        bin_p: Path,
        idx_p: Path,
        P: int,
        T: int,
        dw: Optional[dict[int, float]],
        salt: int,
        *,
        use_cuda_workers: bool = False,
        is_aux: bool = False,
    ) -> Iterator[StaticGridBatch]:
        # Low-frequency capability/SFT auxiliary streams (3%-7% mix) read local NVMe memmap in <0.3ms;
        # keep them in-process (`num_workers=0, pin_memory=False`) so peak workers stay <= 4 (not 32).
        spawn_workers = bool(use_cuda_workers and not self.smoke and not is_aux)
        per_rank_cpus = max(2, (os.cpu_count() or 2) // max(1, self.world_size))
        nw = min(4, per_rank_cpus) if spawn_workers else 0
        loader = build_static_grid_dataloader(
            bin_path=bin_p,
            idx_path=idx_p,
            grid_lanes=P,
            grid_bytes=T,
            doc_meta_cap_per_lane=self.cfg.doc_meta_cap_per_lane,
            domain_weights=dw,
            num_batches=None,
            num_workers=nw,
            pin_memory=spawn_workers,
            seed=self.seed + salt + self.resume_salt + self.rank * 104729,
        )
        return iter(loader)

    def next_batch_cpu(
        self,
        stage: StageWindow,
        step: int,
        *,
        use_cuda_workers: bool = False,
        eff_cap_mix: Optional[float] = None,
    ) -> StaticGridBatch:
        """Fetch next `StaticGridBatch` on host (pinned when CUDA workers active) for async H2D prefetch."""
        P, T = stage.grid_lanes, stage.grid_bytes
        if self._active_grid != (P, T):
            self._evict_grid_cache(keep_grid=(P, T))
            self._active_grid = (P, T)
        if self.smoke or self.data_dir is None or not (self.data_dir / "train.bin").is_file():
            sub_cfg = DCPAFlatConfig(**{**self.cfg.to_dict(), "grid_lanes": P, "grid_bytes": T, "grid_segs": stage.grid_segs})
            return _make_synthetic_grid_batch(sub_cfg, lang_id=(step % 6), seed=self.seed + step, device=torch.device("cpu"))

        cap_p = stage.cap_mix_prob if eff_cap_mix is None else float(eff_cap_mix)
        # Mix multi-turn SFT dialogues in both Stage 4 (`hippocampus` @ 0.25*cap_p for live episodic
        # recall/correction while DG whitening is trainable) and Stage 5 (`full` @ 0.55*cap_p).
        sft_share = 0.55 if stage.mode == "full" else (0.25 if stage.mode == "hippocampus" else 0.0)
        use_sft = sft_share > 0.0 and self.sft_pair is not None and self._rng.random() < (cap_p * sft_share)
        use_cap = (not use_sft) and bool(self.cap_pairs) and self._rng.random() < cap_p

        if use_sft and self.sft_pair is not None:
            key = ("sft", P, T)
            if key not in self._iter_cache:
                self._iter_cache[key] = self._make_iter(
                    self.sft_pair[0], self.sft_pair[1], P, T, self.sft_pair[2], 501, use_cuda_workers=use_cuda_workers, is_aux=True
                )
            return next(self._iter_cache[key])
        if use_cap:
            c_idx = self._rng.randrange(len(self.cap_pairs))
            bp, ip, cap_dw = self.cap_pairs[c_idx]
            key = (f"cap_{c_idx}", P, T)
            if key not in self._iter_cache:
                self._iter_cache[key] = self._make_iter(
                    bp, ip, P, T, cap_dw, 100 + c_idx, use_cuda_workers=use_cuda_workers, is_aux=True
                )
            return next(self._iter_cache[key])
        key = ("base", P, T)
        if key not in self._iter_cache:
            self._iter_cache[key] = self._make_iter(
                self.data_dir / "train.bin",
                self.data_dir / "train.idx",
                P,
                T,
                self.domain_weights,
                1,
                use_cuda_workers=use_cuda_workers,
                is_aux=False,
            )
        return next(self._iter_cache[key])

    def next_batch(self, stage: StageWindow, step: int, device: torch.device, eff_cap_mix: Optional[float] = None) -> StaticGridBatch:
        use_cuda_w = device.type == "cuda"
        batch_cpu = self.next_batch_cpu(stage, step, use_cuda_workers=use_cuda_w, eff_cap_mix=eff_cap_mix)
        return batch_cpu.to(device=device, non_blocking=use_cuda_w)

    def eval_batches(self, P: int, T: int, S: int, device: torch.device, n_batches: int = 4) -> list[StaticGridBatch]:
        if self.smoke or self.data_dir is None or not (self.data_dir / "val.bin").is_file():
            sub_cfg = DCPAFlatConfig(**{**self.cfg.to_dict(), "grid_lanes": P, "grid_bytes": T, "grid_segs": S})
            active_lids = (
                [lid for lid, w in sorted(self.domain_weights.items()) if w > 0.0]
                if self.domain_weights
                else list(range(6))
            ) or [0]
            return [
                _make_synthetic_grid_batch(sub_cfg, lang_id=active_lids[i % len(active_lids)], seed=9000 + i, device=device)
                for i in range(n_batches)
            ]
        val_idx = self.data_dir / "val.idx"
        has_ov, val_dw = self._resolve_shard_domain_weights(val_idx)
        ds = StaticGridByteDataset(
            bin_path=self.data_dir / "val.bin",
            idx_path=val_idx,
            grid_lanes=P,
            grid_bytes=T,
            doc_meta_cap_per_lane=self.cfg.doc_meta_cap_per_lane,
            domain_weights=val_dw if has_ov else None,
            num_batches=n_batches,
            seed=9999 + self.rank * 37,
        )
        return [b.to(device=device) for b in ds]


@torch.no_grad()
def evaluate_val_bpc(
    model: DCPAModelFlat,
    batches: list[StaticGridBatch],
    stage: StageWindow,
    use_bf16: bool,
    device: torch.device,
    *,
    amp_dtype: Optional[torch.dtype] = None,
) -> float:
    was_training = model.training
    old_segs = model.cfg.grid_segs
    model.cfg.grid_segs = stage.grid_segs
    model.eval()
    ce_num = 0.0
    ce_den = 0.0
    ln256 = math.log(256.0)
    eff_dtype = amp_dtype if amp_dtype is not None else (torch.bfloat16 if use_bf16 else None)
    try:
        for b in batches:
            with amp_autocast(device, dtype=eff_dtype or torch.bfloat16, enabled=(eff_dtype is not None)):
                out = model(b, stage=stage.mode, hip_enabled=stage.hip_enabled, return_logits=False)
            valid_byte = b.doc_id_byte >= 0
            valid_non_ovf = valid_byte & (~out.bridge.byte_overflow)
            valid_ovf = valid_byte & out.bridge.byte_overflow
            lw = b.loss_weight.float()
            w_non_ovf = lw * valid_non_ovf.float()
            w_ovf = lw * valid_ovf.float()
            ce_num += (
                float((out.pmd.per_byte_ce.float() * w_non_ovf).sum().item())
                + float(w_ovf.sum().item()) * ln256
            )
            ce_den += float((w_non_ovf + w_ovf).sum().item())
    finally:
        model.cfg.grid_segs = old_segs
        model.train(was_training)
    return (ce_num / max(ce_den, 1.0)) / math.log(2.0)


def main() -> None:
    ap = argparse.ArgumentParser(description="DCPA-Flat v3.3 Production 5-Stage Trainer")
    ap.add_argument("--config", default="configs/v3/dcpa_flat_206m_v3.yaml")
    ap.add_argument("--preset", default=None, help="Optional override: flat_micro | flat_48m | flat_206m | flat_300m | flat_650m")
    ap.add_argument("--data-dir", default=None, help="Local NVMe dir containing train.bin/train.idx/val.bin/val.idx")
    ap.add_argument("--cap-data-dir", default=None, help="Optional NVMe dir containing cap_* shards")
    ap.add_argument("--sft-data-dir", default=None, help="Optional NVMe dir containing sft_train.bin/idx")
    ap.add_argument("--local-cache-dir", default="artifacts/flat_run")
    ap.add_argument("--drive-sync-dir", default=None, help="Google Drive A/B Ping-Pong checkpoint dir")
    ap.add_argument("--drive-logs-dir", default=None, help="Google Drive persistent logs dir")
    ap.add_argument("--export-dir", default=None, help="Local Rust export dir on finish")
    ap.add_argument("--drive-export-dir", default=None, help="Optional Drive mirror for Rust export")
    ap.add_argument("--resume", default="auto", help="auto | none | /path/to/ckpt.pt")
    ap.add_argument("--total-steps", type=int, default=None)
    ap.add_argument("--grad-accum-steps", type=int, default=None)
    ap.add_argument("--grad-checkpoint", choices=("auto", "on", "off"), default=None)
    ap.add_argument(
        "--amp",
        choices=("auto", "bf16", "fp16", "fp32"),
        default=None,
        help="Mixed precision mode: auto (BF16 on SM>=8.0, stable FP32 on T4), bf16, fp16 (+GradScaler), or fp32",
    )
    ap.add_argument(
        "--t4-fast-grid",
        action="store_true",
        help="Opt-in 16GB T4 grid: [32, 1024, S=256] in Stages 1-3 (~1.5x faster CarrierGraph) and [16, 2048, S=384] in Stages 4-5",
    )
    ap.add_argument("--compile-chunks", action="store_true", default=None)
    ap.add_argument("--no-compile-chunks", dest="compile_chunks", action="store_false")
    ap.add_argument(
        "--compile-scope",
        choices=("all", "carrier"),
        default=None,
        help="all: compile all submodules; carrier: skip 4 giant multi-layer cortical compiles (fast on 2-4 vCPU hosts)",
    )
    ap.add_argument(
        "--compile-mode",
        choices=("default", "reduce-overhead"),
        default=None,
        help="torch.compile mode: default (Inductor fusion) or reduce-overhead (adds CUDAGraph capture on static grids)",
    )
    ap.add_argument(
        "--watchdog-sync-every",
        type=int,
        default=None,
        help="Steady-state BF16 watchdog D2H health sync interval (default=1 checks every step; >1 removes per-step GPU stall)",
    )
    ap.add_argument("--c-scan", type=int, default=None, help="Override CarrierGraph chunk unroll size (e.g. 4 or 8)")
    ap.add_argument("--use-local-window-layers", choices=("true", "false"), default=None)
    ap.add_argument("--carrier-grad-guard", choices=("none", "router_sg", "soft_clip"), default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--gpus", default="auto", help="auto | all | 1 | N GPUs for single-node multi-GPU training")
    ap.add_argument("--gpu-ids", default=None, help="Comma-separated CUDA device indices (e.g. '0,1')")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr-scale", type=float, default=None, help="Explicit multiplier applied to all base LRs")
    ap.add_argument("--no-auto-lr-scale", action="store_true", help="Disable sqrt(world_size) LR scaling under multi-GPU")
    ap.add_argument(
        "--kaggle",
        action="store_true",
        help="Opt-in Kaggle runtime preset (enables 10.5h graceful save-and-exit guard unless --max-wall-hours is set)",
    )
    ap.add_argument(
        "--max-wall-hours",
        type=float,
        default=None,
        help="Opt-in wall-clock limit in hours for graceful checkpoint+exit (0 disables; defaults to 10.5 with --kaggle)",
    )
    ap.add_argument("--smoke", action="store_true", help="Fast 4-step end-to-end smoke + checkpoint + export check")
    ap.add_argument("--wandb", action="store_true", default=None)
    ap.add_argument("--no-wandb", dest="wandb", action="store_false")
    ap.add_argument("--wandb-project", default=None)
    ap.add_argument("--wandb-run-name", default=None)
    args = ap.parse_args()

    run_t0 = time.monotonic()
    if not args.smoke:
        relaunch_rc = maybe_relaunch_distributed(
            __file__,
            sys.argv[1:],
            gpus=args.gpus,
            gpu_ids=args.gpu_ids,
            device=args.device,
        )
        if relaunch_rc is not None:
            sys.exit(relaunch_rc)

    dist_ctx, dist_init_here = (
        (DistContext(), False) if args.smoke else init_distributed_context(preferred_device=args.device)
    )
    try:
        _train_main(args, dist_ctx=dist_ctx, run_t0=run_t0)
    finally:
        cleanup_distributed_context(dist_init_here)


def _train_main(args: argparse.Namespace, *, dist_ctx: DistContext, run_t0: float) -> None:
    raw_yaml = load_yaml_config(args.config)
    if args.smoke:
        if args.preset in ("flat_micro", "flat_micro_v4"):
            preset = args.preset
        else:
            is_v4_yaml = str(raw_yaml.get("model", {}).get("hippocampus_mode", "")).strip() == "v4_dual_parallel" or (
                str(raw_yaml.get("preset", "")).strip().endswith("_v4")
            )
            preset = "flat_micro_v4" if is_v4_yaml else "flat_micro"
    else:
        preset = args.preset
    cfg = build_flat_config_from_yaml(raw_yaml, preset_override=preset)
    if args.use_local_window_layers is not None:
        cfg.use_local_window_layers = args.use_local_window_layers == "true"
    if args.carrier_grad_guard is not None:
        cfg.carrier_grad_guard = args.carrier_grad_guard  # type: ignore[assignment]
    if args.c_scan is not None:
        cfg.c_scan = max(1, int(args.c_scan))

    lr_mult_user = float(args.lr_scale) if args.lr_scale is not None else 1.0
    if lr_mult_user <= 0.0:
        raise ValueError(f"--lr-scale must be > 0, got {lr_mult_user}")
    lr_mult_dist = (
        min(2.0, math.sqrt(float(dist_ctx.world_size)))
        if (dist_ctx.is_distributed and not args.no_auto_lr_scale and args.lr_scale is None)
        else 1.0
    )
    eff_lr_scale = lr_mult_user * lr_mult_dist
    if eff_lr_scale != 1.0:
        cfg.lr_micro *= eff_lr_scale
        cfg.lr_concept *= eff_lr_scale
        cfg.lr_scalar_gate *= eff_lr_scale

    if args.smoke:
        device = torch.device("cpu")
        hw = detect_hardware_profile("cpu")
    elif dist_ctx.is_distributed and dist_ctx.backend == "nccl":
        device = torch.device("cuda", dist_ctx.local_rank)
        hw = detect_hardware_profile(f"cuda:{dist_ctx.local_rank}")
    else:
        device = get_device(preferred=args.device)
        hw = detect_hardware_profile(args.device)

    t_cfg = raw_yaml.get("training", {})
    hw_cfg = raw_yaml.get("hardware", {})
    configure_cuda_tf32(device, allow=bool(hw_cfg.get("allow_tf32", True)))
    amp_mode_req = args.amp if args.amp is not None else str(hw_cfg.get("amp", "auto")).strip().lower()
    amp_dtype = (
        None
        if args.smoke
        else resolve_amp_dtype(
            device,
            bf16=bool(hw_cfg.get("bf16", True)),
            fp16_fallback=bool(hw_cfg.get("fp16_fallback", False)),
            amp_mode=amp_mode_req,
        )
    )
    use_amp = amp_dtype is not None
    use_bf16 = amp_dtype == torch.bfloat16
    use_fp16 = amp_dtype == torch.float16
    amp_label = "bf16" if use_bf16 else ("fp16" if use_fp16 else "fp32")
    seed_everything(args.seed, device=device)

    max_wall_hours = 0.0 if args.smoke else _resolve_wall_limit_hours(bool(args.kaggle), args.max_wall_hours)
    max_wall_sec = max_wall_hours * 3600.0 if max_wall_hours > 0.0 else 0.0
    total_steps = 4 if args.smoke else int(args.total_steps or t_cfg.get("total_steps", 100_000))
    warmup_steps = 1 if args.smoke else int(t_cfg.get("warmup_steps", 2000))
    min_lr_ratio = float(t_cfg.get("min_lr_ratio", 0.10))
    lr_schedule_mode = str(t_cfg.get("lr_schedule", "cosine")).strip().lower()
    wsd_decay_frac = float(t_cfg.get("wsd_decay_fraction", 0.15))
    grad_accum = 1 if args.smoke else int(args.grad_accum_steps or hw_cfg.get("grad_accum_steps", 1))
    eval_every = 2 if args.smoke else int(t_cfg.get("eval_every_steps", 1000))
    save_every_steps = 2 if args.smoke else int(t_cfg.get("save_every_steps", 1000))
    save_every_min = float(t_cfg.get("save_every_minutes", 10.0))
    max_healthy_gn = float(t_cfg.get("max_healthy_grad_norm", 1000.0))

    gc_raw = args.grad_checkpoint if args.grad_checkpoint is not None else hw_cfg.get("grad_checkpoint", "auto")
    if isinstance(gc_raw, bool):
        use_ckpt = gc_raw
    else:
        gc_mode = str(gc_raw).strip().lower()
        if gc_mode in ("on", "true", "1", "yes"):
            use_ckpt = True
        elif gc_mode in ("off", "false", "0", "no"):
            use_ckpt = False
        else:
            # Auto-enable chunk checkpointing on <= 40GB GPUs OR >= 206M / deep (>8L) models
            use_ckpt = bool(device.type == "cuda" and (hw.vram_gb < 45.0 or cfg.d_concept >= 768 or cfg.n_layers > 8))

    schedule = build_stage_schedule(raw_yaml, total_steps=total_steps, cfg=cfg, t4_fast_grid=bool(args.t4_fast_grid))
    if args.smoke:
        # Exercise sensory -> cortex -> hippocampus -> full within 4 smoke steps!
        schedule = [
            StageWindow("stage1_sensory", "sensory", 0, 1, cfg.grid_lanes, cfg.grid_bytes, cfg.grid_segs, False, 0.0),
            StageWindow("stage2_cortex", "cortex", 1, 2, cfg.grid_lanes, cfg.grid_bytes, cfg.grid_segs, False, 0.0),
            StageWindow("stage4_hip", "hippocampus", 2, 3, cfg.grid_lanes, cfg.grid_bytes, cfg.grid_segs, True, 0.0),
            StageWindow("stage5_full", "full", 3, 4, cfg.grid_lanes, cfg.grid_bytes, cfg.grid_segs, True, 0.0),
        ]

    local_cache = Path(args.local_cache_dir)
    logs_dir = local_cache / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    drive_logs_dir = Path(args.drive_logs_dir) if args.drive_logs_dir else None

    milestones = tuple(sorted({w.end_step for w in schedule if w.end_step < total_steps} | {total_steps}))
    sync_mgr = ABDriveSyncManager(
        local_cache_dir=local_cache,
        drive_sync_dir=args.drive_sync_dir,
        milestone_steps=milestones,
    )
    trigger = CheckpointTrigger(save_every_steps=save_every_steps, save_every_minutes=save_every_min)

    model = DCPAModelFlat(cfg).to(device=device)
    param_info = model.count_parameters()
    opt_kw: dict[str, Any] = {"betas": (0.9, 0.95)}
    if device.type == "cuda":
        opt_kw["fused"] = True
    optimizer = torch.optim.AdamW(model.parameter_groups(), **opt_kw)
    scaler = torch.amp.GradScaler("cuda", init_scale=16384.0, enabled=use_fp16)

    start_step = 0
    best_val_bpc = float("inf")
    ema_bpc: Optional[float] = None
    resumed_wandb_id: Optional[str] = None

    if args.resume != "none":
        res = None
        if args.resume == "auto":
            res = sync_mgr.load_latest_auto(map_location="cpu")
        else:
            p = Path(args.resume)
            if p.is_file():
                ck = torch.load(str(p), map_location="cpu", weights_only=False)
                res = type("R", (), {"checkpoint": ck, "step": int(ck.get("step", 0)), "reason": str(p)})()
        if res is not None:
            ck = res.checkpoint
            # Strip any legacy `_orig_mod.` prefix defensively before loading
            clean_sd = {k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v for k, v in ck["model"].items()}
            model.load_state_dict(clean_sd, strict=True)
            if "optimizer" in ck:
                try:
                    optimizer.load_state_dict(ck["optimizer"])
                except Exception as opt_exc:
                    if dist_ctx.is_primary:
                        print(f"[Resume][WARN] Optimizer state skipped ({opt_exc}); starting fresh AdamW moments.", flush=True)
            if use_fp16 and isinstance(ck.get("grad_scaler"), dict) and ck["grad_scaler"]:
                try:
                    scaler.load_state_dict(ck["grad_scaler"])
                except Exception as sc_exc:
                    if dist_ctx.is_primary:
                        print(f"[Resume][WARN] GradScaler state skipped ({sc_exc}); starting fresh scale.", flush=True)
            start_step = int(ck.get("step", res.step))
            best_val_bpc = float(ck.get("best_val_bpc", float("inf")))
            if ck.get("ema_bpc") is not None and math.isfinite(float(ck["ema_bpc"])):
                ema_bpc = float(ck["ema_bpc"])
            resumed_wandb_id = ck.get("wandb_run_id")
            if "rng_state" in ck:
                restore_rng_state(ck["rng_state"])
            if dist_ctx.is_primary:
                print(f"[Resume] Restored DCPA-Flat checkpoint at step={start_step} ({res.reason})", flush=True)

    if dist_ctx.is_distributed:
        broadcast_model_state(model, dist_ctx, src=0)

    want_compile = (
        False
        if args.smoke
        else (args.compile_chunks if args.compile_chunks is not None else bool(hw_cfg.get("compile_chunks", True)))
    )
    eff_compile_scope = (
        args.compile_scope
        if args.compile_scope is not None
        else str(hw_cfg.get("compile_scope", "all")).strip().lower()
    )
    eff_compile_mode = (
        args.compile_mode
        if args.compile_mode is not None
        else str(hw_cfg.get("compile_mode", "default")).strip().lower()
    )
    watchdog_sync_every = max(
        1,
        int(
            args.watchdog_sync_every
            if args.watchdog_sync_every is not None
            else t_cfg.get("watchdog_sync_every", 1)
        ),
    )
    compiled_mods = (
        model.enable_compiled_submodules(
            device,
            mode=eff_compile_mode,
            compile_cortical=(eff_compile_scope != "carrier"),
        )
        if want_compile
        else []
    )

    wb_settings = resolve_wandb_settings(
        yaml_wandb_cfg=raw_yaml.get("wandb"),
        cli_enabled=False if args.smoke else args.wandb,
        cli_project=args.wandb_project,
        cli_run_name=args.wandb_run_name or str(raw_yaml.get("experiment_name", "dcpa-flat-v3")),
        default_project="dcpa-flat-v3",
    )
    tracker = WandbTracker(
        enabled=wb_settings["enabled"],
        is_primary=dist_ctx.is_primary,
        project=wb_settings["project"],
        entity=wb_settings["entity"],
        run_name=wb_settings["run_name"],
        mode=wb_settings["mode"],
        tags=["dcpa-flat-v3.3", str(raw_yaml.get("preset", "custom"))],
        log_every_steps=wb_settings["log_every_steps"],
        logs_dir=logs_dir,
        drive_logs_dir=drive_logs_dir,
        config_payload={"model": cfg.to_dict(), "params": param_info, "total_steps": total_steps, "world_size": dist_ctx.world_size},
    )
    tracker.start(resumed_run_id=resumed_wandb_id, resume_step=start_step)

    raw_dw = raw_yaml.get("data", {}).get("domain_weights")
    domain_weights = {int(k): float(v) for k, v in raw_dw.items()} if isinstance(raw_dw, dict) else None
    stream_pool = _BatchStreamPool(
        data_dir=Path(args.data_dir) if args.data_dir else None,
        cap_data_dir=Path(args.cap_data_dir) if args.cap_data_dir else None,
        sft_data_dir=Path(args.sft_data_dir) if args.sft_data_dir else None,
        cfg=cfg,
        domain_weights=domain_weights,
        seed=args.seed,
        smoke=args.smoke,
        resume_salt=int(start_step) * 9973,
        rank=dist_ctx.rank,
        world_size=dist_ctx.world_size,
    )

    prefetcher = AsyncBatchPrefetcher(device, enabled=(device.type == "cuda" and not args.smoke))

    metrics_jsonl = logs_dir / "metrics_flat.jsonl"
    active_stage_mode: Optional[FlatStageMode] = None
    active_stage_name: Optional[str] = None
    stage_enter_step: int = resolve_stage_for_step(schedule, start_step).start_step
    win_bytes = 0
    win_lang_sum_t: Optional[torch.Tensor] = None
    win_lang_cnt = 0
    win_t0 = time.perf_counter()
    last_completed_step = start_step
    stop_reason = "completed"
    consecutive_skips = 0

    log_tee_obj = RunLogTee(logs_dir, drive_logs_dir=drive_logs_dir) if dist_ctx.is_primary else None
    with (log_tee_obj if log_tee_obj is not None else contextlib.nullcontext()):
        if dist_ctx.is_primary:
            dist_desc = f"world={dist_ctx.world_size} ({dist_ctx.backend})" if dist_ctx.is_distributed else "single"
            wall_desc = f" | wall_limit={max_wall_hours:.2f}h" if max_wall_sec > 0.0 else ""
            lr_desc = f" | lr_scale={eff_lr_scale:.3f}" if eff_lr_scale != 1.0 else ""
            wd_desc = f" | wd_sync={watchdog_sync_every}" if watchdog_sync_every > 1 else ""
            comp_desc = f"{compiled_mods} ({eff_compile_mode})" if compiled_mods else "eager"
            print(
                f"[DCPA-Flat v3.3] dist={dist_desc} | device={device} ({hw.device_name}, {hw.vram_gb:.1f}GB) | "
                f"amp={amp_label} | guard={cfg.carrier_grad_guard} | compile={comp_desc} | grad_ckpt={use_ckpt} | grad_accum={grad_accum}{lr_desc}{wd_desc}{wall_desc} | "
                f"trainable={param_info['trainable_total']/1e6:.2f}M | active={param_info['active_avg_per_seg']/1e6:.2f}M | "
                f"steps={start_step}..{total_steps}",
                flush=True,
            )

        for step in range(start_step, total_steps):
            st = resolve_stage_for_step(schedule, step)
            is_stage_first_step = st.name != active_stage_name
            if is_stage_first_step:
                prefetcher.reset()
                active_stage_name = st.name
            if st.mode != active_stage_mode:
                if active_stage_mode is not None:
                    stage_enter_step = step
                model.set_stage_mode(st.mode)
                active_stage_mode = st.mode
            if is_stage_first_step and dist_ctx.is_primary:
                print(
                    f"[Stage Transition] step={step} -> {st.name} (mode={st.mode}, grid=[{st.grid_lanes}, {st.grid_bytes}], "
                    f"S={st.grid_segs}, hip={st.hip_enabled}, cap_mix={st.cap_mix_prob:.2f})",
                    flush=True,
                )

            cfg.grid_lanes = st.grid_lanes
            cfg.grid_bytes = st.grid_bytes
            cfg.grid_segs = st.grid_segs

            # Smooth stage-transition micro-warmup (prevents cold-layer gradient shock on Stage 1->2 & 3->4)
            if lr_schedule_mode == "wsd":
                lr_mult = wsd_lr_multiplier(
                    step,
                    warmup_steps=warmup_steps,
                    total_steps=total_steps,
                    min_ratio=min_lr_ratio,
                    decay_fraction=wsd_decay_frac,
                )
            else:
                lr_mult = cosine_lr_multiplier(
                    step, warmup_steps=warmup_steps, total_steps=total_steps, min_ratio=min_lr_ratio
                )
            if not args.smoke and stage_enter_step > 0 and (step - stage_enter_step) < 500:
                stage_ramp = float(step - stage_enter_step + 1) / 500.0
                lr_mult *= 0.1 + 0.9 * stage_ramp
            for pg in optimizer.param_groups:
                pg["lr"] = float(pg.get("base_lr", cfg.lr_concept)) * lr_mult

            # Linear cap_mix_prob ramp across first 20% of stage window (prevents sudden control-byte cliff)
            st_span = max(st.end_step - st.start_step, 1)
            ramp_len = max(1, int(0.20 * st_span))
            cap_ramp = min(1.0, float(step - st.start_step + 1) / float(ramp_len))
            eff_cap_mix = st.cap_mix_prob * cap_ramp

            optimizer.zero_grad(set_to_none=True)

            step_bytes = 0
            last_out = None
            acc_expert_counts: Optional[list[torch.Tensor]] = None
            use_cuda_w = device.type == "cuda"
            model.train()
            for acc_i in range(grad_accum):
                mb_idx = step * grad_accum + acc_i
                batch = prefetcher.pop_or_fetch(
                    lambda _st=st, _idx=mb_idx, _cm=eff_cap_mix: stream_pool.next_batch_cpu(
                        _st, _idx, use_cuda_workers=use_cuda_w, eff_cap_mix=_cm
                    )
                )
                step_bytes += int(batch.x_bytes.numel())
                with amp_autocast(device, dtype=amp_dtype or torch.bfloat16, enabled=use_amp):
                    out = model(
                        batch,
                        stage=st.mode,
                        hip_enabled=st.hip_enabled,
                        use_checkpoint=use_ckpt,
                        return_logits=False,
                    )
                    loss_scaled = out.loss_total / float(grad_accum)
                if use_fp16:
                    scaler.scale(loss_scaled).backward()
                else:
                    loss_scaled.backward()

                # Overlap next micro-batch CPU fetch + pinned H2D DMA with GPU backward execution
                if prefetcher.enabled:
                    if acc_i + 1 < grad_accum:
                        prefetcher.prefetch(
                            lambda _st=st, _idx=mb_idx + 1, _cm=eff_cap_mix: stream_pool.next_batch_cpu(
                                _st, _idx, use_cuda_workers=True, eff_cap_mix=_cm
                            )
                        )
                    elif (step + 1) < total_steps:
                        nxt_st = resolve_stage_for_step(schedule, step + 1)
                        if nxt_st.name == st.name:
                            nxt_span = max(nxt_st.end_step - nxt_st.start_step, 1)
                            nxt_ramp = min(1.0, float((step + 1) - nxt_st.start_step + 1) / float(max(1, int(0.20 * nxt_span))))
                            nxt_cm = nxt_st.cap_mix_prob * nxt_ramp
                            prefetcher.prefetch(
                                lambda _st=nxt_st, _idx=(step + 1) * grad_accum, _cm=nxt_cm: stream_pool.next_batch_cpu(
                                    _st, _idx, use_cuda_workers=True, eff_cap_mix=_cm
                                )
                            )

                last_out = out
                lang_det = out.loss_lang.detach().float()
                win_lang_sum_t = lang_det.clone() if win_lang_sum_t is None else (win_lang_sum_t + lang_det)
                win_lang_cnt += 1
                if out.expert_counts:
                    if acc_expert_counts is None:
                        acc_expert_counts = [c.detach().clone() for c in out.expert_counts]
                    else:
                        for li, c in enumerate(out.expert_counts):
                            acc_expert_counts[li] = acc_expert_counts[li] + c.detach()

            if dist_ctx.is_distributed:
                # Under FP16 + GradScaler, use_bf16=False forces exact FP32 all-reduce BEFORE unscale_ so
                # any overflow Inf/NaN propagates identically across all ranks' GradScaler state!
                all_reduce_gradients_coalesced(
                    list(model.parameters()),
                    dist_ctx,
                    use_bf16_comm=use_bf16,
                )
                if acc_expert_counts is not None:
                    for c in acc_expert_counts:
                        dist.all_reduce(c, op=dist.ReduceOp.SUM)

            if use_fp16:
                scaler.unscale_(optimizer)

            grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            completed_step = step + 1
            last_completed_step = completed_step
            win_bytes += step_bytes * dist_ctx.world_size

            due, reason = trigger.should_save(completed_step) if dist_ctx.is_primary else (False, "")
            if dist_ctx.is_distributed:
                due = sync_bool_any(due, dist_ctx, device)

            is_final = completed_step == total_steps
            wall_limit_hit = False
            if max_wall_sec > 0.0 and not is_final:
                if dist_ctx.is_primary:
                    wall_limit_hit = (time.monotonic() - run_t0) >= max_wall_sec
                if dist_ctx.is_distributed:
                    wall_limit_hit = sync_bool_any(wall_limit_hit, dist_ctx, device)

            is_log_step = (
                (completed_step == 1)
                or is_stage_first_step
                or (completed_step % 10 == 0)
                or (completed_step % eval_every == 0)
                or is_final
                or due
                or wall_limit_hit
            )

            # Watchdog D2H health check: every step during warmup/stage-entry/FP16/default, or every
            # `--watchdog-sync-every N` steps during steady-state BF16 to keep GPU command queue full.
            loss_t = last_out.loss_total.detach() if last_out is not None else torch.tensor(float("nan"), device=device)
            in_transition_guard = (completed_step <= warmup_steps) or (
                stage_enter_step > 0 and (step - stage_enter_step) < 50
            )
            do_health_sync = (
                is_log_step
                or device.type != "cuda"
                or use_fp16
                or watchdog_sync_every <= 1
                or in_transition_guard
                or (completed_step % watchdog_sync_every == 0)
            )
            if is_log_step or device.type != "cuda":
                stats_cpu = torch.stack([loss_t.float(), grad_norm_t.float()]).to("cpu")
                loss_val = float(stats_cpu[0].item())
                grad_norm = float(stats_cpu[1].item())
                step_healthy = bool(math.isfinite(loss_val) and math.isfinite(grad_norm) and grad_norm <= max_healthy_gn)
            elif do_health_sync:
                healthy_t = torch.isfinite(loss_t) & torch.isfinite(grad_norm_t) & (grad_norm_t <= max_healthy_gn)
                step_healthy = bool(healthy_t.item())
                grad_norm = 0.0
                loss_val = 0.0
            else:
                step_healthy = True
                grad_norm = 0.0
                loss_val = 0.0

            if dist_ctx.is_distributed and do_health_sync:
                step_healthy = not sync_bool_any(not step_healthy, dist_ctx, device)

            if step_healthy:
                consecutive_skips = 0
                if use_fp16:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                if last_out is not None:
                    model.post_optimizer_step(last_out, expert_counts_override=acc_expert_counts)
                if dist_ctx.is_distributed and hasattr(model, "cortical") and hasattr(model.cortical, "tau_think"):
                    sync_tensor_avg_(model.cortical.tau_think, dist_ctx)
            else:
                consecutive_skips += 1
                bad_param_desc = ""
                if dist_ctx.is_primary and (consecutive_skips == 1 or consecutive_skips % 25 == 0):
                    bad_names: list[str] = []
                    for pname, p in model.named_parameters():
                        if p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
                            bad_names.append(pname.replace("._orig_mod.", "."))
                            if len(bad_names) >= 4:
                                break
                    if bad_names:
                        bad_param_desc = f" | bad_grads={bad_names}"
                optimizer.zero_grad(set_to_none=True)
                if use_fp16:
                    scaler.update()
                if dist_ctx.is_primary:
                    if not (is_log_step or device.type != "cuda"):
                        stats_cpu = torch.stack([loss_t.float(), grad_norm_t.float()]).to("cpu")
                        loss_val = float(stats_cpu[0].item())
                        grad_norm = float(stats_cpu[1].item())
                    scale_desc = f" | scale={scaler.get_scale():.0f}" if use_fp16 else ""
                    print(
                        f"[Watchdog][SKIP] step={completed_step} unhealthy loss={loss_val:.4f} grad_norm={grad_norm:.2f}{scale_desc}{bad_param_desc} "
                        "(skipping optimizer step & Drive write)",
                        flush=True,
                    )

            val_bpc: Optional[float] = None
            is_best = False
            if completed_step % eval_every == 0 or is_final:
                v_batches = stream_pool.eval_batches(st.grid_lanes, st.grid_bytes, st.grid_segs, device=device, n_batches=2 if args.smoke else 4)
                val_bpc = evaluate_val_bpc(model, v_batches, st, use_bf16=use_bf16, device=device, amp_dtype=amp_dtype)
                if dist_ctx.is_distributed:
                    val_bpc = all_reduce_metrics_dict({"val_bpc": val_bpc}, dist_ctx, device)["val_bpc"]
                if math.isfinite(val_bpc) and val_bpc < best_val_bpc:
                    best_val_bpc = val_bpc
                    is_best = True

            if is_log_step:
                synchronize(device)
                m = last_out.materialize_metrics() if last_out is not None else {}
                win_lang_mean = (
                    float((win_lang_sum_t / float(win_lang_cnt)).item())
                    if (win_lang_sum_t is not None and win_lang_cnt > 0)
                    else float(m.get("loss_lang", 0.0))
                )
                win_lang_sum_t = None
                win_lang_cnt = 0
                if dist_ctx.is_distributed:
                    avg_pack = all_reduce_metrics_dict(
                        {"__loss_val__": loss_val, "__win_lang__": win_lang_mean, **m}, dist_ctx, device
                    )
                    loss_val = float(avg_pack.pop("__loss_val__", loss_val))
                    win_lang_mean = float(avg_pack.pop("__win_lang__", win_lang_mean))
                    m = avg_pack

                if dist_ctx.is_primary:
                    dt = max(time.perf_counter() - win_t0, 1e-6)
                    kb_s = (win_bytes / 1024.0) / dt
                    win_bytes = 0
                    win_t0 = time.perf_counter()

                    train_bpc = win_lang_mean / math.log(2.0)
                    if step_healthy and math.isfinite(train_bpc):
                        ema_bpc = train_bpc if ema_bpc is None else (0.9 * ema_bpc + 0.1 * train_bpc)
                    ema_val = ema_bpc if ema_bpc is not None else train_bpc
                    v_str = (
                        f" | val_bpc={val_bpc:.4f} (best={best_val_bpc:.4f})"
                        if val_bpc is not None
                        else ""
                    )
                    print(
                        f"[Step {completed_step:>6d}/{total_steps} | {st.name}] "
                        f"bpc={train_bpc:.4f} | ema={ema_val:.4f}{v_str} | jepa={m.get('loss_jepa', 0.0):.4f} | unc={m.get('loss_unc', 0.0):.4f} | "
                        f"ovf={m.get('overflow_byte_ratio', 0.0):.4f} | gn={grad_norm:.2f} | {kb_s:.1f} KB/s",
                        flush=True,
                    )

                    rec = {
                        "step": completed_step,
                        "stage": st.name,
                        "train_bpc": train_bpc,
                        "ema_bpc": ema_val,
                        "val_bpc": val_bpc,
                        "grad_norm": grad_norm,
                        "kb_s": kb_s,
                        "lr": optimizer.param_groups[0]["lr"],
                        **{k: float(v) for k, v in m.items()},
                    }
                    with metrics_jsonl.open("a", encoding="utf-8") as mf:
                        mf.write(json.dumps(rec) + "\n")

                    if tracker.active and (tracker.should_log_step(completed_step, total_steps=total_steps) or val_bpc is not None):
                        wb_payload = {
                            "train/bpc": train_bpc,
                            "train/ema_bpc": ema_val,
                            "train/loss_total": loss_val,
                            "train/loss_jepa": float(m.get("loss_jepa", 0.0)),
                            "train/loss_unc": float(m.get("loss_unc", 0.0)),
                            "train/overflow_ratio": float(m.get("overflow_byte_ratio", 0.0)),
                            "train/grad_norm": grad_norm,
                            "perf/kb_per_sec": kb_s,
                            "perf/tau_think": float(m.get("tau_think", 0.0)),
                        }
                        if val_bpc is not None:
                            wb_payload["val/bpc"] = val_bpc
                        tracker._run.log(wb_payload, step=completed_step)  # type: ignore[union-attr]

            if (due or is_best or is_final or wall_limit_hit) and step_healthy:
                if dist_ctx.is_primary:
                    save_reason = "final" if is_final else ("wall_limit" if wall_limit_hit else ("best" if is_best else reason))
                    payload = {
                        "schema_version": 3,
                        "architecture": "dcpa_flat_v3_3",
                        "step": completed_step,
                        "stage_name": st.name,
                        "cfg": cfg.to_dict(),
                        "model": get_clean_state_dict(model),
                        "optimizer": optimizer.state_dict(),
                        "grad_scaler": scaler.state_dict() if use_fp16 else None,
                        "best_val_bpc": best_val_bpc,
                        "ema_bpc": ema_bpc,
                        "wandb_run_id": tracker.run_id,
                        "rng_state": capture_rng_state(),
                    }
                    sync_mgr.save_ping_pong(
                        payload=payload,
                        step=completed_step,
                        stage_id=st.name,
                        reason=save_reason,
                        is_best=is_best,
                    )
                    if drive_logs_dir is not None:
                        sync_file_to_drive(metrics_jsonl, drive_logs_dir, dest_name="metrics_flat.jsonl")
                    if log_tee_obj is not None:
                        log_tee_obj.sync_to_drive(force=(is_final or wall_limit_hit))
                trigger.mark_saved(completed_step)
                dist_barrier(dist_ctx)

            if wall_limit_hit:
                stop_reason = "wall_limit"
                if dist_ctx.is_primary:
                    elapsed_h = (time.monotonic() - run_t0) / 3600.0
                    print(
                        f"[WallLimit] Elapsed {elapsed_h:.2f}h >= {max_wall_hours:.2f}h at step={completed_step}; "
                        "saved resumable checkpoint and exiting cleanly.",
                        flush=True,
                    )
                break

        # Shut down persistent DataLoader workers cleanly before final export
        stream_pool.close()
        dist_barrier(dist_ctx)

        if dist_ctx.is_primary:
            # Auto-export Rust-ready Flat v3.3 weights on completion (unwrap any torch.compile wrappers first)
            model.disable_compiled_submodules()
            export_dir = Path(args.export_dir) if args.export_dir else (local_cache / "export")
            # Always export FP32 weights so DG orthogonal buffers (`q_rot/r_lex/r_sem`) & Rust Gate 6 golden match <1e-5
            export_paths = export_flat_v3_and_golden(
                model,
                export_dir,
                export_dtype=torch.float32,
            )
            print(f"[Export] Saved Rust-ready Flat v3.3 bundle -> {export_dir}", flush=True)
            if args.drive_export_dir:
                d_exp = Path(args.drive_export_dir)
                for k in ("config", "weights", "golden", "meta"):
                    if k in export_paths:
                        sync_file_to_drive(export_paths[k], d_exp, dest_name=export_paths[k].name)
                print(f"[Export] Mirrored Flat v3.3 export to Drive -> {d_exp}", flush=True)
        dist_barrier(dist_ctx)

    if dist_ctx.is_primary:
        tracker.finish(
            summary_extra={
                "best_val_bpc": best_val_bpc,
                "completed_steps": last_completed_step,
                "stop_reason": stop_reason,
            }
        )


if __name__ == "__main__":
    main()
