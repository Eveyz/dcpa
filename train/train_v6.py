"""Minimal 1-Stage End-to-End Trainer for DCPA v6 (Loop Hybrid + EpisodicSlotBank + Unified Surprise).

Features:
  - 1 end-to-end training stage, zero custom Triton kernels, zero Transformer-grafting baggage.
  - DDP-synchronized random loop depth `R in [loop_min_steps..loop_max_steps]` with last-k TBPTT.
  - Optional online long-range binding & overwrite-correction mixer (`--episodic-mix-prob`) to keep
    `EpisodicSlotBank` sharp against `b_sink` collapse.
  - Multi-depth validation (`--eval-loop-depths 1,2,4,6`) to directly track Gate 2 monotonic test-time
    thinking gain, plus Gate 3 episodic overwrite recall probe!
  - Layer-level `torch.compile` (zero recompilation across varying `R`!), WSD LR schedule, AMP, DDP,
    W&B logging, auto-resume, and safetensors export.
"""

from __future__ import annotations

import argparse
from collections import deque
import gc
import json
import math
import os
import random as _py_random
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np
import torch
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAIN_PY = _REPO_ROOT / "dcpa-train-py"
for _p in (str(_REPO_ROOT), str(_TRAIN_PY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data.episodic_mixer import inject_episodic_lanes, make_episodic_batch
from data.ragged_dataloader import IDX_DTYPE, build_static_grid_dataloader
from dcpa.compile_utils import get_clean_state_dict
from dcpa.interfaces import DCPAV6Config, StaticGridBatch
from dcpa.model_v6 import DCPAModelV6, sample_aux_exit_for_step, sample_loop_steps_for_step
from utils.device import (
    AsyncBatchPrefetcher,
    amp_autocast,
    configure_cuda_tf32,
    get_device,
    resolve_amp_dtype,
    seed_everything,
    synchronize,
)
from utils.distributed import (
    all_reduce_gradients_coalesced,
    all_reduce_metrics_dict,
    broadcast_model_state,
    cleanup_distributed_context,
    dist_barrier,
    init_distributed_context,
    sync_bool_any,
    sync_tensor_avg_,
)
from utils.wandb_tracker import WandbTracker, resolve_wandb_settings

V6_PRESETS = {
    "v6_micro": DCPAV6Config.v6_micro,
    "v6_22m": DCPAV6Config.v6_22m,
    "v6_48m_flat": DCPAV6Config.v6_48m_flat,
    "v6_48m_flat_ep": DCPAV6Config.v6_48m_flat_ep,
    "v6_48m_ouro": DCPAV6Config.v6_48m_ouro,
    "v6_48m_loop": DCPAV6Config.v6_48m_loop,
    "v6_48m": DCPAV6Config.v6_48m,
    "v6_200m": DCPAV6Config.v6_200m,
    "v6_500m": DCPAV6Config.v6_500m,
    "v6_3b": DCPAV6Config.v6_3b,
    "v6_7b": DCPAV6Config.v6_7b,
    "v6_35b": DCPAV6Config.v6_35b,
}


# Purely synthetic/templated capability shards are capped during WSD annealing so their
# ultra-low entropy (bpb~0.003-0.10) never dominates annealing steps or drags patcher `s_ema`.
SYNTHETIC_ANNEAL_CAP_SHARES: dict[str, float] = {
    "cap_brain_stress": 0.04,
    "cap_toolcall": 0.04,
}


def compute_anneal_shard_weights(shard_names: list[str], raw_sizes: list[float]) -> list[float]:
    """Size-proportional WSD annealing weights with gentle caps on purely templated synthetic shards."""
    if not shard_names:
        return []
    raw = [max(float(s), 1.0) for s in raw_sizes]
    non_syn_total = sum(w for nm, w in zip(shard_names, raw) if nm not in SYNTHETIC_ANNEAL_CAP_SHARES)
    if non_syn_total <= 0.0:
        return raw
    # Compute capped shares while keeping total normalized weight = 1.0
    tot_raw = sum(raw)
    shares = [w / tot_raw for w in raw]
    capped_sum = 0.0
    uncapped_idx: list[int] = []
    for i, nm in enumerate(shard_names):
        cap = SYNTHETIC_ANNEAL_CAP_SHARES.get(nm)
        if cap is not None and shares[i] > cap:
            shares[i] = cap
            capped_sum += cap
        else:
            uncapped_idx.append(i)
    if uncapped_idx and capped_sum > 0.0:
        rem = max(1e-6, 1.0 - capped_sum)
        u_sum = sum(shares[i] for i in uncapped_idx)
        if u_sum > 0.0:
            for i in uncapped_idx:
                shares[i] = shares[i] * (rem / u_sum)
    return shares


def load_v6_config_from_yaml(path: str | Path, preset_override: Optional[str] = None) -> tuple[DCPAV6Config, dict[str, Any]]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {path}")

    preset_name = (preset_override or str(raw.get("preset", "v6_48m"))).strip()
    if preset_name not in V6_PRESETS:
        raise ValueError(f"Unknown DCPA v6 preset: {preset_name!r}; expected one of {tuple(V6_PRESETS)}")

    cfg_dict = V6_PRESETS[preset_name]().to_dict()
    if preset_override is None or preset_override.strip() == str(raw.get("preset", "")).strip():
        for k, v in (raw.get("model") or {}).items():
            if k in cfg_dict:
                cfg_dict[k] = v
    return DCPAV6Config(**cfg_dict), raw


def wsd_lr_multiplier(step: int, total_steps: int, warmup_steps: int, decay_frac: float, min_ratio: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    decay_steps = max(1, int(round(total_steps * decay_frac)))
    decay_start = max(warmup_steps, total_steps - decay_steps)
    if step < decay_start:
        return 1.0
    progress = min(1.0, float(step - decay_start) / float(max(1, total_steps - decay_start)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_ratio + (1.0 - min_ratio) * cosine)


def wsd_episodic_mix_prob(
    step: int,
    total_steps: int,
    warmup_steps: int,
    decay_frac: float,
    base_prob: float,
    min_scale: float = 0.25,
) -> float:
    """Hold `base_prob` through warmup/stable phases; linearly cool to `min_scale * base_prob` in WSD decay."""
    if base_prob <= 0.0:
        return 0.0
    decay_steps = max(1, int(round(total_steps * decay_frac)))
    decay_start = max(warmup_steps, total_steps - decay_steps)
    if step < decay_start:
        return float(base_prob)
    progress = min(1.0, float(step - decay_start) / float(max(1, total_steps - decay_start)))
    scale = 1.0 - (1.0 - float(min_scale)) * progress
    return float(base_prob) * scale


def wsd_anneal_cap_prob(
    step: int,
    total_steps: int,
    warmup_steps: int,
    decay_frac: float,
    max_prob: float,
) -> float:
    """Return 0.0 before WSD decay, then ramp smoothly to `max_prob` over the first 20% of WSD cooldown."""
    if max_prob <= 0.0:
        return 0.0
    decay_steps = max(1, int(round(total_steps * decay_frac)))
    decay_start = max(warmup_steps, total_steps - decay_steps)
    if step < decay_start:
        return 0.0
    progress = min(1.0, float(step - decay_start) / float(max(1, total_steps - decay_start)))
    ramp = min(1.0, progress / 0.20)
    return float(max_prob) * ramp


def make_synthetic_batch(P: int, T: int, seed: int) -> StaticGridBatch:
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(32, 126, (P, T), generator=g, dtype=torch.uint8)
    doc_id = torch.zeros((P, T), dtype=torch.int32)
    doc_start = torch.zeros((P, T), dtype=torch.bool)
    doc_end = torch.zeros((P, T), dtype=torch.bool)
    half = T // 2
    if half > 16:
        doc_id[:, half:] = 1
        doc_start[:, 0] = True
        doc_start[:, half] = True
        doc_end[:, half - 1] = True
        doc_end[:, -1] = True
    else:
        doc_start[:, 0] = True
        doc_end[:, -1] = True
    lw = torch.ones((P, T), dtype=torch.float32)
    meta = torch.zeros((P * 2, 3), dtype=torch.int32)
    return StaticGridBatch(x, doc_id, doc_start, doc_end, lw, meta)


def compile_v6_submodules(model: DCPAModelV6) -> None:
    """Compile static-shape submodules so varying loop depth `R` triggers ZERO recompilation."""
    if not hasattr(torch, "compile"):
        return
    model.byte_encoder = torch.compile(model.byte_encoder, dynamic=False)  # type: ignore[assignment]
    model.byte_decoder = torch.compile(model.byte_decoder, dynamic=False)  # type: ignore[assignment]
    for i in range(len(model.prelude)):
        model.prelude[i] = torch.compile(model.prelude[i], dynamic=False)  # type: ignore[assignment]
    for i in range(len(model.core)):
        model.core[i] = torch.compile(model.core[i], dynamic=False)  # type: ignore[assignment]
    for i in range(len(model.coda)):
        model.coda[i] = torch.compile(model.coda[i], dynamic=False)  # type: ignore[assignment]


def _is_drive_fuse_path(path: Path) -> bool:
    """Detect Google Drive FUSE mounts where `os.replace` unparents old files into MyDrive root!"""
    s = str(path)
    return s.startswith(("/content/drive", "/mnt/gdrive"))


def _atomic_copy_with_retry(
    src_local: Path,
    dst_final: Path,
    *,
    retries: int = 3,
    force_inplace: Optional[bool] = None,
) -> None:
    """Copy a local NVMe staged file onto `dst_final` with FUSE-safe in-place overwrite & retries.

    IMPORTANT (Google Drive FUSE bug):
      Calling `os.replace(tmp, dst)` over an existing file on Colab's Google Drive FUSE mount
      creates a new Drive File ID and *unparents* the previous file instead of deleting it, dumping
      duplicate multi-GB `ckpt_latest.pt` / `config.json` orphans directly into `My Drive` root!
      When targeting Drive FUSE, we open `dst_final` in-place (`"wb"`) to update the SAME File ID
      with zero orphans; on local POSIX filesystems we keep atomic `tmp + os.replace`.
    """
    use_inplace = _is_drive_fuse_path(dst_final) if force_inplace is None else bool(force_inplace)
    dst_tmp = dst_final.with_name(f".{dst_final.name}.tmp")
    last_exc: Optional[BaseException] = None
    for attempt in range(1, max(1, int(retries)) + 1):
        try:
            dst_final.parent.mkdir(parents=True, exist_ok=True)
            if use_inplace:
                with src_local.open("rb") as f_in, dst_final.open("wb") as f_out:
                    shutil.copyfileobj(f_in, f_out, length=4 * 1024 * 1024)
                    f_out.flush()
                    os.fsync(f_out.fileno())
            else:
                shutil.copyfile(src_local, dst_tmp)
                os.replace(dst_tmp, dst_final)
            return
        except OSError as exc:
            last_exc = exc
            try:
                if (not use_inplace) and dst_tmp.exists():
                    dst_tmp.unlink()
            except OSError:
                pass
            if attempt < retries:
                time.sleep(3.0 * attempt)
    assert last_exc is not None
    raise last_exc


def save_checkpoint(
    out_dir: Path,
    model: DCPAModelV6,
    optimizer: torch.optim.Optimizer,
    step: int,
    cfg: DCPAV6Config,
    tag: str = "latest",
    scaler: Optional[torch.amp.GradScaler] = None,
    *,
    export_safetensors: bool = True,
    strict: bool = True,
) -> Optional[Path]:
    """Stage checkpoint on fast local NVMe first, then atomically sync to `out_dir` with FUSE retries."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"ckpt_{tag}.pt"
    stage_dir = Path(tempfile.gettempdir())
    local_stage = stage_dir / f"dcpa_v6_ckpt_{tag}_{os.getpid()}.pt"
    payload: dict[str, Any] = {
        "step": step,
        "config": cfg.to_dict(),
        "model": get_clean_state_dict(model),
        "optimizer": optimizer.state_dict(),
    }
    if scaler is not None and scaler.is_enabled():
        payload["grad_scaler"] = scaler.state_dict()

    try:
        torch.save(payload, local_stage)
        _atomic_copy_with_retry(local_stage, ckpt_path, retries=3)
        cfg_dst = out_dir / "config.json"
        if (not cfg_dst.is_file()) or (tag == "final"):
            cfg_tmp = stage_dir / f"dcpa_v6_cfg_{os.getpid()}.json"
            cfg.save_json(cfg_tmp)
            _atomic_copy_with_retry(cfg_tmp, cfg_dst, retries=2)
            cfg_tmp.unlink(missing_ok=True)
    except OSError as exc:
        if strict:
            raise
        fallback = stage_dir / f"dcpa_v6_ckpt_fallback_{tag}.pt"
        try:
            if local_stage.is_file():
                os.replace(local_stage, fallback)
        except OSError:
            pass
        print(
            f"  [WARN] Periodic checkpoint sync to {ckpt_path} failed after retries ({exc}); "
            f"continuing training (local backup: {fallback})",
            flush=True,
        )
        return None
    finally:
        local_stage.unlink(missing_ok=True)

    if export_safetensors:
        st_local = stage_dir / f"dcpa_v6_weights_{tag}_{os.getpid()}.safetensors"
        try:
            from safetensors.torch import save_file as st_save_file

            # Cast 2D+ weight matrices to FP16 for compact inference exports, while preserving ALL
            # 0D/1D control buffers & norms (b_rate, s_ema, churn_ema, b_bal, tau_*, gate_out, b_sink, RMSNorm) in FP32!
            st_tensors = {
                k: (
                    v.detach().to("cpu", dtype=torch.float16).contiguous().clone()
                    if (v.is_floating_point() and v.ndim >= 2)
                    else (
                        v.detach().to("cpu", dtype=torch.float32).contiguous().clone()
                        if v.is_floating_point()
                        else v.detach().cpu().contiguous().clone()
                    )
                )
                for k, v in payload["model"].items()
            }
            st_save_file(st_tensors, str(st_local))
            _atomic_copy_with_retry(st_local, out_dir / f"weights_{tag}_fp16.safetensors", retries=3)
        except Exception:
            pass
        finally:
            st_local.unlink(missing_ok=True)
    return ckpt_path


@torch.no_grad()
def evaluate_v6(
    model: DCPAModelV6,
    val_iter_fn,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    *,
    num_batches: int = 8,
    eval_loop_depths: tuple[int, ...] = (1, 2, 4, 6),
    run_episodic_probe: bool = True,
    seed: int = 999,
) -> dict[str, float]:
    """Evaluate default val BPB, Gate 2 multi-depth scaling (`val_bpb@R*`), and Gate 3 episodic probe."""
    model.eval()
    cfg = model.cfg

    # Cache validation batches on CPU so multi-depth comparisons use IDENTICAL data!
    cached_batches: list[StaticGridBatch] = []
    for b in val_iter_fn():
        cached_batches.append(b)
        if len(cached_batches) >= num_batches:
            break

    totals: dict[str, float] = {}
    for b in cached_batches:
        b_dev = b.to(device, non_blocking=(device.type == "cuda"))
        with amp_autocast(device, dtype=(amp_dtype or torch.bfloat16), enabled=(amp_dtype is not None)):
            out = model(b_dev, use_checkpoint=False)
        m = out.materialize_metrics()
        for k, v in m.items():
            totals[k] = totals.get(k, 0.0) + v
    n = max(len(cached_batches), 1)
    res = {f"val_{k}": v / n for k, v in totals.items()}

    # Gate 2: Multi-depth test-time loop scaling check (same weights, same batches, varying R!)
    if cfg.has_loop_core and eval_loop_depths:
        for r_val in eval_loop_depths:
            bpb_sum = 0.0
            for b in cached_batches:
                b_dev = b.to(device, non_blocking=(device.type == "cuda"))
                with amp_autocast(device, dtype=(amp_dtype or torch.bfloat16), enabled=(amp_dtype is not None)):
                    out_r = model(b_dev, use_checkpoint=False, loop_steps=int(r_val))
                bpb_sum += float((out_r.loss_lang / 0.6931471805599453).detach().float().item())
            res[f"val_bpb_R{int(r_val)}"] = bpb_sum / n

    # Gate 3: Long-range binding & overwrite-correction episodic recall probes (structured [MEM] + natural chat)
    if run_episodic_probe:
        ep_batch = make_episodic_batch(
            min(cfg.grid_lanes, 16), cfg.grid_bytes, seed=seed + 777, force_overwrite=True, style="structured"
        ).to(device)
        with amp_autocast(device, dtype=(amp_dtype or torch.bfloat16), enabled=(amp_dtype is not None)):
            ep_out = model(ep_batch, use_checkpoint=False)
        ep_m = ep_out.materialize_metrics()
        res["val_ep_ow_bpb"] = ep_m["bpb"]
        res["val_ep_ow_mass"] = ep_m["ep_attn_mass"]

        ep_chat_batch = make_episodic_batch(
            min(cfg.grid_lanes, 16), cfg.grid_bytes, seed=seed + 778, force_overwrite=True, style="chat"
        ).to(device)
        with amp_autocast(device, dtype=(amp_dtype or torch.bfloat16), enabled=(amp_dtype is not None)):
            ep_chat_out = model(ep_chat_batch, use_checkpoint=False)
        ep_chat_m = ep_chat_out.materialize_metrics()
        res["val_ep_chat_bpb"] = ep_chat_m["bpb"]

    model.train()
    return res


def _run_training(args: argparse.Namespace, dist_ctx) -> None:
    if dist_ctx.is_distributed and dist_ctx.backend == "nccl":
        device = torch.device("cuda", dist_ctx.local_rank)
    else:
        device = get_device(preferred=args.device)
    seed_everything(args.seed + dist_ctx.rank)

    if args.smoke and args.preset is None:
        cfg = DCPAV6Config.v6_micro()
        raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) if Path(args.config).exists() else {}
    else:
        cfg, raw = load_v6_config_from_yaml(args.config, preset_override=args.preset)

    cfg_ov: dict[str, Any] = {}
    if args.grid_lanes is not None:
        cfg_ov["grid_lanes"] = args.grid_lanes
    if args.grid_bytes is not None:
        cfg_ov["grid_bytes"] = args.grid_bytes
    if args.grid_segs is not None:
        cfg_ov["grid_segs"] = args.grid_segs
    if args.patcher_mode is not None:
        cfg_ov["patcher_mode"] = args.patcher_mode
    if args.use_episodic_bank is not None:
        cfg_ov["use_episodic_bank"] = bool(args.use_episodic_bank)
    if args.loop_deep_top0 is not None:
        cfg_ov["loop_deep_top0_moe"] = bool(args.loop_deep_top0)
    if args.lr is not None:
        cfg_ov["lr"] = float(args.lr)
    if cfg_ov:
        merged = {**cfg.to_dict(), **cfg_ov}
        cfg = DCPAV6Config(**merged)

    hw_cfg = raw.get("hardware") or {}
    tr_cfg = raw.get("training") or {}
    data_cfg = raw.get("data") or {}

    if hw_cfg.get("allow_tf32", True):
        configure_cuda_tf32(device)

    amp_mode = args.amp if args.amp is not None else str(hw_cfg.get("amp", "auto"))
    amp_dtype = None if args.smoke else resolve_amp_dtype(device, amp_mode=amp_mode)
    use_bf16 = bool(amp_dtype == torch.bfloat16)
    use_fp16 = bool(amp_dtype == torch.float16 and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", init_scale=16384.0, enabled=use_fp16)

    yaml_total_steps = int(tr_cfg.get("total_steps", 10000))
    total_steps = 4 if args.smoke else int(args.total_steps or yaml_total_steps)
    warmup_steps = 1 if args.smoke else int(tr_cfg.get("warmup_steps", 400))
    decay_frac = float(tr_cfg.get("wsd_decay_fraction", 0.18))
    min_lr_ratio = float(tr_cfg.get("min_lr_ratio", 0.05))
    grad_accum = 1 if args.smoke else int(args.grad_accum or hw_cfg.get("grad_accum_steps", 1))
    use_ckpt = bool(hw_cfg.get("grad_checkpoint", False) if args.grad_checkpoint is None else args.grad_checkpoint)
    use_compile = bool(hw_cfg.get("compile_model", False) if args.compile is None else args.compile) and (not args.smoke)
    eval_every = 2 if args.smoke else int(tr_cfg.get("eval_every_steps", 500))
    if (not args.smoke) and args.total_steps is not None and total_steps < yaml_total_steps:
        warmup_steps = min(warmup_steps, max(1, int(round(total_steps * 0.08))))
        eval_every = min(eval_every, max(1, total_steps // 10))
    save_every = 4 if args.smoke else int(tr_cfg.get("save_every_steps", 1000))
    log_every = max(1, int((raw.get("wandb") or {}).get("log_every_steps", 10)))
    episodic_mix_prob = float(
        data_cfg.get("episodic_mix_prob", 0.0) if args.episodic_mix_prob is None else args.episodic_mix_prob
    )
    anneal_cap_prob = float(
        data_cfg.get("anneal_cap_prob", 0.0) if args.anneal_cap_prob is None else args.anneal_cap_prob
    )
    sft_cap_prob = float(
        data_cfg.get("sft_cap_prob", 0.0) if args.sft_cap_prob is None else args.sft_cap_prob
    )
    sft_cap_weights_raw = (
        data_cfg.get("sft_cap_weights", "") if args.sft_cap_weights is None else args.sft_cap_weights
    )
    freeze_patcher_stats = bool(
        tr_cfg.get("freeze_patcher_stats", False) if args.freeze_patcher_stats is None else args.freeze_patcher_stats
    )
    eval_depths = tuple(int(x.strip()) for x in args.eval_loop_depths.split(",") if x.strip())

    model = DCPAModelV6(cfg).to(device)
    opt_kw: dict[str, Any] = {"betas": (0.9, 0.95), "eps": 1e-8}
    if device.type == "cuda":
        opt_kw["fused"] = True
    optimizer = torch.optim.AdamW(model.parameter_groups(), **opt_kw)

    out_dir = Path(args.out_dir)
    start_step = 0
    resume_path: Optional[Path] = None
    if not args.smoke and args.resume != "none":
        if args.resume == "auto":
            cand = out_dir / "ckpt_latest.pt"
            if cand.is_file():
                resume_path = cand
        else:
            cand = Path(args.resume)
            if cand.is_file():
                resume_path = cand
    if resume_path is not None:
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        if "optimizer" in ck:
            optimizer.load_state_dict(ck["optimizer"])
        if use_fp16 and isinstance(ck.get("grad_scaler"), dict) and ck["grad_scaler"]:
            try:
                scaler.load_state_dict(ck["grad_scaler"])
            except Exception as sc_exc:
                if dist_ctx.is_primary:
                    print(f"[Resume][WARN] GradScaler state skipped ({sc_exc})", flush=True)
        start_step = int(ck.get("step", 0))
        if args.lr is not None:
            for pg in optimizer.param_groups:
                pg["base_lr"] = float(cfg.lr) * (0.3 if pg.get("name") == "patch_router" else 1.0)
        del ck
        gc.collect()
        if dist_ctx.is_primary:
            print(f"[Resume] Loaded v6 checkpoint {resume_path} at step {start_step}", flush=True)
    elif (not args.smoke) and args.init_from:
        init_path = Path(args.init_from)
        if not init_path.is_file():
            raise FileNotFoundError(f"--init-from weights not found: {init_path}")
        if init_path.suffix == ".safetensors":
            from safetensors.torch import load_file as st_load_file

            sd = st_load_file(str(init_path), device="cpu")
        else:
            ck = torch.load(init_path, map_location="cpu", weights_only=False)
            sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        model.load_state_dict(sd, strict=True)
        if dist_ctx.is_primary:
            print(f"[InitFrom] Loaded weights-only {init_path} -> step=0 (lr={cfg.lr:g})", flush=True)

    if dist_ctx.world_size > 1:
        broadcast_model_state(model, dist_ctx)

    p_stats = model.count_parameters()
    state_kb = model.init_stream_state(1, device=device).state_bytes() / 1024.0
    if dist_ctx.is_primary:
        if cfg.has_loop_core:
            loop_desc = (
                f"Loop({len(cfg.prelude_layers)}+{len(cfg.core_layers)}xR{list(cfg.loop_step_choices)}+{len(cfg.coda_layers)}, "
                f"bptt={cfg.loop_bptt_steps}, aux={cfg.loop_aux_exit_mode}, top0={cfg.loop_deep_top0_moe})"
            )
        elif len(cfg.coda_layers) > 0:
            mid_tag = "+Ep+" if cfg.use_episodic_bank else "+"
            loop_desc = f"Hybrid({len(cfg.prelude_layers)}L{mid_tag}{len(cfg.coda_layers)}L)"
        else:
            loop_desc = f"Flat({len(cfg.prelude_layers)}L)"
        ep_desc = (
            f"Episodic({cfg.ep_num_slots}x{cfg.ep_dv}, C={cfg.ep_chunk_size}, m={cfg.ep_writes_per_chunk}, lane_mix={episodic_mix_prob:.3f})"
            if cfg.use_episodic_bank
            else "Episodic=OFF"
        )
        print(
            f"[DCPA v6] {raw.get('experiment_name', 'v6')} | {loop_desc} | {ep_desc} | "
            f"device={device} | world={dist_ctx.world_size} | amp={amp_dtype or 'fp32'} | "
            f"steps={total_steps}(warmup={warmup_steps},eval={eval_every}) | "
            f"grid=[P={cfg.grid_lanes},T={cfg.grid_bytes},S={cfg.grid_segs},W={cfg.swa_window}] | "
            f"params={p_stats['trainable_total']:,} (active={p_stats['active_avg_per_patch']:,}) | "
            f"O(1) state={state_kb:.1f} KB/stream",
            flush=True,
        )

    if use_compile and device.type == "cuda":
        compile_v6_submodules(model)

    # DataLoader + optional online episodic binding/overwrite mixer + optional replay
    data_dir = Path(args.data_dir)
    bin_prefix = args.bin_prefix if args.bin_prefix is not None else str(data_cfg.get("bin_prefix", ""))
    train_bin = data_dir / f"{bin_prefix}train.bin"
    train_idx = data_dir / f"{bin_prefix}train.idx"
    val_bin = data_dir / f"{bin_prefix}val.bin"
    val_idx = data_dir / f"{bin_prefix}val.idx"
    use_real_data = (not args.smoke) and train_bin.exists() and train_idx.exists()

    resume_salt = int(start_step) * 1000003
    ep_seed_counter = [int(start_step) * max(grad_accum, 1)]
    current_step_ref = [start_step]
    mix_rng = _py_random.Random(args.seed + 7777 + resume_salt + dist_ctx.rank * 997)

    if use_real_data:
        if args.domain_weights:
            dom_w = {}
            for pair in args.domain_weights.split(","):
                pair = pair.strip()
                if pair:
                    k_s, v_s = pair.split(":", 1)
                    dom_w[int(k_s.strip())] = float(v_s.strip())
        else:
            dom_w = {int(k): float(v) for k, v in (data_cfg.get("domain_weights") or {}).items()}

        train_dom_w: Optional[dict[int, float]] = (
            dom_w if (args.domain_weights or not bin_prefix.startswith("sft")) else None
        )
        train_seed = args.seed + resume_salt + dist_ctx.rank * 997
        train_loader = build_static_grid_dataloader(
            bin_path=train_bin,
            idx_path=train_idx,
            grid_lanes=cfg.grid_lanes,
            grid_bytes=cfg.grid_bytes,
            domain_weights=train_dom_w or None,
            num_batches=None,
            seed=train_seed,
        )
        train_iter: Iterator[StaticGridBatch] = iter(train_loader)
        if dist_ctx.is_primary:
            print(
                f"[Data] Continuous full-corpus stream enabled (num_batches=None, start_step={start_step}, "
                f"seed={train_seed}, domain_weights={train_dom_w or 'natural'})",
                flush=True,
            )

        replay_prob = float(args.replay_prob if args.replay_prob is not None else data_cfg.get("replay_prob", 0.0))
        replay_loader = None
        replay_iter: Optional[Iterator[StaticGridBatch]] = None
        if args.replay_data_dir and replay_prob > 0.0:
            r_dir = Path(args.replay_data_dir)
            if (r_dir / "train.bin").exists() and (r_dir / "train.idx").exists():
                replay_dom_w = {int(k): float(v) for k, v in (data_cfg.get("replay_domain_weights") or {}).items()}
                eff_replay_dom_w = replay_dom_w or dom_w or None
                replay_loader = build_static_grid_dataloader(
                    bin_path=r_dir / "train.bin",
                    idx_path=r_dir / "train.idx",
                    grid_lanes=cfg.grid_lanes,
                    grid_bytes=cfg.grid_bytes,
                    domain_weights=eff_replay_dom_w,
                    num_batches=None,
                    seed=args.seed + 54321 + resume_salt + dist_ctx.rank * 997,
                )
                replay_iter = iter(replay_loader)

        anneal_loaders: list[Any] = []
        anneal_iters: list[Iterator[StaticGridBatch]] = []
        anneal_raw_sizes: list[float] = []
        anneal_names: list[str] = []
        if args.anneal_cap_dir and anneal_cap_prob > 0.0:
            cap_dir = Path(args.anneal_cap_dir)
            if cap_dir.is_dir():
                for c_idx, c_bin in enumerate(sorted(cap_dir.glob("cap_*_train.bin"))):
                    c_idx_p = c_bin.with_suffix(".idx")
                    if c_idx_p.is_file() and c_bin.stat().st_size > 0:
                        shard_key = c_bin.stem[:-6] if c_bin.stem.endswith("_train") else c_bin.stem
                        cap_dom_w: Optional[dict[int, float]] = None
                        if dom_w:
                            # Restrict capability shards strictly to configured training domains (e.g. EN+Formal+Python)
                            # while preserving each shard's natural intra-domain proportions!
                            idx_mm = np.memmap(c_idx_p, dtype=IDX_DTYPE, mode="r")
                            lids, cnts = np.unique(idx_mm["lang_id"], return_counts=True)
                            del idx_mm
                            cap_dom_w = {
                                int(l): float(c) for l, c in zip(lids.tolist(), cnts.tolist()) if int(l) in dom_w and int(c) > 0
                            }
                            if not cap_dom_w:
                                continue
                        c_ld = build_static_grid_dataloader(
                            bin_path=c_bin,
                            idx_path=c_idx_p,
                            grid_lanes=cfg.grid_lanes,
                            grid_bytes=cfg.grid_bytes,
                            domain_weights=cap_dom_w,
                            num_batches=None,
                            seed=args.seed + 88001 + resume_salt + c_idx * 131 + dist_ctx.rank * 997,
                        )
                        anneal_loaders.append(c_ld)
                        anneal_iters.append(iter(c_ld))
                        anneal_raw_sizes.append(float(c_bin.stat().st_size))
                        anneal_names.append(shard_key)
                anneal_weights = compute_anneal_shard_weights(anneal_names, anneal_raw_sizes)
                if anneal_loaders and dist_ctx.is_primary:
                    a_tot = sum(anneal_weights) or 1.0
                    a_desc = ", ".join(f"{nm}={w / a_tot:.2f}" for nm, w in zip(anneal_names, anneal_weights))
                    print(
                        f"[Anneal] Loaded {len(anneal_loaders)} high-density capability shards from {cap_dir} "
                        f"(max_prob={anneal_cap_prob:.2f} during final {decay_frac * 100:.0f}% WSD cooldown; "
                        f"shares: {a_desc})",
                        flush=True,
                    )
        else:
            anneal_weights = []

        sft_cap_loaders: list[Any] = []
        sft_cap_iters: list[Iterator[StaticGridBatch]] = []
        sft_cap_weights: list[float] = []
        sft_cap_names: list[str] = []
        if args.sft_cap_dir and sft_cap_prob > 0.0:
            s_cap_dir = Path(args.sft_cap_dir)
            explicit_w: dict[str, float] = {}
            if isinstance(sft_cap_weights_raw, dict):
                explicit_w = {str(k).strip(): float(v) for k, v in sft_cap_weights_raw.items() if float(v) > 0.0}
            elif isinstance(sft_cap_weights_raw, str) and sft_cap_weights_raw.strip():
                for pair in sft_cap_weights_raw.split(","):
                    pair = pair.strip()
                    if ":" in pair:
                        k_s, v_s = pair.split(":", 1)
                        val_w = float(v_s.strip())
                        if val_w > 0.0:
                            explicit_w[k_s.strip()] = val_w
            if s_cap_dir.is_dir():
                for s_idx, c_bin in enumerate(sorted(s_cap_dir.glob("cap_*_train.bin"))):
                    c_idx_p = c_bin.with_suffix(".idx")
                    if not (c_idx_p.is_file() and c_bin.stat().st_size > 0):
                        continue
                    shard_key = c_bin.stem[:-6] if c_bin.stem.endswith("_train") else c_bin.stem
                    if explicit_w and shard_key not in explicit_w:
                        continue
                    cap_dom_w = None
                    if dom_w:
                        idx_mm = np.memmap(c_idx_p, dtype=IDX_DTYPE, mode="r")
                        lids, cnts = np.unique(idx_mm["lang_id"], return_counts=True)
                        del idx_mm
                        cap_dom_w = {
                            int(l): float(c) for l, c in zip(lids.tolist(), cnts.tolist()) if int(l) in dom_w and int(c) > 0
                        }
                        if not cap_dom_w:
                            continue
                    c_ld = build_static_grid_dataloader(
                        bin_path=c_bin,
                        idx_path=c_idx_p,
                        grid_lanes=cfg.grid_lanes,
                        grid_bytes=cfg.grid_bytes,
                        domain_weights=cap_dom_w,
                        num_batches=None,
                        seed=args.seed + 99001 + resume_salt + s_idx * 137 + dist_ctx.rank * 997,
                    )
                    sft_cap_loaders.append(c_ld)
                    sft_cap_iters.append(iter(c_ld))
                    sft_cap_weights.append(float(explicit_w[shard_key]) if explicit_w else float(c_bin.stat().st_size))
                    sft_cap_names.append(shard_key)
                if sft_cap_loaders and dist_ctx.is_primary:
                    w_tot = sum(sft_cap_weights)
                    mix_desc = ", ".join(
                        f"{nm}={sft_cap_prob * w / w_tot:.2f}" for nm, w in zip(sft_cap_names, sft_cap_weights)
                    )
                    print(
                        f"[SFT Mix] Loaded {len(sft_cap_loaders)} constant capability shards from {s_cap_dir} "
                        f"(total_cap_prob={sft_cap_prob:.2f}: {mix_desc}; replay={replay_prob:.2f})",
                        flush=True,
                    )

        is_sft_primary = str(args.bin_prefix).startswith(("sft_", "agent_"))
        batch_nat_queue: deque[bool] = deque()

        def next_batch_cpu() -> StaticGridBatch:
            nonlocal train_iter, replay_iter
            r_draw = mix_rng.random()
            eff_anneal_prob = (
                wsd_anneal_cap_prob(current_step_ref[0], total_steps, warmup_steps, decay_frac, anneal_cap_prob)
                if anneal_loaders
                else 0.0
            )
            eff_sft_cap_prob = sft_cap_prob if sft_cap_loaders else 0.0
            is_natural_batch = False
            if replay_iter is not None and replay_loader is not None and r_draw < replay_prob:
                is_natural_batch = True
                try:
                    batch = next(replay_iter)
                except StopIteration:
                    replay_iter = iter(replay_loader)
                    batch = next(replay_iter)
            elif sft_cap_loaders and r_draw < (replay_prob + eff_sft_cap_prob):
                chosen = mix_rng.choices(range(len(sft_cap_loaders)), weights=sft_cap_weights, k=1)[0]
                try:
                    batch = next(sft_cap_iters[chosen])
                except StopIteration:
                    sft_cap_iters[chosen] = iter(sft_cap_loaders[chosen])
                    batch = next(sft_cap_iters[chosen])
            elif anneal_loaders and r_draw < (replay_prob + eff_sft_cap_prob + eff_anneal_prob):
                chosen = mix_rng.choices(range(len(anneal_loaders)), weights=anneal_weights, k=1)[0]
                try:
                    batch = next(anneal_iters[chosen])
                except StopIteration:
                    anneal_iters[chosen] = iter(anneal_loaders[chosen])
                    batch = next(anneal_iters[chosen])
            else:
                is_natural_batch = not is_sft_primary
                try:
                    batch = next(train_iter)
                except StopIteration:
                    train_iter = iter(train_loader)
                    batch = next(train_iter)
            eff_ep_prob = wsd_episodic_mix_prob(
                current_step_ref[0], total_steps, warmup_steps, decay_frac, episodic_mix_prob
            )
            if eff_ep_prob > 0.0:
                ep_seed_counter[0] += 1
                batch = inject_episodic_lanes(
                    batch,
                    eff_ep_prob,
                    seed=args.seed + 31337 + dist_ctx.rank * 10007 + ep_seed_counter[0],
                )
            batch_nat_queue.append(is_natural_batch)
            return batch

        val_exists = val_bin.exists() and val_idx.exists()
        if val_exists:
            # Materialize fixed CPU validation batches ONCE at startup (exhausting generator cleanly -> 0 lingering mmaps!)
            _val_n = 2 if args.smoke else 8
            _val_cached = list(
                build_static_grid_dataloader(
                    bin_path=val_bin,
                    idx_path=val_idx,
                    grid_lanes=cfg.grid_lanes,
                    grid_bytes=cfg.grid_bytes,
                    domain_weights=train_dom_w or None,
                    num_batches=_val_n,
                    seed=args.seed + 12345 + dist_ctx.rank * 997,
                )
            )

            def val_iter_fn():
                return iter(_val_cached)
        else:
            def val_iter_fn():
                yield make_synthetic_batch(cfg.grid_lanes, cfg.grid_bytes, args.seed + 999 + dist_ctx.rank * 997)
    else:
        step_counter = [0]
        batch_nat_queue = deque()

        def next_batch_cpu() -> StaticGridBatch:
            step_counter[0] += 1
            batch = make_synthetic_batch(
                cfg.grid_lanes, cfg.grid_bytes, args.seed + dist_ctx.rank * 100003 + step_counter[0]
            )
            eff_ep_prob = wsd_episodic_mix_prob(
                current_step_ref[0], total_steps, warmup_steps, decay_frac, episodic_mix_prob
            )
            if eff_ep_prob > 0.0:
                ep_seed_counter[0] += 1
                batch = inject_episodic_lanes(
                    batch,
                    eff_ep_prob,
                    seed=args.seed + 31337 + dist_ctx.rank * 10007 + ep_seed_counter[0],
                )
            batch_nat_queue.append(True)
            return batch

        def val_iter_fn():
            for i in range(2):
                yield make_synthetic_batch(cfg.grid_lanes, cfg.grid_bytes, args.seed + 10000 + dist_ctx.rank * 997 + i)

    prefetcher = AsyncBatchPrefetcher(device=device, enabled=(device.type == "cuda"))
    prefetcher.prefetch(next_batch_cpu)

    wb_cli_en = False if (args.smoke or not dist_ctx.is_primary) else args.wandb
    wb_settings = resolve_wandb_settings(
        yaml_wandb_cfg=raw.get("wandb") or {},
        cli_enabled=wb_cli_en,
        cli_project=args.wandb_project,
    )
    tracker = WandbTracker(
        **wb_settings,
        is_primary=dist_ctx.is_primary,
        logs_dir=out_dir / "logs",
        config_payload={"model": cfg.to_dict(), "params": p_stats},
    )
    tracker.start()

    model.train()
    bytes_per_step = cfg.grid_lanes * cfg.grid_bytes * grad_accum * dist_ctx.world_size
    t_run_start = time.perf_counter()
    t_log = t_run_start
    steps_since_log = 0
    last_completed_step = start_step
    saved_at_wallclock = False
    max_wall_sec = float(args.max_wall_hours) * 3600.0 if args.max_wall_hours > 0.0 else 0.0

    for step in range(start_step, total_steps):
        lr_mult = wsd_lr_multiplier(step, total_steps, warmup_steps, decay_frac, min_lr_ratio)
        for pg in optimizer.param_groups:
            pg["lr"] = pg["base_lr"] * lr_mult

        optimizer.zero_grad(set_to_none=True)
        accum_counts: Optional[list[torch.Tensor]] = None
        accum_rate = torch.zeros((), device=device, dtype=torch.float32)
        accum_surp_mean = torch.zeros((), device=device, dtype=torch.float32)
        accum_surp_std = torch.zeros((), device=device, dtype=torch.float32)
        accum_nat_count = torch.zeros((), device=device, dtype=torch.float32)
        accum_churn_mean: Optional[torch.Tensor] = None
        accum_churn_std: Optional[torch.Tensor] = None
        accum_churn_count: Optional[torch.Tensor] = None
        last_deep_arousal: Optional[list[Optional[torch.Tensor]]] = None
        last_deep_mask: Optional[torch.Tensor] = None
        last_out = None
        last_nat_out = None

        for micro in range(grad_accum):
            current_step_ref[0] = step
            batch_dev = prefetcher.pop_or_fetch(next_batch_cpu)
            is_nat_micro = batch_nat_queue.popleft() if batch_nat_queue else True
            if micro + 1 < grad_accum or step + 1 < total_steps:
                current_step_ref[0] = step if (micro + 1 < grad_accum) else (step + 1)
                prefetcher.prefetch(next_batch_cpu)

            # DDP-synchronized loop depth R and intermediate Ouro auxiliary exit depth (identical across all ranks!)
            r_step = sample_loop_steps_for_step(cfg, args.seed, step, micro) if cfg.has_loop_core else None
            r_aux = (
                sample_aux_exit_for_step(cfg, args.seed, step, micro, r_step)
                if (r_step is not None and cfg.has_loop_core)
                else None
            )

            with amp_autocast(device, dtype=(amp_dtype or torch.bfloat16), enabled=(amp_dtype is not None)):
                out = model(batch_dev, use_checkpoint=use_ckpt, loop_steps=r_step, aux_exit_step=r_aux)
                scaled_loss = out.loss_total / float(grad_accum)
            if use_fp16:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            last_out = out
            if is_nat_micro:
                last_nat_out = out
            if any(a is not None for a in out.arousal_deep):
                last_deep_arousal = out.arousal_deep
                last_deep_mask = out.seg_map.seg_valid

            if accum_counts is None:
                accum_counts = [c.detach().clone() for c in out.expert_counts]
            else:
                for i, c in enumerate(out.expert_counts):
                    accum_counts[i] = accum_counts[i] + c.detach()

            # Protect patcher `s_ema / b_rate / tau_base_top2` from low-entropy synthetic cap/SFT batches!
            if is_nat_micro:
                accum_nat_count = accum_nat_count + 1.0
                br = out.metrics_tensors.get("boundary_rate")
                if br is not None:
                    accum_rate = accum_rate + br.detach().float()
                if cfg.uses_reflex_surprise:
                    accum_surp_mean = accum_surp_mean + out.surp_mean_batch.detach().float()
                    accum_surp_std = accum_surp_std + out.surp_std_batch.detach().float()
            if out.has_churn_stats:
                cc_val = out.churn_count_batch.detach().float()
                cm_val = out.churn_mean_batch.detach().float() * cc_val
                cs_val = out.churn_std_batch.detach().float() * cc_val
                accum_churn_mean = cm_val.clone() if accum_churn_mean is None else (accum_churn_mean + cm_val)
                accum_churn_std = cs_val.clone() if accum_churn_std is None else (accum_churn_std + cs_val)
                accum_churn_count = cc_val.clone() if accum_churn_count is None else (accum_churn_count + cc_val)

        if accum_churn_count is not None and accum_churn_mean is not None and accum_churn_std is not None:
            denom_cc = accum_churn_count.clamp_min(1.0)
            accum_churn_mean = accum_churn_mean / denom_cc
            accum_churn_std = accum_churn_std / denom_cc

        if dist_ctx.world_size > 1:
            all_reduce_gradients_coalesced(
                [p for p in model.parameters() if p.requires_grad],
                dist_ctx,
                use_bf16_comm=use_bf16,
            )
            if accum_counts is not None:
                for c in accum_counts:
                    if c.numel() > 0:
                        sync_tensor_avg_(c, dist_ctx)
            sync_tensor_avg_(accum_nat_count, dist_ctx)
            sync_tensor_avg_(accum_rate, dist_ctx)
            sync_tensor_avg_(accum_surp_mean, dist_ctx)
            sync_tensor_avg_(accum_surp_std, dist_ctx)
            if accum_churn_mean is not None and accum_churn_std is not None:
                sync_tensor_avg_(accum_churn_mean, dist_ctx)
                sync_tensor_avg_(accum_churn_std, dist_ctx)

        has_nat_stats = float(accum_nat_count.item()) > 0.0
        if has_nat_stats:
            rate_avg: Optional[torch.Tensor] = accum_rate / accum_nat_count.clamp_min(1e-6)
            surp_mean_avg: Optional[torch.Tensor] = (
                (accum_surp_mean / accum_nat_count.clamp_min(1e-6)) if cfg.uses_reflex_surprise else None
            )
            surp_std_avg: Optional[torch.Tensor] = (
                (accum_surp_std / accum_nat_count.clamp_min(1e-6)) if cfg.uses_reflex_surprise else None
            )
        else:
            rate_avg = None
            surp_mean_avg = None
            surp_std_avg = None
        step_freeze_patcher = bool(freeze_patcher_stats or (not has_nat_stats))

        if use_fp16:
            scaler.unscale_(optimizer)

        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                cfg.grad_clip_norm,
            )
        )
        loss_ok = bool(last_out is not None and torch.isfinite(last_out.loss_total.detach()).all().item())
        if use_fp16:
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            opt_stepped = scaler.get_scale() >= scale_before
        elif math.isfinite(grad_norm) and loss_ok:
            optimizer.step()
            opt_stepped = True
        else:
            if dist_ctx.is_primary:
                print(
                    f"[WARN] Non-finite step (grad_norm={grad_norm}, loss_ok={loss_ok}) at step {step + 1}; skipping optimizer.step()",
                    flush=True,
                )
            optimizer.zero_grad(set_to_none=True)
            opt_stepped = False

        assert last_out is not None
        if opt_stepped:
            model.post_optimizer_step(
                last_nat_out if last_nat_out is not None else last_out,
                expert_counts_override=accum_counts,
                boundary_rate_override=rate_avg,
                surp_mean_override=surp_mean_avg,
                surp_std_override=surp_std_avg,
                churn_mean_override=accum_churn_mean,
                churn_std_override=accum_churn_std,
                churn_count_override=accum_churn_count,
                arousal_deep_override=last_deep_arousal,
                arousal_deep_mask_override=last_deep_mask,
                freeze_patcher_stats=step_freeze_patcher,
            )
            if dist_ctx.world_size > 1 and not step_freeze_patcher:
                for layer in model.all_unique_layers:
                    sync_tensor_avg_(layer.moe.tau_base_top2, dist_ctx)
                    sync_tensor_avg_(layer.moe.tau_deep_skip, dist_ctx)
                    sync_tensor_avg_(layer.moe.tau_deep_top2, dist_ctx)

        steps_since_log += 1
        last_completed_step = step + 1

        if (step + 1) % log_every == 0 or step == start_step or (step + 1) == total_steps or args.smoke:
            synchronize(device)
            dt = max(time.perf_counter() - t_log, 1e-6)
            metrics = last_out.materialize_metrics()
            if dist_ctx.world_size > 1:
                metrics = all_reduce_metrics_dict(metrics, dist_ctx, device)
            kb_s = (bytes_per_step * steps_since_log / 1024.0) / dt
            metrics["grad_norm"] = grad_norm
            metrics["lr"] = optimizer.param_groups[0]["lr"]
            metrics["kb_per_sec"] = kb_s
            if dist_ctx.is_primary:
                ep_log = ""
                if cfg.use_episodic_bank:
                    ep_log = (
                        f" ep(m={metrics['ep_attn_mass']:.2f},ow={metrics['ep_overwrite_rate']:.2f},"
                        f"sal={metrics['ep_mean_sal']:.2f})"
                    )
                if cfg.has_loop_core:
                    r_log = (
                        f" R={int(round(metrics['loop_steps']))}(top0={metrics['deep_top0_ratio']:.2f})"
                        if cfg.loop_deep_top0_moe
                        else f" R={int(round(metrics['loop_steps']))}(full)"
                    )
                else:
                    r_log = ""
                print(
                    f"step {step + 1:5d}/{total_steps} | loss={metrics['loss_total']:.4f} "
                    f"bpb={metrics['bpb']:.3f} fast={metrics['fast_bpb']:.2f}{r_log} "
                    f"drop={metrics['moe_drop_rate']:.3f} top2={metrics['high_surp_ratio']:.2f}{ep_log} "
                    f"rate={metrics['boundary_rate']:.3f} ovf={metrics['overflow_byte_ratio']:.4f} "
                    f"gnorm={grad_norm:.2f} | {kb_s:.1f} KB/s",
                    flush=True,
                )
                tracker.log_train_step(
                    step=step + 1,
                    stage_id=1,
                    metrics={
                        "loss_total": metrics["loss_total"],
                        "loss_lang": metrics["loss_lang"],
                        "loss_rate": metrics["loss_ratio"],
                        "spike_rate": metrics["boundary_rate"],
                        "grad_norm": grad_norm,
                    },
                    applied_lrs={"v6": optimizer.param_groups[0]["lr"]},
                    kb_per_sec=kb_s,
                    total_steps=total_steps,
                )
            t_log = time.perf_counter()
            steps_since_log = 0

        if (step + 1) % eval_every == 0 or (step + 1) == total_steps:
            val_m = evaluate_v6(
                model,
                val_iter_fn,
                device,
                amp_dtype,
                num_batches=2 if args.smoke else 8,
                eval_loop_depths=(1, 2, 4) if args.smoke else eval_depths,
                run_episodic_probe=True,
                seed=args.seed + step,
            )
            if dist_ctx.world_size > 1:
                val_m = all_reduce_metrics_dict(val_m, dist_ctx, device)
            if dist_ctx.is_primary:
                keys_show = ["val_bpb", "val_fast_bpb", "val_boundary_rate", "val_overflow_byte_ratio"]
                keys_show += [k for k in val_m if k.startswith("val_bpb_R")]
                keys_show += ["val_ep_ow_bpb", "val_ep_chat_bpb", "val_ep_ow_mass", "val_ep_attn_mass"]
                shown = [f"{k}={val_m[k]:.4f}" for k in keys_show if k in val_m]
                print(f"  [eval @ {step + 1}] " + " ".join(shown), flush=True)

        if dist_ctx.is_primary and (step + 1) % save_every == 0:
            ckpt = save_checkpoint(
                out_dir,
                model,
                optimizer,
                step + 1,
                cfg,
                tag="latest",
                scaler=scaler,
                export_safetensors=False,
                strict=False,
            )
            if ckpt is not None:
                print(f"  [saved] {ckpt}", flush=True)

        if max_wall_sec > 0.0:
            local_hit = (time.perf_counter() - t_run_start) >= max_wall_sec
            hit = sync_bool_any(local_hit, dist_ctx, device) if dist_ctx.world_size > 1 else local_hit
            if hit:
                if dist_ctx.is_primary:
                    ckpt = save_checkpoint(
                        out_dir,
                        model,
                        optimizer,
                        step + 1,
                        cfg,
                        tag="latest",
                        scaler=scaler,
                        export_safetensors=True,
                        strict=True,
                    )
                    print(f"[WallClock] Reached {args.max_wall_hours:.2f}h limit at step {step + 1}; saved {ckpt}.", flush=True)
                saved_at_wallclock = True
                break

    final_step = min(total_steps, last_completed_step)
    if dist_ctx.is_primary:
        if not saved_at_wallclock:
            save_checkpoint(
                out_dir,
                model,
                optimizer,
                final_step,
                cfg,
                tag="latest",
                scaler=scaler,
                export_safetensors=True,
                strict=True,
            )
        if final_step >= total_steps:
            save_checkpoint(
                out_dir,
                model,
                optimizer,
                final_step,
                cfg,
                tag="final",
                scaler=scaler,
                export_safetensors=True,
                strict=True,
            )
        (out_dir / "summary.json").write_text(json.dumps(p_stats, indent=2), encoding="utf-8")
    tracker.finish()
    if dist_ctx.world_size > 1:
        dist_barrier(dist_ctx)


def main() -> None:
    ap = argparse.ArgumentParser(description="DCPA v6 Brain-Native 1-Stage Trainer")
    ap.add_argument("--config", type=str, default="configs/v6/dcpa_v6_48m.yaml")
    ap.add_argument("--preset", type=str, default=None, choices=tuple(V6_PRESETS))
    ap.add_argument("--device", type=str, default="auto", help="auto | cuda | cuda:N | mps | cpu")
    ap.add_argument("--data-dir", type=str, default="artifacts/data")
    ap.add_argument("--bin-prefix", type=str, default=None)
    ap.add_argument("--domain-weights", type=str, default=None)
    ap.add_argument("--replay-data-dir", type=str, default=None)
    ap.add_argument("--replay-prob", type=float, default=None)
    ap.add_argument("--anneal-cap-dir", type=str, default=None, help="Directory with cap_*_train.bin shards mixed in during WSD decay")
    ap.add_argument("--anneal-cap-prob", type=float, default=None, help="Target capability shard mix prob during final WSD decay (e.g. 0.45)")
    ap.add_argument("--sft-cap-dir", type=str, default=None, help="Directory with cap_*_train.bin shards mixed constantly throughout SFT")
    ap.add_argument("--sft-cap-prob", type=float, default=None, help="Constant SFT capability shard mix prob (e.g. 0.55)")
    ap.add_argument(
        "--sft-cap-weights",
        type=str,
        default=None,
        help="Optional comma-separated shard weights, e.g. 'cap_agent_long:0.36,cap_toolcall:0.27,cap_instruct:0.27,cap_brain_stress:0.10'",
    )
    ap.add_argument("--episodic-mix-prob", type=float, default=None, help="Online long-range binding/overwrite episode fraction (e.g. 0.03)")
    ap.add_argument("--out-dir", type=str, default="artifacts/v6_run")
    ap.add_argument("--resume", type=str, default="auto")
    ap.add_argument("--init-from", type=str, default=None)
    ap.add_argument("--freeze-patcher-stats", dest="freeze_patcher_stats", action="store_true", default=None)
    ap.add_argument("--no-freeze-patcher-stats", dest="freeze_patcher_stats", action="store_false")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--total-steps", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--amp", type=str, default=None, choices=("auto", "fp32", "bf16", "fp16"))
    ap.add_argument("--grid-lanes", type=int, default=None)
    ap.add_argument("--grid-bytes", type=int, default=None)
    ap.add_argument("--grid-segs", type=int, default=None)
    ap.add_argument("--patcher-mode", type=str, default=None, choices=("fixed", "cosine", "surprise", "surprise_hybrid"))
    ap.add_argument("--episodic-bank", dest="use_episodic_bank", action="store_true", default=None)
    ap.add_argument("--no-episodic-bank", dest="use_episodic_bank", action="store_false")
    ap.add_argument("--loop-deep-top0", dest="loop_deep_top0", action="store_true", default=None)
    ap.add_argument("--no-loop-deep-top0", dest="loop_deep_top0", action="store_false")
    ap.add_argument("--eval-loop-depths", type=str, default="1,2,3,4,6", help="Comma-separated R values for Gate 2 test-time scaling eval")
    ap.add_argument("--max-wall-hours", type=float, default=0.0)
    ap.add_argument("--wandb", dest="wandb", action="store_true", default=None)
    ap.add_argument("--no-wandb", dest="wandb", action="store_false")
    ap.add_argument("--wandb-project", type=str, default=None)
    ap.add_argument("--compile", action="store_true", default=None)
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    ap.add_argument("--grad-checkpoint", action="store_true", default=None)
    ap.add_argument("--smoke", action="store_true", help="Fast synthetic 4-step end-to-end smoke test")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    dist_ctx, dist_inited = init_distributed_context(preferred_device=args.device)
    try:
        _run_training(args, dist_ctx)
    finally:
        cleanup_distributed_context(dist_inited)


if __name__ == "__main__":
    main()
