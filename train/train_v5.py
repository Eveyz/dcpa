"""Minimal 1-Stage End-to-End Trainer for DCPA v5 (`DCPAModelV5`).

Features:
  - Single end-to-end training stage (zero 5-stage freeze/unfreeze choreography!).
  - Two clean losses: Next-Byte CE (`loss_lang`) + H-Net Ratio Balance (`loss_ratio`).
  - Reuses existing `.bin` / `.idx` / `.loss_mask.bin` datasets via `StaticGridByteDataset`.
  - WSD learning rate schedule, gradient accumulation, AMP (`utils/device.py`), optional `torch.compile`,
    distributed DDP (`utils/distributed.py`), W&B logging, and safetensors checkpoint export.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterator, Optional

import torch
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAIN_PY = _REPO_ROOT / "dcpa-train-py"
for _p in (str(_REPO_ROOT), str(_TRAIN_PY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data.ragged_dataloader import StaticGridByteDataset, build_static_grid_dataloader
from dcpa.compile_utils import get_clean_state_dict
from dcpa.interfaces import DCPAV5Config, StaticGridBatch
from dcpa.model_v5 import DCPAModelV5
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


def load_v5_config_from_yaml(path: str | Path, preset_override: Optional[str] = None) -> tuple[DCPAV5Config, dict[str, Any]]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {path}")

    preset_name = (preset_override or str(raw.get("preset", "v5_48m"))).strip()
    presets = {
        "v5_micro": DCPAV5Config.v5_micro,
        "v5_micro_surprise": DCPAV5Config.v5_micro_surprise,
        "v5_22m": DCPAV5Config.v5_22m,
        "v5_22m_surprise": DCPAV5Config.v5_22m_surprise,
        "v5_48m": DCPAV5Config.v5_48m,
        "v5_48m_surprise": DCPAV5Config.v5_48m_surprise,
        "v5_200m": DCPAV5Config.v5_200m,
        "v5_200m_surprise": DCPAV5Config.v5_200m_surprise,
        "v5_500m": DCPAV5Config.v5_500m,
        "v5_500m_surprise": DCPAV5Config.v5_500m_surprise,
        "v5_smollm2_1p7b_dense": DCPAV5Config.v5_smollm2_1p7b_dense,
        "v5_smollm2_1p7b_moe": DCPAV5Config.v5_smollm2_1p7b_moe,
        "v5_llama32_1b_dense": DCPAV5Config.v5_llama32_1b_dense,
        "v5_smollm3_3b_dense": DCPAV5Config.v5_smollm3_3b_dense,
        "v5_smollm3_3b_moe": DCPAV5Config.v5_smollm3_3b_moe,
        "v5_qwen3_8b_dense": DCPAV5Config.v5_qwen3_8b_dense,
        "v5_qwen3_8b_moe": DCPAV5Config.v5_qwen3_8b_moe,
    }
    if preset_name not in presets:
        raise ValueError(f"Unknown DCPA v5 preset: {preset_name!r}")

    cfg_dict = presets[preset_name]().to_dict()
    if preset_override is None or preset_override.strip() == str(raw.get("preset", "")).strip():
        for k, v in (raw.get("model") or {}).items():
            if k in cfg_dict:
                cfg_dict[k] = v
    if isinstance(cfg_dict.get("swa_layer_indices"), list):
        cfg_dict["swa_layer_indices"] = tuple(int(x) for x in cfg_dict["swa_layer_indices"])
    return DCPAV5Config(**cfg_dict), raw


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


def save_checkpoint(
    out_dir: Path,
    model: DCPAModelV5,
    optimizer: torch.optim.Optimizer,
    step: int,
    cfg: DCPAV5Config,
    tag: str = "latest",
    scaler: Optional[torch.amp.GradScaler] = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"ckpt_{tag}.pt"
    tmp_path = out_dir / f".ckpt_{tag}.pt.tmp"
    payload: dict[str, Any] = {
        "step": step,
        "config": cfg.to_dict(),
        "model": get_clean_state_dict(model),
        "optimizer": optimizer.state_dict(),
    }
    if scaler is not None and scaler.is_enabled():
        payload["grad_scaler"] = scaler.state_dict()
    torch.save(payload, tmp_path)
    os.replace(tmp_path, ckpt_path)
    cfg.save_json(out_dir / "config.json")
    # Also export lightweight ~106 MB FP16 weights_only safetensors for easy Kaggle download/backup
    try:
        from safetensors.torch import save_file as st_save_file

        st_tensors = {
            k: (v.detach().to("cpu", dtype=torch.float16).contiguous().clone() if v.is_floating_point() else v.detach().cpu().contiguous().clone())
            for k, v in payload["model"].items()
        }
        st_tmp = out_dir / f".weights_{tag}_fp16.safetensors.tmp"
        st_dst = out_dir / f"weights_{tag}_fp16.safetensors"
        st_save_file(st_tensors, str(st_tmp))
        os.replace(st_tmp, st_dst)
    except Exception:
        pass
    return ckpt_path


@torch.no_grad()
def evaluate_bpb(
    model: DCPAModelV5,
    val_iter_fn,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    num_batches: int = 8,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    n = 0
    for batch in val_iter_fn():
        if n >= num_batches:
            break
        batch_dev = batch.to(device, non_blocking=(device.type == "cuda"))
        with amp_autocast(device, dtype=(amp_dtype or torch.bfloat16), enabled=(amp_dtype is not None)):
            out = model(batch_dev, use_checkpoint=False)
        m = out.materialize_metrics()
        for k, v in m.items():
            totals[k] = totals.get(k, 0.0) + v
        n += 1
    model.train()
    return {f"val_{k}": v / max(n, 1) for k, v in totals.items()}


def _run_training(args: argparse.Namespace, dist_ctx) -> None:
    if dist_ctx.is_distributed and dist_ctx.backend == "nccl":
        device = torch.device("cuda", dist_ctx.local_rank)
    else:
        device = get_device(preferred=args.device)
    seed_everything(args.seed + dist_ctx.rank)

    if args.smoke and args.preset is None:
        cfg = DCPAV5Config.v5_micro()
        raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) if Path(args.config).exists() else {}
    else:
        cfg, raw = load_v5_config_from_yaml(args.config, preset_override=args.preset)

    cfg_ov: dict[str, Any] = {}
    if args.grid_lanes is not None:
        cfg_ov["grid_lanes"] = args.grid_lanes
    if args.grid_bytes is not None:
        cfg_ov["grid_bytes"] = args.grid_bytes
    if args.grid_segs is not None:
        cfg_ov["grid_segs"] = args.grid_segs
    if args.patcher_mode is not None:
        cfg_ov["patcher_mode"] = args.patcher_mode
    if args.surprise_memory is not None:
        cfg_ov["use_surprise_memory"] = bool(args.surprise_memory)
    if args.surprise_adaptive_moe is not None:
        cfg_ov["use_surprise_adaptive_moe"] = bool(args.surprise_adaptive_moe)
    if args.top_k_surprise is not None:
        cfg_ov["top_k_surprise"] = int(args.top_k_surprise)
    if args.surprise_moe_threshold is not None:
        cfg_ov["surprise_moe_threshold"] = float(args.surprise_moe_threshold)
    if args.lambda_fast_ce is not None:
        cfg_ov["lambda_fast_ce"] = float(args.lambda_fast_ce)
    if args.lr is not None:
        cfg_ov["lr"] = float(args.lr)
    if cfg_ov:
        merged = {**cfg.to_dict(), **cfg_ov}
        if isinstance(merged.get("swa_layer_indices"), list):
            merged["swa_layer_indices"] = tuple(int(x) for x in merged["swa_layer_indices"])
        cfg = DCPAV5Config(**merged)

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

    total_steps = 4 if args.smoke else int(args.total_steps or tr_cfg.get("total_steps", 10000))
    warmup_steps = 1 if args.smoke else int(tr_cfg.get("warmup_steps", 400))
    decay_frac = float(tr_cfg.get("wsd_decay_fraction", 0.18))
    min_lr_ratio = float(tr_cfg.get("min_lr_ratio", 0.05))
    grad_accum = 1 if args.smoke else int(args.grad_accum or hw_cfg.get("grad_accum_steps", 1))
    use_ckpt = bool(hw_cfg.get("grad_checkpoint", False) if args.grad_checkpoint is None else args.grad_checkpoint)
    use_compile = bool(hw_cfg.get("compile_model", False) if args.compile is None else args.compile) and (not args.smoke)
    eval_every = 2 if args.smoke else int(tr_cfg.get("eval_every_steps", 500))
    save_every = 4 if args.smoke else int(tr_cfg.get("save_every_steps", 1000))
    log_every = max(1, int((raw.get("wandb") or {}).get("log_every_steps", 10)))

    model = DCPAModelV5(cfg).to(device)
    train_scope = str(args.train_scope or tr_cfg.get("train_scope", "all")).strip()
    freeze_patcher_stats = bool(
        tr_cfg.get("freeze_patcher_stats", False) if args.freeze_patcher_stats is None else args.freeze_patcher_stats
    )
    trainable_n, total_n = model.apply_train_scope(train_scope)
    if dist_ctx.is_primary and train_scope != "all":
        print(
            f"[Scope] train_scope={train_scope} -> trainable={trainable_n:,} / {total_n:,} "
            f"({100.0 * trainable_n / max(total_n, 1):.2f}%)",
            flush=True,
        )
    opt_kw: dict[str, Any] = {"betas": (0.9, 0.95), "eps": 1e-8}
    if device.type == "cuda":
        opt_kw["fused"] = True
    optimizer = torch.optim.AdamW(model.parameter_groups(), **opt_kw)

    # Auto-resume from existing v5 checkpoint when available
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
        if dist_ctx.is_primary:
            print(f"[Resume] Loaded v5 checkpoint {resume_path} at step {start_step}", flush=True)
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
        start_step = 0
        if dist_ctx.is_primary:
            print(
                f"[InitFrom] Loaded weights-only {init_path} -> step=0 (lr={cfg.lr:g}, fresh AdamW)",
                flush=True,
            )

    if dist_ctx.world_size > 1:
        broadcast_model_state(model, dist_ctx)

    p_stats = model.count_parameters()
    state_kb = model.init_stream_state(1, device=device).state_bytes() / 1024.0
    if dist_ctx.is_primary:
        surp_desc = (
            f"mode={cfg.patcher_mode}"
            + (" +surp_mem" if cfg.use_surprise_memory else "")
            + (f" +surp_moe({cfg.top_k_experts}->{cfg.top_k_surprise}@tau={cfg.surprise_moe_threshold:g})" if cfg.use_surprise_adaptive_moe else "")
        )
        print(
            f"[DCPA v5] {raw.get('experiment_name', 'v5')} | {surp_desc} | device={device} | world={dist_ctx.world_size} | "
            f"amp={amp_dtype or 'fp32'} | grid=[P={cfg.grid_lanes},T={cfg.grid_bytes},S={cfg.grid_segs}] | "
            f"params={p_stats['trainable_total']:,} (active={p_stats['active_avg_per_patch']:,}) | "
            f"O(1) state={state_kb:.1f} KB/stream",
            flush=True,
        )

    if use_compile and device.type == "cuda" and hasattr(torch, "compile"):
        model = torch.compile(model, dynamic=False)  # type: ignore[assignment]

    # DataLoader (real .bin/.idx/.loss_mask.bin shards + optional pretrain replay mix for SFT)
    data_dir = Path(args.data_dir)
    bin_prefix = args.bin_prefix if args.bin_prefix is not None else str(data_cfg.get("bin_prefix", ""))
    train_bin = data_dir / f"{bin_prefix}train.bin"
    train_idx = data_dir / f"{bin_prefix}train.idx"
    val_bin = data_dir / f"{bin_prefix}val.bin"
    val_idx = data_dir / f"{bin_prefix}val.idx"
    use_real_data = (not args.smoke) and train_bin.exists() and train_idx.exists()
    if use_real_data:
        if args.domain_weights:
            dom_w = {}
            for pair in args.domain_weights.split(","):
                pair = pair.strip()
                if not pair:
                    continue
                k_s, v_s = pair.split(":", 1)
                dom_w[int(k_s.strip())] = float(v_s.strip())
        else:
            dom_w = {int(k): float(v) for k, v in (data_cfg.get("domain_weights") or {}).items()}
        train_loader = build_static_grid_dataloader(
            bin_path=train_bin,
            idx_path=train_idx,
            grid_lanes=cfg.grid_lanes,
            grid_bytes=cfg.grid_bytes,
            domain_weights=dom_w or None,
            seed=args.seed + dist_ctx.rank * 997,
        )
        train_iter: Iterator[StaticGridBatch] = iter(train_loader)

        replay_prob = float(
            args.replay_prob if args.replay_prob is not None else data_cfg.get("replay_prob", 0.0)
        )
        replay_loader = None
        replay_iter: Optional[Iterator[StaticGridBatch]] = None
        if args.replay_data_dir and replay_prob > 0.0:
            r_dir = Path(args.replay_data_dir)
            if (r_dir / "train.bin").exists() and (r_dir / "train.idx").exists():
                replay_dom_w = {int(k): float(v) for k, v in (data_cfg.get("replay_domain_weights") or {}).items()}
                replay_loader = build_static_grid_dataloader(
                    bin_path=r_dir / "train.bin",
                    idx_path=r_dir / "train.idx",
                    grid_lanes=cfg.grid_lanes,
                    grid_bytes=cfg.grid_bytes,
                    domain_weights=replay_dom_w or None,
                    seed=args.seed + 54321 + dist_ctx.rank * 997,
                )
                replay_iter = iter(replay_loader)
                if dist_ctx.is_primary:
                    print(
                        f"[Data] Primary={train_bin.name} + Replay={r_dir / 'train.bin'} (replay_prob={replay_prob:.2f})",
                        flush=True,
                    )

        import random as _py_random

        mix_rng = _py_random.Random(args.seed + 7777 + dist_ctx.rank * 997)

        def next_batch_cpu() -> StaticGridBatch:
            nonlocal train_iter, replay_iter
            if replay_iter is not None and replay_loader is not None and mix_rng.random() < replay_prob:
                try:
                    return next(replay_iter)
                except StopIteration:
                    replay_iter = iter(replay_loader)
                    return next(replay_iter)
            try:
                return next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                return next(train_iter)

        val_exists = val_bin.exists() and val_idx.exists()
        if val_exists:
            def val_iter_fn():
                return iter(
                    build_static_grid_dataloader(
                        bin_path=val_bin,
                        idx_path=val_idx,
                        grid_lanes=cfg.grid_lanes,
                        grid_bytes=cfg.grid_bytes,
                        domain_weights=dom_w or None,
                        seed=args.seed + 12345 + dist_ctx.rank * 997,
                    )
                )
        else:
            def val_iter_fn():
                yield make_synthetic_batch(cfg.grid_lanes, cfg.grid_bytes, args.seed + 999 + dist_ctx.rank * 997)
    else:
        step_counter = [0]

        def next_batch_cpu() -> StaticGridBatch:
            step_counter[0] += 1
            return make_synthetic_batch(
                cfg.grid_lanes,
                cfg.grid_bytes,
                args.seed + dist_ctx.rank * 100003 + step_counter[0],
            )

        def val_iter_fn():
            for i in range(2):
                yield make_synthetic_batch(
                    cfg.grid_lanes,
                    cfg.grid_bytes,
                    args.seed + 10000 + dist_ctx.rank * 997 + i,
                )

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
    max_wall_sec = float(args.max_wall_hours) * 3600.0 if args.max_wall_hours > 0.0 else 0.0

    for step in range(start_step, total_steps):
        lr_mult = wsd_lr_multiplier(step, total_steps, warmup_steps, decay_frac, min_lr_ratio)
        for pg in optimizer.param_groups:
            pg["lr"] = pg["base_lr"] * lr_mult

        optimizer.zero_grad(set_to_none=True)
        accum_counts: Optional[list[torch.Tensor]] = None
        accum_rate: Optional[torch.Tensor] = None
        accum_surp_mean: Optional[torch.Tensor] = None
        accum_surp_std: Optional[torch.Tensor] = None
        last_out = None

        for micro in range(grad_accum):
            batch_dev = prefetcher.pop_or_fetch(next_batch_cpu)
            if micro + 1 < grad_accum or step + 1 < total_steps:
                prefetcher.prefetch(next_batch_cpu)

            with amp_autocast(device, dtype=(amp_dtype or torch.bfloat16), enabled=(amp_dtype is not None)):
                out = model(batch_dev, use_checkpoint=use_ckpt)
                scaled_loss = out.loss_total / float(grad_accum)
            if use_fp16:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            last_out = out

            if accum_counts is None:
                accum_counts = [c.detach().clone() for c in out.expert_counts]
            else:
                for i, c in enumerate(out.expert_counts):
                    accum_counts[i] = accum_counts[i] + c.detach()

            br = out.metrics_tensors.get("boundary_rate")
            if br is not None:
                br_val = br.detach().float() / float(grad_accum)
                accum_rate = br_val.clone() if accum_rate is None else (accum_rate + br_val)

            if cfg.uses_reflex_surprise:
                sm_val = out.surp_mean_batch.detach().float() / float(grad_accum)
                ss_val = out.surp_std_batch.detach().float() / float(grad_accum)
                accum_surp_mean = sm_val.clone() if accum_surp_mean is None else (accum_surp_mean + sm_val)
                accum_surp_std = ss_val.clone() if accum_surp_std is None else (accum_surp_std + ss_val)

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
            if accum_rate is not None:
                sync_tensor_avg_(accum_rate, dist_ctx)
            if accum_surp_mean is not None:
                sync_tensor_avg_(accum_surp_mean, dist_ctx)
            if accum_surp_std is not None:
                sync_tensor_avg_(accum_surp_std, dist_ctx)

        if use_fp16:
            scaler.unscale_(optimizer)

        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                cfg.grad_clip_norm,
            )
        )
        if use_fp16:
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            opt_stepped = scaler.get_scale() >= scale_before
        else:
            optimizer.step()
            opt_stepped = True

        assert last_out is not None
        raw_model = getattr(model, "_orig_mod", model)
        if opt_stepped:
            raw_model.post_optimizer_step(
                last_out,
                expert_counts_override=accum_counts,
                boundary_rate_override=accum_rate,
                surp_mean_override=accum_surp_mean,
                surp_std_override=accum_surp_std,
                freeze_patcher_stats=freeze_patcher_stats,
            )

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
                surp_log = ""
                if cfg.uses_reflex_surprise:
                    surp_log += f" fast={metrics['fast_bpb']:.2f}"
                if cfg.use_surprise_adaptive_moe:
                    surp_log += f" top2={metrics['high_surp_ratio']:.2f}"
                print(
                    f"step {step + 1:5d}/{total_steps} | loss={metrics['loss_total']:.4f} "
                    f"bpb={metrics['bpb']:.3f}{surp_log} rate={metrics['boundary_rate']:.3f} "
                    f"ovf={metrics['overflow_byte_ratio']:.4f} gnorm={grad_norm:.2f} | {kb_s:.1f} KB/s",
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
                    applied_lrs={"v5": optimizer.param_groups[0]["lr"]},
                    kb_per_sec=kb_s,
                    total_steps=total_steps,
                )
            t_log = time.perf_counter()
            steps_since_log = 0

        if (step + 1) % eval_every == 0 or (step + 1) == total_steps:
            val_m = evaluate_bpb(raw_model, val_iter_fn, device, amp_dtype, num_batches=2 if args.smoke else 8)
            if dist_ctx.world_size > 1:
                val_m = all_reduce_metrics_dict(val_m, dist_ctx, device)
            if dist_ctx.is_primary:
                print(
                    f"  [eval @ {step + 1}] " + " ".join(f"{k}={v:.4f}" for k, v in val_m.items()),
                    flush=True,
                )

        if dist_ctx.is_primary and (step + 1) % save_every == 0:
            ckpt = save_checkpoint(out_dir, raw_model, optimizer, step + 1, cfg, tag="latest", scaler=scaler)
            print(f"  [saved] {ckpt}", flush=True)

        if max_wall_sec > 0.0:
            local_hit = (time.perf_counter() - t_run_start) >= max_wall_sec
            hit = sync_bool_any(local_hit, dist_ctx, device) if dist_ctx.world_size > 1 else local_hit
            if hit:
                if dist_ctx.is_primary:
                    ckpt = save_checkpoint(out_dir, raw_model, optimizer, step + 1, cfg, tag="latest", scaler=scaler)
                    print(
                        f"[WallClock] Reached {args.max_wall_hours:.2f}h limit at step {step + 1}; saved {ckpt} and exiting cleanly.",
                        flush=True,
                    )
                break

    final_step = min(total_steps, last_completed_step)
    if dist_ctx.is_primary:
        raw_model = getattr(model, "_orig_mod", model)
        save_checkpoint(out_dir, raw_model, optimizer, final_step, cfg, tag="latest", scaler=scaler)
        if final_step >= total_steps:
            save_checkpoint(out_dir, raw_model, optimizer, final_step, cfg, tag="final", scaler=scaler)
        (out_dir / "summary.json").write_text(json.dumps(p_stats, indent=2), encoding="utf-8")
    tracker.finish()
    if dist_ctx.world_size > 1:
        dist_barrier(dist_ctx)


def main() -> None:
    ap = argparse.ArgumentParser(description="DCPA v5 Minimalist Parallel 1-Stage Trainer")
    ap.add_argument("--config", type=str, default="configs/v5/dcpa_v5_48m.yaml")
    ap.add_argument("--preset", type=str, default=None)
    ap.add_argument("--device", type=str, default="auto", help="auto | cuda | cuda:N | mps | cpu")
    ap.add_argument("--data-dir", type=str, default="artifacts/data")
    ap.add_argument("--bin-prefix", type=str, default=None, help="Shard filename prefix, e.g. 'sft_' for sft_train.bin")
    ap.add_argument("--domain-weights", type=str, default=None, help="Optional override e.g. '0:0.78,2:0.10,3:0.12'")
    ap.add_argument("--replay-data-dir", type=str, default=None, help="Optional pretrain data dir mixed in during SFT")
    ap.add_argument("--replay-prob", type=float, default=None, help="Fraction of batches drawn from --replay-data-dir (e.g. 0.15)")
    ap.add_argument("--out-dir", type=str, default="artifacts/v5_run")
    ap.add_argument("--resume", type=str, default="auto", help="'auto', 'none', or path to checkpoint .pt")
    ap.add_argument("--init-from", type=str, default=None, help="Load pretrained weights only (.pt or .safetensors) at step=0 for SFT/Graft")
    ap.add_argument("--train-scope", type=str, default=None, choices=("all", "codec_only", "deltanet_only"), help="Freeze scope for 3-stage Route-2 grafting")
    ap.add_argument("--freeze-patcher-stats", dest="freeze_patcher_stats", action="store_true", default=None, help="Freeze patcher b_rate/s_ema stats (recommended for SFT)")
    ap.add_argument("--no-freeze-patcher-stats", dest="freeze_patcher_stats", action="store_false")
    ap.add_argument("--lr", type=float, default=None, help="Override base learning rate (e.g. 6e-5 for SFT)")
    ap.add_argument("--total-steps", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--amp", type=str, default=None, choices=("auto", "fp32", "bf16", "fp16"))
    ap.add_argument("--grid-lanes", type=int, default=None)
    ap.add_argument("--grid-bytes", type=int, default=None)
    ap.add_argument("--grid-segs", type=int, default=None)
    ap.add_argument("--patcher-mode", type=str, default=None, choices=("fixed", "cosine", "surprise", "surprise_hybrid"))
    ap.add_argument("--surprise-memory", dest="surprise_memory", action="store_true", default=None)
    ap.add_argument("--no-surprise-memory", dest="surprise_memory", action="store_false")
    ap.add_argument("--surprise-adaptive-moe", dest="surprise_adaptive_moe", action="store_true", default=None)
    ap.add_argument("--no-surprise-adaptive-moe", dest="surprise_adaptive_moe", action="store_false")
    ap.add_argument("--top-k-surprise", type=int, default=None)
    ap.add_argument("--surprise-moe-threshold", type=float, default=None)
    ap.add_argument("--lambda-fast-ce", type=float, default=None)
    ap.add_argument("--max-wall-hours", type=float, default=0.0, help="Graceful checkpoint & exit before timeout (e.g. 10.5 on Kaggle)")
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
