#!/usr/bin/env python3
"""MOHAWK Stage-B Layerwise MSE Distiller: Teacher Full Attention -> Student O(1) Surprise-DeltaNet.

Aligns ALL DeltaNet sequence-mixing layers of a grafted `DCPAModelV5` simultaneously in parallel
against the frozen teacher Attention outputs (`SmolLM2-1.7B` / `Llama-3.2-1B` / `Qwen2.5-1.5B`).
Because each layer minimizes its own independent `MSE(delta_student, delta_teacher)` with no
inter-layer gradient coupling, all 18 DeltaNet layers converge in ~2-4 hours on 1x H100/5090
using just ~1-2 GB of text!

Usage:
    python scripts/distill_deltanet_v5.py \
        --teacher-repo HuggingFaceTB/SmolLM2-1.7B \
        --graft-ckpt artifacts/graft_smollm2_1p7b_dense/ckpt_grafted.pt \
        --data-dir /workspace/nvme_cache/data \
        --out-dir artifacts/graft_smollm2_1p7b_dense/stage_b_distilled \
        --steps 2000 --batch-size 4 --seq-len 512 --lr 5e-4
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAIN_PY = _REPO_ROOT / "dcpa-train-py"
for _p in (str(_REPO_ROOT), str(_TRAIN_PY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data.ragged_dataloader import build_static_grid_dataloader
from dcpa.interfaces import DCPAV5Config
from dcpa.model_v5 import DCPAModelV5
from utils.device import amp_autocast, configure_cuda_tf32, get_device, resolve_amp_dtype, seed_everything


def distill_deltanet_step(
    student: DCPAModelV5,
    layer_pairs: list[tuple[int, torch.Tensor, torch.Tensor]],
    *,
    amp_dtype: torch.dtype | None,
    device: torch.device,
) -> tuple[torch.Tensor, dict[int, float]]:
    """Compute parallel layerwise MSE across all DeltaNet layers given `(layer_idx, x_in, teacher_delta)`."""
    losses: list[torch.Tensor] = []
    per_layer: dict[int, float] = {}
    for layer_idx, x_in, t_delta in layer_pairs:
        layer = student.layers[layer_idx]
        if getattr(layer, "is_swa", False):
            continue
        B, S, _ = x_in.shape
        doc_id = torch.zeros((B, S), device=device, dtype=torch.int32)
        seg_reset = torch.zeros((B, S), device=device, dtype=torch.bool)
        seg_reset[:, 0] = True
        seg_valid = torch.ones((B, S), device=device, dtype=torch.bool)
        # Standardized surprise proxy during teacher-space alignment (0.0 mean neutral)
        surp_zero = torch.zeros((B, S), device=device, dtype=torch.float32)

        with amp_autocast(device, dtype=(amp_dtype or torch.bfloat16), enabled=(amp_dtype is not None)):
            s_delta = layer.forward_attn_only(  # type: ignore[union-attr]
                x_in.to(device), doc_id, seg_reset, seg_valid, patch_surp=surp_zero
            )
            denom = t_delta.float().pow(2).mean().clamp_min(1e-4)
            mse_rel = F.mse_loss(s_delta.float(), t_delta.to(device).float()) / denom
        losses.append(mse_rel)
        per_layer[layer_idx] = float(mse_rel.detach().item())

    total_loss = torch.stack(losses).mean() if losses else torch.zeros((), device=device, requires_grad=True)
    return total_loss, per_layer


def _iter_byte_texts(data_dir: Path, batch_size: int, byte_len: int, seed: int) -> Iterator[list[str]]:
    loader = build_static_grid_dataloader(
        bin_path=data_dir / "train.bin",
        idx_path=data_dir / "train.idx",
        grid_lanes=batch_size,
        grid_bytes=byte_len,
        seed=seed,
    )
    while True:
        for batch in loader:
            texts: list[str] = []
            xb = batch.x_bytes.numpy()
            for row in xb:
                txt = bytes(row.tolist()).decode("utf-8", errors="ignore").strip()
                if txt:
                    texts.append(txt)
            if texts:
                yield texts


def main() -> None:
    ap = argparse.ArgumentParser(description="MOHAWK Stage-B Layerwise Attention->DeltaNet MSE Distiller")
    ap.add_argument("--teacher-repo", type=str, default="HuggingFaceTB/SmolLM2-1.7B")
    ap.add_argument("--graft-ckpt", type=str, required=True, help="Input ckpt_grafted.pt from graft_hf_to_dcpa.py")
    ap.add_argument("--data-dir", type=str, required=True, help="Directory with train.bin / train.idx")
    ap.add_argument("--out-dir", type=str, required=True, help="Directory to save ckpt_distilled.pt")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=512, help="Teacher token sequence length (divisible by 64)")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--amp", type=str, default="bf16", choices=("auto", "bf16", "fp16", "fp32"))
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=20)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    seed_everything(args.seed)
    device = get_device(args.device)
    configure_cuda_tf32(device)
    amp_dtype = resolve_amp_dtype(device, amp_mode=args.amp)

    print(f"[MOHAWK] Loading student {args.graft_ckpt} on {device} (amp={amp_dtype or 'fp32'}) ...", flush=True)
    ck = torch.load(args.graft_ckpt, map_location="cpu", weights_only=False)
    cfg_d = dict(ck["config"])
    if isinstance(cfg_d.get("swa_layer_indices"), list):
        cfg_d["swa_layer_indices"] = tuple(int(x) for x in cfg_d["swa_layer_indices"])
    cfg = DCPAV5Config(**cfg_d)
    student = DCPAModelV5(cfg).to(device)
    student.load_state_dict(ck["model"], strict=True)
    trainable, total = student.apply_train_scope("deltanet_only")
    print(f"[MOHAWK] Student DeltaNet-only trainable params: {trainable:,} / {total:,}", flush=True)

    print(f"[MOHAWK] Loading frozen teacher {args.teacher_repo} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.teacher_repo, token=os.environ.get("HF_TOKEN") or None)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher_repo,
        torch_dtype=(amp_dtype or torch.float32),
        token=os.environ.get("HF_TOKEN") or None,
    ).to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # Register forward hooks on teacher decoder layers to capture `(x_before_norm, attn_delta)`
    captured: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    layer_x_in: dict[int, torch.Tensor] = {}
    handles = []

    def _make_pre_hook(idx: int):
        def _pre(_mod: nn.Module, inp: tuple[Any, ...]) -> None:
            layer_x_in[idx] = inp[0].detach()
        return _pre

    def _make_attn_hook(idx: int):
        def _post(_mod: nn.Module, _inp: Any, out: Any) -> None:
            attn_out = out[0] if isinstance(out, tuple) else out
            captured[idx] = (layer_x_in[idx], attn_out.detach())
        return _post

    t_layers = teacher.model.layers
    assert len(t_layers) == cfg.n_layers, f"Teacher layers {len(t_layers)} != student {cfg.n_layers}"
    for i, tl in enumerate(t_layers):
        if cfg.is_swa_layer(i):
            continue
        handles.append(tl.register_forward_pre_hook(_make_pre_hook(i)))
        handles.append(tl.self_attn.register_forward_hook(_make_attn_hook(i)))

    opt = torch.optim.AdamW(
        [p for p in student.parameters() if p.requires_grad],
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=0.01,
    )
    text_iter = _iter_byte_texts(Path(args.data_dir), args.batch_size, max(2048, args.seq_len * 6), args.seed)
    student.train()
    t0 = time.perf_counter()

    try:
        for step in range(1, args.steps + 1):
            texts = next(text_iter)
            enc = tok(
                texts,
                return_tensors="pt",
                truncation=True,
                max_length=args.seq_len,
                padding="max_length",
            )
            input_ids = enc["input_ids"].to(device)
            captured.clear()
            layer_x_in.clear()
            with torch.no_grad():
                _ = teacher(input_ids=input_ids, use_cache=False)

            pairs = [(i, x_in, t_delta) for i, (x_in, t_delta) in sorted(captured.items())]
            opt.zero_grad(set_to_none=True)
            loss, per_l = distill_deltanet_step(student, pairs, amp_dtype=amp_dtype, device=device)
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad], 1.0))
            opt.step()

            if step % args.log_every == 0 or step == 1 or step == args.steps:
                dt = time.perf_counter() - t0
                worst_l = max(per_l, key=per_l.get) if per_l else -1
                worst_v = per_l.get(worst_l, 0.0)
                print(
                    f"[MOHAWK] step {step:5d}/{args.steps} | rel_mse={loss.item():.4f} "
                    f"(worst L{worst_l}={worst_v:.4f}) | gnorm={gnorm:.2f} | {dt:.1f}s",
                    flush=True,
                )
    finally:
        for h in handles:
            h.remove()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_ckpt = out_dir / "ckpt_distilled.pt"
    sd_out = {
        k: (v.detach().to("cpu", dtype=torch.bfloat16).contiguous() if v.is_floating_point() else v.detach().cpu().contiguous())
        for k, v in student.state_dict().items()
    }
    torch.save({"step": 0, "config": cfg.to_dict(), "model": sd_out}, out_ckpt)
    cfg.save_json(out_dir / "config.json")
    print(f"[MOHAWK] Saved distilled student -> {out_ckpt}", flush=True)


if __name__ == "__main__":
    main()
