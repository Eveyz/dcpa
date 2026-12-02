"""Throughput, Peak VRAM, Parameter, and O(1) State Benchmark for DCPA v5 Minimalist Parallel.

Usage:
  PYTHONPATH=.:dcpa-train-py python scripts/benchmark_v5.py --preset v5_22m --iters 6
  PYTHONPATH=.:dcpa-train-py python scripts/benchmark_v5.py --preset v5_48m --iters 6 --dtype auto
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "dcpa-train-py")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dcpa.interfaces import DCPAV5Config, StaticGridBatch
from dcpa.model_v5 import DCPAModelV5
from utils.device import amp_autocast, configure_cuda_tf32, get_device, resolve_amp_dtype, synchronize


def _make_batch(P: int, T: int, device: torch.device) -> StaticGridBatch:
    x = torch.randint(32, 122, (P, T), dtype=torch.uint8, device=device)
    doc_id = torch.zeros((P, T), dtype=torch.int32, device=device)
    doc_start = torch.zeros((P, T), dtype=torch.bool, device=device)
    doc_start[:, 0] = True
    doc_end = torch.zeros((P, T), dtype=torch.bool, device=device)
    doc_end[:, -1] = True
    lw = torch.ones((P, T), dtype=torch.float32, device=device)
    meta = torch.zeros((P, 3), dtype=torch.int32, device=device)
    return StaticGridBatch(x, doc_id, doc_start, doc_end, lw, meta)


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark DCPA v5 Minimalist Parallel")
    ap.add_argument(
        "--preset",
        choices=(
            "v5_micro",
            "v5_micro_surprise",
            "v5_22m",
            "v5_22m_surprise",
            "v5_48m",
            "v5_48m_surprise",
            "v5_200m",
            "v5_200m_surprise",
            "v5_500m",
            "v5_500m_surprise",
            "v5_smollm2_1p7b_dense",
            "v5_smollm2_1p7b_moe",
            "v5_llama32_1b_dense",
            "v5_smollm3_3b_dense",
            "v5_smollm3_3b_moe",
            "v5_qwen3_8b_dense",
            "v5_qwen3_8b_moe",
        ),
        default="v5_48m_surprise",
    )
    ap.add_argument("--lanes", type=int, default=None)
    ap.add_argument("--bytes", type=int, default=None)
    ap.add_argument("--segs", type=int, default=None)
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--dtype", choices=("auto", "fp32", "bf16", "fp16"), default="auto")
    ap.add_argument("--grad-ckpt", action="store_true", default=False)
    ap.add_argument("--compile", action="store_true", default=False)
    args = ap.parse_args()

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
    cfg = presets[args.preset]()
    overrides = {}
    if args.lanes is not None:
        overrides["grid_lanes"] = args.lanes
    if args.bytes is not None:
        overrides["grid_bytes"] = args.bytes
    if args.segs is not None:
        overrides["grid_segs"] = args.segs
    if overrides:
        cfg = DCPAV5Config(**{**cfg.to_dict(), **overrides})

    device = get_device()
    configure_cuda_tf32(device)
    amp_dtype = resolve_amp_dtype(device, amp_mode=args.dtype)

    model = DCPAModelV5(cfg).to(device).train()
    cp = model.count_parameters()
    state_kb = model.init_stream_state(1, device=device).state_bytes() / 1024.0
    if args.compile and device.type == "cuda" and hasattr(torch, "compile"):
        model = torch.compile(model, dynamic=False)  # type: ignore[assignment]

    batch = _make_batch(cfg.grid_lanes, cfg.grid_bytes, device)

    # Warmup
    for _ in range(2):
        model.zero_grad(set_to_none=True)
        with amp_autocast(device, dtype=(amp_dtype or torch.bfloat16), enabled=(amp_dtype is not None)):
            out = model(batch, use_checkpoint=args.grad_ckpt)
        out.loss_total.backward()
    synchronize(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    for _ in range(args.iters):
        model.zero_grad(set_to_none=True)
        with amp_autocast(device, dtype=(amp_dtype or torch.bfloat16), enabled=(amp_dtype is not None)):
            out = model(batch, use_checkpoint=args.grad_ckpt)
        out.loss_total.backward()
    synchronize(device)
    dt = (time.perf_counter() - t0) / max(args.iters, 1)

    peak_gb = (torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
    kb_s = (cfg.grid_lanes * cfg.grid_bytes / 1024.0) / max(dt, 1e-9)

    print(f"=== DCPA v5 Benchmark | {args.preset} | device={device} | amp={amp_dtype or 'fp32'} ===")
    print(f"  Grid:   [P={cfg.grid_lanes}, T={cfg.grid_bytes}, S={cfg.grid_segs}] | ckpt={args.grad_ckpt} | compile={args.compile}")
    print(f"  Params: {cp['trainable_total']:,} total | {cp['active_avg_per_patch']:,} avg active/patch")
    for k, v in cp.items():
        if k not in ("trainable_total", "active_avg_per_patch"):
            print(f"    - {k:20s}: {v:>12,}")
    print(f"  State:  {state_kb:.1f} KB / stream (strictly O(1)!)")
    print(f"  Speed:  {dt * 1000.0:.2f} ms/step | {kb_s:.1f} KB/s | Peak VRAM={peak_gb:.2f} GB")


if __name__ == "__main__":
    main()
