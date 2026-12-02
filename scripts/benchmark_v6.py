"""Throughput, Peak VRAM, Parameter, and O(1) State Benchmark for DCPA v6.

Supports single-preset profiling AND 3-way Gate 1 ablation comparison
(`v6_48m_flat` vs `v6_48m_loop` vs `v6_48m`) with exact relative speed ratios!

Usage:
  PYTHONPATH=.:dcpa-train-py python scripts/benchmark_v6.py --preset v6_48m --iters 8 --dtype auto
  PYTHONPATH=.:dcpa-train-py python scripts/benchmark_v6.py --compare-ablation --iters 8 --dtype auto
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "dcpa-train-py")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dcpa.interfaces import DCPAV6Config, StaticGridBatch
from dcpa.model_v6 import DCPAModelV6, sample_loop_steps_for_step
from train.train_v6 import V6_PRESETS, compile_v6_submodules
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


def run_one(
    preset: str,
    *,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    iters: int,
    lanes: Optional[int],
    n_bytes: Optional[int],
    segs: Optional[int],
    grad_ckpt: bool,
    do_compile: bool,
    fixed_r: Optional[int],
) -> dict[str, float]:
    cfg = V6_PRESETS[preset]()
    ov = {}
    if lanes is not None:
        ov["grid_lanes"] = lanes
    if n_bytes is not None:
        ov["grid_bytes"] = n_bytes
    if segs is not None:
        ov["grid_segs"] = segs
    if ov:
        cfg = DCPAV6Config(**{**cfg.to_dict(), **ov})

    model = DCPAModelV6(cfg).to(device).train()
    cp = model.count_parameters()
    state_kb = model.init_stream_state(1, device=device).state_bytes() / 1024.0
    if do_compile and device.type == "cuda":
        compile_v6_submodules(model)

    batch = _make_batch(cfg.grid_lanes, cfg.grid_bytes, device)

    # Warmup
    for w in range(2):
        model.zero_grad(set_to_none=True)
        r_w = fixed_r if fixed_r is not None else (sample_loop_steps_for_step(cfg, 42, w) if cfg.has_loop_core else None)
        with amp_autocast(device, dtype=(amp_dtype or torch.bfloat16), enabled=(amp_dtype is not None)):
            out = model(batch, use_checkpoint=grad_ckpt, loop_steps=r_w)
        out.loss_total.backward()
    synchronize(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    r_used: list[int] = []
    t0 = time.perf_counter()
    for it in range(iters):
        model.zero_grad(set_to_none=True)
        r_it = fixed_r if fixed_r is not None else (sample_loop_steps_for_step(cfg, 42, it + 10) if cfg.has_loop_core else None)
        if r_it is not None:
            r_used.append(r_it)
        with amp_autocast(device, dtype=(amp_dtype or torch.bfloat16), enabled=(amp_dtype is not None)):
            out = model(batch, use_checkpoint=grad_ckpt, loop_steps=r_it)
        out.loss_total.backward()
    synchronize(device)
    dt = (time.perf_counter() - t0) / max(iters, 1)

    peak_gb = (torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
    kb_s = (cfg.grid_lanes * cfg.grid_bytes / 1024.0) / max(dt, 1e-9)
    mean_r = (sum(r_used) / len(r_used)) if r_used else 0.0

    print(f"=== DCPA v6 Benchmark | {preset} | device={device} | amp={amp_dtype or 'fp32'} ===")
    print(f"  Grid:   [P={cfg.grid_lanes}, T={cfg.grid_bytes}, S={cfg.grid_segs}, W={cfg.swa_window}] | mean_R={mean_r:.2f} | ckpt={grad_ckpt} | compile={do_compile}")
    print(f"  Params: {cp['trainable_total']:,} total | {cp['active_avg_per_patch']:,} avg active/patch")
    for k, v in cp.items():
        if k not in ("trainable_total", "active_avg_per_patch"):
            print(f"    - {k:20s}: {v:>12,}")
    print(f"  State:  {state_kb:.1f} KB / stream (strictly O(1)!)")
    print(f"  Speed:  {dt * 1000.0:.2f} ms/step | {kb_s:.1f} KB/s | Peak VRAM={peak_gb:.2f} GB")

    del model, batch
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {"kb_s": kb_s, "ms": dt * 1000.0, "params": float(cp["trainable_total"]), "state_kb": state_kb, "vram_gb": peak_gb}


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark DCPA v6 Brain-Native Architecture")
    ap.add_argument("--preset", choices=tuple(V6_PRESETS), default="v6_48m")
    ap.add_argument("--compare-ablation", action="store_true", help="Run 3-way Gate 1 speed comparison (flat vs loop vs full v6)")
    ap.add_argument("--lanes", type=int, default=None)
    ap.add_argument("--bytes", type=int, default=None)
    ap.add_argument("--segs", type=int, default=None)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--fixed-r", type=int, default=None, help="Optional fixed loop depth R (default: samples realistic Huginn R~2.6)")
    ap.add_argument("--dtype", choices=("auto", "fp32", "bf16", "fp16"), default="auto")
    ap.add_argument("--grad-ckpt", action="store_true", default=False)
    ap.add_argument("--compile", action="store_true", default=False)
    args = ap.parse_args()

    device = get_device()
    configure_cuda_tf32(device)
    amp_dtype = resolve_amp_dtype(device, amp_mode=args.dtype)

    if args.compare_ablation:
        rows = ["v6_48m_flat", "v6_48m_flat_ep", "v6_48m_loop", "v6_48m"]
        results = {}
        for name in rows:
            results[name] = run_one(
                name,
                device=device,
                amp_dtype=amp_dtype,
                iters=args.iters,
                lanes=args.lanes,
                n_bytes=args.bytes,
                segs=args.segs,
                grad_ckpt=args.grad_ckpt,
                do_compile=args.compile,
                fixed_r=args.fixed_r,
            )
        base_kb = results["v6_48m_flat"]["kb_s"]
        print("\n=== Gate 1 Relative Throughput Summary ===")
        for name in rows:
            r = results[name]
            ratio = r["kb_s"] / max(base_kb, 1e-9)
            overhead_pct = (1.0 - ratio) * 100.0
            print(
                f"  {name:14s} | params={int(r['params']):>10,} | {r['kb_s']:>7.1f} KB/s "
                f"| ratio={ratio:.3f}x (overhead={overhead_pct:+.1f}%) | O(1) state={r['state_kb']:.1f} KB"
            )
    else:
        run_one(
            args.preset,
            device=device,
            amp_dtype=amp_dtype,
            iters=args.iters,
            lanes=args.lanes,
            n_bytes=args.bytes,
            segs=args.segs,
            grad_ckpt=args.grad_ckpt,
            do_compile=args.compile,
            fixed_r=args.fixed_r,
        )


if __name__ == "__main__":
    main()
