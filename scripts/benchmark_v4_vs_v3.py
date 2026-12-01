"""Head-to-head CUDA / CPU benchmark: DCPA-Flat v3.3 vs DCPA-Flat v4.0.

Measures exact Stage 2-3 (`cortex`) and Stage 4-5 (`full` with Hippocampus ON) Fwd+Bwd
throughput (KB/s), step latency (ms), peak VRAM (GiB), and O(1) Hippocampus state size (KB).

Usage (Colab T4 / DGX Spark / Cloud GPU):
  PYTHONPATH=.:dcpa-train-py python scripts/benchmark_v4_vs_v3.py --scale 22m --iters 6
  PYTHONPATH=.:dcpa-train-py python scripts/benchmark_v4_vs_v3.py --scale 48m --iters 6 --dtype auto
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "dcpa-train-py") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "dcpa-train-py"))

from dcpa.interfaces import DCPAFlatConfig, StaticGridBatch
from dcpa.model_flat import DCPAModelFlat
from train.train_flat import build_flat_config_from_yaml
from utils.device import amp_autocast, resolve_amp_dtype, synchronize


def _make_batch(P: int, T: int, device: torch.device) -> tuple[StaticGridBatch, torch.Tensor]:
    x = torch.randint(32, 122, (P, T), dtype=torch.uint8, device=device)
    doc_id = torch.zeros((P, T), dtype=torch.int32, device=device)
    doc_start = torch.zeros((P, T), dtype=torch.bool, device=device)
    doc_start[:, 0] = True
    doc_end = torch.zeros((P, T), dtype=torch.bool, device=device)
    doc_end[:, -1] = True
    lw = torch.ones((P, T), dtype=torch.float32, device=device)
    meta = torch.zeros((P, 3), dtype=torch.int32, device=device)
    spikes = torch.zeros((P, T), dtype=torch.bool, device=device)
    spikes[:, 5::6] = True
    spikes[:, -1] = True
    return StaticGridBatch(x, doc_id, doc_start, doc_end, lw, meta), spikes


def _hip_state_kb(model: DCPAModelFlat) -> float:
    if model.is_v4_hip:
        return model.hippocampus.init_state(1).state_bytes() / 1024.0
    st = model.hippocampus.init_chunk_state(1)
    tot = sum(getattr(st, f).numel() * getattr(st, f).element_size() for f in st.__dataclass_fields__)
    return tot / 1024.0


def _build_pair(scale: str, P: int, T: int, S: int) -> tuple[DCPAFlatConfig, DCPAFlatConfig]:
    if scale == "22m":
        raw_v3 = yaml.safe_load((REPO_ROOT / "pocs/dcpa_flat_22m_t4.yaml").read_text(encoding="utf-8"))
        raw_v4 = yaml.safe_load((REPO_ROOT / "configs/v4/dcpa_flat_22m_v4_t4.yaml").read_text(encoding="utf-8"))
        c3 = build_flat_config_from_yaml(raw_v3)
        c4 = build_flat_config_from_yaml(raw_v4)
    else:
        c3 = DCPAFlatConfig.flat_48m()
        c4 = DCPAFlatConfig.flat_48m_v4()
    c3 = DCPAFlatConfig(**{**c3.to_dict(), "grid_lanes": P, "grid_bytes": T, "grid_segs": S, "c_scan": 8})
    c4 = DCPAFlatConfig(**{**c4.to_dict(), "grid_lanes": P, "grid_bytes": T, "grid_segs": S, "c_scan": 8})
    return c3, c4


def _bench_model(
    cfg: DCPAFlatConfig,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    *,
    stage: str,
    hip_on: bool,
    iters: int,
    grad_ckpt: bool,
) -> dict[str, float]:
    model = DCPAModelFlat(cfg).to(device).train()
    model.set_stage_mode(stage)
    batch, spikes = _make_batch(cfg.grid_lanes, cfg.grid_bytes, device)
    state_kb = _hip_state_kb(model)
    cp = model.count_parameters()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # Warmup
    for _ in range(2):
        model.zero_grad(set_to_none=True)
        with amp_autocast(device, dtype=amp_dtype):
            out = model(
                batch,
                stage=stage,
                hip_enabled=hip_on,
                use_checkpoint=grad_ckpt,
                forced_spikes=spikes,
                return_logits=False,
            )
        out.loss_total.backward()
    synchronize(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    for _ in range(iters):
        model.zero_grad(set_to_none=True)
        with amp_autocast(device, dtype=amp_dtype):
            out = model(
                batch,
                stage=stage,
                hip_enabled=hip_on,
                use_checkpoint=grad_ckpt,
                forced_spikes=spikes,
                return_logits=False,
            )
        out.loss_total.backward()
    synchronize(device)
    dt = (time.perf_counter() - t0) / max(iters, 1)

    peak_gb = (torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
    kb_s = (cfg.grid_lanes * cfg.grid_bytes / 1024.0) / max(dt, 1e-9)

    del model, batch, spikes, out
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "ms": dt * 1000.0,
        "kb_s": kb_s,
        "peak_gb": peak_gb,
        "state_kb": state_kb,
        "params_m": cp["trainable_total"] / 1e6,
        "active_m": cp["active_avg_per_seg"] / 1e6,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark DCPA v4.0 vs v3.3 on CUDA / CPU")
    ap.add_argument("--scale", choices=("22m", "48m"), default="22m")
    ap.add_argument("--lanes", type=int, default=32)
    ap.add_argument("--bytes", type=int, default=1024)
    ap.add_argument("--segs", type=int, default=256)
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--dtype", choices=("auto", "fp32", "bf16", "fp16"), default="auto")
    ap.add_argument("--grad-ckpt", action="store_true", default=True)
    ap.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = resolve_amp_dtype(device, amp_mode=args.dtype)
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(
        f"=== DCPA v4.0 vs v3.3 Benchmark | {args.scale.upper()} | {dev_name} | "
        f"amp={amp_dtype or 'fp32'} | grid=[{args.lanes}, {args.bytes}, S={args.segs}] | ckpt={args.grad_ckpt} ==="
    )

    c3, c4 = _build_pair(args.scale, args.lanes, args.bytes, args.segs)

    for stage, hip_on in [("cortex", False), ("full", True)]:
        r3 = _bench_model(c3, device, amp_dtype, stage=stage, hip_on=hip_on, iters=args.iters, grad_ckpt=args.grad_ckpt)
        r4 = _bench_model(c4, device, amp_dtype, stage=stage, hip_on=hip_on, iters=args.iters, grad_ckpt=args.grad_ckpt)
        sp = r3["ms"] / max(r4["ms"], 1e-6)
        print(f"\n[Stage: {stage:6s} | hip={str(hip_on):5s}]")
        print(
            f"  v3.3 ({r3['params_m']:5.2f}M / {r3['active_m']:5.2f}M act | hip_state={r3['state_kb']:8.1f} KB): "
            f"{r3['ms']:7.1f} ms | {r3['kb_s']:6.1f} KB/s | VRAM={r3['peak_gb']:.2f} GB"
        )
        print(
            f"  v4.0 ({r4['params_m']:5.2f}M / {r4['active_m']:5.2f}M act | hip_state={r4['state_kb']:8.1f} KB): "
            f"{r4['ms']:7.1f} ms | {r4['kb_s']:6.1f} KB/s | VRAM={r4['peak_gb']:.2f} GB"
        )
        print(f"  ==> Speedup: {sp:.2f}x | State reduction: {r3['state_kb'] / max(r4['state_kb'], 1e-6):.1f}x")


if __name__ == "__main__":
    main()
