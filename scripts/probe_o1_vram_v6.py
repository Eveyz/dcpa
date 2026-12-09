#!/usr/bin/env python3
"""DCPA v6 O(1) Streaming GPU/MPS VRAM & Throughput Curve Probe.

Measures real device memory (`torch.cuda.memory_allocated` on CUDA,
`torch.mps.current_allocated_memory` on Apple Silicon MPS) and exact `DCPAV6StreamState`
size as a single continuous context stream grows from 0 KB -> 32 KB (or 64 KB+),
proving flat O(1) VRAM and O(1) per-byte throughput vs linear O(N) Transformer KV cache.

Examples:
  # On Mac M3 Pro (MPS) or Colab GPU (CUDA) with your trained 200M weights:
  python scripts/probe_o1_vram_v6.py \
      --ckpt artifacts/v6_200m_release/weights_final_fp16.safetensors \
      --points-kb 0,2,4,8,16,32 --out-json o1_vram_probe.json --out-html o1_vram_curve.html

  # Quick hardware-only O(1) probe on preset architecture (no checkpoint needed):
  python scripts/probe_o1_vram_v6.py --preset v6_200m --points-kb 0,2,4,8,16,32
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAIN_PY = _REPO_ROOT / "dcpa-train-py"
for _p in (str(_REPO_ROOT), str(_TRAIN_PY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dcpa import DCPAModelV6
from train.train_v6 import V6_PRESETS
from dcpa.chat_v6 import O1ChatSession, load_v6_model
from utils.device import get_device


def _sync_and_read_mem(dev: torch.device) -> tuple[float, float]:
    """Return `(allocated_mb, reserved_or_peak_mb)` from the live device allocator."""
    if dev.type == "cuda":
        torch.cuda.synchronize()
        alloc = torch.cuda.memory_allocated(dev) / (1024**2)
        peak = torch.cuda.max_memory_allocated(dev) / (1024**2)
        return alloc, peak
    if dev.type == "mps":
        torch.mps.synchronize()
        alloc = torch.mps.current_allocated_memory() / (1024**2)
        driver = torch.mps.driver_allocated_memory() / (1024**2)
        return alloc, driver
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux reports KiB
    rss_mb = rss / (1024**2) if sys.platform == "darwin" else rss / 1024.0
    return rss_mb, rss_mb


def _render_curve_html(payload: dict[str, Any]) -> str:
    pts = payload["points"]
    max_kb = max(p["context_kb"] for p in pts) or 1
    allocs = [p["mem_alloc_mb"] for p in pts]
    min_a, max_a = min(allocs), max(allocs)
    y_lo = max(0.0, min_a - max(25.0, (max_a - min_a) * 2.0))
    y_hi = max_a + max(25.0, (max_a - min_a) * 2.0)
    span_y = max(y_hi - y_lo, 1.0)

    w, h, pad_l, pad_r, pad_t, pad_b = 760, 320, 74, 28, 28, 48
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    def sx(kb: float) -> float:
        return pad_l + (kb / max_kb) * pw

    def sy(mb: float) -> float:
        return pad_t + (1.0 - (mb - y_lo) / span_y) * ph

    poly_alloc = " ".join(f"{sx(p['context_kb']):.1f},{sy(p['mem_alloc_mb']):.1f}" for p in pts)
    circles = "".join(
        f'<circle cx="{sx(p["context_kb"]):.1f}" cy="{sy(p["mem_alloc_mb"]):.1f}" r="4.5" fill="#10b981"/>'
        f'<text x="{sx(p["context_kb"]):.1f}" y="{sy(p["mem_alloc_mb"]) - 10:.1f}" '
        f'text-anchor="middle" font-size="11" fill="#e2e8f0">{p["mem_alloc_mb"]:.1f} MB</text>'
        for p in pts
    )
    x_ticks = "".join(
        f'<text x="{sx(p["context_kb"]):.1f}" y="{h - 18}" text-anchor="middle" font-size="11" fill="#94a3b8">'
        f'{p["context_kb"]} KB</text>'
        for p in pts
    )
    rows = "".join(
        f"<tr><td>{p['context_kb']} KB</td><td>{p['context_bytes']:,}</td><td>{p['state_kb']:.1f} KB</td>"
        f"<td>{p['mem_alloc_mb']:.2f} MB</td><td>{p['mem_peak_or_driver_mb']:.2f} MB</td>"
        f"<td>{p['kv_ref_bf16_mb']:.2f} MB</td><td>{p['chunk_bytes_per_sec']:.0f} B/s</td></tr>"
        for p in pts
    )
    status = "PASS" if payload["passed_o1"] else "WARN"
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>DCPA v6 O(1) VRAM Curve</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,sans-serif;background:#0f172a;color:#e2e8f0;padding:24px;max-width:860px;margin:auto}}
h1{{font-size:20px;margin:0 0 8px}} .sub{{color:#94a3b8;font-size:13px;margin-bottom:16px}}
.badge{{display:inline-block;padding:2px 8px;border-radius:6px;font-weight:600;background:{'#065f46' if payload['passed_o1'] else '#92400e'};color:#fff}}
svg{{background:#1e293b;border-radius:10px;display:block;margin:16px 0}}
table{{width:100%;border-collapse:collapse;font-size:13px;background:#1e293b;border-radius:10px;overflow:hidden}}
th,td{{padding:8px 10px;border-bottom:1px solid #334155;text-align:right}} th:first-child,td:first-child{{text-align:left}}
th{{color:#94a3b8;font-weight:600}}
</style></head><body>
<h1>DCPA v6 O(1) Streaming VRAM Curve <span class="badge">{status}</span></h1>
<div class="sub">Preset: <b>{payload['preset']}</b> | Device: <b>{payload['device']}</b> | Weight dtype: <b>{payload['dtype']}</b> |
State Δ: <b>{payload['state_delta_kb']:+.2f} KB</b> | Live VRAM Δ: <b>{payload['vram_alloc_delta_mb']:+.2f} MB</b> (0 → {max_kb} KB)</div>
<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}">
  <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+ph}" stroke="#475569"/>
  <line x1="{pad_l}" y1="{pad_t+ph}" x2="{pad_l+pw}" y2="{pad_t+ph}" stroke="#475569"/>
  <text x="{pad_l-8}" y="{pad_t+4}" text-anchor="end" font-size="11" fill="#94a3b8">{y_hi:.0f} MB</text>
  <text x="{pad_l-8}" y="{pad_t+ph+4}" text-anchor="end" font-size="11" fill="#94a3b8">{y_lo:.0f} MB</text>
  <polyline fill="none" stroke="#10b981" stroke-width="3" points="{poly_alloc}"/>
  {circles}
  {x_ticks}
</svg>
<table><thead><tr><th>Context</th><th>Bytes</th><th>O(1) State</th><th>Live Alloc VRAM</th><th>Peak/Driver VRAM</th><th>Ref Dense KV (BF16)</th><th>Ingest Speed</th></tr></thead>
<tbody>{rows}</tbody></table>
</body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser(description="Measure DCPA v6 live O(1) GPU/MPS VRAM curve across growing context.")
    ap.add_argument("--ckpt", type=str, default=None, help="Path to weights_final_fp16.safetensors or ckpt_*.pt")
    ap.add_argument("--config-json", type=str, default=None)
    ap.add_argument("--preset", type=str, default="v6_200m", choices=tuple(V6_PRESETS))
    ap.add_argument("--plugin", type=str, default=None, help="Optional .dcpa_expert.safetensors to mount during probe")
    ap.add_argument("--device", type=str, default="auto", help="auto | cuda | mps | cpu")
    ap.add_argument("--fp16", action="store_true", help="Cast model weights to FP16 on CUDA/MPS")
    ap.add_argument("--think-steps", type=int, default=4)
    ap.add_argument("--points-kb", type=str, default="0,2,4,8,16,32", help="Comma-separated KB checkpoints")
    ap.add_argument("--out-json", type=str, default=None)
    ap.add_argument("--out-html", type=str, default=None)
    args = ap.parse_args()

    dev = get_device(args.device)
    if args.ckpt:
        model, step = load_v6_model(args.ckpt, config_json=args.config_json, device=dev)
        preset_name = f"{args.ckpt}"
    else:
        cfg = V6_PRESETS[args.preset]()
        model = DCPAModelV6(cfg).to(dev).eval()
        step = 0
        preset_name = args.preset

    if args.fp16 and dev.type in ("cuda", "mps"):
        model = model.to(dtype=torch.float16)

    dtype_str = str(next(model.parameters()).dtype).replace("torch.", "")
    session = O1ChatSession(model, think_steps=args.think_steps, auto_ponder=False)
    if args.plugin:
        session.mount_plugin(args.plugin, strict_fingerprint=True)

    # Warm up 1 tiny pass so allocator caches & kernels are initialized BEFORE measuring 0 KB baseline
    session._absorb_bytes(b"Warmup stream calibration.\n")
    session.reset()
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    elif dev.type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()

    pts_kb = sorted({max(0, int(x.strip())) for x in args.points_kb.split(",") if x.strip()})
    if 0 not in pts_kb:
        pts_kb = [0, *pts_kb]

    # Reference dense Transformer KV-cache size (same effective depth & d_model, BF16, ~4 bytes/tok)
    eff_layers = len(model.cfg.prelude_layers) + len(model.cfg.core_layers) * max(args.think_steps, 1) + len(model.cfg.coda_layers)
    d_model = int(model.cfg.d_model)

    filler = (
        b"Engineering telemetry entry: distributed consensus checkpoint verified across all active worker nodes; "
        b"zero packet drops, nominal latency, deterministic state hash confirmed. "
    )
    records: list[dict[str, Any]] = []
    fed = 0
    print(f"=== DCPA v6 O(1) VRAM Probe | preset={preset_name} | step={step} | device={dev} | dtype={dtype_str} | R={args.think_steps} ===", flush=True)
    for kb in pts_kb:
        target_b = kb * 1024
        t_chunk = time.perf_counter()
        added = target_b - fed
        if added > 0:
            chunk = (filler * ((added // len(filler)) + 2))[:added]
            session._absorb_bytes(chunk)
            fed += added
        dt = max(time.perf_counter() - t_chunk, 1e-6)
        bps = added / dt if added > 0 else 0.0
        alloc_mb, peak_mb = _sync_and_read_mem(dev)
        # Equivalent dense BPE Transformer KV cache: 2 (K,V) * L * D * 2 bytes (bf16) * (bytes / 4)
        kv_ref_mb = (2.0 * eff_layers * d_model * 2.0 * (fed / 4.0)) / (1024**2)
        rec = {
            "context_kb": kb,
            "context_bytes": fed,
            "state_kb": round(session.state_kb(), 2),
            "mem_alloc_mb": round(alloc_mb, 2),
            "mem_peak_or_driver_mb": round(peak_mb, 2),
            "kv_ref_bf16_mb": round(kv_ref_mb, 2),
            "chunk_bytes_per_sec": round(bps, 1),
        }
        records.append(rec)
        print(
            f"  [{kb:3d} KB] bytes={fed:7,d} | O(1)_state={rec['state_kb']:7.1f} KB | "
            f"VRAM_alloc={rec['mem_alloc_mb']:7.2f} MB | peak/drv={rec['mem_peak_or_driver_mb']:7.2f} MB | "
            f"ref_KV={rec['kv_ref_bf16_mb']:6.2f} MB | speed={rec['chunk_bytes_per_sec']:6.1f} B/s",
            flush=True,
        )

    d_state = round(records[-1]["state_kb"] - records[0]["state_kb"], 3)
    d_vram = round(records[-1]["mem_alloc_mb"] - records[0]["mem_alloc_mb"], 3)
    passed = bool(abs(d_state) < 0.1 and abs(d_vram) < 2.0)
    print(
        f"=== O(1) VERDICT: 0 KB -> {pts_kb[-1]} KB | state_delta={d_state:+.2f} KB | "
        f"VRAM_alloc_delta={d_vram:+.2f} MB | PASS={passed} ===",
        flush=True,
    )

    payload = {
        "preset": preset_name,
        "step": step,
        "device": str(dev),
        "dtype": dtype_str,
        "think_steps": args.think_steps,
        "state_delta_kb": d_state,
        "vram_alloc_delta_mb": d_vram,
        "passed_o1": passed,
        "points": records,
    }
    if args.out_json:
        p_j = Path(args.out_json)
        p_j.parent.mkdir(parents=True, exist_ok=True)
        p_j.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[Saved JSON] {p_j}", flush=True)
    if args.out_html:
        p_h = Path(args.out_html)
        p_h.parent.mkdir(parents=True, exist_ok=True)
        p_h.write_text(_render_curve_html(payload), encoding="utf-8")
        print(f"[Saved HTML Curve] {p_h}", flush=True)


if __name__ == "__main__":
    main()
