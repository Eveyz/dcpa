#!/usr/bin/env python3
"""Cloud GPU One-Click Correctness & Roofline Benchmark Suite for DCPA-Flat v3.3 Triton Kernels.

Run on any NVIDIA GPU server (T4 / L4 / A100 / H100 / DGX Spark GB10 Blackwell) after pushing this branch:
    python scripts/benchmark_triton_kernels.py --preset 48m --dtype fp16      # Tesla T4 (SM 7.5)
    python scripts/benchmark_triton_kernels.py --preset 48m_en --dtype bf16   # DGX Spark / A100 / H100

Features:
  1. Prints GPU architecture, SM count, VRAM, PyTorch/CUDA/Triton versions, and measured HBM BW.
  2. Strict numerical equivalence checks (`torch.allclose` + max abs/rel error) across non-power-of-2
     production shapes (`d_s=192`, `D=768`, `d_k=24`, `K=10`, `N=1, 37, 1023, 20480`) and dtypes
     (`fp16`, `bf16`, `fp32`), always cloning inputs before testing in-place kernels.
  3. Accurate `torch.cuda.Event` warmup + timed benchmarks reporting latency (ms), speedup (x),
     effective HBM bandwidth (GB/s), and `torch.cuda.max_memory_allocated()` peak VRAM delta (MiB)
     for Kernels 1-5, Stage 4 Hippocampus 2-slot compaction, and end-to-end `DCPAModelFlat`
     forward & streaming decode.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Callable

# Allow direct execution from repo root without manual PYTHONPATH setup
_REPO_ROOT = Path(__file__).resolve().parents[1]
_PKG_ROOT = _REPO_ROOT / "dcpa-train-py"
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

import torch
import torch.nn.functional as F

from dcpa.interfaces import DCPAFlatConfig, StaticGridBatch
from dcpa.model_flat import DCPAModelFlat, _G2CarrierStepAdapter
from dcpa.modules.copy_ring import HolographicCopyRing
from dcpa.modules.graph_carrier import ContractiveGraphCarrier
from dcpa.modules.hippocampus_flat import HippocampusFlat
from dcpa.ops.rmsnorm import RMSNorm
from dcpa.ops.rope import (
    _get_rope_tables,
    apply_concept_rope_2d,
    apply_holographic_rope,
    gather_and_apply_holographic_rope,
)
from dcpa.ops.static_grid import build_static_segment_map, compute_static_seg_depths_and_triggers, gather_seg_to_byte, static_lif_scan
from dcpa.ops.triton_fused import (
    HAS_TRITON,
    fused_add_rmsnorm,
    fused_carrier_state_update,
    fused_concept_rope_2d,
    fused_copy_ring_attn,
    fused_gather_holographic_rope,
    fused_holographic_rope,
    fused_masked_swiglu,
    fused_moe_unpermute_residual,
    fused_residual_rmsnorm_inplace,
    fused_rmsnorm,
    fused_rmsnorm_inplace,
    fused_swiglu_inplace_left,
    fused_window_graph_attn,
    triton_fused_override,
)
from dcpa.ops.triton_train_ops import (
    flash_copy_ring_attn_autograd,
    flash_window_graph_attn_autograd,
    fused_carrier_state_update_autograd,
    fused_concept_rope_2d_autograd,
    fused_cosine_linear_ce,
    fused_gather_holographic_rope_autograd,
    fused_holographic_rope_autograd,
    fused_masked_swiglu_autograd,
    fused_moe_unpermute_residual_autograd,
    fused_rmsnorm_autograd,
)


# ---------------------------------------------------------------------------
# Hardware Introspection & Timing Utilities
# ---------------------------------------------------------------------------


def _dtype_from_str(name: str) -> torch.dtype:
    mapping = {
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if name.lower() not in mapping:
        raise ValueError(f"Unsupported dtype: {name}")
    return mapping[name.lower()]


def _tols_for_dtype(dtype: torch.dtype, relax_attn: bool = False) -> tuple[float, float]:
    if dtype == torch.float32:
        return (1e-4, 1e-4) if relax_attn else (1e-5, 1e-5)
    if dtype == torch.float16:
        return (5e-3, 5e-3) if relax_attn else (2e-3, 2e-3)
    # bfloat16 (~7-bit mantissa)
    return (2e-2, 2e-2) if relax_attn else (1.5e-2, 1.5e-2)


def _error_metrics(ref: torch.Tensor, test: torch.Tensor) -> tuple[float, float]:
    diff = (ref.float() - test.float()).abs()
    max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
    denom = ref.float().abs().clamp_min(1e-5)
    max_rel = float((diff / denom).max().item()) if diff.numel() > 0 else 0.0
    return max_abs, max_rel


def _measure_memcpy_hbm_bw(device: torch.device) -> float:
    """Empirically measure device-to-device HBM copy bandwidth (GB/s) with a 256 MiB tensor."""
    n_elems = 64 * 1024 * 1024  # 64M float32 = 256 MiB
    src = torch.empty(n_elems, device=device, dtype=torch.float32)
    dst = torch.empty_like(src)
    for _ in range(10):
        dst.copy_(src)
    torch.cuda.synchronize(device)
    s_ev = torch.cuda.Event(enable_timing=True)
    e_ev = torch.cuda.Event(enable_timing=True)
    iters = 30
    s_ev.record()
    for _ in range(iters):
        dst.copy_(src)
    e_ev.record()
    torch.cuda.synchronize(device)
    ms = s_ev.elapsed_time(e_ev) / iters
    bytes_rw = 2.0 * n_elems * 4.0
    del src, dst
    torch.cuda.empty_cache()
    return (bytes_rw / (ms * 1e-3)) / 1e9


def _has_native_bf16(device: torch.device) -> bool:
    """Return True only when the GPU has hardware BF16 Tensor Cores (SM >= 8.0),
    excluding software-emulated BF16 on Turing (T4 SM 7.5)."""
    major, _ = torch.cuda.get_device_capability(device)
    if major < 8:
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())


def print_hardware_info(device: torch.device) -> dict[str, Any]:
    props = torch.cuda.get_device_properties(device)
    triton_ver = "N/A"
    if HAS_TRITON:
        import triton

        triton_ver = getattr(triton, "__version__", "unknown")
    emp_bw = _measure_memcpy_hbm_bw(device)
    native_bf16 = _has_native_bf16(device)
    info = {
        "gpu_name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "multi_processor_count": int(props.multi_processor_count),
        "total_vram_gib": round(props.total_memory / (1024**3), 2),
        "bf16_supported": native_bf16,
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "triton_version": triton_ver,
        "measured_hbm_copy_gbps": round(emp_bw, 1),
    }
    print("=" * 88)
    print("DCPA-Flat v3.3 Cloud GPU Triton Verification & Roofline Benchmark")
    print("=" * 88)
    print(f"  GPU Device      : {info['gpu_name']} (SM {info['compute_capability']}, {info['multi_processor_count']} SMs)")
    print(f"  Total VRAM      : {info['total_vram_gib']:.2f} GiB | BF16: {info['bf16_supported']}")
    print(f"  Measured HBM BW : {info['measured_hbm_copy_gbps']:.1f} GB/s (256 MiB D2D copy)")
    print(f"  Software Stack  : PyTorch {info['pytorch_version']} | CUDA {info['cuda_version']} | Triton {info['triton_version']}")
    print("=" * 88)
    return info


def benchmark_cuda_fn(
    fn: Callable[[], Any],
    *,
    warmup: int = 15,
    iters: int = 50,
    device: torch.device,
    inference_mode: bool = True,
) -> tuple[float, float]:
    """Return `(median_ms, peak_vram_mib)` using `torch.cuda.Event` and `max_memory_allocated`."""
    ctx = torch.inference_mode() if inference_mode else torch.enable_grad()
    with ctx:
        for _ in range(warmup):
            out = fn()
            del out
        torch.cuda.synchronize(device)

        torch.cuda.reset_peak_memory_stats(device)
        mem_before = torch.cuda.memory_allocated(device)
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        times_ms: list[float] = []
        for _ in range(iters):
            s_ev.record()
            out = fn()
            e_ev.record()
            torch.cuda.synchronize(device)
            times_ms.append(float(s_ev.elapsed_time(e_ev)))
            del out
        peak_delta_mib = max(0.0, (torch.cuda.max_memory_allocated(device) - mem_before) / (1024.0**2))
    return float(statistics.median(times_ms)), peak_delta_mib


def _make_synthetic_batch(cfg: DCPAFlatConfig, device: torch.device, seed: int = 42) -> StaticGridBatch:
    g = torch.Generator(device="cpu").manual_seed(seed)
    P, T = cfg.grid_lanes, cfg.grid_bytes
    x_bytes = torch.randint(32, 126, (P, T), generator=g, dtype=torch.uint8)
    doc_id_byte = torch.zeros((P, T), dtype=torch.int32)
    doc_start = torch.zeros((P, T), dtype=torch.bool)
    doc_end = torch.zeros((P, T), dtype=torch.bool)
    for p in range(P):
        # 2 docs per lane + tail pad to exercise doc boundaries & padding masks
        mid = T // 2
        tail = T - max(8, T // 32)
        doc_id_byte[p, :mid] = 2 * p
        doc_id_byte[p, mid:tail] = 2 * p + 1
        doc_id_byte[p, tail:] = -1
        doc_start[p, 0] = True
        doc_start[p, mid] = True
        doc_end[p, mid - 1] = True
        doc_end[p, tail - 1] = True
    loss_weight = torch.where(doc_id_byte >= 0, torch.ones((P, T), dtype=torch.float32), torch.zeros((P, T)))
    doc_meta = torch.zeros((P * cfg.doc_meta_cap_per_lane, 3), dtype=torch.int32)
    return StaticGridBatch(
        x_bytes=x_bytes,
        doc_id_byte=doc_id_byte,
        doc_start_byte=doc_start,
        doc_end_byte=doc_end,
        loss_weight=loss_weight,
        doc_meta=doc_meta,
    ).to(device)


# ---------------------------------------------------------------------------
# Correctness Verification Suite (Kernels 1-5 + Hippocampus + E2E Model)
# ---------------------------------------------------------------------------


def run_correctness_suite(device: torch.device, dtypes: list[torch.dtype]) -> list[dict[str, Any]]:
    print("\n[1/4] Inference Numerical Equivalence Assertions (Kernels 1-5 + Stage 4 Hippocampus + E2E)")
    print(f"  {'Test Name':<44} {'Dtype':<8} {'MaxAbs':>10} {'MaxRel':>10} {'Status':>8}")
    print("  " + "-" * 84)
    results: list[dict[str, Any]] = []

    def _record(name: str, dtype: torch.dtype, ref: torch.Tensor, test: torch.Tensor, relax: bool = False) -> None:
        atol, rtol = _tols_for_dtype(dtype, relax_attn=relax)
        max_abs, max_rel = _error_metrics(ref, test)
        ok = bool(torch.allclose(ref.float(), test.float(), atol=atol, rtol=rtol))
        status = "PASS" if ok else "FAIL"
        print(f"  {name:<44} {str(dtype).replace('torch.', ''):<8} {max_abs:>10.2e} {max_rel:>10.2e} {status:>8}", flush=True)
        results.append({"name": name, "dtype": str(dtype), "max_abs": max_abs, "max_rel": max_rel, "pass": ok})
        if not ok:
            raise AssertionError(f"Correctness check FAILED for {name} ({dtype}): max_abs={max_abs}, max_rel={max_rel}")

    torch.manual_seed(1234)
    with torch.inference_mode():
        for dt in dtypes:
            # --- Kernel 1: RMSNorm (incl. non-power-of-2 N=192, 768 & M=1, 37, 1023) ---
            for M, N in [(1, 192), (37, 768), (1023, 512)]:
                x = torch.randn((M, N), device=device, dtype=dt)
                dx = torch.randn((M, N), device=device, dtype=dt) * 0.25
                w = torch.randn((N,), device=device, dtype=torch.float32)

                with triton_fused_override(False):
                    ref_rms = fused_rmsnorm(x, w, 1e-6)
                    ref_add = fused_add_rmsnorm(x, dx, w, 1e-6)
                    ref_sum, ref_res_rms = fused_residual_rmsnorm_inplace(x.clone(), dx.clone(), w, 1e-6)

                with triton_fused_override(True):
                    got_rms = fused_rmsnorm(x, w, 1e-6)
                    x_ip = x.clone()
                    ptr_before = x_ip.data_ptr()
                    got_rms_ip = fused_rmsnorm_inplace(x_ip, w, 1e-6)
                    assert got_rms_ip.data_ptr() == ptr_before, "fused_rmsnorm_inplace must mutate in-place!"

                    got_add = fused_add_rmsnorm(x, dx, w, 1e-6)

                    x_c, dx_c = x.clone(), dx.clone()
                    dx_ptr = dx_c.data_ptr()
                    got_sum, got_res_rms = fused_residual_rmsnorm_inplace(x_c, dx_c, w, 1e-6, mutate_target="delta")
                    assert got_sum.data_ptr() == dx_ptr, "mutate_target='delta' must overwrite delta in-place!"
                    assert torch.equal(x_c, x), "mutate_target='delta' must NOT touch residual!"

                if (M, N) == (37, 768):
                    _record("K1.rmsnorm(37x768)", dt, ref_rms, got_rms)
                    _record("K1.rmsnorm_inplace(37x768)", dt, ref_rms, got_rms_ip)
                    _record("K1.add_rmsnorm(37x768)", dt, ref_add, got_add)
                    _record("K1.residual_rmsnorm_sum(37x768)", dt, ref_sum, got_sum)
                    _record("K1.residual_rmsnorm_norm(37x768)", dt, ref_res_rms, got_res_rms)
                else:
                    atol, rtol = _tols_for_dtype(dt)
                    assert torch.allclose(ref_rms.float(), got_rms.float(), atol=atol, rtol=rtol)
                    assert torch.allclose(ref_rms.float(), got_rms_ip.float(), atol=atol, rtol=rtol)

            # --- Kernel 2: Concept-RoPE 2D (incl. non-pow2 d_k=24) & Gather+HoloRoPE ---
            for P, S, H, Dh in [(4, 65, 8, 24), (2, 131, 12, 64)]:
                x = torch.randn((P, S, H, Dh), device=device, dtype=dt)
                pos = torch.arange(S, device=device, dtype=torch.int32).unsqueeze(0).expand(P, S)  # non-contig stride 0
                dep = torch.randint(0, 32, (P, S), device=device, dtype=torch.int32)
                for inv in (False, True):
                    with triton_fused_override(False):
                        ref = apply_concept_rope_2d(x, pos, dep, inverse=inv)
                    with triton_fused_override(True):
                        x_ip = x.clone()
                        got = apply_concept_rope_2d(x_ip, pos, dep, inverse=inv, inplace=True)
                        assert got.data_ptr() == x_ip.data_ptr(), "Concept-RoPE inplace must reuse storage!"
                    if (P, S, H, Dh) == (4, 65, 8, 24) and not inv:
                        _record("K2.concept_rope_2d_ip(4x65x8x24)", dt, ref, got)
                    elif (P, S, H, Dh) == (2, 131, 12, 64) and inv:
                        _record("K2.concept_rope_2d_inv(2x131x12x64)", dt, ref, got)
                    else:
                        atol, rtol = _tols_for_dtype(dt)
                        assert torch.allclose(ref.float(), got.float(), atol=atol, rtol=rtol)

            P_g, S_g, T_g, d_s_g = 4, 64, 513, 192
            seg_v = torch.randn((P_g, S_g, d_s_g), device=device, dtype=dt)
            b2s = torch.randint(0, S_g + 1, (P_g, T_g), device=device, dtype=torch.int32)  # includes trash slot S_g!
            intra_p = torch.randint(1, 17, (P_g, T_g), device=device, dtype=torch.int32)
            with triton_fused_override(False):
                ref_gh = apply_holographic_rope(gather_seg_to_byte(seg_v, b2s), intra_p, inverse=True, max_pos=16)
            with triton_fused_override(True):
                got_gh = gather_and_apply_holographic_rope(seg_v, b2s, intra_p, inverse=True, max_pos=16)
            _record("K2.gather_holo_rope(4x513x192,trash)", dt, ref_gh, got_gh)
            # Trash slot S_g must produce exact zeros!
            trash_mask = b2s == S_g
            if bool(trash_mask.any()):
                assert got_gh[trash_mask].abs().max().item() == 0.0, "Trash slot must zero out!"

            # --- Kernel 3: MoE SwiGLU (In-Place Left + Masked NaN-safe) + Unpermute-Residual ---
            M_moe, H_s, D_moe = 317, 384, 768
            gu_shared = torch.randn((M_moe, 2 * H_s), device=device, dtype=dt)
            with triton_fused_override(False):
                ref_sw = fused_swiglu_inplace_left(gu_shared.clone())
            with triton_fused_override(True):
                gu_ip = gu_shared.clone()
                got_sw = fused_swiglu_inplace_left(gu_ip)
                assert got_sw.data_ptr() == gu_ip.data_ptr(), "SwiGLU left-half must write in-place!"
            _record("K3.swiglu_inplace_left(317x384)", dt, ref_sw, got_sw)

            # Inject NaNs into inactive tail rows (simulating uninitialized _grouped_mm tail!)
            gu_routed = torch.randn((M_moe, 2 * H_s), device=device, dtype=dt)
            active_r = (torch.arange(M_moe, device=device) < 250).unsqueeze(-1)
            gu_routed[250:] = float("nan")
            with triton_fused_override(False):
                ref_msw = fused_masked_swiglu(gu_routed, active_row=active_r)
            with triton_fused_override(True):
                got_msw = fused_masked_swiglu(gu_routed, active_row=active_r)
            assert torch.isfinite(got_msw).all(), "fused_masked_swiglu must be immune to inactive tail NaNs!"
            _record("K3.masked_swiglu_nan_safe(317x384)", dt, ref_msw, got_msw)

            for top_k in (1, 2):
                x_m = torch.randn((M_moe, D_moe), device=device, dtype=dt)
                ys_m = torch.randn((M_moe, D_moe), device=device, dtype=dt)
                yr_m = torch.randn((M_moe * top_k, D_moe), device=device, dtype=dt)
                perm_m = torch.randperm(M_moe * top_k, device=device, dtype=torch.int64)
                gb_m = torch.rand((M_moe, top_k), device=device, dtype=torch.float32)
                sm_m = torch.rand((M_moe,), device=device) > 0.15
                with triton_fused_override(False):
                    ref_unp = fused_moe_unpermute_residual(x_m.clone(), ys_m, yr_m, perm_m, gb_m, sample_mask=sm_m)
                with triton_fused_override(True):
                    x_ip = x_m.clone()
                    got_unp = fused_moe_unpermute_residual(
                        x_ip, ys_m, yr_m, perm_m, gb_m, sample_mask=sm_m, inplace_x=True
                    )
                    assert got_unp.data_ptr() == x_ip.data_ptr(), "MoE unpermute inplace_x must reuse storage!"
                _record(f"K3.moe_unpermute_res_ip(k={top_k},317x768)", dt, ref_unp, got_unp)

            # --- Kernel 4: Unified Window + Graph + Sink Attention & CopyRing ---
            P_a, S_a, W_a, H_a, Dh_a, K_a = 2, 128, 32, 8, 64, 10  # K=10 non-pow2!
            q_a = torch.randn((P_a, S_a, H_a, Dh_a), device=device, dtype=dt)
            k_a = torch.randn((P_a, S_a, H_a, Dh_a), device=device, dtype=dt)
            v_a = torch.randn((P_a, S_a, H_a, Dh_a), device=device, dtype=dt)
            doc_a = torch.zeros((P_a, S_a), device=device, dtype=torch.int32)
            doc_a[:, 50:115] = 1
            doc_a[:, 115:] = -1
            val_a = doc_a >= 0
            scale_a = 1.0 / math.sqrt(float(Dh_a))

            # 4A: PreG1 L1 inclusive window (0 <= diff < W, diag fallback on invalid rows)
            def _ref_l1() -> torch.Tensor:
                Nc = S_a // W_a
                q_t = q_a.view(P_a, Nc, W_a, H_a, Dh_a).permute(0, 1, 3, 2, 4)
                k_t = k_a.view(P_a, Nc, W_a, H_a, Dh_a).permute(0, 1, 3, 2, 4)
                v_t = v_a.view(P_a, Nc, W_a, H_a, Dh_a).permute(0, 1, 3, 2, 4)
                doc_t = doc_a.view(P_a, Nc, W_a)
                val_t = val_a.view(P_a, Nc, W_a)
                z = torch.zeros((P_a, 1, H_a, W_a, Dh_a), device=device, dtype=dt)
                k_2w = torch.cat([torch.cat([z, k_t[:, :-1]], dim=1), k_t], dim=3)
                v_2w = torch.cat([torch.cat([z, v_t[:, :-1]], dim=1), v_t], dim=3)
                nd = torch.full((P_a, 1, W_a), -1, device=device, dtype=torch.int32)
                doc_2w = torch.cat([torch.cat([nd, doc_t[:, :-1]], dim=1), doc_t], dim=2)
                diff = (torch.arange(W_a, device=device) + W_a)[:, None] - torch.arange(2 * W_a, device=device)[None, :]
                in_w = (diff >= 0) & (diff < W_a)
                same = (doc_t.unsqueeze(-1) == doc_2w.unsqueeze(-2)) & (doc_t.unsqueeze(-1) >= 0) & val_t.unsqueeze(-1)
                dfb = (diff == 0).view(1, 1, W_a, 2 * W_a) & (~val_t.unsqueeze(-1) | (doc_t.unsqueeze(-1) < 0))
                mask = ((same & in_w.view(1, 1, W_a, 2 * W_a)) | dfb).unsqueeze(2)
                sc = torch.matmul(q_t, k_2w.transpose(-2, -1)).float() * scale_a
                sc = torch.where(mask, sc, torch.full_like(sc, -1.0e9))
                att = F.softmax(sc, dim=-1).to(dt)
                return torch.matmul(att, v_2w).permute(0, 1, 3, 2, 4).reshape(P_a, S_a, H_a, Dh_a)

            ref_l1 = _ref_l1()
            got_l1 = fused_window_graph_attn(
                q_a, k_a, v_a, doc_a, val_a, window_size=W_a, scale=scale_a, strict_past=False
            )
            assert got_l1 is not None
            _record("K4.window_attn_L1(2x128x8x64)", dt, ref_l1, got_l1, relax=True)

            # 4B: Unified L4/L6 strict-past + K=10 graph + sink
            sg_a = torch.randn((P_a, S_a, H_a, K_a), device=device, dtype=torch.float32) * 0.5
            # Test non-contiguous transposed v_g layout exactly as `_GraphKVProjection` emits!
            vg_a = torch.randn((P_a, S_a, K_a, H_a, Dh_a), device=device, dtype=dt).transpose(-3, -2)
            sink_a = torch.randn((H_a,), device=device, dtype=torch.float32) * 0.2

            def _ref_l4() -> torch.Tensor:
                Nc = S_a // W_a
                q_t = q_a.view(P_a, Nc, W_a, H_a, Dh_a).permute(0, 1, 3, 2, 4)
                k_t = k_a.view(P_a, Nc, W_a, H_a, Dh_a).permute(0, 1, 3, 2, 4)
                v_t = v_a.view(P_a, Nc, W_a, H_a, Dh_a).permute(0, 1, 3, 2, 4)
                doc_t = doc_a.view(P_a, Nc, W_a)
                val_t = val_a.view(P_a, Nc, W_a)
                z = torch.zeros((P_a, 1, H_a, W_a, Dh_a), device=device, dtype=dt)
                k_2w = torch.cat([torch.cat([z, k_t[:, :-1]], dim=1), k_t], dim=3)
                v_2w = torch.cat([torch.cat([z, v_t[:, :-1]], dim=1), v_t], dim=3)
                nd = torch.full((P_a, 1, W_a), -1, device=device, dtype=torch.int32)
                doc_2w = torch.cat([torch.cat([nd, doc_t[:, :-1]], dim=1), doc_t], dim=2)
                diff = (torch.arange(W_a, device=device) + W_a)[:, None] - torch.arange(2 * W_a, device=device)[None, :]
                in_sp = (diff >= 1) & (diff <= W_a)
                mask = (
                    (doc_t.unsqueeze(-1) == doc_2w.unsqueeze(-2))
                    & (doc_t.unsqueeze(-1) >= 0)
                    & val_t.unsqueeze(-1)
                    & in_sp.view(1, 1, W_a, 2 * W_a)
                ).unsqueeze(2)
                sw = torch.matmul(q_t, k_2w.transpose(-2, -1)).float() * scale_a
                sw = torch.where(mask, sw, torch.full_like(sw, -1.0e9))
                sg_t = sg_a.view(P_a, Nc, W_a, H_a, K_a).permute(0, 1, 3, 2, 4)
                sk = sink_a.view(1, 1, H_a, 1, 1).expand(P_a, Nc, H_a, W_a, 1)
                att = F.softmax(torch.cat([sw, sg_t, sk], dim=-1), dim=-1)
                att_w = att[..., : 2 * W_a].to(dt)
                att_g = att[..., 2 * W_a : 2 * W_a + K_a].to(dt)
                gv_t = vg_a.reshape(P_a, Nc, W_a, H_a, K_a, Dh_a).permute(0, 1, 3, 2, 4, 5)
                ctx_g = torch.matmul(att_g.unsqueeze(-2), gv_t).squeeze(-2)
                ctx_w = torch.matmul(att_w, v_2w)
                return (ctx_w + ctx_g).permute(0, 1, 3, 2, 4).reshape(P_a, S_a, H_a, Dh_a)

            ref_l4 = _ref_l4()
            got_l4 = fused_window_graph_attn(
                q_a,
                k_a,
                v_a,
                doc_a,
                val_a,
                window_size=W_a,
                scale=scale_a,
                strict_past=True,
                scores_g=sg_a,
                v_g=vg_a,
                b_sink=sink_a,
            )
            assert got_l4 is not None
            _record("K4.unified_win_graph(K=10,transposed_vg)", dt, ref_l4, got_l4, relax=True)

            # 4C: CopyRing (non-pow2 d_k=24, d_s=192, H=8)
            cfg_cr = DCPAFlatConfig.flat_48m()
            cfg_cr.grid_lanes = 2
            cfg_cr.grid_segs = 128
            cfg_cr.window_size = 32
            ring = HolographicCopyRing(cfg_cr).to(device=device, dtype=dt).eval()
            q_cr = torch.randn((2, 128, cfg_cr.d_concept), device=device, dtype=dt)
            f_cr = torch.randn((2, 128, cfg_cr.d_s), device=device, dtype=dt)
            with triton_fused_override(False):
                ref_cr = ring(q_cr, f_cr, doc_a)
            with triton_fused_override(True):
                got_cr = ring(q_cr, f_cr, doc_a)
            _record("K4.copy_ring(d_k=24,d_s=192,H=8)", dt, ref_cr, got_cr, relax=True)

            # --- Kernel 5: ContractiveGraphCarrier G1 (in-place) & G2 (pin_trig, out-of-place) ---
            cfg_c = DCPAFlatConfig.flat_micro()
            cfg_c.k_slots = 10  # non-pow2 K=10!
            cfg_c.d_concept = 768  # non-pow2 D=768!
            cfg_c.n_heads = 12
            for pin_en, ret_pr, tag in [(False, False, "G1_ip"), (True, True, "G2_pin_oop")]:
                car = ContractiveGraphCarrier(cfg_c, pin_enabled=pin_en, return_prior=ret_pr).to(device=device, dtype=dt).eval()
                st0 = car.init_state(8, device=device, dtype=dt)
                # Make slots partially occupied so both assim/empty/merge branches fire
                st0 = type(st0)(
                    slots=F.normalize(torch.randn_like(st0.slots), dim=-1) * 0.6,
                    edges=torch.tanh(torch.randn_like(st0.edges) * 0.2),
                    occ=torch.empty_like(st0.occ).uniform_(0.1, 0.85),
                    slot0_pinned=torch.tensor([i % 3 == 0 for i in range(8)], device=device, dtype=torch.bool) if pin_en else st0.slot0_pinned,
                )
                x_seq = torch.randn((8, 16, cfg_c.d_concept), device=device, dtype=dt)
                rst = torch.zeros((8, 16), device=device, dtype=torch.bool)
                rst[:, 0] = True
                rst[2, 7] = True
                val = torch.ones((8, 16), device=device, dtype=torch.bool)
                val[5, 10:] = False
                pt = torch.zeros((8, 16), device=device, dtype=torch.bool)
                pt[1, 5] = True
                pt[4, 9] = True
                ut = torch.zeros((8, 16), device=device, dtype=torch.bool)
                ut[0, 8] = True
                with triton_fused_override(False):
                    ref_scan = car.forward_scan(x_seq, rst, val, init_state=st0, seg_pin_trig=pt, seg_unpin_trig=ut)
                with triton_fused_override(True):
                    got_scan = car.forward_scan(x_seq, rst, val, init_state=st0, seg_pin_trig=pt, seg_unpin_trig=ut)
                _record(f"K5.carrier_{tag}.slots(K=10,D=768)", dt, ref_scan.slots_seq, got_scan.slots_seq, relax=True)
                _record(f"K5.carrier_{tag}.edges(K=10,D=768)", dt, ref_scan.edges_seq, got_scan.edges_seq, relax=True)
                _record(f"K5.carrier_{tag}.occ(K=10,D=768)", dt, ref_scan.occ_seq, got_scan.occ_seq, relax=True)
                if ref_scan.evict_target is not None:
                    assert got_scan.evict_target is not None
                    _record(f"K5.carrier_{tag}.evict_tgt(K=10,D=768)", dt, ref_scan.evict_target, got_scan.evict_target, relax=True)
                assert torch.equal(ref_scan.final_state.slot0_pinned, got_scan.final_state.slot0_pinned)

            # Direct Kernel 5 `inplace=True` buffer mutation parity check (uint8-backed slot0_pinned)
            P_ip, K_ip, D_ip, dr_ip = 7, 10, 768, 16
            sl_0 = F.normalize(torch.randn((P_ip, K_ip, D_ip), device=device, dtype=dt), dim=-1) * 0.6
            ed_0 = torch.tanh(torch.randn((P_ip, K_ip, K_ip, dr_ip), device=device, dtype=dt) * 0.2)
            oc_0 = torch.empty((P_ip, K_ip), device=device, dtype=torch.float32).uniform_(0.1, 0.85)
            pn_0 = torch.tensor([i % 2 == 0 for i in range(P_ip)], device=device, dtype=torch.bool)
            rt_0 = (0.05 + 0.98 * (oc_0 - 0.05)).clamp(0.05, 0.95)
            ui_0 = F.normalize(torch.randn((P_ip, D_ip), device=device, dtype=torch.float32), dim=-1) * 0.8
            sm_0 = F.normalize(torch.randn((P_ip, D_ip), device=device, dtype=torch.float32), dim=-1) * 0.8
            lm_0 = torch.empty((P_ip, K_ip), device=device, dtype=torch.float32).uniform_(0.2, 0.9)
            eo_0 = torch.tanh(torch.randn((P_ip, K_ip, dr_ip), device=device, dtype=torch.float32))
            ei_0 = torch.tanh(torch.randn((P_ip, K_ip, dr_ip), device=device, dtype=torch.float32))
            ks_0 = torch.randint(0, K_ip, (P_ip,), device=device, dtype=torch.int64)
            kc_0 = torch.randint(0, K_ip, (P_ip,), device=device, dtype=torch.int64)
            us_0 = torch.zeros((P_ip,), device=device, dtype=torch.int64)
            vs_0 = torch.ones((P_ip,), device=device, dtype=torch.int64)
            ga_0 = torch.rand((P_ip, 1), device=device, dtype=torch.float32)
            sf_0 = torch.rand((P_ip,), device=device, dtype=torch.float32)
            ro_0 = torch.empty((P_ip,), device=device, dtype=torch.float32).uniform_(0.2, 0.88)
            eta_0 = torch.tensor(0.12, device=device, dtype=torch.float32)
            vb_0 = torch.tensor([i != 3 for i in range(P_ip)], device=device, dtype=torch.bool)
            pt_0 = torch.tensor([i == 1 for i in range(P_ip)], device=device, dtype=torch.bool)
            with triton_fused_override(True):
                oop_res = fused_carrier_state_update(
                    sl_0.clone(), ed_0.clone(), oc_0.clone(), pn_0.clone(),
                    rt_0, ui_0, sm_0, lm_0, eo_0, ei_0, ks_0, kc_0, us_0, vs_0,
                    ga_0, sf_0, ro_0, eta_0, vb_0, pin_trig=pt_0, pin_enabled=True,
                    occ_min=0.05, occ_max=0.95, write_occ=0.75, edge_decay=0.97, eps=1e-6, inplace=False,
                )
                sl_ip, ed_ip, oc_ip, pn_ip = sl_0.clone(), ed_0.clone(), oc_0.clone(), pn_0.clone()
                ip_res = fused_carrier_state_update(
                    sl_ip, ed_ip, oc_ip, pn_ip,
                    rt_0, ui_0, sm_0, lm_0, eo_0, ei_0, ks_0, kc_0, us_0, vs_0,
                    ga_0, sf_0, ro_0, eta_0, vb_0, pin_trig=pt_0, pin_enabled=True,
                    occ_min=0.05, occ_max=0.95, write_occ=0.75, edge_decay=0.97, eps=1e-6, inplace=True,
                )
            assert oop_res is not None and ip_res is not None
            assert ip_res[0].data_ptr() == sl_ip.data_ptr() and ip_res[3].data_ptr() == pn_ip.data_ptr()
            assert torch.equal(oop_res[3], ip_res[3])
            _record("K5.carrier_direct_inplace_vs_oop", dt, oop_res[0], ip_res[0])

        # --- Stage 4 Hippocampus 2-Slot Compaction vs Dense K-Slot Parity (FP32) ---
        cfg_h = DCPAFlatConfig.flat_micro()
        car_g2 = ContractiveGraphCarrier(cfg_h, pin_enabled=True, return_prior=True).to(device).eval()
        hip = HippocampusFlat(cfg_h).to(device).eval()
        adapter = _G2CarrierStepAdapter(car_g2)
        P_h, S_h = cfg_h.grid_lanes, cfg_h.grid_segs
        x3_h = torch.randn((P_h, S_h, cfg_h.d_concept), device=device)
        fs_h = torch.randn((P_h, S_h, cfg_h.d_s), device=device)
        sn_h = torch.rand((P_h, S_h), device=device) * 0.5
        mi_h = torch.rand((P_h, S_h), device=device) * 4.0 + 1.0
        doc_h = torch.zeros((P_h, S_h), device=device, dtype=torch.int32)
        rst_h = torch.zeros((P_h, S_h), device=device, dtype=torch.bool)
        rst_h[:, 0] = True
        val_h = torch.ones((P_h, S_h), device=device, dtype=torch.bool)
        pin_h = torch.zeros((P_h, S_h), device=device, dtype=torch.bool)
        unpin_h = torch.zeros((P_h, S_h), device=device, dtype=torch.bool)
        g2_init = car_g2.init_state(P_h, device=device, dtype=torch.float32)

        out_k = hip.forward_interleaved_with_carrier_g2(
            x3_h, fs_h, sn_h, mi_h, doc_h, rst_h, val_h, pin_h, unpin_h,
            g2_init, adapter, compact_two_slot=False, write_threshold=0.01,
        )
        out_2 = hip.forward_interleaved_with_carrier_g2(
            x3_h, fs_h, sn_h, mi_h, doc_h, rst_h, val_h, pin_h, unpin_h,
            g2_init, adapter, compact_two_slot=True, write_threshold=0.01,
        )
        q_exp = torch.randn((P_h, S_h, cfg_h.d_concept), device=device)
        f_k, r_k = hip.read_expression_chunk_triangular(q_exp, doc_h, val_h, out_k.write_events, seg_reset=rst_h)
        f_2, r_2 = hip.read_expression_chunk_triangular(q_exp, doc_h, val_h, out_2.write_events, seg_reset=rst_h)
        assert out_2.write_events.beta.shape[2] == 2
        _record("Hip.2slot_vs_Kslot.c_fused", torch.float32, out_k.c_fused_seq, out_2.c_fused_seq)
        _record("Hip.2slot_vs_Kslot.f_hip", torch.float32, f_k, f_2)
        _record("Hip.2slot_vs_Kslot.rho_out", torch.float32, r_k, r_2)
        _record("Hip.2slot_vs_Kslot.max_beta", torch.float32, out_k.max_beta_seq, out_2.max_beta_seq)

        # --- End-to-End DCPAModelFlat Triton vs PyTorch Parity ---
        cfg_e2e = DCPAFlatConfig.flat_micro()
        model = DCPAModelFlat(cfg_e2e).to(device).eval()
        batch_e2e = _make_synthetic_batch(cfg_e2e, device)
        e2e_dt = dtypes[0]
        with torch.amp.autocast("cuda", dtype=e2e_dt, enabled=(e2e_dt != torch.float32)):
            with triton_fused_override(False):
                out_ref = model(batch_e2e, stage="full")
            with triton_fused_override(True):
                out_tri = model(batch_e2e, stage="full")
        _record("E2E.DCPAModelFlat.f_out_seg", e2e_dt, out_ref.f_out_seg, out_tri.f_out_seg, relax=True)
        _record("E2E.DCPAModelFlat.byte_logits", e2e_dt, out_ref.pmd.byte_logits, out_tri.pmd.byte_logits, relax=True)

    return results


def run_training_grad_parity_suite(device: torch.device, dtypes: list[torch.dtype]) -> list[dict[str, Any]]:
    """Verify exact forward + analytical backward gradients for Stage 1-3 training custom_ops."""
    print("\n[2/4] Training Forward + Backward Gradient Parity Suite (Ops 1-7)")
    print(f"  {'Test Name':<46} {'Dtype':<8} {'MaxAbs':>10} {'MaxRel':>10} {'Status':>8}")
    print("  " + "-" * 86)
    results: list[dict[str, Any]] = []

    def _check(name: str, dtype: torch.dtype, ref: torch.Tensor, test: torch.Tensor, relax: bool = False) -> None:
        atol, rtol = _tols_for_dtype(dtype, relax_attn=relax)
        if dtype != torch.float32:
            atol = max(atol, 3e-2 if dtype == torch.bfloat16 else 8e-3)
            rtol = max(rtol, 3e-2 if dtype == torch.bfloat16 else 8e-3)
        max_abs, max_rel = _error_metrics(ref, test)
        ok = bool(torch.allclose(ref.float(), test.float(), atol=atol, rtol=rtol))
        status = "PASS" if ok else "FAIL"
        print(f"  {name:<46} {str(dtype).replace('torch.', ''):<8} {max_abs:>10.2e} {max_rel:>10.2e} {status:>8}", flush=True)
        results.append({"name": name, "dtype": str(dtype), "max_abs": max_abs, "max_rel": max_rel, "pass": ok})
        if not ok:
            raise AssertionError(f"Training grad check FAILED for {name} ({dtype}): max_abs={max_abs}, max_rel={max_rel}")

    torch.manual_seed(5678)
    for dt in dtypes:
        # --- Op 1A & 1B: Flash Window (L1) & Unified Window+Graph+Sink (L4/L6, K=10 non-pow2) ---
        P, S, W, H, Dh, K = 2, 128, 32, 8, 64, 10
        scale = 1.0 / math.sqrt(float(Dh))
        doc = torch.zeros((P, S), device=device, dtype=torch.int32)
        doc[:, 50:115] = 1
        doc[:, 115:] = -1
        val = doc >= 0

        q0 = torch.randn((P, S, H, Dh), device=device, dtype=dt) * 0.5
        k0 = torch.randn((P, S, H, Dh), device=device, dtype=dt) * 0.5
        v0 = torch.randn((P, S, H, Dh), device=device, dtype=dt) * 0.5
        sg0 = torch.randn((P, S, H, K), device=device, dtype=torch.float32) * 0.4
        vg0 = torch.randn((P, S, K, H, Dh), device=device, dtype=dt).transpose(-3, -2) * 0.5
        sink0 = torch.randn((H,), device=device, dtype=torch.float32) * 0.2
        g_out = torch.randn((P, S, H, Dh), device=device, dtype=dt) * 0.5

        def _ref_l4_bwd(q_i, k_i, v_i, sg_i, vg_i, sk_i):
            Nc = S // W
            q_t = q_i.view(P, Nc, W, H, Dh).permute(0, 1, 3, 2, 4)
            k_t = k_i.view(P, Nc, W, H, Dh).permute(0, 1, 3, 2, 4)
            v_t = v_i.view(P, Nc, W, H, Dh).permute(0, 1, 3, 2, 4)
            doc_t = doc.view(P, Nc, W)
            val_t = val.view(P, Nc, W)
            z = torch.zeros((P, 1, H, W, Dh), device=device, dtype=dt)
            k_2w = torch.cat([torch.cat([z, k_t[:, :-1]], dim=1), k_t], dim=3)
            v_2w = torch.cat([torch.cat([z, v_t[:, :-1]], dim=1), v_t], dim=3)
            nd = torch.full((P, 1, W), -1, device=device, dtype=torch.int32)
            doc_2w = torch.cat([torch.cat([nd, doc_t[:, :-1]], dim=1), doc_t], dim=2)
            diff = (torch.arange(W, device=device) + W)[:, None] - torch.arange(2 * W, device=device)[None, :]
            in_sp = (diff >= 1) & (diff <= W)
            mask = (
                (doc_t.unsqueeze(-1) == doc_2w.unsqueeze(-2))
                & (doc_t.unsqueeze(-1) >= 0)
                & val_t.unsqueeze(-1)
                & in_sp.view(1, 1, W, 2 * W)
            ).unsqueeze(2)
            sw = torch.matmul(q_t, k_2w.transpose(-2, -1)).float() * scale
            sw = torch.where(mask, sw, torch.full_like(sw, -1.0e9))
            sg_t = sg_i.view(P, Nc, W, H, K).permute(0, 1, 3, 2, 4)
            sk = sk_i.view(1, 1, H, 1, 1).expand(P, Nc, H, W, 1)
            att = F.softmax(torch.cat([sw, sg_t, sk], dim=-1), dim=-1)
            att_w = att[..., : 2 * W].to(dt)
            att_g = att[..., 2 * W : 2 * W + K].to(dt)
            gv_t = vg_i.reshape(P, Nc, W, H, K, Dh).permute(0, 1, 3, 2, 4, 5)
            ctx = (torch.matmul(att_w, v_2w) + torch.matmul(att_g.unsqueeze(-2), gv_t).squeeze(-2))
            return ctx.permute(0, 1, 3, 2, 4).reshape(P, S, H, Dh)

        q_r, k_r, v_r = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
        sg_r, vg_r, sk_r = sg0.clone().requires_grad_(True), vg0.clone().detach().requires_grad_(True), sink0.clone().requires_grad_(True)
        o_r = _ref_l4_bwd(q_r, k_r, v_r, sg_r, vg_r, sk_r)
        o_r.backward(g_out)

        q_t, k_t, v_t = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
        sg_t, vg_t, sk_t = sg0.clone().requires_grad_(True), vg0.clone().detach().requires_grad_(True), sink0.clone().requires_grad_(True)
        with triton_fused_override(True):
            o_t = flash_window_graph_attn_autograd(
                q_t, k_t, v_t, doc, val, window_size=W, scale=scale, strict_past=True,
                scores_g=sg_t, v_g=vg_t, b_sink=sk_t,
            )
        assert o_t is not None
        o_t.backward(g_out)
        _check("Train.Op1.L4_Unified.fwd", dt, o_r, o_t, relax=True)
        _check("Train.Op1.L4_Unified.dQ", dt, q_r.grad, q_t.grad, relax=True)
        _check("Train.Op1.L4_Unified.dK", dt, k_r.grad, k_t.grad, relax=True)
        _check("Train.Op1.L4_Unified.dV", dt, v_r.grad, v_t.grad, relax=True)
        _check("Train.Op1.L4_Unified.dScores_g", dt, sg_r.grad, sg_t.grad, relax=True)
        _check("Train.Op1.L4_Unified.dV_g", dt, vg_r.grad, vg_t.grad, relax=True)
        _check("Train.Op1.L4_Unified.dSink", dt, sk_r.grad, sk_t.grad, relax=True)

        # Op 1A: L1 inclusive window (strict_past=False, no graph/sink) + ragged partial tile S_rag=99!
        S_rag = 99
        doc_rag = doc[:, :S_rag].contiguous()
        val_rag = val[:, :S_rag].contiguous()
        q1_0 = q0[:, :S_rag].contiguous()
        k1_0 = k0[:, :S_rag].contiguous()
        v1_0 = v0[:, :S_rag].contiguous()
        go1_0 = g_out[:, :S_rag].contiguous()

        def _ref_l1_rag(q_i, k_i, v_i):
            idx_s = torch.arange(S_rag, device=device)
            diff_m = idx_s[:, None] - idx_s[None, :]
            in_w = (diff_m >= 0) & (diff_m < W)
            same = (doc_rag[:, :, None] == doc_rag[:, None, :]) & (doc_rag[:, :, None] >= 0) & val_rag[:, :, None]
            dfb = (diff_m == 0)[None, :, :] & ((~val_rag[:, :, None]) | (doc_rag[:, :, None] < 0))
            m_full = (same & in_w[None, :, :]) | dfb  # [P, S_rag, S_rag]
            qh = q_i.permute(0, 2, 1, 3)
            kh = k_i.permute(0, 2, 1, 3)
            vh = v_i.permute(0, 2, 1, 3)
            sc = torch.matmul(qh, kh.transpose(-2, -1)).float() * scale
            sc = torch.where(m_full.unsqueeze(1), sc, torch.full_like(sc, -1.0e9))
            att = F.softmax(sc, dim=-1).to(dt)
            return torch.matmul(att, vh).permute(0, 2, 1, 3).contiguous()

        q1r, k1r, v1r = q1_0.clone().requires_grad_(True), k1_0.clone().requires_grad_(True), v1_0.clone().requires_grad_(True)
        o1r = _ref_l1_rag(q1r, k1r, v1r)
        o1r.backward(go1_0)

        q1t, k1t, v1t = q1_0.clone().requires_grad_(True), k1_0.clone().requires_grad_(True), v1_0.clone().requires_grad_(True)
        with triton_fused_override(True):
            o1t = flash_window_graph_attn_autograd(
                q1t, k1t, v1t, doc_rag, val_rag, window_size=W, scale=scale, strict_past=False
            )
        assert o1t is not None
        o1t.backward(go1_0)
        _check("Train.Op1A.L1_Ragged(S=99).fwd", dt, o1r, o1t, relax=True)
        _check("Train.Op1A.L1_Ragged(S=99).dQ", dt, q1r.grad, q1t.grad, relax=True)
        _check("Train.Op1A.L1_Ragged(S=99).dK", dt, k1r.grad, k1t.grad, relax=True)
        _check("Train.Op1A.L1_Ragged(S=99).dV", dt, v1r.grad, v1t.grad, relax=True)

        # --- Op 2: Flash CopyRing (non-pow2 d_k=24, d_s=192, H=8, plus partial-tile S_rag=99 check!) ---
        d_k_c, d_s_c = 24, 192
        scale_c = 1.0 / math.sqrt(float(d_k_c))
        qc0 = torch.randn((P, S, H, d_k_c), device=device, dtype=dt) * 0.5
        kc0 = torch.randn((P, S, H, d_k_c), device=device, dtype=dt) * 0.5
        fs0 = torch.randn((P, S, d_s_c), device=device, dtype=dt) * 0.5
        skc0 = torch.randn((H,), device=device, dtype=torch.float32) * 0.2
        gc_out = torch.randn((P, S, d_s_c), device=device, dtype=dt) * 0.5

        def _ref_cr_bwd(q_i, k_i, v_i, sk_i):
            Nc = S // W
            B_b = P * Nc
            q_b = q_i.view(P, Nc, W, H, d_k_c).reshape(B_b, W, H, d_k_c).permute(0, 2, 1, 3)
            k_ch = k_i.view(P, Nc, W, H, d_k_c)
            v_ch = v_i.view(P, Nc, W, d_s_c)
            d_ch = doc.view(P, Nc, W)
            kz = torch.zeros((P, 1, W, H, d_k_c), device=device, dtype=dt)
            vz = torch.zeros((P, 1, W, d_s_c), device=device, dtype=dt)
            dz = torch.full((P, 1, W), -1, device=device, dtype=torch.int32)
            k_2w = torch.cat([torch.cat([kz, k_ch[:, :-1]], dim=1), k_ch], dim=2).reshape(B_b, 2 * W, H, d_k_c).permute(0, 2, 1, 3)
            v_2w = torch.cat([torch.cat([vz, v_ch[:, :-1]], dim=1), v_ch], dim=2).reshape(B_b, 2 * W, d_s_c)
            dq_b = d_ch.reshape(B_b, W)
            d_2w = torch.cat([torch.cat([dz, d_ch[:, :-1]], dim=1), d_ch], dim=2).reshape(B_b, 2 * W)
            diff = (torch.arange(W, device=device) + W)[:, None] - torch.arange(2 * W, device=device)[None, :]
            band = ((diff >= 1) & (diff <= W)).view(1, 1, W, 2 * W)
            vw = ((dq_b.unsqueeze(2) == d_2w.unsqueeze(1)) & (dq_b.unsqueeze(2) >= 0)).unsqueeze(1) & band
            sw = torch.matmul(q_b, k_2w.transpose(-2, -1)).float() * scale_c
            sw = torch.where(vw, sw, torch.full_like(sw, float("-inf")))
            sc = sk_i.view(1, H, 1, 1).expand(B_b, H, W, 1)
            aw = F.softmax(torch.cat([sw, sc], dim=-1), dim=-1)[..., : 2 * W].mean(dim=1)
            return torch.matmul(aw.to(dt), v_2w).view(P, S, d_s_c)

        qcr, kcr, fsr, skr = qc0.clone().requires_grad_(True), kc0.clone().requires_grad_(True), fs0.clone().requires_grad_(True), skc0.clone().requires_grad_(True)
        ocr = _ref_cr_bwd(qcr, kcr, fsr, skr)
        ocr.backward(gc_out)

        qct, kct, fst, skt = qc0.clone().requires_grad_(True), kc0.clone().requires_grad_(True), fs0.clone().requires_grad_(True), skc0.clone().requires_grad_(True)
        with triton_fused_override(True):
            oct_ = flash_copy_ring_attn_autograd(qct, kct, fst, doc, skt, window_size=W, scale=scale_c)
        assert oct_ is not None
        oct_.backward(gc_out)
        _check("Train.Op2.CopyRing.fwd", dt, ocr, oct_, relax=True)
        _check("Train.Op2.CopyRing.dQ", dt, qcr.grad, qct.grad, relax=True)
        _check("Train.Op2.CopyRing.dK", dt, kcr.grad, kct.grad, relax=True)
        _check("Train.Op2.CopyRing.dV(f_stem)", dt, fsr.grad, fst.grad, relax=True)
        _check("Train.Op2.CopyRing.dSink", dt, skr.grad, skt.grad, relax=True)

        # Op 2 partial boundary tile test (`S_rag = 99`, non-multiple of BLOCK_M=16 & BLOCK_N=32)
        def _ref_cr_rag(q_i, k_i, v_i, sk_i):
            idx_s = torch.arange(S_rag, device=device)
            diff_m = idx_s[:, None] - idx_s[None, :]
            vw = (
                (doc_rag[:, :, None] == doc_rag[:, None, :])
                & (doc_rag[:, :, None] >= 0)
                & (diff_m >= 1)[None, :, :]
                & (diff_m <= W)[None, :, :]
            ).unsqueeze(1)
            qh = q_i.permute(0, 2, 1, 3)
            kh = k_i.permute(0, 2, 1, 3)
            sw = torch.matmul(qh, kh.transpose(-2, -1)).float() * scale_c
            sw = torch.where(vw, sw, torch.full_like(sw, float("-inf")))
            sc = sk_i.view(1, H, 1, 1).expand(P, H, S_rag, 1)
            aw = F.softmax(torch.cat([sw, sc], dim=-1), dim=-1)[..., :S_rag].mean(dim=1)
            return torch.matmul(aw.to(dt), v_i)

        qcr_g = qc0[:, :S_rag].contiguous().requires_grad_(True)
        kcr_g = kc0[:, :S_rag].contiguous().requires_grad_(True)
        fsr_g = fs0[:, :S_rag].contiguous().requires_grad_(True)
        skr_g = skc0.clone().requires_grad_(True)
        gc_rag = gc_out[:, :S_rag].contiguous()
        _ref_cr_rag(qcr_g, kcr_g, fsr_g, skr_g).backward(gc_rag)

        qct_g = qc0[:, :S_rag].contiguous().requires_grad_(True)
        kct_g = kc0[:, :S_rag].contiguous().requires_grad_(True)
        fst_g = fs0[:, :S_rag].contiguous().requires_grad_(True)
        skt_g = skc0.clone().requires_grad_(True)
        with triton_fused_override(True):
            oct_g = flash_copy_ring_attn_autograd(qct_g, kct_g, fst_g, doc_rag, skt_g, window_size=W, scale=scale_c)
        assert oct_g is not None
        oct_g.backward(gc_rag)
        _check("Train.Op2.CopyRing_Ragged(S=99).dQ", dt, qcr_g.grad, qct_g.grad, relax=True)
        _check("Train.Op2.CopyRing_Ragged(S=99).dK", dt, kcr_g.grad, kct_g.grad, relax=True)
        _check("Train.Op2.CopyRing_Ragged(S=99).dV", dt, fsr_g.grad, fst_g.grad, relax=True)

        # --- Op 3: Fused Cosine-Linear-CE (V=256, D=192, h_eps=1e-2, w_eps=1e-6) ---
        N_ce, D_ce = 4097, 192  # non-pow2 N and D!
        h_ce0 = torch.randn((N_ce, D_ce), device=device, dtype=dt) * 0.6
        w_ce0 = torch.randn((256, D_ce), device=device, dtype=torch.float32) * 0.2
        tmp_ce0 = torch.tensor(8.0, device=device, dtype=torch.float32)
        tgt_ce = torch.randint(0, 256, (N_ce,), device=device, dtype=torch.uint8)
        g_ce = torch.rand((N_ce,), device=device, dtype=torch.float32) * 0.1

        h_r, w_r, t_r = h_ce0.clone().requires_grad_(True), w_ce0.clone().requires_grad_(True), tmp_ce0.clone().requires_grad_(True)
        with triton_fused_override(False):
            ce_r = fused_cosine_linear_ce(h_r, w_r, t_r, tgt_ce, h_eps=1e-2, w_eps=1e-6)
        ce_r.backward(g_ce)

        h_t, w_t, t_t = h_ce0.clone().requires_grad_(True), w_ce0.clone().requires_grad_(True), tmp_ce0.clone().requires_grad_(True)
        with triton_fused_override(True):
            ce_t = fused_cosine_linear_ce(h_t, w_t, t_t, tgt_ce, h_eps=1e-2, w_eps=1e-6)
        ce_t.backward(g_ce)
        _check("Train.Op3.CosineCE(4097x192).ce", dt, ce_r, ce_t, relax=True)
        _check("Train.Op3.CosineCE(4097x192).dH", dt, h_r.grad, h_t.grad, relax=True)
        _check("Train.Op3.CosineCE(4097x192).dW", dt, w_r.grad, w_t.grad, relax=True)
        _check("Train.Op3.CosineCE(4097x192).dTemp", dt, t_r.grad, t_t.grad, relax=True)

        # --- Op 4A: Training RMSNorm (37x768) ---
        xr0 = torch.randn((37, 768), device=device, dtype=dt)
        wr0 = torch.randn((768,), device=device, dtype=torch.float32)
        gyr = torch.randn((37, 768), device=device, dtype=dt)
        x_rr, w_rr = xr0.clone().requires_grad_(True), wr0.clone().requires_grad_(True)
        with triton_fused_override(False):
            y_rr = fused_rmsnorm(x_rr, w_rr, 1e-6)
        y_rr.backward(gyr)
        x_rt, w_rt = xr0.clone().requires_grad_(True), wr0.clone().requires_grad_(True)
        with triton_fused_override(True):
            y_rt = fused_rmsnorm_autograd(x_rt, w_rt, 1e-6)
        assert y_rt is not None
        y_rt.backward(gyr)
        _check("Train.Op4.RMSNorm(37x768).dX", dt, x_rr.grad, x_rt.grad)
        _check("Train.Op4.RMSNorm(37x768).dW", dt, w_rr.grad, w_rt.grad, relax=True)

        # --- Op 4B: Training Masked SwiGLU (NaN-safe tail) ---
        gu0 = torch.randn((317, 768), device=device, dtype=dt)
        act_m = (torch.arange(317, device=device) < 250).unsqueeze(-1)
        gu0[250:] = float("nan")
        g_sw = torch.randn((317, 384), device=device, dtype=dt)
        gu_r = gu0.clone().requires_grad_(True)
        with triton_fused_override(False):
            sw_r = fused_masked_swiglu(gu_r, active_row=act_m)
        sw_r.backward(g_sw)
        gu_t = gu0.clone().requires_grad_(True)
        with triton_fused_override(True):
            sw_t = fused_masked_swiglu_autograd(gu_t, active_row=act_m)
        assert sw_t is not None
        sw_t.backward(g_sw)
        assert torch.isfinite(gu_t.grad).all(), "Training masked SwiGLU backward must emit finite zero grads on NaN tails!"
        _check("Train.Op4.MaskedSwiGLU(317x384).dGU", dt, gu_r.grad, gu_t.grad)

        # --- Op 4C: Training Atomic-Free MoE Unpermute-Residual (k=2) ---
        xm0 = torch.randn((317, 768), device=device, dtype=dt)
        ysm0 = torch.randn((317, 768), device=device, dtype=dt)
        yrm0 = torch.randn((317 * 2, 768), device=device, dtype=dt)
        pm0 = torch.randperm(317 * 2, device=device, dtype=torch.int64)
        gbm0 = torch.rand((317, 2), device=device, dtype=torch.float32)
        smm0 = torch.rand((317,), device=device) > 0.15
        g_mo = torch.randn((317, 768), device=device, dtype=dt)

        xmr, ysmr, yrmr, gbmr = xm0.clone().requires_grad_(True), ysm0.clone().requires_grad_(True), yrm0.clone().requires_grad_(True), gbm0.clone().requires_grad_(True)
        with triton_fused_override(False):
            omr = fused_moe_unpermute_residual(xmr, ysmr, yrmr, pm0, gbmr, sample_mask=smm0)
        omr.backward(g_mo)
        xmt, ysmt, yrmt, gbmt = xm0.clone().requires_grad_(True), ysm0.clone().requires_grad_(True), yrm0.clone().requires_grad_(True), gbm0.clone().requires_grad_(True)
        with triton_fused_override(True):
            omt = fused_moe_unpermute_residual_autograd(xmt, ysmt, yrmt, pm0, gbmt, sample_mask=smm0)
        assert omt is not None
        omt.backward(g_mo)
        _check("Train.Op4.MoEUnperm(k=2).dY_raw", dt, yrmr.grad, yrmt.grad)
        _check("Train.Op4.MoEUnperm(k=2).dG_base", dt, gbmr.grad, gbmt.grad, relax=True)

        # --- Op 6: K2 Orthogonal RoPE Training Autograd (ConceptRoPE2D, HoloRoPE, Gather+HoloRoPE) ---
        xr2_0 = torch.randn((4, 65, 8, 24), device=device, dtype=dt)
        gr2_0 = torch.randn_like(xr2_0)
        pos2_0 = torch.arange(65, device=device, dtype=torch.int32).unsqueeze(0).expand(4, 65)
        dep2_0 = torch.randint(0, 16, (4, 65), device=device, dtype=torch.int32)
        xr2_r = xr2_0.clone().requires_grad_(True)
        with triton_fused_override(False):
            apply_concept_rope_2d(xr2_r, pos2_0, dep2_0, inverse=False).backward(gr2_0)
        xr2_t = xr2_0.clone().requires_grad_(True)
        with triton_fused_override(True):
            yr2_t = fused_concept_rope_2d_autograd(xr2_t, pos2_0, dep2_0, inverse=False)
            assert yr2_t is not None
            yr2_t.backward(gr2_0)
        _check("Train.Op6.ConceptRoPE2D(4x65x8x24).dX", dt, xr2_r.grad, xr2_t.grad)

        xh_0 = torch.randn((4, 65, 192), device=device, dtype=dt)
        gh_0 = torch.randn_like(xh_0)
        ph_0 = torch.randint(1, 17, (4, 65), device=device, dtype=torch.int32)
        xh_r = xh_0.clone().requires_grad_(True)
        with triton_fused_override(False):
            apply_holographic_rope(xh_r, ph_0, max_pos=16, inverse=False).backward(gh_0)
        xh_t = xh_0.clone().requires_grad_(True)
        cos_h, sin_h = _get_rope_tables(192, 33.0, 16, 16, device)
        with triton_fused_override(True):
            yh_t = fused_holographic_rope_autograd(xh_t, ph_0, max_pos=16, cos_tbl=cos_h, sin_tbl=sin_h, inverse=False)
            assert yh_t is not None
            yh_t.backward(gh_0)
        _check("Train.Op6.HoloRoPE_Tbl(4x65x192).dX", dt, xh_r.grad, xh_t.grad)

        sv_0 = torch.randn((4, 48, 192), device=device, dtype=dt)
        b2s_0 = torch.randint(0, 49, (4, 513), device=device, dtype=torch.int32)  # 48 == trash slot!
        ip_0 = torch.randint(1, 17, (4, 513), device=device, dtype=torch.int32)
        ggh_0 = torch.randn((4, 513, 192), device=device, dtype=dt)
        sv_r = sv_0.clone().requires_grad_(True)
        with triton_fused_override(False):
            gather_and_apply_holographic_rope(sv_r, b2s_0, ip_0, inverse=True, max_pos=16).backward(ggh_0)
        sv_t = sv_0.clone().requires_grad_(True)
        with triton_fused_override(True):
            ygh_t = fused_gather_holographic_rope_autograd(sv_t, b2s_0, ip_0, cos_h, sin_h, max_pos=16, inverse=True)
            assert ygh_t is not None
            ygh_t.backward(ggh_0)
        _check("Train.Op6.GatherHoloRoPE(4x513x192).dSeg", dt, sv_r.grad, sv_t.grad, relax=True)

        # --- Op 7: K5 ContractiveGraphCarrier 4-Step Full-Grad Training Parity (non-pow2 K=10, D=768) ---
        cfg_k5 = DCPAFlatConfig.flat_206m()
        cfg_k5.k_slots = 10
        cfg_k5.c_scan = 4
        cfg_k5.carrier_grad_guard = "none"  # un-detach 100% of carry, STE, occupancy & merge scorer paths!
        P_k5, C_k5 = 6, 4
        x_k5_0 = torch.randn((P_k5, C_k5, cfg_k5.d_concept), device=device, dtype=dt) * 0.3
        rst_k5 = torch.zeros((P_k5, C_k5), device=device, dtype=torch.bool)
        rst_k5[0, 2] = True
        val_k5 = torch.ones((P_k5, C_k5), device=device, dtype=torch.bool)
        val_k5[-1, -1] = False
        pin_k5 = torch.zeros((P_k5, C_k5), device=device, dtype=torch.bool)
        pin_k5[1, 1] = True
        pin_k5[2, 2] = True
        unpin_k5 = torch.zeros((P_k5, C_k5), device=device, dtype=torch.bool)
        unpin_k5[1, 3] = True
        gs_k5 = torch.randn((P_k5, C_k5, 10, cfg_k5.d_concept), device=device, dtype=torch.float32) * 0.2
        ge_k5 = torch.randn((P_k5, C_k5, 10, 10, cfg_k5.d_r), device=device, dtype=torch.float32) * 0.2
        go_k5 = torch.randn((P_k5, C_k5, 10), device=device, dtype=torch.float32) * 0.2

        for pin_flag, tag in ((False, "G1"), (True, "G2_Pin")):
            car_r = ContractiveGraphCarrier(cfg_k5, pin_enabled=pin_flag, return_prior=False).to(device=device)
            car_t = ContractiveGraphCarrier(cfg_k5, pin_enabled=pin_flag, return_prior=False).to(device=device)
            car_t.load_state_dict(car_r.state_dict())

            st0_base = car_r.init_state(P_k5, device=device, dtype=dt)
            if pin_flag:
                st0_base.slot0_pinned[0] = True
                st0_base.slot0_pinned[3] = True

            def _run_car(car_m: ContractiveGraphCarrier, tri_flag: bool):
                x_i = x_k5_0.clone().requires_grad_(True)
                s0 = st0_base.slots.detach().clone().requires_grad_(True)
                e0 = st0_base.edges.detach().clone().requires_grad_(True)
                o0 = st0_base.occ.detach().clone().requires_grad_(True)
                st_in = type(st0_base)(slots=s0, edges=e0, occ=o0, slot0_pinned=st0_base.slot0_pinned.clone())
                with triton_fused_override(tri_flag), torch.amp.autocast("cuda", dtype=dt, enabled=(dt != torch.float32)):
                    s_seq, e_seq, o_seq, *_ = car_m.forward_chunk(
                        st_in, x_i, rst_k5, val_k5,
                        pin_chunk=pin_k5 if pin_flag else None,
                        unpin_chunk=unpin_k5 if pin_flag else None,
                    )
                loss = (s_seq.float() * gs_k5).sum() + (e_seq.float() * ge_k5).sum() + (o_seq.float() * go_k5).sum()
                loss.backward()
                return x_i.grad, s0.grad, e0.grad, o0.grad

            dx_r, ds_r, de_r, do_r = _run_car(car_r, False)
            dx_t, ds_t, de_t, do_t = _run_car(car_t, True)
            _check(f"Train.Op7.Carrier{tag}(K=10,D=768).dX_in", dt, dx_r, dx_t, relax=True)
            _check(f"Train.Op7.Carrier{tag}(K=10,D=768).dSlots0", dt, ds_r, ds_t, relax=True)
            _check(f"Train.Op7.Carrier{tag}(K=10,D=768).dEdges0", dt, de_r, de_t, relax=True)
            _check(f"Train.Op7.Carrier{tag}(K=10,D=768).dOcc0", dt, do_r, do_t, relax=True)
            _check(
                f"Train.Op7.Carrier{tag}(K=10,D=768).dW_pair",
                dt,
                car_r.w_pair_score.weight.grad,
                car_t.w_pair_score.weight.grad,
                relax=True,
            )
            _check(
                f"Train.Op7.Carrier{tag}(K=10,D=768).dW_mrg",
                dt,
                car_r.w_merge_delta.weight.grad,
                car_t.w_merge_delta.weight.grad,
                relax=True,
            )

    # --- Op 5: Single-Pass `static_lif_scan` Discrete Kernel (UTF-8 multi-byte + doc reset + pad) ---
    P_l, T_l = 16, 2048
    info_l = torch.rand((P_l, T_l), device=device, dtype=torch.float32) * 3.0
    dinfo_l = torch.rand((P_l, T_l), device=device, dtype=torch.float32) * 1.5
    # Mix ASCII, 2-byte, 3-byte, 4-byte UTF-8 lead & continuation bytes
    rb_l = torch.randint(0, 256, (P_l, T_l), device=device, dtype=torch.uint8)
    doc_l = torch.zeros((P_l, T_l), device=device, dtype=torch.int32)
    ds_l = torch.zeros((P_l, T_l), device=device, dtype=torch.bool)
    de_l = torch.zeros((P_l, T_l), device=device, dtype=torch.bool)
    doc_l[:, 900:1900] = 1
    doc_l[:, 1900:] = -1
    ds_l[:, 0] = True
    ds_l[:, 900] = True
    de_l[:, 899] = True
    de_l[:, 1899] = True
    th_l = torch.tensor(4.2, device=device, dtype=torch.float32)

    with triton_fused_override(False):
        v_ref, sp_ref = static_lif_scan(info_l, dinfo_l, rb_l, doc_l, ds_l, de_l, 0.85, 1.0, 0.5, th_l, max_seg_len=16)
    with triton_fused_override(True):
        v_tri, sp_tri = static_lif_scan(info_l, dinfo_l, rb_l, doc_l, ds_l, de_l, 0.85, 1.0, 0.5, th_l, max_seg_len=16)
    assert torch.equal(sp_ref, sp_tri), f"static_lif_scan spike mismatch: {(sp_ref != sp_tri).sum().item()} diffs!"
    _check("Train.Op5.static_lif_scan.v_tilde(bit-exact)", torch.float32, v_ref, v_tri)

    # --- Op 5B: Single-Pass `static_byte_depths_triggers` (bit-exact vs PyTorch fallback at T=1024!) ---
    P_d, T_d, S_d = 16, 1024, 256
    rb_d = torch.randint(32, 126, (P_d, T_d), device=device, dtype=torch.uint8)
    # Inject brackets, protocol resets (0x04/0x13/0x1E), and \x1dE\n both inside docs and across doc starts
    rb_d[:, 10:50] = ord("(")
    rb_d[:, 50:60] = ord(")")
    rb_d[:, 100] = 0x1D
    rb_d[:, 101] = ord("E")
    rb_d[:, 102] = 0x0A
    rb_d[:, 200] = 0x04
    rb_d[:, 511] = 0x1D
    rb_d[:, 512] = ord("E")
    rb_d[:, 513] = 0x0A
    doc_d = torch.zeros((P_d, T_d), device=device, dtype=torch.int32)
    doc_d[:, 512:950] = 1
    doc_d[:, 950:] = -1
    ds_d = torch.zeros((P_d, T_d), device=device, dtype=torch.bool)
    ds_d[:, 0] = True
    ds_d[:, 512] = True
    de_d = torch.zeros((P_d, T_d), device=device, dtype=torch.bool)
    de_d[:, 511] = True
    de_d[:, 949] = True
    sp_d = torch.zeros((P_d, T_d), device=device, dtype=torch.bool)
    sp_d[:, 7::8] = True
    sp_d[:, 511] = True
    sp_d[:, 949] = True
    seg_map_d = build_static_segment_map(sp_d & (doc_d >= 0), doc_d, ds_d, de_d, grid_segs=S_d)
    with triton_fused_override(False):
        sd_r, ed_r, pt_r, ut_r = compute_static_seg_depths_and_triggers(rb_d, doc_d, ds_d, seg_map_d, S_d)
    with triton_fused_override(True):
        sd_t, ed_t, pt_t, ut_t = compute_static_seg_depths_and_triggers(rb_d, doc_d, ds_d, seg_map_d, S_d)
    assert torch.equal(sd_r, sd_t), "Op5B seg_start_depth mismatch!"
    assert torch.equal(ed_r, ed_t), "Op5B seg_end_depth mismatch!"
    assert torch.equal(pt_r, pt_t), "Op5B seg_pin_trig mismatch!"
    assert torch.equal(ut_r, ut_t), "Op5B seg_unpin_trig mismatch!"
    _check("Train.Op5B.byte_depths_triggers(bit-exact)", torch.float32, ed_r.float(), ed_t.float())
    return results


# ---------------------------------------------------------------------------
# Single-Kernel & End-to-End Roofline Benchmarks
# ---------------------------------------------------------------------------


def run_kernel_benchmarks(
    device: torch.device,
    dtype: torch.dtype,
    warmup: int,
    iters: int,
) -> list[dict[str, Any]]:
    print(f"\n[3/4] Single-Kernel Latency, Effective HBM BW & Peak VRAM ({str(dtype).replace('torch.', '')})")
    print(
        f"  {'Benchmark':<34} {'PyT(ms)':>8} {'Tri(ms)':>8} {'SpdUp':>7} "
        f"{'PyT GB/s':>9} {'Tri GB/s':>9} {'ΔVRAM(MiB)':>11}"
    )
    print("  " + "-" * 92)
    rows: list[dict[str, Any]] = []
    elem_b = 2 if dtype in (torch.float16, torch.bfloat16) else 4

    def _bench(
        name: str,
        bytes_eff: float,
        fn_pyt: Callable[[], Any],
        fn_tri: Callable[[], Any],
        inference_mode: bool = True,
    ) -> None:
        with triton_fused_override(False):
            t_pyt, m_pyt = benchmark_cuda_fn(
                fn_pyt, warmup=warmup, iters=iters, device=device, inference_mode=inference_mode
            )
        with triton_fused_override(True):
            t_tri, m_tri = benchmark_cuda_fn(
                fn_tri, warmup=warmup, iters=iters, device=device, inference_mode=inference_mode
            )
        spd = t_pyt / max(t_tri, 1e-6)
        bw_pyt = (bytes_eff / (t_pyt * 1e-3)) / 1e9
        bw_tri = (bytes_eff / (t_tri * 1e-3)) / 1e9
        d_mem = m_tri - m_pyt
        print(
            f"  {name:<34} {t_pyt:>8.3f} {t_tri:>8.3f} {spd:>6.2f}x "
            f"{bw_pyt:>9.1f} {bw_tri:>9.1f} {d_mem:>+11.1f}",
            flush=True,
        )
        rows.append(
            {
                "name": name,
                "pytorch_ms": round(t_pyt, 4),
                "triton_ms": round(t_tri, 4),
                "speedup": round(spd, 3),
                "pytorch_gbps": round(bw_pyt, 1),
                "triton_gbps": round(bw_tri, 1),
                "peak_vram_delta_mib": round(d_mem, 2),
            }
        )

    P, S, T, W = 32, 640, 4096, 128
    N_flat = P * S  # 20,480
    D, H, Dh, d_s, H_r = 768, 12, 64, 192, 768

    # K1: Residual + RMSNorm (20480 x 768); alternate +x1/-x1 on in-place bench so dx1 NEVER overflows/drifts!
    x1_pos = torch.randn((N_flat, D), device=device, dtype=dtype) * 0.1
    x1_neg = -x1_pos
    dx1 = torch.randn((N_flat, D), device=device, dtype=dtype)
    w1 = torch.ones((D,), device=device, dtype=torch.float32)
    k1_step = 0

    def _pyt_k1_oop() -> tuple[torch.Tensor, torch.Tensor]:
        s = x1_pos + dx1
        return s, fused_rmsnorm(s, w1, 1e-6)

    def _tri_k1_ip() -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal k1_step
        src = x1_pos if (k1_step & 1) == 0 else x1_neg
        k1_step += 1
        return fused_residual_rmsnorm_inplace(src, dx1, w1, 1e-6, mutate_target="delta")

    _bench(
        "K1.Residual+RMSNorm(20480x768)",
        bytes_eff=4.0 * N_flat * D * elem_b,  # read x, read dx, write sum, write norm
        fn_pyt=_pyt_k1_oop,
        fn_tri=_tri_k1_ip,
    )

    # K2A: Concept-RoPE 2D (32 x 640 x 12 x 64); alternate forward/inverse so in-place q2 norm never drifts!
    q2 = torch.randn((P, S, H, Dh), device=device, dtype=dtype)
    pos2 = torch.arange(S, device=device, dtype=torch.int32).unsqueeze(0).expand(P, S)
    dep2 = torch.randint(0, 32, (P, S), device=device, dtype=torch.int32)
    k2_step = 0

    def _tri_k2_ip() -> torch.Tensor:
        nonlocal k2_step
        inv = (k2_step & 1) == 1
        k2_step += 1
        return apply_concept_rope_2d(q2, pos2, dep2, inverse=inv, inplace=True)

    _bench(
        "K2.ConceptRoPE2D_ip(32x640x12x64)",
        bytes_eff=2.0 * P * S * H * Dh * elem_b,
        fn_pyt=lambda: apply_concept_rope_2d(q2, pos2, dep2, inplace=False),
        fn_tri=_tri_k2_ip,
    )

    # K2B: Gather + Inverse Holo-RoPE (32 x 4096 x 192)
    seg2 = torch.randn((P, S, d_s), device=device, dtype=dtype)
    b2s2 = torch.randint(0, S + 1, (P, T), device=device, dtype=torch.int32)
    ipos2 = torch.randint(1, 17, (P, T), device=device, dtype=torch.int32)
    _bench(
        "K2.Gather+HoloRoPE(32x4096x192)",
        bytes_eff=(P * S * d_s + P * T * d_s) * elem_b + 2.0 * P * T * 4,
        fn_pyt=lambda: gather_and_apply_holographic_rope(seg2, b2s2, ipos2, inverse=True, max_pos=16),
        fn_tri=lambda: gather_and_apply_holographic_rope(seg2, b2s2, ipos2, inverse=True, max_pos=16),
    )

    # K3A: Masked SwiGLU (20480 x 1536 -> 768)
    gu3 = torch.randn((N_flat, 2 * H_r), device=device, dtype=dtype)
    act3 = torch.ones((N_flat, 1), device=device, dtype=torch.bool)
    _bench(
        "K3.MaskedSwiGLU(20480x1536->768)",
        bytes_eff=3.0 * N_flat * H_r * elem_b,
        fn_pyt=lambda: fused_masked_swiglu(gu3, active_row=act3),
        fn_tri=lambda: fused_masked_swiglu(gu3, active_row=act3),
    )

    # K3B: Atomic-Free MoE Unpermute + 3-Way Residual (top_k=2, 20480 x 768); alternate +ys/-ys to stay bounded!
    x3 = torch.randn((N_flat, D), device=device, dtype=dtype)
    ys3_pos = torch.randn((N_flat, D), device=device, dtype=dtype) * 0.1
    ys3_neg = -ys3_pos
    yr3_pos = torch.randn((N_flat * 2, D), device=device, dtype=dtype) * 0.1
    yr3_neg = -yr3_pos
    perm3 = torch.randperm(N_flat * 2, device=device, dtype=torch.int64)
    gb3 = torch.rand((N_flat, 2), device=device, dtype=torch.float32)
    sm3 = torch.ones((N_flat,), device=device, dtype=torch.bool)
    k3_step = 0

    def _tri_k3_ip() -> torch.Tensor:
        nonlocal k3_step
        even = (k3_step & 1) == 0
        k3_step += 1
        return fused_moe_unpermute_residual(
            x3, ys3_pos if even else ys3_neg, yr3_pos if even else yr3_neg, perm3, gb3, sample_mask=sm3, inplace_x=True
        )

    _bench(
        "K3.MoE_Unperm+Res(k=2,20480x768)",
        bytes_eff=5.0 * N_flat * D * elem_b,
        fn_pyt=lambda: fused_moe_unpermute_residual(x3, ys3_pos, yr3_pos, perm3, gb3, sample_mask=sm3, inplace_x=False),
        fn_tri=_tri_k3_ip,
    )

    # K4A: Unified L4/L6 Window (W=128) + Graph (K=8) + Sink (32 x 640 x 12 x 64)
    q4 = torch.randn((P, S, H, Dh), device=device, dtype=dtype)
    k4 = torch.randn((P, S, H, Dh), device=device, dtype=dtype)
    v4 = torch.randn((P, S, H, Dh), device=device, dtype=dtype)
    doc4 = torch.zeros((P, S), device=device, dtype=torch.int32)
    val4 = torch.ones((P, S), device=device, dtype=torch.bool)
    sg4 = torch.randn((P, S, H, 8), device=device, dtype=torch.float32)
    vg4 = torch.randn((P, S, 8, H, Dh), device=device, dtype=dtype).transpose(-3, -2)
    sink4 = torch.zeros((H,), device=device, dtype=torch.float32)
    scale4 = 1.0 / math.sqrt(float(Dh))

    def _pyt_l4() -> torch.Tensor:
        Nc = S // W
        q_t = q4.view(P, Nc, W, H, Dh).permute(0, 1, 3, 2, 4)
        k_t = k4.view(P, Nc, W, H, Dh).permute(0, 1, 3, 2, 4)
        v_t = v4.view(P, Nc, W, H, Dh).permute(0, 1, 3, 2, 4)
        z = torch.zeros((P, 1, H, W, Dh), device=device, dtype=dtype)
        k_2w = torch.cat([torch.cat([z, k_t[:, :-1]], dim=1), k_t], dim=3)
        v_2w = torch.cat([torch.cat([z, v_t[:, :-1]], dim=1), v_t], dim=3)
        sw = torch.matmul(q_t, k_2w.transpose(-2, -1)).float() * scale4
        sg_t = sg4.view(P, Nc, W, H, 8).permute(0, 1, 3, 2, 4)
        sk = sink4.view(1, 1, H, 1, 1).expand(P, Nc, H, W, 1)
        att = F.softmax(torch.cat([sw, sg_t, sk], dim=-1), dim=-1)
        gv_t = vg4.reshape(P, Nc, W, H, 8, Dh).permute(0, 1, 3, 2, 4, 5)
        return torch.matmul(att[..., : 2 * W].to(dtype), v_2w) + torch.matmul(
            att[..., 2 * W : 2 * W + 8].to(dtype).unsqueeze(-2), gv_t
        ).squeeze(-2)

    _bench(
        "K4.UnifiedWinGraph(32x640,W=128)",
        bytes_eff=(4.0 * P * S * H * Dh + P * S * H * 8 * Dh) * elem_b,
        fn_pyt=_pyt_l4,
        fn_tri=lambda: fused_window_graph_attn(
            q4, k4, v4, doc4, val4, window_size=W, scale=scale4, strict_past=True,
            scores_g=sg4, v_g=vg4, b_sink=sink4,
        ),
    )

    # K4B: CopyRing (32 x 640, d_k=24, d_s=192, H=8)
    cfg48 = DCPAFlatConfig.flat_48m()
    ring48 = HolographicCopyRing(cfg48).to(device=device, dtype=dtype).eval()
    q_cr = torch.randn((P, S, cfg48.d_concept), device=device, dtype=dtype)
    f_cr = torch.randn((P, S, cfg48.d_s), device=device, dtype=dtype)
    _bench(
        "K4.CopyRing(32x640,d_k=24,d_s=192)",
        bytes_eff=(2.0 * P * S * cfg48.d_s + P * S * cfg48.d_concept) * elem_b,
        fn_pyt=lambda: ring48(q_cr, f_cr, doc4),
        fn_tri=lambda: ring48(q_cr, f_cr, doc4),
    )

    # K5: Carrier G1 16-step chunk scan (P=32, C=16, K=8, D=768)
    cfg206 = DCPAFlatConfig.flat_206m()
    car5 = ContractiveGraphCarrier(cfg206, pin_enabled=False, return_prior=False).to(device=device, dtype=dtype).eval()
    st5 = car5.init_state(P, device=device, dtype=dtype)
    x5 = torch.randn((P, 16, cfg206.d_concept), device=device, dtype=dtype)
    r5 = torch.zeros((P, 16), device=device, dtype=torch.bool)
    v5 = torch.ones((P, 16), device=device, dtype=torch.bool)
    _bench(
        "K5.CarrierG1_Chunk(32x16,D=768)",
        bytes_eff=16.0 * (3.0 * P * 8 * 768 + 3.0 * P * 8 * 8 * 32) * elem_b,
        fn_pyt=lambda: car5.forward_chunk(st5, x5, r5, v5),
        fn_tri=lambda: car5.forward_chunk(st5, x5, r5, v5),
    )

    # --- Training Fwd+Bwd Single-Op Microbenchmarks ---
    # Train Op 3: Fused Cosine-Linear-CE Fwd+Bwd (N=131,072, D=192, V=256 — eliminates 134 MiB FP32 logits!)
    N_ce_b = P * T  # 131,072
    h_ce = torch.randn((N_ce_b, d_s), device=device, dtype=dtype, requires_grad=True)
    w_ce = torch.randn((256, d_s), device=device, dtype=torch.float32, requires_grad=True)
    tmp_ce = torch.tensor(8.0, device=device, dtype=torch.float32, requires_grad=True)
    tgt_ce = torch.randint(0, 256, (N_ce_b,), device=device, dtype=torch.uint8)

    def _train_cosine_ce_step() -> None:
        h_ce.grad = None
        w_ce.grad = None
        tmp_ce.grad = None
        ce = fused_cosine_linear_ce(h_ce, w_ce, tmp_ce, tgt_ce, h_eps=1e-2, w_eps=1e-6)
        ce.mean().backward()

    _bench(
        "T.CosineCE_FwdBwd(131Kx192)",
        bytes_eff=3.0 * N_ce_b * d_s * elem_b + 4.0 * 256 * d_s * 4,
        fn_pyt=_train_cosine_ce_step,
        fn_tri=_train_cosine_ce_step,
        inference_mode=False,
    )

    # Train Op 1: Flash Unified L4/L6 Fwd+Bwd (32 x 640 x 12 x 64, W=128, K=8)
    q4_t = torch.randn((P, S, H, Dh), device=device, dtype=dtype, requires_grad=True)
    k4_t = torch.randn((P, S, H, Dh), device=device, dtype=dtype, requires_grad=True)
    v4_t = torch.randn((P, S, H, Dh), device=device, dtype=dtype, requires_grad=True)
    sg4_t = torch.randn((P, S, H, 8), device=device, dtype=torch.float32, requires_grad=True)
    vg4_t = torch.randn((P, S, 8, H, Dh), device=device, dtype=dtype).transpose(-3, -2).detach().requires_grad_(True)
    sk4_t = torch.zeros((H,), device=device, dtype=torch.float32, requires_grad=True)
    g4_out = torch.randn((P, S, H, Dh), device=device, dtype=dtype)

    def _pyt_l4_train() -> None:
        for t_p in (q4_t, k4_t, v4_t, sg4_t, vg4_t, sk4_t):
            t_p.grad = None
        Nc = S // W
        qt = q4_t.view(P, Nc, W, H, Dh).permute(0, 1, 3, 2, 4)
        kt = k4_t.view(P, Nc, W, H, Dh).permute(0, 1, 3, 2, 4)
        vt = v4_t.view(P, Nc, W, H, Dh).permute(0, 1, 3, 2, 4)
        z = torch.zeros((P, 1, H, W, Dh), device=device, dtype=dtype)
        k2w = torch.cat([torch.cat([z, kt[:, :-1]], dim=1), kt], dim=3)
        v2w = torch.cat([torch.cat([z, vt[:, :-1]], dim=1), vt], dim=3)
        sw = torch.matmul(qt, k2w.transpose(-2, -1)).float() * scale4
        sgt = sg4_t.view(P, Nc, W, H, 8).permute(0, 1, 3, 2, 4)
        sk = sk4_t.view(1, 1, H, 1, 1).expand(P, Nc, H, W, 1)
        att = F.softmax(torch.cat([sw, sgt, sk], dim=-1), dim=-1)
        gvt = vg4_t.reshape(P, Nc, W, H, 8, Dh).permute(0, 1, 3, 2, 4, 5)
        out = (
            torch.matmul(att[..., : 2 * W].to(dtype), v2w)
            + torch.matmul(att[..., 2 * W : 2 * W + 8].to(dtype).unsqueeze(-2), gvt).squeeze(-2)
        ).permute(0, 1, 3, 2, 4).reshape(P, S, H, Dh)
        out.backward(g4_out)

    def _tri_l4_train() -> None:
        for t_p in (q4_t, k4_t, v4_t, sg4_t, vg4_t, sk4_t):
            t_p.grad = None
        out = flash_window_graph_attn_autograd(
            q4_t, k4_t, v4_t, doc4, val4, window_size=W, scale=scale4, strict_past=True,
            scores_g=sg4_t, v_g=vg4_t, b_sink=sk4_t,
        )
        assert out is not None
        out.backward(g4_out)

    _bench(
        "T.FlashL4_FwdBwd(32x640,W=128)",
        bytes_eff=3.0 * (4.0 * P * S * H * Dh + P * S * H * 8 * Dh) * elem_b,
        fn_pyt=_pyt_l4_train,
        fn_tri=_tri_l4_train,
        inference_mode=False,
    )

    # Train Op 5: Single-Pass Triton `static_lif_scan` (32 x 4096)
    info_b = torch.rand((P, T), device=device, dtype=torch.float32) * 3.0
    dinfo_b = torch.rand((P, T), device=device, dtype=torch.float32) * 1.5
    rb_b = torch.randint(32, 126, (P, T), device=device, dtype=torch.uint8)
    doc_b = torch.zeros((P, T), device=device, dtype=torch.int32)
    ds_b = torch.zeros((P, T), device=device, dtype=torch.bool)
    de_b = torch.zeros((P, T), device=device, dtype=torch.bool)
    ds_b[:, 0] = True
    de_b[:, -1] = True
    th_b = torch.tensor(4.5, device=device, dtype=torch.float32)
    _bench(
        "T.StaticLIFScan(32x4096)",
        bytes_eff=P * T * (4 + 4 + 1 + 4 + 1 + 1 + 4 + 1),
        fn_pyt=lambda: static_lif_scan(info_b, dinfo_b, rb_b, doc_b, ds_b, de_b, 0.85, 1.0, 0.5, th_b, 16),
        fn_tri=lambda: static_lif_scan(info_b, dinfo_b, rb_b, doc_b, ds_b, de_b, 0.85, 1.0, 0.5, th_b, 16),
    )

    # Train Op 6: Gather+HoloRoPE Fwd+Bwd (32 x 4096 x 192 — eliminates [P, T, d_s] saved trig/gather tensors!)
    sv_tr = torch.randn((P, S, d_s), device=device, dtype=dtype, requires_grad=True)
    g_gh_tr = torch.randn((P, T, d_s), device=device, dtype=dtype)

    def _train_gather_holo() -> None:
        sv_tr.grad = None
        out = gather_and_apply_holographic_rope(sv_tr, b2s2, ipos2, inverse=True, max_pos=16)
        out.backward(g_gh_tr)

    _bench(
        "T.GatherHoloRoPE_FwdBwd(32x4Kx192)",
        bytes_eff=2.0 * (P * T * d_s * elem_b + P * S * d_s * elem_b + P * T * 8),
        fn_pyt=_train_gather_holo,
        fn_tri=_train_gather_holo,
        inference_mode=False,
    )

    # Train Op 7: Carrier G1 16-Step Chunk Fwd+Bwd (P=32, C=16, K=8, D=768)
    car5_tr = ContractiveGraphCarrier(cfg206, pin_enabled=False, return_prior=False).to(device=device).train()
    x5_tr = torch.randn((P, 16, cfg206.d_concept), device=device, dtype=dtype, requires_grad=True)
    gs5_tr = torch.randn((P, 16, 8, cfg206.d_concept), device=device, dtype=dtype)
    ge5_tr = torch.randn((P, 16, 8, 8, cfg206.d_r), device=device, dtype=dtype)

    def _train_car_chunk() -> None:
        car5_tr.zero_grad(set_to_none=True)
        x5_tr.grad = None
        with torch.amp.autocast("cuda", dtype=dtype, enabled=(dtype != torch.float32)):
            st5_tr = car5_tr.init_state(P, device=device, dtype=dtype)
            s_q, e_q, *_ = car5_tr.forward_chunk(st5_tr, x5_tr, r5, v5)
        (s_q * gs5_tr).sum().add((e_q * ge5_tr).sum()).backward()

    _bench(
        "T.CarrierG1_FwdBwd(32x16,D=768)",
        bytes_eff=32.0 * (3.0 * P * 8 * 768 + 3.0 * P * 8 * 8 * 32) * elem_b,
        fn_pyt=_train_car_chunk,
        fn_tri=_train_car_chunk,
        inference_mode=False,
    )

    return rows


def run_e2e_benchmarks(
    preset: str,
    device: torch.device,
    dtype: torch.dtype,
    warmup: int,
    iters: int,
    compile_e2e: bool = False,
) -> dict[str, Any]:
    cfg_map = {
        "micro": DCPAFlatConfig.flat_micro,
        "48m": DCPAFlatConfig.flat_48m,
        "48m_en": DCPAFlatConfig.flat_48m,
        "206m": DCPAFlatConfig.flat_206m,
        "300m": DCPAFlatConfig.flat_300m,
        "650m": DCPAFlatConfig.flat_650m,
    }
    cfg = cfg_map[preset]()
    torch.cuda.empty_cache()
    total_vram_gib = torch.cuda.get_device_properties(device).total_memory / (1024**3)
    compact_gpu = bool(preset != "micro" and total_vram_gib < 20.0)
    use_ckpt = compact_gpu
    ckpt_tag = ", grad_ckpt=True" if use_ckpt else ""
    print(
        f"\n[4/4] End-to-End DCPAModelFlat-{preset.upper()} Inference & Stage 1-3 Training "
        f"({str(dtype).replace('torch.', '')}{ckpt_tag})",
        flush=True,
    )
    print(f"  {'Workload':<38} {'Base(ms)':>9} {'Opt(ms)':>9} {'SpdUp':>7} {'BaseVRAM':>10} {'OptVRAM':>10}", flush=True)
    print("  " + "-" * 88, flush=True)
    model = DCPAModelFlat(cfg).to(device).eval()
    batch = _make_synthetic_batch(cfg, device)
    use_amp = dtype != torch.float32

    def _print_row(label: str, t0: float, t1: float, m0: float, m1: float) -> None:
        print(
            f"  {label:<38} {t0:>9.2f} {t1:>9.2f} {t0/max(t1,1e-6):>6.2f}x {m0:>8.1f}MB {m1:>8.1f}MB",
            flush=True,
        )

    fwd_warmup = 1 if compact_gpu else max(3, warmup // 3)
    fwd_iters = 3 if compact_gpu else max(8, iters // 4)

    def _run_stage(stage_name: str, triton_on: bool) -> tuple[float, float]:
        torch.cuda.empty_cache()

        def _fn() -> Any:
            with torch.amp.autocast("cuda", dtype=dtype, enabled=use_amp):
                return model(batch, stage=stage_name)  # type: ignore[arg-type]

        with triton_fused_override(triton_on):
            return benchmark_cuda_fn(_fn, warmup=fwd_warmup, iters=fwd_iters, device=device)

    t_c_pyt, m_c_pyt = _run_stage("cortex", False)
    t_c_tri, m_c_tri = _run_stage("cortex", True)
    _print_row("Forward (stage=cortex, PyT->Tri)", t_c_pyt, t_c_tri, m_c_pyt, m_c_tri)
    t_f_pyt, m_f_pyt = _run_stage("full", False)
    t_f_tri, m_f_tri = _run_stage("full", True)
    _print_row("Forward (stage=full, PyT->Tri)", t_f_pyt, t_f_tri, m_f_pyt, m_f_tri)

    # Stage 1 (Sensory) & Stage 2-3 (Cortex) Training Step (Fwd + Bwd): Baseline vs Triton custom_ops + return_logits=False
    def _run_train_step(stage_name: str, triton_on: bool, ret_logits: bool) -> tuple[float, float]:
        torch.cuda.empty_cache()
        model.train()
        model.set_stage_mode(stage_name)  # type: ignore[arg-type]
        step_warmup = (1 if stage_name != "sensory" else 2) if compact_gpu else max(2, warmup // 5)
        step_iters = (3 if stage_name != "sensory" else 5) if compact_gpu else max(5, iters // 8)

        def _fn() -> None:
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=dtype, enabled=use_amp):
                out = model(
                    batch,
                    stage=stage_name,  # type: ignore[arg-type]
                    use_checkpoint=use_ckpt,
                    return_logits=ret_logits,
                )
            out.loss_total.backward()

        with triton_fused_override(triton_on):
            res = benchmark_cuda_fn(
                _fn, warmup=step_warmup, iters=step_iters, device=device, inference_mode=False
            )
        model.zero_grad(set_to_none=True)
        model.eval()
        torch.cuda.empty_cache()
        return res

    t_s1_pyt, m_s1_pyt = _run_train_step("sensory", False, True)
    t_s1_tri, m_s1_tri = _run_train_step("sensory", True, False)
    _print_row("Train Fwd+Bwd (Stage 1 sensory)", t_s1_pyt, t_s1_tri, m_s1_pyt, m_s1_tri)
    t_s2_pyt, m_s2_pyt = _run_train_step("cortex", False, True)
    t_s2_tri, m_s2_tri = _run_train_step("cortex", True, False)
    _print_row("Train Fwd+Bwd (Stage 2-3 cortex)", t_s2_pyt, t_s2_tri, m_s2_pyt, m_s2_tri)

    t_s2_cmp, m_s2_cmp = 0.0, 0.0
    if compile_e2e:
        model.train()
        model.set_stage_mode("cortex")
        model.enable_compiled_submodules(device, mode="default", compile_cortical=True)
        try:
            t_s2_cmp, m_s2_cmp = _run_train_step("cortex", True, False)
        finally:
            model.disable_compiled_submodules()
            model.eval()
        _print_row("Train Fwd+Bwd (Stage 2-3 Tri+Compile)", t_s2_pyt, t_s2_cmp, m_s2_pyt, m_s2_cmp)

    # Also measure Stage 4 Hippocampus 2-slot vs K-slot on a 2-chunk slice
    P_h = min(cfg.grid_lanes, 16)
    S_h = cfg.hip_chunk_size * 2
    x3_h = torch.randn((P_h, S_h, cfg.d_concept), device=device, dtype=dtype)
    fs_h = torch.randn((P_h, S_h, cfg.d_s), device=device, dtype=dtype)
    sn_h = torch.rand((P_h, S_h), device=device)
    mi_h = torch.rand((P_h, S_h), device=device) * 4.0
    doc_h = torch.zeros((P_h, S_h), device=device, dtype=torch.int32)
    rst_h = torch.zeros((P_h, S_h), device=device, dtype=torch.bool)
    rst_h[:, 0] = True
    val_h = torch.ones((P_h, S_h), device=device, dtype=torch.bool)
    pin_h = torch.zeros((P_h, S_h), device=device, dtype=torch.bool)
    unpin_h = torch.zeros((P_h, S_h), device=device, dtype=torch.bool)
    g2_init = model.carrier_g2.init_state(P_h, device=device, dtype=dtype)
    q_h = torch.randn((P_h, S_h, cfg.d_concept), device=device, dtype=dtype)

    def _hip_pass(compact: bool) -> Any:
        with torch.amp.autocast("cuda", dtype=dtype, enabled=use_amp):
            ho = model.hippocampus.forward_interleaved_with_carrier_g2(
                x3_h, fs_h, sn_h, mi_h, doc_h, rst_h, val_h, pin_h, unpin_h,
                g2_init, model._g2_carrier_step_adapter, compact_two_slot=compact,
            )
            return model.hippocampus.read_expression_chunk_triangular(q_h, doc_h, val_h, ho.write_events, seg_reset=rst_h)

    with triton_fused_override(True):
        t_h_k, m_h_k = benchmark_cuda_fn(lambda: _hip_pass(False), warmup=3, iters=10, device=device)
        t_h_2, m_h_2 = benchmark_cuda_fn(lambda: _hip_pass(True), warmup=3, iters=10, device=device)
    _print_row("Hippocampus (K-slot -> 2-slot compact)", t_h_k, t_h_2, m_h_k, m_h_2)

    # Single-document streaming decode latency (128 bytes -> ~13 segments, exercises SGSC skip + PMD + CopyRing + G1/G2)
    doc_stream = torch.randint(32, 126, (128,), device=device, dtype=torch.uint8)
    with triton_fused_override(False):
        t_dec_pyt, m_dec_pyt = benchmark_cuda_fn(
            lambda: model.forward_streaming_sequence(doc_stream, hip_enabled=True),
            warmup=2,
            iters=5,
            device=device,
        )
    with triton_fused_override(True):
        t_dec_tri, m_dec_tri = benchmark_cuda_fn(
            lambda: model.forward_streaming_sequence(doc_stream, hip_enabled=True),
            warmup=2,
            iters=5,
            device=device,
        )
    _print_row("Streaming Decode (128B, PyT->Tri)", t_dec_pyt, t_dec_tri, m_dec_pyt, m_dec_tri)

    return {
        "preset": preset,
        "cortex_pytorch_ms": round(t_c_pyt, 3),
        "cortex_triton_ms": round(t_c_tri, 3),
        "cortex_speedup": round(t_c_pyt / max(t_c_tri, 1e-6), 3),
        "full_pytorch_ms": round(t_f_pyt, 3),
        "full_triton_ms": round(t_f_tri, 3),
        "full_speedup": round(t_f_pyt / max(t_f_tri, 1e-6), 3),
        "train_stage1_pytorch_ms": round(t_s1_pyt, 3),
        "train_stage1_triton_ms": round(t_s1_tri, 3),
        "train_stage1_speedup": round(t_s1_pyt / max(t_s1_tri, 1e-6), 3),
        "train_stage1_vram_delta_mib": round(m_s1_tri - m_s1_pyt, 1),
        "train_stage23_pytorch_ms": round(t_s2_pyt, 3),
        "train_stage23_triton_ms": round(t_s2_tri, 3),
        "train_stage23_speedup": round(t_s2_pyt / max(t_s2_tri, 1e-6), 3),
        "train_stage23_vram_delta_mib": round(m_s2_tri - m_s2_pyt, 1),
        "train_stage23_compiled_ms": round(t_s2_cmp, 3),
        "train_stage23_compiled_speedup": round(t_s2_pyt / max(t_s2_cmp, 1e-6), 3) if t_s2_cmp > 0.0 else 0.0,
        "train_stage23_compiled_vram_mib": round(m_s2_cmp, 1),
        "hip_kslot_ms": round(t_h_k, 3),
        "hip_2slot_ms": round(t_h_2, 3),
        "hip_speedup": round(t_h_k / max(t_h_2, 1e-6), 3),
        "decode_128b_pytorch_ms": round(t_dec_pyt, 3),
        "decode_128b_triton_ms": round(t_dec_tri, 3),
        "decode_128b_speedup": round(t_dec_pyt / max(t_dec_tri, 1e-6), 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Cloud GPU Triton Correctness & Benchmark Suite (DCPA-Flat v3.3)")
    parser.add_argument("--preset", choices=["micro", "48m", "48m_en", "206m", "300m", "650m"], default="48m")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--skip-e2e", action="store_true")
    parser.add_argument("--compile-e2e", action="store_true", help="Also benchmark Stage 2-3 with torch.compile enabled")
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA device not available. Run this script on a cloud NVIDIA GPU server.", file=sys.stderr)
        return 2
    if not HAS_TRITON:
        print("ERROR: OpenAI Triton is not installed in this Python environment.", file=sys.stderr)
        return 2

    device = torch.device("cuda:0")
    hw = print_hardware_info(device)

    bench_dtype = _dtype_from_str(args.dtype)
    native_bf16 = _has_native_bf16(device)
    if bench_dtype == torch.bfloat16 and not native_bf16:
        print("WARNING: GPU lacks native BF16 Tensor Cores (SM < 8.0, e.g. T4); falling back to FP16 for benchmark.")
        bench_dtype = torch.float16

    test_dtypes = [torch.float32, torch.float16]
    if native_bf16:
        test_dtypes.append(torch.bfloat16)

    correctness = run_correctness_suite(device, test_dtypes)
    train_grad_parity = run_training_grad_parity_suite(device, test_dtypes)
    kernels = run_kernel_benchmarks(device, bench_dtype, warmup=args.warmup, iters=args.iters)
    e2e = (
        {}
        if args.skip_e2e
        else run_e2e_benchmarks(
            args.preset, device, bench_dtype, warmup=args.warmup, iters=args.iters, compile_e2e=args.compile_e2e
        )
    )

    report = {
        "hardware": hw,
        "correctness": correctness,
        "train_grad_parity": train_grad_parity,
        "kernels": kernels,
        "e2e": e2e,
    }
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {args.json_out}")

    print("\nALL CORRECTNESS ASSERTIONS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
