# DCPA v5 Minimalist Parallel Architecture

Branch: `feat/dcpa-v5-minimal`

## Design Philosophy

DCPA v5 cuts ~90% of the legacy v1–v4 complexity while preserving every high-leverage systems advantage:

1. **Zero-Tokenizer Dynamic Byte Patching (~6× Compression)**:
   - Raw UTF-8 bytes (`V = 256`) enter a 2-layer causal local byte encoder (`W_byte = 32` native SDPA).
   - `DynamicBytePatcher` predicts strictly causal, UTF-8-safe end-of-patch boundaries in **O(1) parallel depth** (zero 2048-step serial LIF scan, zero holographic RoPE, zero AST counters) and pools bytes via static `S + 1` overflow-safe scatter with H-Net STE + exact ratio loss.
2. **Uniform Hardware-Native O(1) Hybrid Backbone (`3:1` DeltaNet + SWA + DecoupledMoE)**:
   - Replaces dual nonlinear `Carrier G1/G2` (96 serial steps), `EpisodicSlotBank` (48 serial Python loops), `CopyRing`, `L7–L8 MoD`, and `JEPA` with **N homogeneous layers** alternating:
     - **Gated DeltaNet (`3/4` of layers)**: Chunk-Parallel WY / UT solver (`C = 64`, 100% Tensor-Core GEMMs + batched `solve_triangular`), strict multi-document isolation, O(1) fast associative memory with native overwrite semantics.
     - **Causal Sliding-Window Attention (`1/4` of layers, `W = 128`)**: Native PyTorch SDPA / FlashAttention with QK-RMSNorm & standard 1D RoPE.
     - **DecoupledMoE**: 1 Always-On Shared SwiGLU + `E` Routed SwiGLU (`F.grouped_mm`) + aux-loss-free `b_bal` + optional hot-mountable dead-zone plugins (`0.0` drift on non-target inputs).
3. **Lightweight Local Byte Decoder (`W_byte = 32`, Weight-Tied)**:
   - Replaces inverse RoPE demodulation, `w_chi` handoff gate, 128B differentiable pushdown stack (`parallel_stack_scan`), and motor charge depletion gate (`L_halt`) with 2 lightweight causal `W_byte = 32` SDPA layers conditioned on strictly causal `z_hat[byte_to_seg[t]]` + `intra_patch_pos`.
4. **1 Training Stage · 2 Losses · 0 Custom Triton Kernels**:
   - `loss_total = loss_lang + lambda_ratio * loss_ratio` (down from 8 losses & 5 stages).
   - 100% pure PyTorch + native SDPA / `F.grouped_mm`, natively runnable on CUDA, Apple Silicon MPS, and CPU.

## Presets & Verified Counts

| Preset | Config | Total Params | Avg Active / Patch | Backbone Layout | O(1) State (FP32) |
|---|---|---:|---:|---|---:|
| `v5_22m` | `configs/v5/dcpa_v5_22m.yaml` | 23,246,442 | 12,629,610 | 8L (6 DeltaNet + 2 SWA), `D=384, E=4 Top-1` | ~1.5 MB (~0.8 MB BF16) |
| `v5_48m` | `configs/v5/dcpa_v5_48m.yaml` | 53,156,578 | 20,126,434 | 8L (6 DeltaNet + 2 SWA), `D=512, E=8 Top-1` | ~2.0 MB (~1.1 MB BF16) |
| `v5_200m` | `configs/v5/dcpa_v5_200m.yaml` | ~200M | ~95M | 12L (9 DeltaNet + 3 SWA), `D=768, E=8 Top-2` | ~4.4 MB (~2.3 MB BF16) |

## Quick Commands

```bash
# Run full causality, multi-doc isolation, streaming parity & gradient verification
pytest -v tests/test_v5_architecture.py

# Fast 4-step end-to-end smoke training
python train/train_v5.py --config configs/v5/dcpa_v5_22m.yaml --smoke --out-dir /tmp/dcpa_v5_smoke

# Real training (reuses existing artifacts/data/{train,val}.{bin,idx})
python train/train_v5.py --config configs/v5/dcpa_v5_48m.yaml --data-dir artifacts/data --out-dir artifacts/v5_48m

# Benchmark throughput, VRAM & O(1) state
python scripts/benchmark_v5.py --preset v5_48m --iters 6 --dtype auto
```
