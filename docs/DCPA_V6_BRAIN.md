# DCPA v6 — Brain-Native Loop Hybrid + EpisodicSlotBank + Unified Surprise

Branch: `feat/dcpa-v6-brain`

> **First-Principles Synthesis**: Combines v5's hardware-native O(1) parallel cortex (`~50×` faster than v4, `0` custom Triton kernels) with true **recurrent latent thinking** (Huginn/Ouro-style `SharedCore × R` + deep-loop `Top-0` sparsity) and **complementary continual learning** (v4's `EpisodicSlotBank` redesigned for `< 4%` overhead + Additive Dead-Zone sleep plugins). All Route-2 Transformer grafting baggage is removed (v5 remains preserved on `feat/dcpa-v5-surprise`).

## Architecture Overview

```text
Raw UTF-8 Bytes (V=256, zero tokenizer)
   │
   ▼
LocalByteEncoder (W_byte=32 SDPA) ──► Causal Reflex Surprise s_t = -log p_fast(x_t | x_{<t}) (detached vocab)
   │  Dynamic Byte Patching (~6x compression, surprise-weighted pool-in + end-byte anchor)
   ▼
Prelude (2L: DeltaNet, DeltaNet) ──► Anchor Representation x_pre
   │                                    │
   │                                    ▼ (Written ONCE per C_ep=64 chunk, Top-2 salient)
   │                        ┌───────────────────────────────┐
   │                        │ Shared EpisodicSlotBank (O(1))│ ◄── Cosine conflict overwrite (sim>=0.82)
   │                        │ 256/512 slots, hit-LRU refresh│     One-shot exact recall & corrections
   │                        └──────────────┬────────────────┘
   ▼                                       │ (Multi-hop read-only query in EVERY loop!)
╔══════════════════════════════════════════▼═════════════════╗
║   Iterative SharedCore x R (2L: DeltaNet + SWA W=64)       ║
║   • Anchor input injection: RMSNorm(h + sigmoid(α)·x_pre)  ║
║     (no fixed step_emb -> extrapolates R=1..16 cleanly!)   ║
║   • Per-loop independent O(1) state state[r]               ║
║   • Deep-loop r >= 1 Decoupled Soft-Ramp Arousal Gate:     ║
║     a_i = sp(w_s)·sp(S_p) + sp(w_d)·sp(z_churn) + u^T ĥ_i ║
║     quantile deadband locks ~72% Top-0 | ~18% Top-1 | 10%  ║
║   • Zero-Sync MoE: Time-Major Static Bucket BMM (T4/MPS)   ║
║     & Sentinel-Tail F.grouped_mm (SM80+ BF16)              ║
╚═══════════════════════════════╤════════════════════════════╝
   ▲                            │ (Train: heavy-tailed R in {1,2,3,4,6,8}, last-2 TBPTT)
   └────────────────────────────┘ (Infer: --think-steps R + optional --auto-ponder)
   │
   ▼
Coda (2L: DeltaNet, SWA W=64)  [1x pass]
   │
   ▼
LocalByteDecoder (W_byte=32 SDPA, weight-tied) ──► Next-byte logits
```

### Key Alignment Invariant (`W_swa = 128`, `delta_chunk = ep_chunk = 64`)
- `delta_chunk_size = 64`, `ep_chunk_size = 64`, `swa_window = 128` (`grid_segs = 384` is cleanly divisible by both `64` and `128`):
  - Within 128 patches (~768 bytes), `SWA (W=128)` provides crisp exact local attention (matching Row A flat fairly).
  - Beyond 64–128 patches, `EpisodicSlotBank` flushes chunk-boundary Top-`m` (`m=2`) entries with cosine conflict overwrite (`sim >= 0.82`) and zero-sandwich `q_pre` access-based LRU hit refresh (`hit_sim >= 0.65`), creating zero blind spot while guaranteeing `< 1e-5` batch-vs-streaming parity.

### Zero-Sync MoE, Bounded Cosine Arousal Gate & Ouro Deep Supervision
- **Zero-Sync Hardware Backends**: Eliminates all `.tolist()` / `nonzero()` host-sync bubbles during training (`100% torch.compile(fullgraph=True)` & DDP straggler-free, real-time `drop` rate telemetry):
  - **Non-SM80 CUDA (T4 SM75) / MPS / CPU training**: Time-Major `[S, P]` strictly-causal `cumsum` → 16-aligned static capacity buckets `[E, C_cap, D]` (`C_base = 1.68·N/E`, `C_deep = 0.62·N/E`) → 2× `torch.bmm` (rare overflow smoothly degrades to always-on `Shared Expert`).
  - **SM80+ CUDA BF16**: Zero-sync sentinel-tail `argsort` → GPU `offs` → `F.grouped_mm` with tail-NaN mask.
  - **Eval & O(1) Streaming**: Exact zero-drop path preserving `< 1e-4` batch↔stream parity.
- **Strictly Bounded Soft-Ramp Arousal Gate (`D + 2` params/layer)**: Unit-normalized cosine semantic probe `2·cos(h_hat, u_hat) ∈ [-2, +2]` + bounded non-negative neuromodulators `2·sig(w_s)·sp(S_p) + 2·sig(w_d)·sp(z_churn)` + bias-free DeepSeek-V3 router (`b_bal lr = 1e-2`). Physically immune to norm runaway and expert collapse, locking `deep_top0_ratio ∈ [66%, 78%]` and `moe_drop_rate < 2%` across long runs.
- **Ouro Damped Residual Refinement + Multi-Depth Supervision**: `h_{r} = h_{r-1} + tanh(core_out_scale)·(Core(h_in) - h_in)` starting from `x_pre`, with `R ∈ {2, 3, 4, 6, 8}` and auxiliary early-exit CE at depth `R-1` (`lambda_deep_sup = 0.25`) for monotonic test-time depth scaling.

## Verified Presets & Footprints

| Preset | Config | Backbone (`Pre + Core×R + Coda`) | Total Params | Active / Patch | Episodic Bank | O(1) State (FP32) |
|---|---|---|---:|---:|---:|---:|
| `v6_22m` | [dcpa_v6_22m.yaml](../configs/v6/dcpa_v6_22m.yaml) | `2L + 2L×R + 2L`, `D=384, E=4` | `21.30M` | `11.53M` | `149K` (`128×128`) | `1.63 MB` |
| `v6_48m_flat` *(Row A)* | [dcpa_v6_48m_flat.yaml](../configs/v6/dcpa_v6_48m_flat.yaml) | `8L Flat` (`W=128`), `D=512, E=8` | `53.12M` | `21.27M` | OFF | `1.98 MB` |
| `v6_48m_flat_ep` *(Row A+Ep)* | [dcpa_v6_48m_flat_ep.yaml](../configs/v6/dcpa_v6_48m_flat_ep.yaml) | `4L + Ep + 4L` (`W=128`), `D=512, E=8` | `53.39M` | `21.54M` | `264K` (`256×192`) | `2.31 MB` |
| `v6_48m_loop` *(Row B)* | [dcpa_v6_48m_loop.yaml](../configs/v6/dcpa_v6_48m_loop.yaml) | `2L + 2L×R + 2L` (`W=128`), `D=512, E=8` | `53.22M` | `19.47M` | OFF | `2.98 MB` |
| **`v6_48m`** *(Row C)* | [dcpa_v6_48m.yaml](../configs/v6/dcpa_v6_48m.yaml) | `2L + 2L×R + 2L` (`W=128`), `D=512, E=8` | **`53.49M`** | **`19.73M`** | `264K` (`256×192`) | **`3.31 MB`** |
| `v6_200m` | [dcpa_v6_200m.yaml](../configs/v6/dcpa_v6_200m.yaml) | `3L + 3L×R + 3L`, `D=768, E=16` | `210.16M` | `53.56M` (`25.5%`) | `494K` (`512×256`) | `6.70 MB` |
| `v6_500m` | [dcpa_v6_500m.yaml](../configs/v6/dcpa_v6_500m.yaml) | `4L + 3L×R + 4L`, `D=1024, E=16` | `505.41M` | `122.62M` (`24.3%`) | `659K` (`512×256`) | `9.25 MB` |

### Milestone 2 Design Invariant (Long-Term Sleep Plugin Compaction)
- Personal sleep memories are periodically compacted via mixed replay (new awake fragments + historical replay) into a single atomically-swapped `personal_sleep.dcpa_expert.safetensors` rather than accumulating unbounded fragmented plugin files, preventing dead-zone overlap and routing drift over months of continual learning.

## Milestone 1 Kill-Gates (Gates 1–4)

- **Gate 1 (Throughput Ceiling)**: 51M on 2×T4 `>= 65–70 KB/s` (`<= 25–30%` overhead vs `v6_48m_flat`), 0 custom Triton kernels.
- **Gate 2 (Test-Time Loop Scaling)**: With frozen weights, `val_bpb` / reasoning probes monotonically improve across `R = 1 → 2 → 4 → 6`.
- **Gate 3 (Episodic Recall & Conflict Overwrite)**: `EpisodicSlotBank` stays active (`ep_attn_mass > 0`, `ep_overwrite_rate > 0`) and significantly beats Row B on long-range binding & mid-stream correction probes (`data/episodic_mixer.py`).
- **Gate 4 (Pure Language Parity)**: Pure-language 5k ablation (`--episodic-mix-prob 0.0`) achieves `val_bpb <= 1.5546`.
- *(Milestone 2 adds Gate 5: offline sleep consolidation into zero-drift Additive Dead-Zone plugins.)*

## Quick Commands

```bash
# 1. Full v6 verification suite (causality, multi-doc isolation, batch<->stream parity, TBPTT, Top-0, DDP)
dcpa-train-py/.venv/bin/pytest -v tests/test_v6_architecture.py

# 2. Gate 1 apples-to-apples speed comparison (Row A flat vs Row B loop vs Row C full v6)
PYTHONPATH=.:dcpa-train-py python scripts/benchmark_v6.py --compare-ablation --iters 8 --dtype auto

# 3. 4-step end-to-end smoke check (includes Gate 2 multi-depth eval & Gate 3 episodic probe)
PYTHONPATH=.:dcpa-train-py python train/train_v6.py --smoke --out-dir /tmp/dcpa_v6_smoke

# 4. 3-way 5k pure-language fairness ablation (Row A / Row B / Row C)
python train/train_v6.py --config configs/v6/dcpa_v6_48m_flat.yaml --total-steps 5000 --out-dir artifacts/v6_rowA_flat
python train/train_v6.py --config configs/v6/dcpa_v6_48m_loop.yaml --total-steps 5000 --out-dir artifacts/v6_rowB_loop
python train/train_v6.py --config configs/v6/dcpa_v6_48m.yaml --episodic-mix-prob 0.0 --total-steps 5000 --out-dir artifacts/v6_rowC_pure

# 5. Full Brain Training (with 8% online long-range binding & conflict-overwrite mix)
python train/train_v6.py --config configs/v6/dcpa_v6_48m.yaml --out-dir artifacts/v6_48m_brain

# 6. O(1) Streaming Chat with controllable thinking depth & read-only auto-ponder
python scripts/chat_v6.py --ckpt artifacts/v6_48m_brain/ckpt_latest.pt --think-steps 3 --auto-ponder
```
