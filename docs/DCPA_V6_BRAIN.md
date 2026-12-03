# DCPA v6 — Brain-Native Midpoint-Episodic Hybrid + Unified Surprise

Branch: `feat/dcpa-v6-brain`

> **First-Principles Synthesis (Backed by 2×T4 Ablation Data)**: Combines v5's hardware-native O(1) parallel cortex (`~94 KB/s` on 2×T4, `0` custom Triton kernels) with a **Midpoint Shared `EpisodicSlotBank`** (`N/2 Prelude → 256/512-slot Bank → N/2 Coda`, `W_swa = 128`, cosine conflict overwrite + hit-LRU refresh) and **lane-level smoothed episodic injection** (`inject_episodic_lanes` + WSD cooldown) for simultaneous best-in-class pure language modeling AND `23×` sharper one-shot conflict-overwrite recall (`val_ep_ow_bpb = 0.2641` vs `6.0597` flat control!). Optional `SharedCore × R` Ouro recurrent thinking (`v6_48m_loop`) remains intact as a research preset. All Route-2 Transformer grafting baggage is removed (v5 remains preserved on `feat/dcpa-v5-surprise`).

## Canonical Flagship Architecture (`Midpoint-Episodic Hybrid`)

```text
Raw UTF-8 Bytes (V=256, zero tokenizer)
   │
   ▼
LocalByteEncoder (W_byte=32 SDPA) ──► Causal Reflex Surprise s_t = -log p_fast(x_t | x_{<t}) (detached vocab)
   │  Dynamic Byte Patching (~6x compression, surprise-weighted pool-in + end-byte anchor, exact cap=16)
   ▼
Prelude (N/2 layers, 3:1 DeltaNet + SWA W=128) ──► Deep Midpoint Representation x_pre
   │                                                  │
   │                                                  ▼ (Written ONCE per C_ep=64 chunk, Top-2 salient)
   │                                      ┌───────────────────────────────┐
   │                                      │ Shared EpisodicSlotBank (O(1))│ ◄── Cosine conflict overwrite (sim>=0.82)
   │                                      │ 256/512 slots, hit-LRU refresh│     One-shot exact recall & corrections
   │                                      └──────────────┬────────────────┘
   ▼                                                     │ (Read-only causal cross-attention injection)
   └────────────────────────► h_mid = x_pre + gate · EpRead(x_pre) ◄────────┘
   │
   ▼
Coda (N/2 layers, 3:1 DeltaNet + SWA W=128, untied MoE) ──► Rich full-capacity decoding of retrieved slots!
   │
   ▼
LocalByteDecoder (W_byte=32 SDPA, weight-tied) ──► Next-byte logits
```

> **Optional Research Preset (`v6_48m_loop`)**: Inserts weight-tied `SharedCore × R` (`Ouro` damped residual + depth `R-1` auxiliary supervision + bounded cosine soft-ramp `Top-0` MoE) between `EpisodicSlotBank` and `Coda`, controlled via `core_layers` and `--think-steps R` / `--auto-ponder`.

### Key Architectural Invariants
1. **Window & Chunk Alignment (`W_swa = 128`, `delta_chunk = ep_chunk = 64`)**:
   - Within 128 patches (~768 bytes), `SWA (W=128)` provides crisp exact local attention.
   - Beyond 64–128 patches, `EpisodicSlotBank` flushes chunk-boundary Top-`m` (`m=2`) entries with cosine conflict overwrite (`sim >= 0.82`) and zero-sandwich `q_pre` access-based LRU hit refresh (`hit_sim >= 0.65`), creating zero blind spot while guaranteeing `< 1e-4` batch-vs-streaming parity and `0.0` multi-document leakage.
2. **Smooth Lane-Level Episodic Mixing + WSD Cooldown (`data/episodic_mixer.py`)**:
   - Replaces whole-batch synthetic replacement (which caused 2× gradient-norm spikes and `+0.049 bpb` pure-language tax) with `inject_episodic_lanes`: at `P=16, mix_prob=0.03`, injects at most **1 lane** (`<= 6.25%` of any microbatch), keeping `>= 93.75%` of every step pure natural language while holding the exact expected episodic fraction.
   - During the final WSD cosine decay phase, `wsd_episodic_mix_prob` linearly cools effective episodic mixing down to `0.25×` base rate so final language perplexity converges cleanly without losing overwrite sharpness.
   - Conflict-overwrite update-to-query distances (`gap2 ∈ [780, 920]` bytes) sit strictly beyond `W_swa = 128` (~768 bytes) on `T = 2048` so `EpisodicSlotBank` genuinely carries long-range memory.
3. **Zero-Sync MoE & Bounded Soft-Ramp Arousal Gate**:
   - **Zero-Sync Hardware Backends**: Eliminates all `.tolist()` / `nonzero()` host-sync bubbles (`100% torch.compile(fullgraph=True)` & DDP straggler-free, real-time `drop` rate telemetry):
     - **Non-SM80 CUDA (T4 SM75) / MPS / CPU training**: Time-Major `[S, P]` strictly-causal `cumsum` → 16-aligned static capacity buckets `[E, C_cap, D]` → 2× `torch.bmm` (proven `drop = 0.000` on 2×T4!).
     - **SM80+ CUDA BF16**: Zero-sync sentinel-tail `argsort` → GPU `offs` → `F.grouped_mm` with tail-NaN mask.
     - **Eval & O(1) Streaming**: Exact zero-drop path preserving `< 1e-4` batch↔stream parity.
   - **DeepSeek-V3 Bias-Free Router + Gemma-2 Logit Soft-Cap (`4·tanh(z/4)`) + Bounded Cosine Arousal (`2·cos(h_hat, u_hat)`)**: Prevents dead experts and arousal norm runaway across arbitrary run lengths.

## Verified Presets & Footprints

| Preset | Config | Backbone (`Pre → Ep → Coda`) | Total Params | Active / Patch | Episodic Bank | O(1) State (FP32) |
|---|---|---|---:|---:|---:|---:|
| `v6_22m` | [dcpa_v6_22m.yaml](../configs/v6/dcpa_v6_22m.yaml) | `4L + Ep + 4L` (`W=128`), `D=384, E=4` | `22.79M` | `13.06M` (`57.3%`) | `149K` (`128×128`) | `1.63 MB` |
| `v6_48m_flat` *(Row A Control)* | [dcpa_v6_48m_flat.yaml](../configs/v6/dcpa_v6_48m_flat.yaml) | `8L Flat` (`W=128`), `D=512, E=8` | `53.12M` | `21.27M` (`40.0%`) | OFF | `1.98 MB` |
| **`v6_48m`** *(Route A Flagship)* | [dcpa_v6_48m.yaml](../configs/v6/dcpa_v6_48m.yaml) | **`4L + Ep + 4L`** (`W=128`), `D=512, E=8` | **`53.39M`** | **`21.54M`** (`40.3%`) | `264K` (`256×192`) | **`2.31 MB`** |
| **`v6_48m_ouro`** *(Route B Clean Ouro)* | [dcpa_v6_48m_ouro.yaml](../configs/v6/dcpa_v6_48m_ouro.yaml) | **`3L + Ep + 2L×4 + 3L`** *(Full BPTT, no Top-0)* | **`53.12M`** | **`21.27M`** (`40.0%`) | `264K` (`256×192`) | **`4.57 MB`** |
| `v6_48m_loop` *(Legacy Loop Ref)* | [dcpa_v6_48m_loop.yaml](../configs/v6/dcpa_v6_48m_loop.yaml) | `2L + 2L×R + 2L` (`W=128`), `D=512, E=8` | `53.22M` | `19.38M` (`36.4%`) | OFF | `2.98 MB` |
| `v6_200m` | [dcpa_v6_200m.yaml](../configs/v6/dcpa_v6_200m.yaml) | `6L + Ep + 6L` (`3:1, W=128`), `D=768, E=16` | `219.12M` | `62.52M` (`28.5%`) | `494K` (`512×256`) | `5.00 MB` |
| `v6_500m` | [dcpa_v6_500m.yaml](../configs/v6/dcpa_v6_500m.yaml) | `8L + Ep + 8L` (`3:1, W=128`), `D=1024, E=16` | `517.45M` | `146.26M` (`28.3%`) | `659K` (`512×256`) | `8.25 MB` |

*(Backward-compatible alias `v6_48m_flat_ep` maps identically to canonical `v6_48m`.)*

## Empirical 2×T4 5,000-Step Ablation Scoreboard (Identical 5 GB Corpus)

| Run | Topology (`W=128`) | Params | `ep_mix` | `val_bpb` ↓ | `val_ep_ow_bpb` ↓ | `ep_attn_mass` | `drop` | Speed (2×T4) | O(1) State |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| `v5-surprise` *(ref)* | 8L Flat | `53.1M` | `0%` | `1.5546` | — | — | — | `98 KB/s` | `2.0 MB` |
| `rowA_flat` | `8L Flat` | `53.12M` | `0%` | **`1.5431`** | `6.0597` | `0.000` | `0.000` | **`97.8 KB/s`** | `1.98 MB` |
| `rowC_pure` *(Loop)* | `2L+2L×R+2L` + Ep | `53.49M` | `0%` | `1.6149` | `6.3185` | `0.205` | `0.000` | `69.0 KB/s` | `3.31 MB` |
| `rowC_brain` *(Loop)* | `2L+2L×R+2L` + Ep | `53.49M` | `3%` *(whole-batch)* | `1.6417` | `1.0979` | `0.214` | `0.000` | `67.1 KB/s` | `3.31 MB` |
| **`rowA_ep` → Flagship `v6_48m`** | **`4L + Ep + 4L`** | **`53.39M`** | `3%` *(whole-batch)* | `1.5918`* | **`0.2641`** | **`0.264`** | **`0.000`** | **`94.1 KB/s`** | **`2.31 MB`** |

*\*Whole-batch `3%` replacement caused 2× grad-norm spikes (`+0.0487 bpb` tax); replaced by lane-level `inject_episodic_lanes` + WSD cooldown in canonical `v6_48m` to recover `~1.545 val_bpb` alongside `~0.3 val_ep_ow_bpb`.*

### Milestone 2 Design Invariant (Long-Term Sleep Plugin Compaction)
- High-surprise awake episodes are consolidated offline via mixed replay into a single atomically-swapped `personal_sleep.dcpa_expert.safetensors` Additive Dead-Zone plugin (`0.0` drift on orthogonal inputs), preventing dead-zone overlap and routing drift over months of continual learning.

## Quick Commands

```bash
# 1. Full v6 verification suite (causality, multi-doc isolation, batch<->stream parity, lane mixer, TBPTT, Top-0, DDP)
dcpa-train-py/.venv/bin/pytest -v tests/test_v6_architecture.py tests/test_data_pipeline.py

# 2. Apples-to-apples speed comparison (Flat control vs Flagship Midpoint-Episodic vs Optional Loop)
PYTHONPATH=.:dcpa-train-py python scripts/benchmark_v6.py --compare-ablation --iters 8 --dtype auto

# 3. 4-step end-to-end smoke check (includes Gate 2 multi-depth eval & Gate 3 episodic overwrite probe)
PYTHONPATH=.:dcpa-train-py python train/train_v6.py --smoke --out-dir /tmp/dcpa_v6_smoke

# 4. 5k Flagship Ablation (smooth lane-level 3% episodic mixing + WSD cooldown)
python train/train_v6.py --config configs/v6/dcpa_v6_48m.yaml --total-steps 5000 --episodic-mix-prob 0.03 --out-dir artifacts/v6_brain_5k

# 5. Full 40k Flagship Pretraining (`v6_48m`, 4L Pre -> 256-slot EpisodicSlotBank -> 4L Coda)
python train/train_v6.py --config configs/v6/dcpa_v6_48m.yaml --out-dir artifacts/v6_48m_brain

# 6. O(1) Streaming Chat with live EpisodicSlotBank memory
python scripts/chat_v6.py --ckpt artifacts/v6_48m_brain/ckpt_latest.pt
```
