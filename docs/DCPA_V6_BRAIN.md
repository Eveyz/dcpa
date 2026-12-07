# DCPA v6 — Brain-Native True Ouro Loop + Midpoint EpisodicSlotBank + Unified Surprise

Branch: `feat/dcpa-v6-brain`

> **First-Principles Synthesis (Proven on 2×T4 Head-to-Head Ablation)**: Combines hardware-native O(1) parallel cortex (`0` custom Triton kernels, zero-sync static-bucket / `F.grouped_mm` MoE with `drop = 0.000`) with a **True Ouro Full-BPTT Recurrent Depth Core** (`Prelude → Shared EpisodicSlotBank → SharedCore × 4 → Coda`, `W_swa = 128`, unbiased multi-depth exit supervision, full MoE capacity) and **lane-level smoothed episodic mixing + WSD cooldown**. Proven on identical 53M / 5k-step / 5 GB runs to beat BOTH Route A (`4L+Ep+4L`: `1.5496`, `ow=0.9076`) AND pure-language 8L Flat (`1.5431`, `ow=6.06`) simultaneously: **`val_bpb = 1.5389`** with strictly monotonic test-time thinking **`R1=1.5532 → R2=1.5426 → R3=1.5394 → R4=1.5389`** and **`val_ep_ow_bpb = 0.7367`** strictly beyond `W_swa = 128`!

## Canonical Flagship Architecture (`True Ouro + Midpoint Episodic`)

```text
Raw UTF-8 Bytes (V=256, zero tokenizer)
   │
   ▼
LocalByteEncoder (W_byte=32 SDPA) ──► Causal Reflex Surprise s_t = -log p_fast(x_t | x_{<t}) (detached vocab)
   │  Dynamic Byte Patching (~6x compression, surprise-weighted pool-in + end-byte anchor, exact cap=16)
   ▼
Prelude (3L at 22M/48M/200M, 4L 3:1 at 500M, ending in SWA W=128) ──► Deep Anchor x_pre
   │                                                                      │
   │                                                                      ▼ (Written ONCE per C_ep=64 chunk, Top-2)
   │                                                          ┌───────────────────────────────┐
   │                                                          │ Shared EpisodicSlotBank (O(1))│ ◄── Cosine overwrite (0.82)
   │                                                          │ 128/256/512 slots, hit-LRU    │     One-shot exact recall
   │                                                          └──────────────┬────────────────┘
   ▼                                                                         │ (Multi-hop read-only query in EVERY loop!)
╔════════════════════════════════════════════════════════════════════════════▼══════════════╗
║   True Ouro SharedCore × R (2L at 22M/48M, 3L at 200M, 4L 3:1 at 500M; R_train = 4)      ║
║   • Anchor input injection + contractive damped residual: h_{r} = h_{r-1} + tanh(s)·Δh   ║
║   • True Full BPTT across all R=4 loops (loop_bptt_steps=4, zero gradient truncation!)   ║
║   • Unbiased Ouro multi-depth exit supervision (r=4 @ 0.70 + DDP random r_aux∈1..3 @ 0.30)║
║   • Full Surprise-Adaptive MoE on every loop (no 72% Top-0 starvation; drop = 0.000)     ║
║   • Per-loop O(1) state: controllable depth R=1..4 (+ stable extrapolation to R=6)       ║
╚════════════════════════════════════════════╤══════════════════════════════════════════════╝
   ▲                                         │ (500M: 12L -> 16L -> 20L -> 24L effective depth!)
   └─────────────────────────────────────────┘ (Infer: --think-steps 2 fast / 4 deep + --auto-ponder)
   │
   ▼
Coda (3L at 22M/48M/200M, 4L 3:1 at 500M, untied MoE) ──► Rich full-capacity synthesis
   │
   ▼
LocalByteDecoder (W_byte=32 SDPA, weight-tied) ──► Next-byte logits
```

### Key Architectural Invariants
1. **Window & Chunk Alignment (`W_swa = 128`, `delta_chunk = ep_chunk = 64`)**:
   - Within 128 patches (~768 bytes), `SWA (W=128)` delivers crisp local attention.
   - Beyond 64–128 patches, `EpisodicSlotBank` writes chunk-boundary Top-`m` (`m=2`) salient slots with cosine conflict overwrite (`sim >= 0.82`) and zero-sandwich `q_pre` hit-LRU refresh (`hit_sim >= 0.65`), and is queried on **every loop `r = 1..R`** (enabling native `R`-hop associative retrieval inside strictly O(1) memory with `< 1e-4` batch↔streaming parity and `0.0` cross-document leakage).
2. **Smooth Lane-Level Episodic Mixing + WSD Cooldown (`data/episodic_mixer.py`)**:
   - `inject_episodic_lanes` caps replacement to `<= 1` lane per microbatch at `P=16, p=0.03` (`>= 93.75%` genuine natural language on every step), eliminating whole-batch gradient/EMA shocks.
   - `wsd_episodic_mix_prob` linearly cools episodic injection down to `0.25×` during the final WSD decay phase, while overwrite `[UPDATE] → [ANS]` gaps (`780..920` bytes) sit strictly beyond `W_swa = 128`.
3. **Zero-Sync MoE & Bounded Cosine Arousal**:
   - **Non-SM80 CUDA (T4 SM75) / MPS / CPU training**: Time-Major `[S, P]` strictly-causal `cumsum` → 16-aligned static capacity buckets `[E, C_cap, D]` → 2× `torch.bmm` (`drop = 0.000`, `0` host syncs).
   - **SM80+ CUDA BF16**: Zero-sync sentinel-tail `argsort` → GPU `offs` → `F.grouped_mm`.
   - **DeepSeek-V3 Bias-Free Router + Gemma-2 Logit Soft-Cap (`4·tanh(z/4)`) + Bounded Cosine Arousal (`2·cos(h_hat, u_hat)`)**: Prevents dead experts and norm runaway.

## Verified Presets & Footprints

| Preset | Role | Backbone (`Pre → Ep → Core×4 → Coda`, `W=128`) | Total Params | Active / Pass | Eff. Depth (`R=1..4`) | Episodic Bank | O(1) State (FP32) |
|---|---|---|---:|---:|---|---:|---:|
| **`v6_22m`** | PoC Flagship | `3L + Ep + 2L×4 + 3L`, `D=384, E=4` | `22.64M` | `12.91M` (`57.0%`) | `8L → 14L` | `149K` (`128×128`) | `3.32 MB` |
| `v6_48m_flat` | Row A Control | `8L Flat` (no Ep), `D=512, E=8` | `53.12M` | `21.27M` (`40.0%`) | `8L` | OFF | `1.98 MB` |
| `v6_48m_flat_ep` | Route A Control | `4L + Ep + 4L`, `D=512, E=8` | `53.39M` | `21.54M` (`40.3%`) | `8L` | `264K` (`256×192`) | `2.31 MB` |
| **`v6_48m`** | **53M Flagship** | **`3L + Ep + 2L×4 + 3L`**, `D=512, E=8` | **`53.12M`** | **`21.27M`** (`40.0%`) | **`8L → 14L`** | `264K` (`256×192`) | **`4.57 MB`** |
| **`v6_200m`** | **200M Scale-Up** | **`3L + Ep + 3L×4 + 3L`**, `D=768, E=16 (Top-2→3)` | **`210.16M`** | **`64.18M`** (`30.5%`) | **`9L → 18L`** | `494K` (`512×256`) | **`7.84 MB`** |
| **`v6_500m`** | **500M Entry Flagship** | **`4L + Ep + 4L×4 + 4L`** (`3:1`), `D=1024, E=16 (Top-2→3)` | **`510.71M`** | **`153.87M`** (`30.1%`) | **`12L → 24L`** | `659K` (`512×256`) | **`11.82 MB`** |
| **`v6_3b`** | **3B Desktop / 1-Node** | **`4L + Ep + 4L×4 + 4L`** (`3:1`), `D=2048, GQA 4:1, E=32 (2→3), W=256` | **`3.04B`** | **`517M`** (`17.0%`) | **`12L → 24L`** | `1.84M` (`768×384`) | **`26.4 MB`** (`23.1 MB` bf16) |
| **`v6_7b`** | **7B Cloud Pro** | **`8L + Ep + 4L×4 + 4L`** (`3:1`), `D=2560, GQA 4:1, E=32 (2→3), W=512` | **`6.98B`** | **`1.13B`** (`16.2%`) | **`16L → 28L`** | `3.28M` (`1024×512`) | **`48.1 MB`** (`38.7 MB` bf16) |
| **`v6_35b`** | **35B Frontier Ultra** | **`8L + Ep + 4L×4 + 8L`** (`3:1`), `D=4096, GQA 4:1, E=64 (3→4), W=1024` | **`35.26B`** | **`3.73B`** (`10.6%`) | **`20L → 32L`** | `5.25M` (`2048×512`) | **`120.1 MB`** (`87.3 MB` bf16) |

*(Full 3B / 7B / 35B data budgets, multi-stage mixes, cluster topologies, and launch commands: [DCPA_SCALING_3B_7B_35B.md](DCPA_SCALING_3B_7B_35B.md).)*

*(Backward-compatible alias `v6_48m_ouro` maps identically to canonical `v6_48m`; legacy `v6_48m_loop` stays intact for TBPTT+Top-0 reference.)*

## Empirical 2×T4 5,000-Step Ablation Scoreboard (Identical 5 GB Corpus)

| Run | Topology (`W=128`) | Params | `ep_mix` | `val_bpb` ↓ | Depth Scaling (`R1→R2→R3→R4→R6`) | `val_ep_ow_bpb` ↓ | `ep_mass` | `drop` | Speed (2×T4) | O(1) State |
|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|
| `v5-surprise` *(ref)* | 8L Flat | `53.1M` | `0%` | `1.5546` | — | — | — | — | `98 KB/s` | `2.0 MB` |
| `rowA_flat` | `8L Flat` | `53.12M` | `0%` | `1.5431` | — | `6.0597` | `0.000` | `0.000` | `97.8 KB/s` | `1.98 MB` |
| `rowC_brain` *(old crippled loop)* | `2L+2L×R+2L` (`TBPTT=2, top0=72%`) | `53.49M` | `3%` whole-batch | `1.6417` | `1.630→1.615→1.625` *(pure)* | `1.0979` | `0.214` | `0.000` | `67.1 KB/s` | `3.31 MB` |
| Route A (`v6_48m_flat_ep`) | `4L + Ep + 4L` | `53.39M` | `3%` lane+WSD | `1.5496` | — | `0.9076`* | `0.219` | `0.000` | **`91.5 KB/s`** | `2.31 MB` |
| **Route B → Flagship `v6_48m`** 🏆 | **`3L + Ep + 2L×4 + 3L`** *(Full BPTT)* | **`53.12M`** | `3%` lane+WSD | **`1.5389`** | **`1.5532 → 1.5426 → 1.5394 → 1.5389`** `→ 1.5422` | **`0.7367`**\* | **`0.276`** | **`0.000`** | `52.2 KB/s` | `4.57 MB` |

*\*Evaluated under strict post-`W_swa=128` overwrite probe (`[UPDATE] → [ANS]` gap `780–920` bytes > `W=128 ≈ 768B`).*

### Milestone 2 — Offline Sleep Consolidation & Additive Dead-Zone Plugins (`dcpa/sleep_v6.py`)
- **Awake High-Surprise Capture (`SleepReplayRing`)**: `O1ChatSession` monitors causal reflex surprise per turn and captures high-surprise interactions + explicit `/remember` / `/teach <q> => <a>` pins into a crash-safe bounded 4 MB JSONL ring (`episodes.jsonl`).
- **Single-Plugin Mixed-Replay Compaction**: Offline sleep (`train/train_sleep_plugin_v6.py` or live `/sleep` in `scripts/chat_v6.py`) freezes 100% of base weights & non-grad buffers, solves whitened-LDA discriminative prototypes across all unique layers & Ouro Core loops, locks dual-precision hard dead-zone thresholds `tau >= max(tau_min, max_anchor_cos + margin)` across verified loop depths, runs locked-`tau` polish, and atomically swaps a single `personal_sleep.dcpa_expert.safetensors` (`0.0` drift on orthogonal inputs, retained Night-1 + Night-2 recall with cleared `EpisodicSlotBank`, and `< 1e-4` batch↔streaming parity).

## Quick Commands

```bash
# 1. Full v6 verification suite (causality, multi-doc isolation, batch<->stream parity, Ouro BPTT, Gate 5 sleep consolidation)
dcpa-train-py/.venv/bin/pytest -v tests/test_v6_architecture.py tests/test_v6_sleep_plugin.py tests/test_data_pipeline.py

# 2. Apples-to-apples speed comparison (Row A flat vs Route A flat_ep vs Flagship True Ouro v6_48m)
PYTHONPATH=.:dcpa-train-py python scripts/benchmark_v6.py --compare-ablation --iters 8 --dtype auto

# 3. 4-step end-to-end smoke check (includes Gate 2 multi-depth eval & Gate 3 episodic overwrite probe)
PYTHONPATH=.:dcpa-train-py python train/train_v6.py --smoke --out-dir /tmp/dcpa_v6_smoke

# 4. Milestone 2 Gate 5 smoke check (Awake Ring -> Offline Sleep Consolidation -> 0.0 drift + cleared-bank recall)
PYTHONPATH=.:dcpa-train-py python train/train_sleep_plugin_v6.py --smoke

# 5. Offline sleep consolidation from awake ring into compacted personal_sleep.dcpa_expert.safetensors
python train/train_sleep_plugin_v6.py --mode sleep --ckpt artifacts/v6_200m/ckpt_latest.pt \
    --ring-dir artifacts/plugins/sleep_ring --verify-loop-depths 1,2,4 \
    --out-plugin artifacts/plugins/personal_sleep.dcpa_expert.safetensors

# 6. O(1) Streaming Chat with controllable thinking depth (R=2 fast / R=4 deep), /remember, /sleep & hot-mount plugins
python scripts/chat_v6.py --ckpt artifacts/v6_200m/ckpt_latest.pt --think-steps 4 --auto-ponder \
    --sleep-ring artifacts/plugins/sleep_ring --plugin artifacts/plugins/personal_sleep.dcpa_expert.safetensors
```
