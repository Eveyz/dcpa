# DCPA v5 Unified Surprise — "Surprise Is All You Need"

Branch: `feat/dcpa-v5-surprise`

## One Big Idea

A single strictly causal, weight-tied **Shannon Reflex Surprise** signal $s_t = -\log \hat{p}_{\text{fast}}(x_t \mid x_{<t})$ computed in $O(1)$ parallel depth from `LocalByteEncoder` (zero external BLT model, zero extra embedding parameters) unifies all three non-Transformer mechanisms on top of the verified `v5` parallel backbone:

1. **Surprise → When to Chunk (`patcher_mode: "surprise"`)**:
   - Predictable bytes stay inside the lightweight local byte encoder/decoder (skipping the deep backbone).
   - High-surprise bytes trigger a UTF-8-safe patch boundary, waking the backbone immediately with the unexpected observation.
   - Calibrated by running EMA (`s_ema`, `s_std_ema`) + zero-momentum overdamped `b_rate` threshold controller (`rate ≈ 0.167`, `ovf ≈ 0`), with detached `s_t` so gating can never sabotage fast reflex prediction.
2. **Surprise → What to Remember (`use_surprise_memory: true`)**:
   - Completed patch surprise $S_p = \frac{1}{2}(s_{\text{end}} + \bar{s}_{\text{patch}})$ (causally 1-patch shifted!) modulates Gated DeltaNet write & retention gates:
     $$\beta_p = \sigma(W_\beta x_p + w_{\beta,s} \cdot S_p), \qquad \gamma_p = \exp(-\text{softplus}(W_\gamma x_p + w_{\gamma,s} \cdot S_p))$$
   - 100% chunk-parallel WY (zero inner-loop gradients like Titans) and bit-exact O(1) streaming.
3. **Surprise → How Hard to Think (`use_surprise_adaptive_moe: true`)**:
   - Low-surprise patches (~75–80%) execute `Top-1` routed MoE (`1×` routed FLOPs).
   - High-surprise patches (`S_p > surprise_moe_threshold`, top ~20–25%) dynamically upgrade to **`Top-2` routed MoE** with zero router collapse, strict inference causality, and zero wasted FLOPs on low-surprise patches.

## Verified 4-Row Paper Ablation Matrix (53.1M, 5,000 steps / 320 MB on 2×T4)

| Row | Variant | CLI Flags | 2×T4 `val_bpb` (5k steps) | Notes |
|---|---|---|---|---|
| 1 | Fixed-6 Patch | `--patcher-mode fixed --no-surprise-memory --no-surprise-adaptive-moe` | TBD | Fixed-stride control |
| 2 | H-Net Cosine (v5 baseline) | `--patcher-mode cosine --no-surprise-memory --no-surprise-adaptive-moe` | **`1.6104`** (57 min) | `rate=0.1624`, `ovf=0.0130`, `96.7 KB/s` |
| 3 | Pure Surprise Patching | `--patcher-mode surprise --no-surprise-memory --no-surprise-adaptive-moe` | TBD | Isolate chunking gain |
| 4 | **Full Unified Surprise** | `--patcher-mode surprise --surprise-memory --surprise-adaptive-moe` | **`1.5546`** (58 min) | **`-0.0558 bpb` vs H-Net**; 40k steps (2.56 GB) -> **`1.2533 bpb`** (`ovf=0.58%`, `gnorm=0.20`) |

## Scaling Presets (Exact Measured Footprints)

| Preset | YAML Config | Layers (DeltaNet : SWA) | Total Params | Active / Patch | O(1) State (BF16) | Target Corpus |
|---|---|---|---:|---:|---:|---|
| `v5_22m_surprise` | `configs/v5/dcpa_v5_22m_surprise.yaml` | 8L (6 : 2) | `23.2M` | `13.4M` | `1.03 MB` | `v3_flat_5g` (~5.5 GB) |
| `v5_48m_surprise` | `configs/v5/dcpa_v5_48m_surprise.yaml` | 8L (6 : 2) | `53.1M` | `21.2M` | `1.38 MB` | `v3_flat_en_12g` / `v3_flat_18g` |
| `v5_200m_surprise` | `configs/v5/dcpa_v5_200m_surprise.yaml` | 12L (9 : 3) | `222.1M` | `78.3M` | `3.02 MB` | `v5_200m_20g` (~20.1 GB / ~5.0B tok) |
| **`v5_500m_surprise`** | **`configs/v5/dcpa_v5_500m_surprise.yaml`** | **16L (12 : 4)** | **`504.1M`** | **`184.6M`** | **`5.34 MB`** | **`v5_500m_50g` (~50.5 GB / ~12.6B tok)** |

## Quick Commands

```bash
# 1. Run full architecture, causality, streaming parity, scaling YAML & 2-rank DDP tests
pytest -v tests/test_v5_architecture.py

# 2. Zero-download Hugging Face dataset smoke-ping (verifies repo, config/split, parquet path & gated auth)
python scripts/ping_hf_datasets.py --config configs/v5/dcpa_v5_500m_surprise.yaml --v3-flat

# 3. Inspect or forge the 50.5 GB 6-domain bilingual corpus (~12.6B BPE-equiv tokens)
python data/prepare_vast_corpus.py --profile v5_500m_50g --dry-run
python data/prepare_vast_corpus.py --profile v5_500m_50g --nvme-root /workspace/nvme_cache

# 4. Launch 500M Flagship Unified Surprise (1x RTX PRO 6000 / H100 / H200 / A100 80GB)
#    (On RTX 5090 32GB add --grad-checkpoint; on 4x GPU use torchrun --nproc_per_node=4 ... --grad-accum 1)
python train/train_v5.py --config configs/v5/dcpa_v5_500m_surprise.yaml \
    --data-dir /workspace/nvme_cache/data --out-dir artifacts/v5_500m_surprise

# 5. Visualize per-byte Shannon surprise, patch cuts, and Top-2 MoE triggers
PYTHONPATH=.:dcpa-train-py python scripts/visualize_surprise.py \
    --ckpt artifacts/v5_500m_surprise/ckpt_latest.pt
```
