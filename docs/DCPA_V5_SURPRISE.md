# DCPA v5 Unified Surprise — "Surprise Is All You Need"

Branch: `feat/dcpa-v5-surprise`

## One Big Idea

A single strictly causal, weight-tied **Shannon Reflex Surprise** signal $s_t = -\log \hat{p}_{\text{fast}}(x_t \mid x_{<t})$ computed in $O(1)$ parallel depth from `LocalByteEncoder` (zero external BLT model, zero extra embedding parameters) unifies all three non-Transformer mechanisms on top of the verified `v5` parallel backbone:

1. **Surprise → When to Chunk (`patcher_mode: "surprise"`)**:
   - Predictable bytes stay inside the lightweight local byte encoder/decoder (skipping the 50M backbone).
   - High-surprise bytes trigger a UTF-8-safe patch boundary, waking the backbone immediately with the unexpected observation.
   - Calibrated by running EMA (`s_ema`, `s_std_ema`) + zero-momentum overdamped `b_rate` threshold controller (`rate ≈ 0.167`, `ovf ≈ 0`), with detached `s_t` so gating can never sabotage fast reflex prediction.
2. **Surprise → What to Remember (`use_surprise_memory: true`)**:
   - Completed patch surprise $S_p = \frac{1}{2}(s_{\text{end}} + \bar{s}_{\text{patch}})$ (causally 1-patch shifted!) modulates Gated DeltaNet write & retention gates:
     $$\beta_p = \sigma(W_\beta x_p + w_{\beta,s} \cdot S_p), \qquad \gamma_p = \exp(-\text{softplus}(W_\gamma x_p + w_{\gamma,s} \cdot S_p))$$
   - 100% chunk-parallel WY (zero inner-loop gradients like Titans) and bit-exact O(1) streaming.
3. **Surprise → How Hard to Think (`use_surprise_adaptive_moe: true`)**:
   - Low-surprise patches (~75–80%) execute `Top-1` routed MoE (`1×` routed FLOPs).
   - High-surprise patches (`S_p > surprise_moe_threshold`, top ~20–25%) dynamically upgrade to **`Top-2` routed MoE** with zero router collapse, strict inference causality, and zero wasted FLOPs on low-surprise patches.

## Clean 4-Row Paper Ablation Matrix (53M, 5,000 steps / 320 MB)

| Row | Variant | CLI Flags | 2×T4 `val_bpb` (5k steps) |
|---|---|---|---|
| 1 | Fixed-6 Patch | `--patcher-mode fixed --no-surprise-memory --no-surprise-adaptive-moe` | TBD |
| 2 | H-Net Cosine (v5 baseline) | `--patcher-mode cosine --no-surprise-memory --no-surprise-adaptive-moe` | **`1.6104`** (57 min) |
| 3 | Pure Surprise Patching | `--patcher-mode surprise --no-surprise-memory --no-surprise-adaptive-moe` | TBD |
| 4 | **Full Unified Surprise** | `--patcher-mode surprise --surprise-memory --surprise-adaptive-moe` | TBD |

## Quick Commands

```bash
# Run all 16 architecture, causality, multi-doc, streaming parity & 2-rank DDP tests
pytest -v tests/test_v5_architecture.py

# Train Full Unified Surprise (53.1M total, ~21.2M avg active, strictly O(1) 2.0 MB state)
python train/train_v5.py --config configs/v5/dcpa_v5_48m_surprise.yaml \
    --data-dir artifacts/data --out-dir artifacts/v5_surprise

# Visualize per-byte Shannon surprise, patch cuts, and Top-2 MoE triggers
PYTHONPATH=.:dcpa-train-py python scripts/visualize_surprise.py \
    --ckpt artifacts/v5_surprise/ckpt_latest.pt
```
