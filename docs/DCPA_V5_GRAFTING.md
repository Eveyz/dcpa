# DCPA v5 Route-2 Grafting Guide (`SmolLM2-1.7B` / `Llama-3.2-1B` → Tokenizer-Free O(1) Surprise DCPA)

Instead of spending **\$10,000–\$15,000** pretraining a 1.7B–2.6B model from scratch, **Route-2 Grafting** transplants a pretrained Transformer backbone directly into `DCPAModelV5`, removes its BPE tokenizer, linearizes 75% of attention layers into **O(1) Surprise-Modulated Gated DeltaNet**, and optionally upcycles its SwiGLU MLPs into **Surprise-Routed Adaptive MoE** — at **~1% of the pretraining cost**!

## Exact Architecture Footprints (`SmolLM2-1.7B` Source)

`HuggingFaceTB/SmolLM2-1.7B` (`Apache 2.0`, 11T tokens) is a **1:1 exact shape twin** of `DCPAModelV5`:
`24L`, `d_model=2048`, **pure MHA `32Q / 32KV`** (`d_head=64`), bias-free SwiGLU `H=8192`, `rope_theta=130000`, `eps=1e-5`.

| Variant | Preset / YAML | Total Params | Active / Patch | Byte Codec | O(1) State (BF16) |
|---|---|---:|---:|---:|---:|
| **Route-2 Dense** | `v5_smollm2_1p7b_dense` ([YAML](../configs/v5/dcpa_v5_smollm2_1p7b_dense.yaml)) | **`1,705.9M`** | **`1,705.9M`** | `17.1M` | **`15.69 MB`** |
| **Route-2 Adaptive MoE** | `v5_smollm2_1p7b_moe` ([YAML](../configs/v5/dcpa_v5_smollm2_1p7b_moe.yaml)) | **`2,612.3M`** | **`1,079.0M`** | `17.1M` | **`15.69 MB`** |
| **Llama-3.2-1B Dense** | `v5_llama32_1b_dense` (auto GQA expand) | **`1,143.0M`** | **`1,143.0M`** | `17.1M` | **`10.55 MB`** |

---

## Step-by-Step Migration Commands (Zero Guesswork)

### Step 0: Forge Adaptation Corpus (All 100% Live-Verified Ungated HF Repos)

```bash
# Recommended minimum for Dense (~20.1 GB / ~5.0B BPE-equiv tokens):
python data/prepare_vast_corpus.py --profile v5_200m_20g --nvme-root /workspace/nvme_cache

# Recommended for Adaptive MoE Upcycling or Bilingual EN+ZH expansion (~50.5 GB / ~12.6B tokens):
python data/prepare_vast_corpus.py --profile v5_500m_50g --nvme-root /workspace/nvme_cache
```

### Step 1: Weight Surgery (`scripts/graft_hf_to_dcpa.py`, ~1–2 min on CPU)

```bash
# Dense 1:1 lossless transplant (~1.71B):
python scripts/graft_hf_to_dcpa.py \
    --hf-repo HuggingFaceTB/SmolLM2-1.7B \
    --mode dense \
    --out-dir artifacts/graft_1p7b_dense

# OR Sparse Adaptive MoE Upcycling (~2.61B total / ~1.08B active):
python scripts/graft_hf_to_dcpa.py \
    --hf-repo HuggingFaceTB/SmolLM2-1.7B \
    --mode moe \
    --out-dir artifacts/graft_1p7b_moe
```

### Step 2 (Stage A): Byte Codec Head/Tail Alignment (`--train-scope codec_only`)
Freeze all 24 transplanted backbone layers and train **ONLY the 17.1M Byte Encoder + Surprise Patcher + Byte Decoder** (~2–3 GB, ~2–3 hours on 1×H100 / ~4h on RTX 5090; tiny AdamW footprint fits easily on 24–32 GB GPU!):

```bash
python train/train_v5.py \
    --config configs/v5/dcpa_v5_smollm2_1p7b_dense.yaml \
    --init-from artifacts/graft_1p7b_dense/ckpt_grafted.pt \
    --train-scope codec_only \
    --lr 6e-4 --total-steps 6000 \
    --data-dir /workspace/nvme_cache/data \
    --out-dir artifacts/graft_1p7b_stageA
```

### Step 3 (Stage B): MOHAWK Layerwise Attention → Surprise-DeltaNet MSE Distillation
Align all 18 DeltaNet layers simultaneously in parallel to the frozen `SmolLM2-1.7B` Attention residuals (~1–2 GB text, ~2–4 hours on 1×H100 / RTX 5090):

```bash
python scripts/distill_deltanet_v5.py \
    --teacher-repo HuggingFaceTB/SmolLM2-1.7B \
    --graft-ckpt artifacts/graft_1p7b_stageA/ckpt_final.pt \
    --data-dir /workspace/nvme_cache/data \
    --out-dir artifacts/graft_1p7b_stageB \
    --steps 2000 --batch-size 4 --seq-len 512 --lr 5e-4
```

*(Alternative if you don't want to load the teacher model: run `train_v5.py --init-from artifacts/graft_1p7b_stageA/ckpt_final.pt --train-scope deltanet_only --lr 3e-4 --total-steps 5000`.)*

### Step 4 (Stage C): Full End-to-End Byte-Level Unfreeze (~15–30 GB)
Unfreeze all layers and polish end-to-end with byte-level CE (`~20 GB` for Dense ≈ 1 day on 1×H100 / PRO 6000; `~30 GB` for MoE Upcycling ≈ 1.5 days):

```bash
python train/train_v5.py \
    --config configs/v5/dcpa_v5_smollm2_1p7b_dense.yaml \
    --init-from artifacts/graft_1p7b_stageB/ckpt_distilled.pt \
    --train-scope all \
    --lr 1.5e-4 --total-steps 40000 \
    --data-dir /workspace/nvme_cache/data \
    --out-dir artifacts/graft_1p7b_stageC
```

### Step 5 (Clean SFT — Always Pass `--freeze-patcher-stats`!)
Critical lesson from our 48M SFT diagnostic: **ALWAYS pass `--freeze-patcher-stats`** during SFT so low-entropy chat templates NEVER drift `b_rate / s_ema` away from natural language chunking (~5 B/patch), keep `replay_prob >= 0.25`, and train **short** (~800–1,500 steps on pure natural dialogues like `HuggingFaceTB/smoltalk` + `OpenHermes-2.5`):

```bash
python train/train_v5.py \
    --config configs/v5/dcpa_v5_smollm2_1p7b_dense.yaml \
    --init-from artifacts/graft_1p7b_stageC/ckpt_final.pt \
    --train-scope all --freeze-patcher-stats \
    --data-dir /workspace/nvme_cache/sft_data --bin-prefix sft_ \
    --replay-data-dir /workspace/nvme_cache/data --replay-prob 0.30 \
    --lr 3e-5 --total-steps 1200 \
    --out-dir artifacts/graft_1p7b_sft
```

---

## Adaptation Data Recipe (Why These Exact Datasets?)

To avoid distribution shock when grafting onto `SmolLM2-1.7B`, Stage A/B/C MUST stay aligned with SmolLM2's native pretraining mix (all 100% live-verified ungated via `scripts/ping_hf_datasets.py`):

| Stage | Volume | Exact Dataset Mix | Goal |
|---|---:|---|---|
| **Stage A (`codec_only`)** | `2–3 GB` | `FineWeb-Edu (sample-100BT)` + `smollm-corpus (cosmopedia-v2, python-edu)` + `finemath (finemath-4plus)` | Teach Byte Codec + Surprise Patcher to emit `d=2048` patch embeddings matching SmolLM2's native semantic space |
| **Stage B (`MOHAWK MSE`)** | `1–2 GB` | Same clean prose + code + math sequences (`512–1024` tokens/sample) | Align all 18 O(1) DeltaNet layers to frozen Attention residuals before end-to-end unfreezing |
| **Stage C (`all` polish)** | `15–30 GB` (Dense) / `30–50 GB` (MoE) | `60% EN` (`FineWeb-Edu` + `Cosmopedia-v2`) + `18% Python` (`Swallow-Code-v2` + `OpenCodeReasoning 1&2` + `Python-Edu`) + `12% Math` (`FineMath-4plus` + `OpenWebMath`) + `5–15% ZH` (`FineWeb2-HQ` + `OpenCSG V2.1`, optional bilingual boost) + `5% SQL/JS` | Recover 95–99% original capability, calibrate Surprise Memory gates, and specialize MoE experts |
| **Step 5 (`SFT`)** | `~150–300 MB` (~1k steps) | Pure natural multi-turn dialogues (`HuggingFaceTB/smoltalk` + `teknium/OpenHermes-2.5` + `OpenAssistant/oasst2`) + **30% pretrain replay** + **`--freeze-patcher-stats`** | Crisp chat & coding without synthetic template overfitting or patcher threshold drift |
