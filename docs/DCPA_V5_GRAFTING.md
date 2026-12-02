# DCPA v5 Route-2 Grafting Guide (`SmolLM2-1.7B` / `SmolLM3-3B` / `Qwen3-8B` → Tokenizer-Free O(1) Surprise DCPA)

Instead of spending **\$10,000–\$20,000+** pretraining a 1.7B–8B model from scratch, **Route-2 Grafting** transplants an Apache-2.0 Transformer backbone directly into `DCPAModelV5`, removes its BPE tokenizer, linearizes 75% of attention layers into **O(1) Surprise-Modulated Gated DeltaNet**, and optionally upcycles its SwiGLU MLPs into **Surprise-Routed Adaptive MoE** — at **~1% of the pretraining cost**!

## Exact Verified Architecture Footprints (All Apache-2.0 Ungated)

| Source Backbone | Target Variant / YAML | Layers (DeltaNet : SWA) | Total Params | Active / Patch | Byte Codec | O(1) State (BF16) |
|---|---|---|---:|---:|---:|---:|
| `HuggingFaceTB/SmolLM2-1.7B` | **1.7B Dense** ([YAML](../configs/v5/dcpa_v5_smollm2_1p7b_dense.yaml)) | 24L (18 : 6) | **`1.71B`** | **`1.71B`** | `17.1M` | **`15.69 MB`** |
| `HuggingFaceTB/SmolLM2-1.7B` | **2.6B Adaptive MoE** ([YAML](../configs/v5/dcpa_v5_smollm2_1p7b_moe.yaml)) | 24L (18 : 6) | **`2.61B`** | **`1.08B`** | `17.1M` | **`15.69 MB`** |
| `HuggingFaceTB/SmolLM3-3B` | **3.2B Dense** ([YAML](../configs/v5/dcpa_v5_smollm3_3b_dense.yaml)) | 36L (27 : 9) | **`3.17B`** | **`3.17B`** | `17.1M` | **`36.92 MB`** |
| `HuggingFaceTB/SmolLM3-3B` | **3.9B Adaptive MoE** ([YAML](../configs/v5/dcpa_v5_smollm3_3b_moe.yaml)) | 36L (27 : 9) | **`3.91B`** | **`1.61B`** | `17.1M` | **`36.92 MB`** |
| **`Qwen/Qwen3-8B`** *(native QK-Norm!)* | **8.4B Dense** ([YAML](../configs/v5/dcpa_v5_qwen3_8b_dense.yaml)) | 36L (27 : 9) | **`8.35B`** | **`8.35B`** | `38.4M` | **`73.68 MB`** |
| **`Qwen/Qwen3-8B`** *(native QK-Norm!)* | **9.3B Adaptive MoE** ([YAML](../configs/v5/dcpa_v5_qwen3_8b_moe.yaml)) | 36L (27 : 9) | **`9.26B`** | **`4.66B`** | `38.4M` | **`73.68 MB`** |

> **Why `Qwen/Qwen3-8B` is the flagship graft target**: zero QKV bias, exact `32 × 128 == 4096 == hidden_size`, exact `36L = 27 DeltaNet + 9 SWA`, **native `q_norm / k_norm` transplanted 1:1 into our `CausalSlidingWindowAttn`**, replaces `1.24B` dead BPE vocabulary parameters with a `38.4M` Byte Codec, and shrinks 1M-token context state from **~140 GB KV-cache → `73.7 MB` O(1)**! *(Note: `Qwen3-4B` has decoupled `32×128 != 2560` and is intentionally rejected by `infer_dcpa_config_from_hf`.)*

---

## Step-by-Step Flagship Migration (`Qwen/Qwen3-8B` → `9.26B-A4.66B` Adaptive MoE)

*(To run `SmolLM2-1.7B` or `SmolLM3-3B` or Dense mode instead, simply swap `--hf-repo`, `--mode`, and `--config`!)*

### Step 0: Forge Full Bilingual EN+ZH+Math+Code Corpus (~50.5 GB, 100% Ungated)

```bash
python scripts/ping_hf_datasets.py --config configs/v5/dcpa_v5_qwen3_8b_moe.yaml
python data/prepare_vast_corpus.py --profile v5_500m_50g --nvme-root /workspace/nvme_cache
```

### Step 1: Weight Surgery (`scripts/graft_hf_to_dcpa.py`, ~2–3 min on CPU)
Automatically expands GQA `8 KV → 32`, copies native `q_norm / k_norm` into all 9 SWA layers, and energy-upcycles `H=12288` SwiGLU into `Shared 2048 + 8×Routed 1536`:

```bash
python scripts/graft_hf_to_dcpa.py \
    --hf-repo Qwen/Qwen3-8B \
    --mode moe \
    --out-dir artifacts/graft_qwen3_8b_moe
```

### Step 2 (Stage A): Byte Codec Head/Tail Alignment (`--train-scope codec_only`)
Freezes all 36 backbone layers and trains **ONLY the 38.4M Byte Codec + Surprise Patcher** (~3 GB, ~3–4h on 1×PRO 6000 / H100 / H200; low optimizer VRAM!):

```bash
python train/train_v5.py \
    --config configs/v5/dcpa_v5_qwen3_8b_moe.yaml \
    --init-from artifacts/graft_qwen3_8b_moe/ckpt_grafted.pt \
    --train-scope codec_only \
    --lr 5e-4 --total-steps 6000 \
    --data-dir /workspace/nvme_cache/data \
    --out-dir artifacts/graft_qwen3_8b_stageA
```

### Step 3 (Stage B): MOHAWK Layerwise Attention → O(1) Surprise-DeltaNet MSE Distillation
Aligns all 27 DeltaNet layers simultaneously in parallel to frozen `Qwen3-8B` Attention outputs (~1–2 GB text, ~4–6h on 1×H200 / PRO 6000):

```bash
python scripts/distill_deltanet_v5.py \
    --teacher-repo Qwen/Qwen3-8B \
    --graft-ckpt artifacts/graft_qwen3_8b_stageA/ckpt_final.pt \
    --data-dir /workspace/nvme_cache/data \
    --out-dir artifacts/graft_qwen3_8b_stageB \
    --steps 2500 --batch-size 2 --seq-len 512 --lr 4e-4
```

*(Single-GPU low-VRAM alternative without teacher in memory: `train_v5.py --train-scope deltanet_only --lr 2e-4 --total-steps 6000`.)*

### Step 4 (Stage C): Full End-to-End Bilingual Unfreeze (~35–50 GB)
Recommended: `1× H200 (141GB)` / `1× RTX PRO 6000 (96GB)` (`--grad-accum 32`) or `2× H100 (80GB)` (`torchrun --nproc_per_node=2 ... --grad-accum 16`):

```bash
python train/train_v5.py \
    --config configs/v5/dcpa_v5_qwen3_8b_moe.yaml \
    --init-from artifacts/graft_qwen3_8b_stageB/ckpt_distilled.pt \
    --train-scope all \
    --lr 1.0e-4 --total-steps 95000 \
    --data-dir /workspace/nvme_cache/data \
    --out-dir artifacts/graft_qwen3_8b_stageC
```

### Step 5 (Clean Bilingual SFT — ALWAYS Pass `--freeze-patcher-stats`!)

```bash
python train/train_v5.py \
    --config configs/v5/dcpa_v5_qwen3_8b_moe.yaml \
    --init-from artifacts/graft_qwen3_8b_stageC/ckpt_final.pt \
    --train-scope all --freeze-patcher-stats \
    --data-dir /workspace/nvme_cache/sft_data --bin-prefix sft_ \
    --replay-data-dir /workspace/nvme_cache/data --replay-prob 0.30 \
    --lr 2e-5 --total-steps 1200 \
    --out-dir artifacts/graft_qwen3_8b_sft
```

---

## Adaptation Data Recipe (All Live-Verified Ungated HF Sources)

| Stage | Volume | Dataset Mix | Purpose |
|---|---:|---|---|
| **Stage A (`codec_only`)** | `2–4 GB` | `FineWeb-Edu (sample-100BT)` + `Cosmopedia-v2` + `FineWeb2-HQ (cmn_Hani)` + `FineMath-4plus` + `Swallow-Code-v2` | Align tokenizer-free Byte Codec + Surprise Patcher to backbone hidden space |
| **Stage B (`MOHAWK MSE`)** | `1–2 GB` | Same clean EN+ZH+Code+Math sequences (`512–1024` tokens) | Align 27 O(1) DeltaNet layers directly to frozen Attention residuals |
| **Stage C (`all` polish)** | `1.7B: 20–30 GB`<br>`3B: 25–40 GB`<br>`8B: 35–50 GB` | For **`Qwen3-8B`**: `42% EN` + `22% ZH` + `16% Python` + `12% Math` + `8% SQL/JS` (`v5_500m_50g`).<br>For **`SmolLM2/3`**: `55–60% EN` + `18% Python` + `12% Math` + `5–10% ZH` + `5% SQL/JS`. | Recover 95–99% capability, calibrate Surprise Memory gates, specialize Adaptive MoE experts |
| **Step 5 (`SFT`)** | `~150–300 MB` (~1.2k steps) | Pure natural dialogues (`HuggingFaceTB/smoltalk` + `m-a-p/COIG-CQIA` + `teknium/OpenHermes-2.5` + `OpenAssistant/oasst2`) + **30% pretrain replay** + **`--freeze-patcher-stats`** | Crisp bilingual chat & coding without synthetic template overfitting or patcher drift |
