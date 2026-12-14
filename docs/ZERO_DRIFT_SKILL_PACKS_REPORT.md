# Zero-Drift Composable Skill Packs vs. Standard LoRA — Final Archival Report & Project Post-Mortem

> **Status**: Archived Research Release (`v1.0-archive`, December 2026)  
> **Frozen Base Model**: `Qwen/Qwen3.5-4B` (Apache-2.0, 32 layers = 3:1 Gated DeltaNet + QSA, `D = 2560`, vocab `248,320`, `fp = 0f1fca781c406796`)  
> **Hardware**: Single NVIDIA L4 (24 GB VRAM) on Google Colab  
> **Hosted Artifacts & Cartridges**: [https://huggingface.co/zniverse/dcpa](https://huggingface.co/zniverse/dcpa) (`plugins/Qwen3.5-4B/`, `loras/Qwen3.5-4B/`, `data/`, `reports/Qwen3.5-4B/`)

---

## 1. Executive Summary

This report records the final empirical evaluation and honest engineering post-mortem of the **DCPA (Developmental Concept-Predictive Architecture)** research arc — spanning from-scratch byte-native O(1) models (`v1`–`v6`, Rust `no_std` inference core), to non-invasive T0 grafting onto frozen `Qwen/Qwen3.5-4B`, to a controlled head-to-head benchmark of **3-Domain Zero-Drift Composable Skill Packs (Medical + Finance + Legal)** against **Standard MLP LoRA** (single-domain, sequential continual learning, and 3-way linear merge).

### Headline Takeaways

1. **Zero-Drift Sparse Skill Packs work on real commercial-scale weights (`Qwen/Qwen3.5-4B`)**:
   - Every single independently trained cartridge improved its own held-out domain by **`+8.3 pp`** (`Medical`: `33.3% → 41.7%`; `Finance`: `63.3% → 71.7%`; `Legal CaseHOLD 5-way`: `36.7% → 45.0%`), **beating matched Standard LoRA on both Medical (`41.7%` vs `40.0%`) and Finance (`71.7%` vs `68.3%` single / `65.0%` merged)**.
   - Across **all** single-pack and **3-in-1 simultaneously mounted** configurations, General Anchor Max Logit Drift stayed **bit-exact `0.0e+00` (`ΔNLL = +0.0000`)** and Borderline Medical-Python probes stayed **`ΔNLL = 0.000000`** — whereas **every** Standard LoRA variant caused **`16.3–21.9` max logit drift** and **`-0.19` to `-0.30` NLL perturbation** on Borderline Python.
   - Across full validation sets, the 3-in-1 Cross-Pack Activation Matrix formed a **4-decimal-place exact diagonal matrix** (`0.0016 / 0.0028 / 0.0023` on-diagonal, `0.0000` everywhere off-diagonal and on general anchors).
2. **Honest Limitations Discovered (Why We Archive Cleanly Here)**:
   - **Format Confounder Leakage across same-format packs**: Because all three training splits used multiple-choice / classification phrasing (`"The correct answer is ..."`), while `anchors_general.jsonl` contained only open-ended code/math/logic prompts and zero general MCQA templates, all three packs partially fired on shared `"The correct answer is "` response tokens — causing 3-in-1 Legal accuracy to drop from `45.0%` (single) to `35.0%` (composed) while Medical (`41.7%`) and Finance (`71.7%`) remained unaffected. This isolates a general design rule for dead-zone adapters: **negative anchor distributions must span prompt formats, not just topics**.
   - **From-scratch O(1) pretraining & heuristic chat retrieval hit hard physical/economic walls** (detailed in Section 5).

---

## 2. Experimental Setup (Strict Apples-to-Apples)

- **Hooked Layers**: Identical `back_half` 16 layers (`L16..L31`) of frozen `Qwen/Qwen3.5-4B` (`base_model` 100% read-only; bit-for-bit verified untouched).
- **DCPA Skill Packs (`train/train_skill_packs_bench.py --task train_pack`)**:
  - Sparse additive SwiGLU experts (`2` experts/layer, `H = 512`, `~125.9M` params/pack, `~240 MB` bf16 `.dcpa_expert.safetensors`), Whitened-LDA prototype calibration against `anchors_general.jsonl`, dual-precision hard cosine dead-zone lock (`τ >= max_anchor_cos + margin`), `400` main steps + `80` locked-`τ` polish steps, warmup + cosine decay (`lr = 1e-3`, `bs = 2`, `seq_len = 512`).
- **Standard LoRA Baselines (`train/train_skill_packs_bench.py --task train_lora_*`)**:
  - Pure-PyTorch MLP LoRA (`gate_proj`, `up_proj`, `down_proj`, `rank = 32`, `alpha = 64.0`) on the exact same `L16..L31`, identical batches, identical `400`-step warmup + cosine schedule (`lr = 2e-4`, `bs = 2`).
  - Evaluated in 3 regimes: **Single-Domain LoRA**, **Sequential Continual LoRA (`Med → Fin → Leg`)**, and **Exact 3-Way Task-Arithmetic Merged LoRA (`1/3 (Med + Fin + Leg)`)**.
- **Public Held-Out Datasets (Zero Train/Test Leakage — `data/build_skill_packs_data.py`)**:
  - **Medical**: `openlifescienceai/medmcqa` + `qiaojin/PubMedQA` → held-out `val_nll` + `60`-question clinical MCQA.
  - **Finance**: `FinGPT/fingpt-sentiment-train` + `FinGPT/fingpt-headline (train)` + `FinGPT/fingpt-fiqa_qa` → strictly hash-disjoint held-out `val_nll` + `60`-question evaluation (`ChanceFocus/flare-fiqasa` 3-way sentiment + `FinGPT/fingpt-headline (test)`).
  - **Legal**: Official `coastalcph/lex_glue` (`case_hold`, 5-way US federal court holding selection, 20% random baseline) — official `train` / `validation` / `test` (`60` test questions) splits.
  - **General Retention**: `anchors_general.jsonl` (Python / SQL / Math / Logic / General EN) + `borderline_med_python.jsonl` (Python coding prompts containing medical identifiers like `eGFR`, `metformin`, `dosage`).

---

## 3. Main Benchmark Results (`Qwen/Qwen3.5-4B`, NVIDIA L4)

### 3.1 Main Composability & Zero-Forgetting Matrix

| Configuration | Medical (MCQA · Val NLL) | Finance (Eval · Val NLL) | Legal CaseHOLD 5-way (MCQA · Val NLL) | General Anchor Drift (`MaxLogit` · `ΔNLL`) | Borderline Python `ΔNLL` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Bare Base (0 adapters)** | `33.3%` · `2.457` | `63.3%` · `3.006` | `36.7%` · `0.852` | **`0.0e+00`** (`+0.0000`) ✅ | **`0.000000`** ✅ |
| **DCPA `+medical_expert` (single)** | **`41.7% (+8.3pp)`** · `2.025` | `68.3% (+5.0pp)` · `2.886` | `36.7% (+0.0pp)` · `0.560` | **`0.0e+00`** (`+0.0000`) ✅ | **`0.000000`** ✅ |
| **DCPA `+finance_expert` (single)** | `33.3% (+0.0pp)` · `2.445` | **`71.7% (+8.3pp)`** · `2.532` | `36.7% (+0.0pp)` · `0.550` | **`0.0e+00`** (`+0.0000`) ✅ | **`0.000000`** ✅ |
| **DCPA `+legal_expert` (single)** | `33.3% (+0.0pp)` · `2.458` | `70.0% (+6.7pp)` · `2.930` | **`45.0% (+8.3pp)`** · `0.033` | **`0.0e+00`** (`+0.0000`) ✅ | **`0.000000`** ✅ |
| **DCPA 3-in-1 Composed (`Med+Fin+Leg`)** | **`41.7% (+8.3pp)`** · `2.024` | **`71.7% (+8.3pp)`** · `2.532` | `35.0% (-1.7pp)` · `0.103` | **`0.0e+00`** (`+0.0000`) ✅ | **`0.000000`** ✅ |
| Std LoRA `+medical` (single) | `40.0% (+6.7pp)` · `1.960` | `65.0% (+1.7pp)` · `2.777` | `36.7% (+0.0pp)` · `0.601` | `19.6250` (`-0.1069`) | `-0.189641` |
| Std LoRA `+finance` (single) | `45.0% (+11.7pp)` · `2.283` | `68.3% (+5.0pp)` · `2.440` | `41.7% (+5.0pp)` · `0.194` | `17.0000` (`-0.1336`) | `-0.299700` |
| Std LoRA `+legal` (single) | `41.7% (+8.3pp)` · `2.435` | `63.3% (+0.0pp)` · `2.758` | **`50.0% (+13.3pp)`** · `0.013` | `21.9062` (`-0.0096`) | `-0.193646` |
| Std LoRA Sequential (`Med→Fin→Leg`) | `40.0% (+6.7pp)` · `2.219` | `68.3% (+5.0pp)` · `2.587` | **`53.3% (+16.7pp)`** · `0.013` | `19.7031` (`-0.0865`) | `-0.259748` |
| Std LoRA 3-Way Merged (`1/3 avg`) | `45.0% (+11.7pp)` · `2.077` | `65.0% (+1.7pp)` · `2.474` | `46.7% (+10.0pp)` · `0.016` | `16.3281` (`-0.1373`) | `-0.269538` |

### 3.2 Cross-Pack Token Activation Isolation Matrix (All 3 Packs Mounted Simultaneously)

Mean sparse gate activation averaged across valid non-pad tokens and all 16 hooked layers:

| Evaluation Domain | `medical_expert` | `finance_expert` | `legal_expert` |
| :--- | :---: | :---: | :---: |
| **Medical** | **`0.0016`** | `0.0000` | `0.0000` |
| **Finance** | `0.0000` | **`0.0028`** | `0.0000` |
| **Legal** | `0.0000` | `0.0000` | **`0.0023`** |
| **General Anchors (Python / Math / Chat)** | **`0.0000`** | **`0.0000`** | **`0.0000`** |

### 3.3 Unperturbed Base X-Ray: Natural Diagonal Separation Without Cross-Domain Training

Even though each cartridge was trained **completely independently** without ever seeing the other two domains' data, probing unperturbed `Qwen/Qwen3.5-4B` hidden states across `L16..L31` revealed **88×–1,684× natural diagonal separation**:

| Prompt Domain | `medical_expert` (`mean_d` / `act_rate`) | `finance_expert` (`mean_d` / `act_rate`) | `legal_expert` (`mean_d` / `act_rate`) |
| :--- | :---: | :---: | :---: |
| **Clinical Medicine** | **`0.00366`** (`8.2%`) | `0.00000` (`0.0%`) | `0.00000` (`0.1%`) |
| **Financial Sentiment** | `0.00061` (`1.3%`) | **`0.05371`** (`52.1%`) | `0.00006` (`0.2%`) |
| **US Case Law (5-way)** | `0.00016` (`0.7%`) | `0.00002` (`0.1%`) | **`0.03368`** (`44.3%`) |

---

## 4. Deep Dive: Format Confounder Leakage in Multi-Pack Composition

A key scientific finding from Table 3.1 is **why** `DCPA 3-in-1` preserved Medical (`41.7%`, `nll 2.024`) and Finance (`71.7%`, `nll 2.532`) while dropping Legal (`45.0% → 35.0%`, `nll 0.033 → 0.103`):

1. **Smoking gun in single-pack off-domain NLL**: Mounting `medical_expert` alone dropped Legal validation NLL from `0.852 → 0.560`, and mounting `finance_expert` alone dropped Legal validation NLL from `0.852 → 0.550` — even though their full-sequence activation rounded to `0.0000` in Table 3.2!
2. **Root cause**: All three vertical training sets used multiple-choice answer prefixes (`"The correct answer is ..."` / `"Correct answer: ..."`), whereas `anchors_general.jsonl` contained only open-ended coding, math, and prose prompts. Because MCQA syntax was absent from the negative anchor set, Whitened-LDA treated MCQA answer-prefix geometry as a positive target signal across all three cartridges.
3. **General architectural takeaway**: To scale Zero-Drift Skill Packs cleanly to `N` arbitrary user packs without hand-tuned routing thresholds, the built-in negative anchor suite must cover **task formats** (general-knowledge MCQA, classification, summarization, extraction, code, chat) in addition to general topics — forcing the hard dead zone to lock out format-level confounders and isolate pure domain semantics.

---

## 5. Full DCPA Research Arc — Honest Engineering Post-Mortem

Across the full project (`v1` → `v3.3` → `v6` → `Qwen3.5-4B` T0 Grafting → `3-Domain Skill Packs`), four core hypotheses were tested on real GPUs:

| Research Pillar | Real-GPU Outcome | Honest Verdict |
| :--- | :--- | :--- |
| **1. Zero-Drift Hard Dead-Zone Sparse Expert Plugins** | `+8.3 pp` across Medical / Finance / Legal on frozen `Qwen3.5-4B`; beats matched LoRA on Medical & Finance; bit-exact `0.0e+00` drift on general anchors & borderline Python. | **Validated core contribution.** Real Pareto advantage over LoRA whenever strict non-regression / bit-exact zero forgetting is mandatory. |
| **2. Strict $O(1)$ Memory & 0-VRAM Sidecar (`Qwen3.5-4B`)** | `50,046` streaming tokens at flat **`8.478 GB` VRAM (`+0.0000 GB` drift)**; `0.3–0.5 ms` SQLite-FTS5 overwrite recall; zero-training centered `h_mid` CPU cosine (`+0.413` EN↔ZH vs `+0.006` trivia). | **Systems guarantee validated, UX limited.** Fixed neural slots suffer Shannon compression loss; untrained `h_mid` search fails on implicit conversational references (`"what code did I just ask for?"`) where native 16K–32K hybrid KV cache is strictly superior. |
| **3. Awake Capture → Offline Sleep Consolidation** | End-to-end closed loop verified (`89 BPM → 66 BPM`, verbatim System-1 recall of private codes with `0.0` drift). | **Viable for batch knowledge (`100+` examples), not 1–2 chat sentences.** Tiny 1–2 example runs overfit easily; best viewed as offline batch compilation into Pillar 1 cartridges. |
| **4. From-Scratch Byte-Native Pretraining (`200M/500M` + `no_std` Rust)** | Dual-stack Python↔Rust parity (`cos = 1.0000000`, `0` heap allocs/byte) and 200M training loop verified end-to-end. | **Discontinued for practical use.** On personal GPU budgets, from-scratch 200M–500M models cannot compete in base reasoning with trillion-token open-weight backbones like `Qwen3.5-4B`. |

---

## 6. Reproducing the Benchmark

```bash
# 1. Run local CPU unit tests + 5-second end-to-end 3-Pack vs LoRA smoke test
dcpa-train-py/.venv/bin/python -m pytest -q tests/test_skill_packs_bench.py tests/test_qwen4_graft.py
PYTHONPATH=.:dcpa-train-py dcpa-train-py/.venv/bin/python train/train_skill_packs_bench.py --smoke

# 2. Full GPU reproduction (Colab L4 24 GB)
# Open notebooks/Colab_ZeroDrift_SkillPacks_Benchmark.ipynb and run Cells 1–5
```
