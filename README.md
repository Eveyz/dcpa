# DCPA — Zero-Drift Composable Skill Packs & O(1) Cognitive Architecture Research

> **Status: Archived Research Release (`v1.0-archive`)**  
> This repository archives our end-to-end engineering exploration of **DCPA (Developmental Concept-Predictive Architecture)** — evolving from a byte-native, KV-cache-free cognitive model (`v1`–`v6`, with a pure `no_std` Rust inference core) into **non-invasive T0 grafting onto frozen `Qwen/Qwen3.5-4B`** and **Zero-Drift Composable Skill Packs vs. Standard LoRA**.
>
> All empirical results below were measured on real hardware (single **NVIDIA L4 24 GB** & **Apple M3 Pro 18 GB**). Pretrained `Qwen/Qwen3.5-4B` cartridges (`.dcpa_expert.safetensors`), LoRA baselines, datasets, and JSON/Markdown reports are archived at **[huggingface.co/zniverse/dcpa](https://huggingface.co/zniverse/dcpa)**.

- **Final 3-Domain vs. LoRA Benchmark & Post-Mortem**: [docs/ZERO_DRIFT_SKILL_PACKS_REPORT.md](docs/ZERO_DRIFT_SKILL_PACKS_REPORT.md)
- **Qwen3.5-4B T0 Full-Suite Grafting Report (50K O(1) VRAM + Sleep + Glass-Box)**: [docs/QWEN35_4B_T0_EXPERIMENT_REPORT.md](docs/QWEN35_4B_T0_EXPERIMENT_REPORT.md)
- **Colab Notebooks**: [3-Domain Skill Packs vs. LoRA Benchmark](notebooks/Colab_ZeroDrift_SkillPacks_Benchmark.ipynb) · [Qwen3.5/Qwen4 T0 Grafting & Glass-Box Studio](notebooks/Colab_DCPA_Qwen4_T0.ipynb)
- **License**: [Apache-2.0](LICENSE)

---

## 1. Headline Result: Zero-Drift Composable Skill Packs vs. Standard LoRA (`Qwen/Qwen3.5-4B`)

Using **True-Sparse Additive Dead-Zone Plugins** (`g = tanh(α · ReLU(cos(ĥ, k̂) − τ))`) calibrated via **Whitened-LDA** and locked with a dual-precision hard dead zone (`τ ≥ max_anchor_cos + margin`), we trained three independent domain cartridges (**Medical**, **Finance**, **Legal**) on the frozen back-half MLP layers (`L16..L31`, `0` bits of base weights modified) of `Qwen/Qwen3.5-4B` and benchmarked them head-to-head against matched **Standard MLP LoRA** (`r=32, α=64`, identical layers, data, and cosine schedule).

### 1.1 Main Composability & Zero-Forgetting Matrix (NVIDIA L4, Held-Out Splits)

| Configuration | Medical (MCQA · Val NLL) | Finance (Eval · Val NLL) | Legal CaseHOLD 5-way (MCQA · Val NLL) | General Anchor Drift (`MaxLogit` · `ΔNLL`) | Borderline Python `ΔNLL` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Bare Base (`Qwen/Qwen3.5-4B`)** | `33.3%` · `2.457` | `63.3%` · `3.006` | `36.7%` · `0.852` | **`0.0e+00`** (`+0.0000`) ✅ | **`0.000000`** ✅ |
| **DCPA `+medical_expert` (single)** | **`41.7% (+8.3pp)`** · `2.025` | `68.3% (+5.0pp)` · `2.886` | `36.7% (+0.0pp)` · `0.560` | **`0.0e+00`** (`+0.0000`) ✅ | **`0.000000`** ✅ |
| **DCPA `+finance_expert` (single)** | `33.3% (+0.0pp)` · `2.445` | **`71.7% (+8.3pp)`** · `2.532` | `36.7% (+0.0pp)` · `0.550` | **`0.0e+00`** (`+0.0000`) ✅ | **`0.000000`** ✅ |
| **DCPA `+legal_expert` (single)** | `33.3% (+0.0pp)` · `2.458` | `70.0% (+6.7pp)` · `2.930` | **`45.0% (+8.3pp)`** · `0.033` | **`0.0e+00`** (`+0.0000`) ✅ | **`0.000000`** ✅ |
| **DCPA 3-in-1 Composed (`Med+Fin+Leg`)** | **`41.7% (+8.3pp)`** · `2.024` | **`71.7% (+8.3pp)`** · `2.532` | `35.0% (-1.7pp)` · `0.103` | **`0.0e+00`** (`+0.0000`) ✅ | **`0.000000`** ✅ |
| Std LoRA `+medical` (single) | `40.0% (+6.7pp)` · `1.960` | `65.0% (+1.7pp)` · `2.777` | `36.7% (+0.0pp)` · `0.601` | `19.6250` (`-0.1069`) | `-0.189641` |
| Std LoRA `+finance` (single) | `45.0% (+11.7pp)` · `2.283` | `68.3% (+5.0pp)` · `2.440` | `41.7% (+5.0pp)` · `0.194` | `17.0000` (`-0.1336`) | `-0.299700` |
| Std LoRA `+legal` (single) | `41.7% (+8.3pp)` · `2.435` | `63.3% (+0.0pp)` · `2.758` | **`50.0% (+13.3pp)`** · `0.013` | `21.9062` (`-0.0096`) | `-0.193646` |
| Std LoRA Sequential (`Med→Fin→Leg`) | `40.0% (+6.7pp)` · `2.219` | `68.3% (+5.0pp)` · `2.587` | **`53.3% (+16.7pp)`** · `0.013` | `19.7031` (`-0.0865`) | `-0.259748` |
| Std LoRA 3-Way Merged (`1/3 avg`) | `45.0% (+11.7pp)` · `2.077` | `65.0% (+1.7pp)` · `2.474` | `46.7% (+10.0pp)` · `0.016` | `16.3281` (`-0.1373`) | `-0.269538` |

### 1.2 Cross-Pack Token Activation Isolation Matrix (All 3 Packs Mounted Simultaneously)

| Evaluation Domain | `medical_expert` | `finance_expert` | `legal_expert` |
| :--- | :---: | :---: | :---: |
| **Medical** | **`0.0016`** | `0.0000` | `0.0000` |
| **Finance** | `0.0000` | **`0.0028`** | `0.0000` |
| **Legal** | `0.0000` | `0.0000` | **`0.0023`** |
| **General Anchors (Python / Math / Chat)** | **`0.0000`** | **`0.0000`** | **`0.0000`** |

### 1.3 Additional Verified Milestones on `Qwen/Qwen3.5-4B`

- **Strict $O(1)$ Streaming GPU VRAM**: Streaming `2,078 → 50,046` tokens in `28.3 s` kept GPU memory flat at **`8.478 GB` (`+0.0000 GB` drift)** with sub-millisecond (`0.32–0.48 ms`) 0-VRAM SQLite-FTS5 conflict-overwrite recall.
- **Offline Sleep Consolidation (`personal_sleep`)**: Compiling private facts offline into a hot-swappable plugin dropped Glass-Box surprise heartbeat from **`89 BPM (+1.2σ)` → `66 BPM (-0.1σ)`** with verbatim System-1 recall and `0.0` drift on general anchors.
- **Pure `no_std` Rust Inference Core (`dcpa-core-rs`)**: Zero-allocation byte-level inference core verified against PyTorch (`cos_sim = 1.0000000`, `max_abs_err <= 1.192e-6`, `0` heap allocations/byte).

---

## 2. Honest Engineering Post-Mortem: What Worked vs. What Hit Walls

We are archiving this repository with an honest accounting of both validated wins and falsified hypotheses:

| Pillar | Verdict | Key Finding |
| :--- | :---: | :--- |
| **Zero-Drift Sparse Expert Plugins** | ✅ **Validated** | Beats matched LoRA on Medical & Finance while guaranteeing bit-exact **`0.0e+00`** non-regression and `0` FLOPs on orthogonal inputs. **Lesson learned**: negative anchor sets must cover *prompt formats* (e.g., general MCQA templates), not just topics, to avoid cross-pack format-prefix interference (`Legal 45.0% → 35.0%` under 3-in-1). |
| **Strict $O(1)$ Memory + Untrained `h_mid` Chat Retrieval** | ⚠️ **Systems OK, UX Limited** | VRAM is strictly constant (`+0.0000 GB`), and centered `h_mid` cosine gave `+0.413` EN↔ZH vs `+0.006` trivia on isolated facts. However, fixed neural slots suffer Shannon compression loss, and untrained vector lookup fails on implicit conversational references (`"what code did I just ask for?"`) where native 16K–32K hybrid KV cache is strictly better. |
| **Awake-to-Sleep 1–2 Sentence Updates** | ⚠️ **Batch Only** | Works cleanly as offline batch compilation (`100–3,000+` examples into a domain cartridge); running weight updates on 1–2 chat sentences quickly overfits. |
| **From-Scratch Byte-Native 200M/500M Pretraining** | ❌ **Discontinued** | Engineering and Rust parity succeeded, but personal-GPU 200M–500M scratch models cannot compete with trillion-token open-weight backbones in everyday reasoning. |

---

## 3. Quick Start & Reproduction

### Local Verification (CPU, ~15 seconds)

```bash
# 1. Run 3-Domain Zero-Drift Skill Packs vs. Standard LoRA + Qwen4 Grafting unit tests
dcpa-train-py/.venv/bin/python -m pytest -q tests/test_skill_packs_bench.py tests/test_qwen4_graft.py

# 2. Run 5-second CPU end-to-end 3-Pack vs. LoRA smoke benchmark (no GPU / no HF download)
PYTHONPATH=.:dcpa-train-py dcpa-train-py/.venv/bin/python train/train_skill_packs_bench.py --smoke

# 3. Optional: Verify Rust no_std inference workspace (legacy Flat v3.3 core)
cargo test --workspace
cargo check -p dcpa-core-rs --no-default-features
```

### Training a Zero-Drift Skill Pack from JSONL QA or Raw `.md`/`.txt` Docs

```bash
# Train from built-in Finance/Legal/Medical JSONL splits (built via data/build_skill_packs_data.py)
PYTHONPATH=.:dcpa-train-py python train/train_skill_packs_bench.py \
  --task train_pack --domain finance \
  --model-path Qwen/Qwen3.5-4B --data-dir ./data --plugins-dir ./plugins

# Or train directly from a folder of raw .md/.txt documents (no QA formatting required)
PYTHONPATH=.:dcpa-train-py python train/train_skill_packs_bench.py \
  --task train_pack --domain custom --pack-id my_docs_expert \
  --text-dir ./my_markdown_docs/ --data-dir ./data --plugins-dir ./plugins
```

### Interactive Local Terminal (Apple Silicon MPS / CUDA)

```bash
# Automatically downloads Qwen/Qwen3.5-4B + pretrained cartridges from huggingface.co/zniverse/dcpa
python scripts/chat_qwen4_graft.py --hf-repo zniverse/dcpa
```

### One-Click Colab Reproduction

- **3-Domain Skill Packs vs. LoRA Benchmark (L4 24 GB)**: [notebooks/Colab_ZeroDrift_SkillPacks_Benchmark.ipynb](notebooks/Colab_ZeroDrift_SkillPacks_Benchmark.ipynb)
- **Qwen3.5-4B T0 Grafting, 50K O(1) Stress Test & Interactive Glass-Box Studio**: [notebooks/Colab_DCPA_Qwen4_T0.ipynb](notebooks/Colab_DCPA_Qwen4_T0.ipynb)

---

## 4. Repository Map

```text
dcpa/
├── LICENSE                                         # Apache-2.0
├── README.md                                       # Archived release overview & headline benchmarks
├── dcpa-train-py/dcpa/
│   ├── qwen4_graft.py                              # Core Zero-Drift Sparse Plugin engine, O(1) EpisodicSlotBank,
│   │                                               # SleepReplayRing, Global Multi-Pack Probe & Glass-Box telemetry
│   ├── episodic_archive_v6.py                      # 0-VRAM SQLite-FTS5 chronological overwrite archive
│   ├── model_v6.py / sleep_v6.py                   # Native DCPA v6 Brain model & sleep consolidation engine
│   └── modules/                                    # Native byte-level, DeltaNet/SWA, Hippocampus & MoE modules
├── data/
│   ├── build_skill_packs_data.py                   # Leak-free Medical + Finance (FinGPT/FiQASA) + Legal (CaseHOLD) forge
│   └── build_qwen4_graft_data.py                   # Qwen4 T0 clinical, anchor, borderline & Tier-2 episodic data forge
├── train/
│   ├── train_skill_packs_bench.py                  # 3-Pack vs. Standard LoRA (single/sequential/merged) benchmark runner
│   └── train_qwen4_t0.py                           # Qwen3.5/Qwen4 T0 domain/sleep/episodic trainer
├── scripts/
│   └── chat_qwen4_graft.py                         # Local Mac MPS / CUDA interactive Glass-Box CLI
├── notebooks/
│   ├── Colab_ZeroDrift_SkillPacks_Benchmark.ipynb  # Dedicated 3-Domain Skill Packs vs. LoRA Colab notebook
│   ├── Colab_DCPA_Qwen4_T0.ipynb                   # Full Qwen3.5/Qwen4 T0 grafting & Glass-Box studio
│   └── Colab_DCPA_V6_Train.ipynb                   # Native DCPA v6 scratch training notebook
├── docs/
│   ├── ZERO_DRIFT_SKILL_PACKS_REPORT.md            # Final 3-Domain vs. LoRA benchmark & project post-mortem
│   ├── QWEN35_4B_T0_EXPERIMENT_REPORT.md           # Qwen3.5-4B T0 grafting, 50K VRAM & Glass-Box report
│   ├── DCPA_V6_BRAIN.md                            # Native DCPA v6 architecture spec
│   ├── DCPA_FLAT_V3_3_SPEC.md                      # Flat v3.3 dual-stack Python/Rust spec
│   └── DCPA_ROADMAP.md                             # Chronological research roadmap & milestone log
├── dcpa-core-rs/                                   # Pure no_std Rust zero-allocation inference core
├── dcpa-data-forge/                                # Rust streaming corpus shard forge
├── dcpa-sleep-daemon/                              # Rust/Python offline sleep consolidation daemon
└── tests/                                          # Comprehensive unit & integration pytest suites
```
