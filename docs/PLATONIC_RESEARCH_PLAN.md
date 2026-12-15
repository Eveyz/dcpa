# Platonic Research Plan: Direction 1 Falsification → Direction 2 Code Good-View JEPA

Branch: `feat/platonic-jepa-router` · Source paper: Balestriero & LeCun (2026), *Proving and Improving the Platonic Representation Hypothesis with JEPAs*, arXiv:2610.39302.

## 0. Why this order

The original Direction 1 premise (3-in-1 Legal 45.0% → 35.0%) rests on 60 MCQA items: z = 1.12, p ≈ 0.26, single-arm 95% CI ±12.6pp. The +8.3pp pack gains are likewise not significant (p ≈ 0.35). Routing 4 classes is also an easy classification problem that frozen sentence encoders may already solve. So we **first falsify cheaply**, and only then spend GPU on Direction 2, whose premise matches the paper (cross-"modality" alignment with genuinely independent views).

---

## 1. Direction 1 — three falsification experiments (no Qwen training)

Run: `notebooks/Colab_Direction1_Falsification.ipynb` (L4, ~45–70 min at 1,500 items/domain; per-item results cached in `runs/`).
CLI: `train/falsify_direction1.py --task build_eval` then `--task run --exps 1,2,3`. Smoke: `--smoke`.

| Exp | Question | Design |
|---|---|---|
| 1 | Is 3-in-1 interference real? | MedMCQA dev, CaseHOLD test, FiQA-SA test + FinGPT-headline test (hash-deduped vs train). Per-item paired: Bare, DCPA single (= oracle-routed 3-in-1), DCPA 3-in-1 with v1.0 NTP Pass-1 probe. McNemar exact + paired bootstrap. Probe co-firing diagnostic per domain. |
| 2 | Do off-the-shelf routers already fix it? | TF-IDF softmax and **frozen** `multilingual-e5-small` linear probe as hard routers (silent ⇒ exact bare). Router train set = domain train prompts + 50% of negatives; FPR measured on the other 50% + held-out MCQA format traps. Cross-format / EN↔ZH routing on the paraphrase set. |
| 3 | Is DCPA zero-drift unique? | Router-gated LoRA (same routers) vs DCPA single; exact drift on held-out negatives for: probe, gated DCPA, gated LoRA, always-on LoRA. |

Router outcomes are computed **exactly by lookup** (a hard router is either silent = Bare, or one pack = that single pack), so only the configs a router actually picks are scored.

**Pre-registered rules** (auto-evaluated in the report):
- **R1** interference real on d ⇔ Δ(3-in-1 probe − single) ≤ −2pp AND McNemar p < 0.05
- **R2** pack helps on d ⇔ Δ(single − bare) > 0 AND p < 0.05
- **R3** router recovers d ⇔ Δ(router − oracle) ≥ −1pp AND not significantly lower
- **R4** LeJEPA router post-training warranted ⇔ R1 somewhere AND no frozen router recovers all domains with held-out FPR ≤ 1%
- **R5** DCPA zero-drift not unique ⇔ gated LoRA not significantly worse than DCPA on every domain

**Decision table**

| Outcome | Action |
|---|---|
| R1 fails everywhere | Direction 1 motivation is gone. Report it honestly; move to Direction 2. |
| R1 holds, a frozen router recovers (R4 false) | Ship the frozen router as an engineering fix (skip Pass-1, ~2× prefill saving). No LeJEPA. |
| R1 holds, R4 true | Only then run `train_platonic_router.py --task train_jepa` (good vs bad) and re-test. |
| R2 fails | The Skill Packs gains themselves are not real at scale — revisit the pack recipe before any routing work. |
| R5 true | DCPA's distinguishing claim must shift (e.g., to "drift stays 0 even when the router errs", which Table E measures). |

Known caveats: DCPA packs were calibrated on all of `anchors_general` (their τ-lock saw them), so for packs the anchor FPR is optimistic; held-out MCQA traps are clean for everyone.

---

## 2. Direction 2 — Code Good-View JEPA

Run: `notebooks/Colab_Code_JEPA.ipynb`. CLI: `train/train_code_jepa.py --task build_data | train | eval_all`, smoke `--smoke`. Core module: `dcpa-train-py/dcpa/code_jepa.py`.

### 2.1 Prior work (literature review, Dec 2026) — what is NOT novel

- Same-problem solutions as positives: POJ-104 fine-tuning (Mou et al. 2016), CodeNet similarity (Puri et al. 2021), **C4** (Tao et al., ICPC 2022: cross-language same-problem contrastive), xCodeEval (Khan et al. 2024).
- Transform-based "bad views": ContraCode (Jain et al. 2021), Corder (Bui et al. 2021), DISCO (Ding et al. 2022).
- Contrastive code embedders: UniXcoder (2022; introduced zero-shot CodeNet code-to-code MAP, overall 20.45), SCodeR (23.57), CodeSage (ICLR 2024; Fig. 3b: bimodal ≫ dropout-view contrastive), CodeT5+ embedding, CodeXEmbed, Nomic Embed Code, C2LLM.
- Non-contrastive SSL on code: LWVIC4Code (layer-wise VICReg, 2026). JEPA with code as a view: **LLM-JEPA** (Huang, LeCun, Balestriero 2025; NL↔code views, generation-oriented) — must be cited and contrasted.
- PRH on code: FARS (Yuan & Su 2026: prose/math/code concept subspace; code is the *least* compatible format) — motivates code as a hard PRH modality. No paper found testing PRH alignment metrics (mutual-kNN, ρ) across programming languages or code↔NL vs code-LLM scale.

**Candid verdict**: the training signal is incremental ("good-view JEPA ≈ SupCon with problem-ID labels"). What remains plausibly novel: (a) **pair-free cross-language alignment of separately trained per-language encoders** (the faithful analog of the theorem; distinct from C4 and ZC3), (b) a **nuisance decomposition** (ρ_problem vs ρ_language) of existing code models incl. Qwen2.5-Coder scale, (c) a **sample-efficiency / q-scaling law** for code, (d) **executable world states** (I/O behaviour as an oracle kernel; future work). Realistic target: workshop paper; main track only if (a) and (c) replicate cleanly with the NTP-grouped control.

### 2.2 Design

- **Data**: `deepmind/code_contests`; AtCoder/Aizu problems dropped (imported from CodeNet); split by problem (valid + test + 300 held-out train problems), description-hash dedupe across splits; ≤6 solutions/language/problem, whitespace-hash dedupe. POJ-104 test for evaluation only. *Limitation*: no author IDs → same-author resubmissions cannot be removed (they turn good views partly bad).
- **Backbone**: identical pure-PyTorch transformer for every objective (`small` = 6L, d384), tokenizer `microsoft/unixcoder-base`; same steps × problems × views; NTP sees ≥ as many tokens.
- **Objectives**: `jepa_good`, `jepa_bad`, `jepa_bad_transform` (Python alpha-renaming, semantics-checked), `supcon_good` (separates positives from objective), `ntp`, `ntp_grouped` (NTP gets the grouping signal).
- **LeJEPA settings** (paper): invariance to the mean of 2 global views + SIGReg with the classical N-scaled Epps–Pulley statistic, λ = 0.02, 1024 slices, grad-clip 1.0, warmup + cosine. A CPU check on synthetic groups confirmed λ = 0.02 expands projector std to ~0.86 without collapse while keeping invariance (λ = 0.1 hurt retrieval).
- **Metrics** (zero-shot): ρ_problem ↑ / ρ_language ↓, effective rank, cross-language MAP@R & R@1, all-solutions MAP@R, POJ-104 MAP@R, correct-vs-incorrect AUC (diagnostic), code↔description mutual-kNN (one item per problem per side) and one-rotation Procrustes R@1, pair-free per-language encoder alignment.
- **Baselines**: random init, TF-IDF lexical floor; legacy anchors UniXcoder + CodeT5+ 110M embedding; 2025–2026 embedding specialists Qwen3-Embedding-0.6B/4B, papr-embed-code-1-0.6b/4b, EmbeddingGemma-2 (single L4, bf16), plus Qwen3-Embedding-8B / nomic-embed-code / SFR-Embedding-Code-2B_R / C2LLM on A100 (C2LLM optional: remote code needs peft+deepspeed); code-LLM hidden states Qwen2.5-Coder-1.5B (mid & last layer; add 7B on A100). Per-model pooling / prompt recipes: `resolve_baseline_spec` in `dcpa/code_jepa.py` (`DEFAULT_BASELINES` = 8-model L4 suite).

### 2.3 Pre-registered hypotheses

- **H1** `jepa_good` > `jepa_bad`, `jepa_bad_transform`, `ntp`, `ntp_grouped` on cross-language MAP@R and ρ_problem (≥ 2 seeds before claiming).
- **H2** code↔NL mutual-kNN: `jepa_good` (never sees NL) > `ntp`; reported next to code-LLM hidden states.
- **H3** separately trained Python-only and C++-only encoders align far above chance (mutual-kNN, one rotation), more for good views than bad/NTP.
- **H4** alignment increases monotonically with good-view fraction q ∈ {0, 0.1, 0.3, 1}.

### 2.4 Pitfalls we explicitly guard against / still open

- Surface shortcuts (problem constants, I/O boilerplate, macro templates) — TF-IDF floor exposes them; identifier-normalized evaluation is future work.
- Metric artefacts: mutual-kNN k is capped at (N−1)/4 and reported with chance; ρ uses whitened top-k with finite-sample bias correction.
- Contamination of pretrained baselines (they likely saw Codeforces/POJ solutions) — favours the baselines; stated in the report.
- Not yet implemented: CodeNet AtCoder/AOJ source with per-author dedupe, execution-trace views, fully pair-free (Gromov–Wasserstein / OT) alignment, grouped-document NTP at longer context.
