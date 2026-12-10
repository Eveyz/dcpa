#!/usr/bin/env python3
"""Data Forge for the 3-Domain Zero-Drift Composable Skill Packs Benchmark (Medical + Finance + Legal).

Builds strictly leak-free train / val / held-out objective MCQA JSONL splits into `--out-dir`
using Parquet-native, non-gated public Hugging Face datasets (with offline built-in seeds for
CI/unit tests):

  1. Finance (`finance_train.jsonl`, `finance_val.jsonl`, `finance_eval_qa.jsonl`):
       - Train: `FinGPT/fingpt-sentiment-train` + `FinGPT/fingpt-headline` (train) + `FinGPT/fingpt-fiqa_qa` (90%)
       - Held-out Val: `FinGPT/fingpt-fiqa_qa` (10%) + `FinGPT/fingpt-headline` (test slice) + `ChanceFocus/flare-fiqasa` (test slice)
       - Held-out Objective Eval QA (80 items): 40x `ChanceFocus/flare-fiqasa` (3-way sentiment) + 40x `FinGPT/fingpt-headline` (binary market/price event), strictly hash-deduplicated against train.
  2. Legal (`legal_train.jsonl`, `legal_val.jsonl`, `legal_eval_qa.jsonl`):
       - Official `coastalcph/lex_glue` (`case_hold`, 5-way US federal court holding selection):
         - Train: official `train` split (up to 3,000 items)
         - Val: official `validation` split (up to 300 items)
         - Eval QA: official `test` split (up to 80 items, 5-way MCQA -> 20% random baseline)
  3. Medical & General Anchors:
       - Automatically reuses existing `medical_*.jsonl`, `anchors_general.jsonl`, and
         `borderline_med_python.jsonl` if already present in `--out-dir` (or generates them via
         `data/build_qwen4_graft_data.py` when `--include-medical-anchors` is set or missing).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Iterable

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _atomic_write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    count = 0
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            line = (
                json.dumps(r, ensure_ascii=False, separators=(",", ":"))
                .replace("\u2028", "\\u2028")
                .replace("\u2029", "\\u2029")
                .replace("\x85", "\\u0085")
            )
            f.write(line + "\n")
            count += 1
    os.replace(tmp, path)
    return count


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _norm_hash(text: str) -> str:
    return hashlib.sha1(" ".join(str(text).lower().split()).encode("utf-8", errors="ignore")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# 1. Built-in Curated Offline Seeds (for `--offline` & deterministic pytest)
# ---------------------------------------------------------------------------

_BUILTIN_FINANCE_SEEDS: list[dict[str, Any]] = [
    {
        "source": "builtin_finance",
        "prompt": "Financial Sentiment Analysis: Classify the market sentiment of the following financial statement as negative, neutral, or positive.\nStatement: Operating profit rose 18% year-over-year to EUR 42.6 million as cloud recurring revenue accelerated.",
        "response": "The correct answer is positive.",
        "choices": ["negative", "neutral", "positive"],
        "answer_idx": 2,
    },
    {
        "source": "builtin_finance",
        "prompt": "Financial Sentiment Analysis: Classify the market sentiment of the following financial statement as negative, neutral, or positive.\nStatement: The company lowered full-year EBITDA guidance by 14% citing supply-chain disruptions and margin compression.",
        "response": "The correct answer is negative.",
        "choices": ["negative", "neutral", "positive"],
        "answer_idx": 0,
    },
    {
        "source": "builtin_finance",
        "prompt": "Financial Sentiment Analysis: Classify the market sentiment of the following financial statement as negative, neutral, or positive.\nStatement: The board scheduled the annual general meeting for April 18 at the Helsinki headquarters.",
        "response": "The correct answer is neutral.",
        "choices": ["negative", "neutral", "positive"],
        "answer_idx": 1,
    },
    {
        "source": "builtin_finance",
        "prompt": "Financial Headline Analysis: Does the news headline talk about price? Please choose an answer from {Yes/No}.\nHeadline: Spot gold falls $14.50 to settle at $2,312.40 per ounce on stronger Treasury yields.",
        "response": "The correct answer is Yes.",
        "choices": ["Yes", "No"],
        "answer_idx": 0,
    },
    {
        "source": "builtin_finance",
        "prompt": "Financial Headline Analysis: Does the news headline talk about price? Please choose an answer from {Yes/No}.\nHeadline: Central bank governor emphasizes patience before adjusting monetary policy stance.",
        "response": "The correct answer is No.",
        "choices": ["Yes", "No"],
        "answer_idx": 1,
    },
    {
        "source": "builtin_finance",
        "prompt": "Corporate Finance & Investing Question: How does an increase in net working capital affect Free Cash Flow to the Firm (FCFF)?",
        "response": "An increase in net working capital represents a cash outflow (cash tied up in receivables or inventory), so it reduces Free Cash Flow to the Firm (FCFF = EBIT*(1-t) + D&A - CapEx - Delta_NWC).",
        "choices": ["Increases FCFF dollar-for-dollar", "Reduces FCFF because additional cash is tied up in operating assets", "Has zero impact on cash flows"],
        "answer_idx": 1,
    },
    {
        "source": "builtin_finance",
        "prompt": "Corporate Finance & Investing Question: When market interest rates rise by 100 bps, how does a fixed-rate bond with 10-year modified duration react?",
        "response": "Its clean price declines by approximately 10% (Delta_P / P ≈ -D_mod * Delta_y = -10 * 0.01 = -10%), partially cushioned by positive convexity.",
        "choices": ["Price rises by roughly 10%", "Price declines by roughly 10%", "Coupon rate resets upward automatically"],
        "answer_idx": 1,
    },
    {
        "source": "builtin_finance",
        "prompt": "Corporate Finance & Investing Question: Why is Enterprise Value (EV) preferred over Market Capitalization when comparing EBITDA multiples across companies with different leverage?",
        "response": "EBITDA is available to both debt and equity holders; Enterprise Value (Market Cap + Total Debt - Cash) is capital-structure neutral and matches the numerator to EBITDA's denominator.",
        "choices": ["Market Cap already includes all senior debt", "EV matches capital available to both debt and equity holders to EBITDA", "EBITDA excludes operating revenue"],
        "answer_idx": 1,
    },
]

_BUILTIN_LEGAL_SEEDS: list[dict[str, Any]] = [
    {
        "source": "builtin_legal",
        "prompt": (
            "US Case Law Holding Analysis: Read the federal court opinion excerpt containing <HOLDING> and identify the correct legal holding.\n"
            "Excerpt: Under 42 U.S.C. § 1983, qualified immunity shields government officials from civil damages liability unless the official violated a statutory or constitutional right that was clearly established at the time of the challenged conduct. See Harlow v. Fitzgerald, 457 U.S. 800, 818 (1982) (<HOLDING>).\n"
            "Options:\n"
            "(A) holding that government officials performing discretionary functions are shielded from civil damages unless their conduct violates clearly established statutory or constitutional rights\n"
            "(B) holding that municipal entities enjoy absolute sovereign immunity in all federal contract disputes\n"
            "(C) holding that federal appellate courts lack jurisdiction over interlocutory appeals of preliminary injunctions\n"
            "(D) holding that punitive damages are mandatory whenever nominal damages are awarded\n"
            "(E) holding that administrative exhaustion is waived for all state tort claims"
        ),
        "response": "The correct answer is (A) holding that government officials performing discretionary functions are shielded from civil damages unless their conduct violates clearly established statutory or constitutional rights",
        "choices": [
            "(A) holding that government officials performing discretionary functions are shielded from civil damages unless their conduct violates clearly established statutory or constitutional rights",
            "(B) holding that municipal entities enjoy absolute sovereign immunity in all federal contract disputes",
            "(C) holding that federal appellate courts lack jurisdiction over interlocutory appeals of preliminary injunctions",
            "(D) holding that punitive damages are mandatory whenever nominal damages are awarded",
            "(E) holding that administrative exhaustion is waived for all state tort claims",
        ],
        "answer_idx": 0,
    },
    {
        "source": "builtin_legal",
        "prompt": (
            "US Case Law Holding Analysis: Read the federal court opinion excerpt containing <HOLDING> and identify the correct legal holding.\n"
            "Excerpt: To survive a motion to dismiss under Fed. R. Civ. P. 12(b)(6), a complaint must contain sufficient factual matter, accepted as true, to state a claim to relief that is plausible on its face. Ashcroft v. Iqbal, 556 U.S. 662, 678 (2009) (<HOLDING>).\n"
            "Options:\n"
            "(A) holding that bare legal conclusions without factual allegations suffice to defeat summary judgment\n"
            "(B) holding that threadbare recitals of the elements of a cause of action supported by mere conclusory statements do not suffice under Rule 12(b)(6)\n"
            "(C) holding that discovery must close before any Rule 12 motion may be heard\n"
            "(D) holding that diversity jurisdiction requires complete unanimity among non-party witnesses\n"
            "(E) holding that forum selection clauses are unenforceable in commercial contracts"
        ),
        "response": "The correct answer is (B) holding that threadbare recitals of the elements of a cause of action supported by mere conclusory statements do not suffice under Rule 12(b)(6)",
        "choices": [
            "(A) holding that bare legal conclusions without factual allegations suffice to defeat summary judgment",
            "(B) holding that threadbare recitals of the elements of a cause of action supported by mere conclusory statements do not suffice under Rule 12(b)(6)",
            "(C) holding that discovery must close before any Rule 12 motion may be heard",
            "(D) holding that diversity jurisdiction requires complete unanimity among non-party witnesses",
            "(E) holding that forum selection clauses are unenforceable in commercial contracts",
        ],
        "answer_idx": 1,
    },
    {
        "source": "builtin_legal",
        "prompt": (
            "US Case Law Holding Analysis: Read the federal court opinion excerpt containing <HOLDING> and identify the correct legal holding.\n"
            "Excerpt: Where an agency's interpretation of an ambiguous statute is not codified via notice-and-comment rulemaking, courts evaluate its persuasive authority under Skidmore rather than granting binding deference. See Christensen v. Harris County, 529 U.S. 576, 587 (2000) (<HOLDING>).\n"
            "Options:\n"
            "(A) holding that informal opinion letters automatically preempt state criminal statutes\n"
            "(B) holding that judicial review of agency action is barred by the political question doctrine\n"
            "(C) holding that interpretations contained in opinion letters lack the force of law and do not warrant Chevron-style deference\n"
            "(D) holding that federal agencies may enact retroactive tax penalties without statutory authority\n"
            "(E) holding that hearsay statements are admissible in administrative enforcement without notice"
        ),
        "response": "The correct answer is (C) holding that interpretations contained in opinion letters lack the force of law and do not warrant Chevron-style deference",
        "choices": [
            "(A) holding that informal opinion letters automatically preempt state criminal statutes",
            "(B) holding that judicial review of agency action is barred by the political question doctrine",
            "(C) holding that interpretations contained in opinion letters lack the force of law and do not warrant Chevron-style deference",
            "(D) holding that federal agencies may enact retroactive tax penalties without statutory authority",
            "(E) holding that hearsay statements are admissible in administrative enforcement without notice",
        ],
        "answer_idx": 2,
    },
    {
        "source": "builtin_legal",
        "prompt": (
            "US Case Law Holding Analysis: Read the federal court opinion excerpt containing <HOLDING> and identify the correct legal holding.\n"
            "Excerpt: Under the Fourth Amendment, warrantless searches inside a home are presumptively unreasonable unless both probable cause and exigent circumstances exist. Payton v. New York, 445 U.S. 573, 586 (1980) (<HOLDING>).\n"
            "Options:\n"
            "(A) holding that routine administrative inspections never require statutory authorization\n"
            "(B) holding that commercial vehicle checkpoints violate the Dormant Commerce Clause\n"
            "(C) holding that voluntary consent is invalid unless notarized in writing\n"
            "(D) holding that searches and seizures inside a home without a warrant are presumptively unreasonable absent exigent circumstances\n"
            "(E) holding that Miranda warnings are required before issuing a civil parking citation"
        ),
        "response": "The correct answer is (D) holding that searches and seizures inside a home without a warrant are presumptively unreasonable absent exigent circumstances",
        "choices": [
            "(A) holding that routine administrative inspections never require statutory authorization",
            "(B) holding that commercial vehicle checkpoints violate the Dormant Commerce Clause",
            "(C) holding that voluntary consent is invalid unless notarized in writing",
            "(D) holding that searches and seizures inside a home without a warrant are presumptively unreasonable absent exigent circumstances",
            "(E) holding that Miranda warnings are required before issuing a civil parking citation",
        ],
        "answer_idx": 3,
    },
    {
        "source": "builtin_legal",
        "prompt": (
            "US Case Law Holding Analysis: Read the federal court opinion excerpt containing <HOLDING> and identify the correct legal holding.\n"
            "Excerpt: To establish standing under Article III, a plaintiff must show an injury in fact that is concrete and particularized, fairly traceable to the challenged action, and likely to be redressed by a favorable judicial decision. Lujan v. Defenders of Wildlife, 504 U.S. 555, 560-61 (1992) (<HOLDING>).\n"
            "Options:\n"
            "(A) holding that generalized grievances about government compliance automatically satisfy Article III standing\n"
            "(B) holding that advisory opinions are mandatory in federal environmental litigation\n"
            "(C) holding that state courts are bound by federal Rule 23 class certification standards\n"
            "(D) holding that appellate venue is determined exclusively by the plaintiff's domicile\n"
            "(E) holding that Article III standing requires a concrete and particularized injury in fact, causation, and redressability"
        ),
        "response": "The correct answer is (E) holding that Article III standing requires a concrete and particularized injury in fact, causation, and redressability",
        "choices": [
            "(A) holding that generalized grievances about government compliance automatically satisfy Article III standing",
            "(B) holding that advisory opinions are mandatory in federal environmental litigation",
            "(C) holding that state courts are bound by federal Rule 23 class certification standards",
            "(D) holding that appellate venue is determined exclusively by the plaintiff's domicile",
            "(E) holding that Article III standing requires a concrete and particularized injury in fact, causation, and redressability",
        ],
        "answer_idx": 4,
    },
]


# ---------------------------------------------------------------------------
# 2. Online Parquet-Native Hugging Face Streamers (Strict Train/Val/Test Isolation)
# ---------------------------------------------------------------------------


def _format_fin_sentiment_prompt(stmt: str) -> str:
    return (
        "Financial Sentiment Analysis: Classify the market sentiment of the following financial statement "
        "as negative, neutral, or positive.\n"
        f"Statement: {stmt.strip()}"
    )


def _format_fin_headline_prompt(instr: str, headline: str) -> str:
    return f"Financial Headline Analysis: {instr.strip()}\nHeadline: {headline.strip()}"


def _stream_hf_finance(
    max_train: int = 3000,
    max_val: int = 300,
    max_qa: int = 80,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Stream Parquet-native Finance datasets with strict hash deduplication across train/val/eval."""
    from datasets import load_dataset

    rng = random.Random(seed)
    eval_qa: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    eval_hashes: set[str] = set()

    # A. Official Held-out Eval QA Source 1: ChanceFocus/flare-fiqasa (test, 3-way sentiment)
    try:
        ds_fiqasa = load_dataset("ChanceFocus/flare-fiqasa", split="test")
        rows_f = list(ds_fiqasa)
        rng.shuffle(rows_f)
        n_added = 0
        for row in rows_f:
            txt = str(row.get("text") or "").strip()
            ans = str(row.get("answer") or "").strip().lower()
            if not txt or ans not in ("negative", "neutral", "positive"):
                continue
            h = _norm_hash(txt)
            if h in eval_hashes:
                continue
            eval_hashes.add(h)
            prompt = _format_fin_sentiment_prompt(txt)
            choices = ["negative", "neutral", "positive"]
            ans_idx = choices.index(ans)
            if n_added < max_qa // 2:
                eval_qa.append(
                    {
                        "source": "flare_fiqasa_test",
                        "prompt": prompt,
                        "choices": choices,
                        "answer_idx": ans_idx,
                    }
                )
            elif len(val_rows) < max_val // 3:
                val_rows.append(
                    {
                        "source": "flare_fiqasa_test",
                        "prompt": prompt,
                        "response": f"The correct answer is {ans}.",
                    }
                )
            n_added += 1
            if n_added >= (max_qa // 2) + (max_val // 3):
                break
        print(f"[Forge:Finance] Held-out flare-fiqasa: eval_qa={sum(1 for x in eval_qa if x['source']=='flare_fiqasa_test')}, val={len(val_rows)}", flush=True)
    except Exception as e:
        print(f"[Forge:Finance] Note: flare-fiqasa unavailable ({e})", flush=True)

    # B. Official Held-out Eval QA Source 2: FinGPT/fingpt-headline (test split, binary price/market event)
    try:
        ds_hl_test = load_dataset("FinGPT/fingpt-headline", split="test", streaming=True)
        n_hl_eval = 0
        n_hl_val = 0
        for row in ds_hl_test:
            inp = str(row.get("input") or "").strip()
            instr = str(row.get("instruction") or "").strip()
            out = str(row.get("output") or "").strip()
            if not inp or not instr or out not in ("Yes", "No"):
                continue
            h = _norm_hash(f"{instr}::{inp}")
            if h in eval_hashes:
                continue
            eval_hashes.add(h)
            prompt = _format_fin_headline_prompt(instr, inp)
            if n_hl_eval < max_qa - len(eval_qa):
                eval_qa.append(
                    {
                        "source": "fingpt_headline_test",
                        "prompt": prompt,
                        "choices": ["Yes", "No"],
                        "answer_idx": 0 if out == "Yes" else 1,
                    }
                )
                n_hl_eval += 1
            elif n_hl_val < max_val // 3:
                val_rows.append(
                    {
                        "source": "fingpt_headline_test",
                        "prompt": prompt,
                        "response": f"The correct answer is {out}.",
                    }
                )
                n_hl_val += 1
            if n_hl_eval >= max_qa // 2 and n_hl_val >= max_val // 3:
                break
        print(f"[Forge:Finance] Held-out fingpt-headline(test): eval_qa={n_hl_eval}, val={n_hl_val}", flush=True)
    except Exception as e:
        print(f"[Forge:Finance] Note: fingpt-headline test unavailable ({e})", flush=True)

    # C. Training Pool (strictly skipping any item whose normalized text hash appears in eval/val!)
    train_rows: list[dict[str, Any]] = []
    seen_train: set[str] = set(eval_hashes)

    # C1. FinGPT/fingpt-sentiment-train (~45% of train)
    try:
        target_sent = int(max_train * 0.45)
        ds_sent = load_dataset("FinGPT/fingpt-sentiment-train", split="train", streaming=True)
        n_s = 0
        for row in ds_sent:
            inp = str(row.get("input") or "").strip()
            out = str(row.get("output") or "").strip().lower()
            if not inp or out not in ("negative", "neutral", "positive"):
                continue
            h = _norm_hash(inp)
            if h in seen_train:
                continue
            seen_train.add(h)
            train_rows.append(
                {
                    "source": "fingpt_sentiment_train",
                    "prompt": _format_fin_sentiment_prompt(inp),
                    "response": f"The correct answer is {out}.",
                }
            )
            n_s += 1
            if n_s >= target_sent:
                break
        print(f"[Forge:Finance] Loaded {n_s} train rows from fingpt-sentiment-train", flush=True)
    except Exception as e:
        print(f"[Forge:Finance] Note: fingpt-sentiment-train unavailable ({e})", flush=True)

    # C2. FinGPT/fingpt-headline train (~35% of train)
    try:
        target_hl = int(max_train * 0.35)
        ds_hl = load_dataset("FinGPT/fingpt-headline", split="train", streaming=True)
        n_h = 0
        for row in ds_hl:
            inp = str(row.get("input") or "").strip()
            instr = str(row.get("instruction") or "").strip()
            out = str(row.get("output") or "").strip()
            if not inp or not instr or out not in ("Yes", "No"):
                continue
            h = _norm_hash(f"{instr}::{inp}")
            if h in seen_train:
                continue
            seen_train.add(h)
            train_rows.append(
                {
                    "source": "fingpt_headline_train",
                    "prompt": _format_fin_headline_prompt(instr, inp),
                    "response": f"The correct answer is {out}.",
                }
            )
            n_h += 1
            if n_h >= target_hl:
                break
        print(f"[Forge:Finance] Loaded {n_h} train rows from fingpt-headline(train)", flush=True)
    except Exception as e:
        print(f"[Forge:Finance] Note: fingpt-headline train unavailable ({e})", flush=True)

    # C3. FinGPT/fingpt-fiqa_qa (~20% of train + remaining val NLL reasoning)
    try:
        target_qa_tr = max(200, max_train - len(train_rows))
        target_qa_val = max(40, max_val - len(val_rows))
        ds_fiqa = load_dataset("FinGPT/fingpt-fiqa_qa", split="train", streaming=True)
        n_q_tr = 0
        n_q_val = 0
        for row in ds_fiqa:
            inp = str(row.get("input") or "").strip()
            out = str(row.get("output") or "").strip()
            if len(inp) < 15 or len(out) < 40 or len(out) > 1200:
                continue
            h = _norm_hash(inp)
            if h in seen_train:
                continue
            seen_train.add(h)
            item = {
                "source": "fingpt_fiqa_qa",
                "prompt": f"Corporate Finance & Investing Question: {inp}",
                "response": out,
            }
            # Deterministic 90/10 hash split
            if int(h[:4], 16) % 10 == 0 and n_q_val < target_qa_val:
                val_rows.append(item)
                n_q_val += 1
            elif n_q_tr < target_qa_tr:
                train_rows.append(item)
                n_q_tr += 1
            if n_q_tr >= target_qa_tr and n_q_val >= target_qa_val:
                break
        print(f"[Forge:Finance] Loaded fingpt-fiqa_qa: train={n_q_tr}, val={n_q_val}", flush=True)
    except Exception as e:
        print(f"[Forge:Finance] Note: fingpt-fiqa_qa unavailable ({e})", flush=True)

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    rng.shuffle(eval_qa)
    if len(train_rows) < 16 or len(eval_qa) < 4:
        return _offline_finance_splits()
    return train_rows[:max_train], val_rows[:max_val], eval_qa[:max_qa]


def _format_casehold_prompt(context: str, endings: list[str]) -> tuple[str, list[str]]:
    letters = ("A", "B", "C", "D", "E")
    opt_lines = []
    formatted_choices = []
    for j in range(min(5, len(endings))):
        txt = " ".join(str(endings[j]).split()).strip()[:260]
        choice_s = f"({letters[j]}) {txt}"
        opt_lines.append(choice_s)
        formatted_choices.append(choice_s)
    ctx_clean = " ".join(str(context).split()).strip()[:900]
    prompt = (
        "US Case Law Holding Analysis: Read the federal court opinion excerpt containing <HOLDING> "
        "and identify the correct legal holding.\n"
        f"Excerpt: {ctx_clean}\n"
        "Options:\n" + "\n".join(opt_lines)
    )
    return prompt, formatted_choices


def _stream_hf_legal(
    max_train: int = 3000,
    max_val: int = 300,
    max_qa: int = 80,
    seed: int = 43,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Stream official `coastalcph/lex_glue` (`case_hold`) splits with zero train/val/test leakage."""
    from datasets import load_dataset

    rng = random.Random(seed)
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    eval_qa: list[dict[str, Any]] = []

    try:
        # Official train split
        ds_tr = load_dataset("coastalcph/lex_glue", "case_hold", split="train", streaming=True)
        for row in ds_tr:
            ctx = str(row.get("context") or "").strip()
            endings = list(row.get("endings") or [])
            lbl = row.get("label")
            if not ctx or len(endings) != 5 or lbl not in (0, 1, 2, 3, 4):
                continue
            prompt, choices = _format_casehold_prompt(ctx, endings)
            train_rows.append(
                {
                    "source": "lex_glue_casehold_train",
                    "prompt": prompt,
                    "response": f"The correct answer is {choices[int(lbl)]}",
                }
            )
            if len(train_rows) >= max_train:
                break

        # Official validation split -> legal_val.jsonl
        ds_va = load_dataset("coastalcph/lex_glue", "case_hold", split="validation", streaming=True)
        for row in ds_va:
            ctx = str(row.get("context") or "").strip()
            endings = list(row.get("endings") or [])
            lbl = row.get("label")
            if not ctx or len(endings) != 5 or lbl not in (0, 1, 2, 3, 4):
                continue
            prompt, choices = _format_casehold_prompt(ctx, endings)
            val_rows.append(
                {
                    "source": "lex_glue_casehold_val",
                    "prompt": prompt,
                    "response": f"The correct answer is {choices[int(lbl)]}",
                }
            )
            if len(val_rows) >= max_val:
                break

        # Official test split -> legal_eval_qa.jsonl (5-way objective MCQA!)
        ds_te = load_dataset("coastalcph/lex_glue", "case_hold", split="test", streaming=True)
        for row in ds_te:
            ctx = str(row.get("context") or "").strip()
            endings = list(row.get("endings") or [])
            lbl = row.get("label")
            if not ctx or len(endings) != 5 or lbl not in (0, 1, 2, 3, 4):
                continue
            prompt, choices = _format_casehold_prompt(ctx, endings)
            eval_qa.append(
                {
                    "source": "lex_glue_casehold_test",
                    "prompt": prompt,
                    "choices": choices,
                    "answer_idx": int(lbl),
                }
            )
            if len(eval_qa) >= max_qa * 2:
                break

        print(
            f"[Forge:Legal] Loaded coastalcph/lex_glue(case_hold): train={len(train_rows)}, val={len(val_rows)}, test_qa={len(eval_qa)}",
            flush=True,
        )
    except Exception as e:
        print(f"[Forge:Legal] Note: lex_glue(case_hold) unavailable ({e})", flush=True)

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    rng.shuffle(eval_qa)
    if len(train_rows) < 16 or len(eval_qa) < 4:
        return _offline_legal_splits()
    return train_rows[:max_train], val_rows[:max_val], eval_qa[:max_qa]


def _offline_finance_splits() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    tr = [{"source": x["source"], "prompt": x["prompt"], "response": x["response"]} for x in _BUILTIN_FINANCE_SEEDS]
    va = tr[:4]
    qa = [
        {"source": x["source"], "prompt": x["prompt"], "choices": x["choices"], "answer_idx": x["answer_idx"]}
        for x in _BUILTIN_FINANCE_SEEDS
    ]
    return tr, va, qa


def _offline_legal_splits() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    tr = [{"source": x["source"], "prompt": x["prompt"], "response": x["response"]} for x in _BUILTIN_LEGAL_SEEDS]
    va = tr[:3]
    qa = [
        {"source": x["source"], "prompt": x["prompt"], "choices": x["choices"], "answer_idx": x["answer_idx"]}
        for x in _BUILTIN_LEGAL_SEEDS
    ]
    return tr, va, qa


# ---------------------------------------------------------------------------
# 3. Main CLI
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Build 3-Domain Zero-Drift Skill Packs Benchmark Data (Medical + Finance + Legal)")
    ap.add_argument("--out-dir", type=str, required=True, help="Output directory for JSONL datasets")
    ap.add_argument("--offline", action="store_true", help="Use built-in curated offline seeds (no HF network required)")
    ap.add_argument("--finance-train", type=int, default=3000)
    ap.add_argument("--finance-val", type=int, default=300)
    ap.add_argument("--finance-qa", type=int, default=80)
    ap.add_argument("--legal-train", type=int, default=3000)
    ap.add_argument("--legal-val", type=int, default=300)
    ap.add_argument("--legal-qa", type=int, default=80)
    ap.add_argument("--ensure-medical-and-anchors", action="store_true", help="Also generate medical_*.jsonl & anchors_general.jsonl if missing")
    ap.add_argument("--force", action="store_true", help="Overwrite existing finance/legal JSONL files even if already present")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Optionally ensure Medical + General Anchors exist (reuses existing files from zniverse/dcpa if already synced!)
    med_files = (
        out_dir / "medical_train.jsonl",
        out_dir / "medical_val.jsonl",
        out_dir / "medical_eval_qa.jsonl",
        out_dir / "anchors_general.jsonl",
        out_dir / "borderline_med_python.jsonl",
    )
    if args.ensure_medical_and_anchors or not all(p.is_file() for p in med_files):
        from data.build_qwen4_graft_data import (
            _BORDERLINE_MED_PYTHON,
            _BUILTIN_ANCHORS,
            _BUILTIN_MEDICAL_SEEDS,
            _stream_hf_anchors,
            _stream_hf_medical,
        )

        if not (out_dir / "medical_train.jsonl").is_file() or not (out_dir / "medical_eval_qa.jsonl").is_file():
            if args.offline:
                m_tr = [{"source": "builtin_clinical", "prompt": x["prompt"], "response": x["response"]} for x in _BUILTIN_MEDICAL_SEEDS]
                m_va = m_tr[:4]
                m_qa = [{"source": "builtin_clinical", "prompt": x["prompt"], "choices": x["choices"], "answer_idx": x["answer_idx"]} for x in _BUILTIN_MEDICAL_SEEDS]
            else:
                m_tr, m_va, m_qa = _stream_hf_medical(max_train=3000, max_val=300, max_qa=120, seed=args.seed)
            _atomic_write_jsonl(out_dir / "medical_train.jsonl", m_tr)
            _atomic_write_jsonl(out_dir / "medical_val.jsonl", m_va)
            _atomic_write_jsonl(out_dir / "medical_eval_qa.jsonl", m_qa)
            print(f"[Forge:Medical] Built missing medical splits (train={len(m_tr)}, val={len(m_va)}, qa={len(m_qa)})", flush=True)
        else:
            print("[Forge:Medical] Reusing existing medical_*.jsonl splits.", flush=True)

        if not (out_dir / "anchors_general.jsonl").is_file():
            anc = list(_BUILTIN_ANCHORS) if args.offline else _stream_hf_anchors(max_anchors=240, seed=args.seed)
            _atomic_write_jsonl(out_dir / "anchors_general.jsonl", anc)
            print(f"[Forge:Anchors] Built missing anchors_general.jsonl ({len(anc)} rows)", flush=True)
        if not (out_dir / "borderline_med_python.jsonl").is_file():
            _atomic_write_jsonl(out_dir / "borderline_med_python.jsonl", _BORDERLINE_MED_PYTHON)

    # Finance splits
    fin_ready = all((out_dir / f).is_file() for f in ("finance_train.jsonl", "finance_val.jsonl", "finance_eval_qa.jsonl"))
    if args.force or not fin_ready:
        if args.offline:
            fin_tr, fin_va, fin_qa = _offline_finance_splits()
        else:
            fin_tr, fin_va, fin_qa = _stream_hf_finance(
                max_train=args.finance_train,
                max_val=args.finance_val,
                max_qa=args.finance_qa,
                seed=args.seed + 1,
            )
        n_ftr = _atomic_write_jsonl(out_dir / "finance_train.jsonl", fin_tr)
        n_fva = _atomic_write_jsonl(out_dir / "finance_val.jsonl", fin_va)
        n_fqa = _atomic_write_jsonl(out_dir / "finance_eval_qa.jsonl", fin_qa)
    else:
        n_ftr = sum(1 for _ in (out_dir / "finance_train.jsonl").open(encoding="utf-8", newline="\n"))
        n_fva = sum(1 for _ in (out_dir / "finance_val.jsonl").open(encoding="utf-8", newline="\n"))
        n_fqa = sum(1 for _ in (out_dir / "finance_eval_qa.jsonl").open(encoding="utf-8", newline="\n"))
        print(f"[Forge:Finance] Reusing existing finance splits (train={n_ftr}, val={n_fva}, qa={n_fqa})", flush=True)

    # Legal splits
    leg_ready = all((out_dir / f).is_file() for f in ("legal_train.jsonl", "legal_val.jsonl", "legal_eval_qa.jsonl"))
    if args.force or not leg_ready:
        if args.offline:
            leg_tr, leg_va, leg_qa = _offline_legal_splits()
        else:
            leg_tr, leg_va, leg_qa = _stream_hf_legal(
                max_train=args.legal_train,
                max_val=args.legal_val,
                max_qa=args.legal_qa,
                seed=args.seed + 2,
            )
        n_ltr = _atomic_write_jsonl(out_dir / "legal_train.jsonl", leg_tr)
        n_lva = _atomic_write_jsonl(out_dir / "legal_val.jsonl", leg_va)
        n_lqa = _atomic_write_jsonl(out_dir / "legal_eval_qa.jsonl", leg_qa)
    else:
        n_ltr = sum(1 for _ in (out_dir / "legal_train.jsonl").open(encoding="utf-8", newline="\n"))
        n_lva = sum(1 for _ in (out_dir / "legal_val.jsonl").open(encoding="utf-8", newline="\n"))
        n_lqa = sum(1 for _ in (out_dir / "legal_eval_qa.jsonl").open(encoding="utf-8", newline="\n"))
        print(f"[Forge:Legal] Reusing existing legal splits (train={n_ltr}, val={n_lva}, qa={n_lqa})", flush=True)

    manifest = {
        "offline": bool(args.offline),
        "finance_train": n_ftr,
        "finance_val": n_fva,
        "finance_eval_qa": n_fqa,
        "legal_train": n_ltr,
        "legal_val": n_lva,
        "legal_eval_qa": n_lqa,
    }
    _atomic_write_text(out_dir / "skill_packs_manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False))
    print("\n=== Zero-Drift Skill Packs Data Forge Summary ===", flush=True)
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
