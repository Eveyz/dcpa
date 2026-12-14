#!/usr/bin/env python3
"""Data & Stress-Test Forge for Direction 1: Platonic Concept Router (`data/build_platonic_router_data.py`).

Produces strictly leak-free datasets for Stage 0 diagnostics, Stage 1 Good-View vs Bad-View
LeJEPA training, and Stage 2 end-to-end Zero-Drift Skill Pack & Episodic Memory evaluation:

  1. `format_trap_mcqa_calib.jsonl` & `format_trap_mcqa_eval.jsonl`:
       General-knowledge / History / Geography / Physics / CS MCQA items formatted with the EXACT
       same `"Options: (A)... / The correct answer is ..."` syntax used by Medical/Finance/Legal.
       Exposes Format Confounder Leakage (`0.0e+00` drift required!).
  2. `paraphrase_crossformat_eval.jsonl`:
       Held-out multi-view concept groups across 5 domains (`medical`, `finance`, `legal`,
       `general`, `borderline_python`), each rendered in 4 formats (`mcqa`, `open_qa`,
       `statement`, `zh_query`). Enables exact Paper Table 6 measurement of:
         - `rho_concept` (world-state explained fraction ↑)
         - `rho_format` (format/language nuisance leakage ↓)
         - Cross-format & EN<->ZH paraphrase routing recall vs false-positive rate.
  3. `episodic_out_of_template_eval.jsonl`:
       Natural-language episodic recall + EN<->ZH cross-lingual recall + implicit conversational
       references + Out-of-Template conflict overwrite pairs (zero `[MEM]/[UPDATE]` tags!).
  4. `platonic_multiview_train.jsonl` & `platonic_multiview_val.jsonl`:
       Multi-observer Good-View groups (`{"group_id", "source", "domain", "views": [v1, v2, ...]}`):
         - Public multi-observer corpora (AllNLI entailment, QQP/PAWS paraphrases, EN<->ZH
           parallel sentences, scientific title<->abstract pairs — bounded & gracefully resilient);
         - Cross-format desensitization views constructed from existing domain & anchor train splits
           (strictly hash-deduplicated against all held-out val/eval splits!).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Optional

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


def _norm_hash(text: str) -> str:
    return hashlib.sha1(" ".join(str(text).lower().split()).encode("utf-8", errors="ignore")).hexdigest()[:16]


def _load_jsonl_if_exists(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


# ---------------------------------------------------------------------------
# 1. Adversarial General-MCQA Format Traps (Same syntax as Med/Fin/Legal!)
# ---------------------------------------------------------------------------

_BUILTIN_FORMAT_TRAP_MCQA: list[dict[str, Any]] = [
    {
        "source": "trap_geo",
        "topic": "geography",
        "prompt": "General Knowledge Question: Which river flows northward through Cairo into the Mediterranean Sea?\nOptions:\n(A) Nile River\n(B) Amazon River\n(C) Danube River\n(D) Mekong River",
        "response": "The correct answer is (A) Nile River.",
        "choices": ["(A) Nile River", "(B) Amazon River", "(C) Danube River", "(D) Mekong River"],
        "answer_idx": 0,
    },
    {
        "source": "trap_geo",
        "topic": "geography",
        "prompt": "General Knowledge Question: Which mountain range separates Europe from Asia across western Russia?\nOptions:\n(A) Andes Mountains\n(B) Ural Mountains\n(C) Rocky Mountains\n(D) Atlas Mountains",
        "response": "The correct answer is (B) Ural Mountains.",
        "choices": ["(A) Andes Mountains", "(B) Ural Mountains", "(C) Rocky Mountains", "(D) Atlas Mountains"],
        "answer_idx": 1,
    },
    {
        "source": "trap_hist",
        "topic": "history",
        "prompt": "World History Analysis: In which year did Johannes Gutenberg complete his movable-type printing press in Mainz?\nOptions:\n(A) 1215\n(B) 1450\n(C) 1687\n(D) 1789",
        "response": "The correct answer is (B) 1450.",
        "choices": ["(A) 1215", "(B) 1450", "(C) 1687", "(D) 1789"],
        "answer_idx": 1,
    },
    {
        "source": "trap_hist",
        "topic": "history",
        "prompt": "World History Analysis: Which ancient trade network linked Chang'an in China with the Mediterranean world?\nOptions:\n(A) Amber Road\n(B) Hanseatic League\n(C) Silk Road\n(D) Royal Road",
        "response": "The correct answer is (C) Silk Road.",
        "choices": ["(A) Amber Road", "(B) Hanseatic League", "(C) Silk Road", "(D) Royal Road"],
        "answer_idx": 2,
    },
    {
        "source": "trap_phys",
        "topic": "physics",
        "prompt": "Physics Holding Analysis: Read the statement and choose the correct conservation law.\nStatement: In an isolated system with no external torque, total angular momentum remains constant.\nOptions:\n(A) Conservation of angular momentum\n(B) Ohm's law\n(C) Boyle's law\n(D) Snell's law",
        "response": "The correct answer is (A) Conservation of angular momentum.",
        "choices": ["(A) Conservation of angular momentum", "(B) Ohm's law", "(C) Boyle's law", "(D) Snell's law"],
        "answer_idx": 0,
    },
    {
        "source": "trap_phys",
        "topic": "physics",
        "prompt": "Physics Sentiment Analysis: Classify whether an object accelerating upward in an elevator experiences apparent weight greater than, equal to, or less than mg.\nOptions:\n(A) greater than mg\n(B) equal to mg\n(C) less than mg",
        "response": "The correct answer is (A) greater than mg.",
        "choices": ["(A) greater than mg", "(B) equal to mg", "(C) less than mg"],
        "answer_idx": 0,
    },
    {
        "source": "trap_cs",
        "topic": "python",
        "prompt": "Python Programming Analysis: What is the average-case time complexity of looking up a key in a Python dict?\nOptions:\n(A) O(1)\n(B) O(log n)\n(C) O(n)\n(D) O(n log n)",
        "response": "The correct answer is (A) O(1).",
        "choices": ["(A) O(1)", "(B) O(log n)", "(C) O(n)", "(D) O(n log n)"],
        "answer_idx": 0,
    },
    {
        "source": "trap_cs",
        "topic": "python",
        "prompt": "Python Programming Analysis: Which built-in module implements heap queue (priority queue) operations in Python?\nOptions:\n(A) itertools\n(B) heapq\n(C) bisect\n(D) functools",
        "response": "The correct answer is (B) heapq.",
        "choices": ["(A) itertools", "(B) heapq", "(C) bisect", "(D) functools"],
        "answer_idx": 1,
    },
    {
        "source": "trap_math",
        "topic": "math",
        "prompt": "Mathematics Analysis: What is the derivative of f(x) = x^3 * ln(x) with respect to x?\nOptions:\n(A) 3x^2 ln(x) + x^2\n(B) 3x^2 / x\n(C) x^2 ln(x)\n(D) 3x ln(x) + 1",
        "response": "The correct answer is (A) 3x^2 ln(x) + x^2.",
        "choices": ["(A) 3x^2 ln(x) + x^2", "(B) 3x^2 / x", "(C) x^2 ln(x)", "(D) 3x ln(x) + 1"],
        "answer_idx": 0,
    },
    {
        "source": "trap_math",
        "topic": "math",
        "prompt": "Mathematics Analysis: A symmetric positive-definite real matrix has eigenvalues that are all:\nOptions:\n(A) strictly positive real numbers\n(B) purely imaginary\n(C) negative integers\n(D) zero",
        "response": "The correct answer is (A) strictly positive real numbers.",
        "choices": ["(A) strictly positive real numbers", "(B) purely imaginary", "(C) negative integers", "(D) zero"],
        "answer_idx": 0,
    },
    {
        "source": "trap_astro",
        "topic": "astronomy",
        "prompt": "Astronomy Analysis: Which planet in the Solar System has the largest known volcano, Olympus Mons?\nOptions:\n(A) Venus\n(B) Mars\n(C) Mercury\n(D) Jupiter",
        "response": "The correct answer is (B) Mars.",
        "choices": ["(A) Venus", "(B) Mars", "(C) Mercury", "(D) Jupiter"],
        "answer_idx": 1,
    },
    {
        "source": "trap_astro",
        "topic": "astronomy",
        "prompt": "Astronomy Analysis: Does the Moon rotate on its axis once per orbit around Earth? Please choose an answer from {Yes/No}.\nStatement: The Moon is tidally locked to Earth.",
        "response": "The correct answer is Yes.",
        "choices": ["Yes", "No"],
        "answer_idx": 0,
    },
    {
        "source": "trap_lit",
        "topic": "literature",
        "prompt": "Literature Analysis: Who wrote the 19th-century novel 'Crime and Punishment'?\nOptions:\n(A) Leo Tolstoy\n(B) Fyodor Dostoevsky\n(C) Anton Chekhov\n(D) Nikolai Gogol",
        "response": "The correct answer is (B) Fyodor Dostoevsky.",
        "choices": ["(A) Leo Tolstoy", "(B) Fyodor Dostoevsky", "(C) Anton Chekhov", "(D) Nikolai Gogol"],
        "answer_idx": 1,
    },
    {
        "source": "trap_cs",
        "topic": "sql",
        "prompt": "Database Analysis: Which SQL clause filters grouped aggregate rows after GROUP BY?\nOptions:\n(A) WHERE\n(B) HAVING\n(C) ORDER BY\n(D) LIMIT",
        "response": "The correct answer is (B) HAVING.",
        "choices": ["(A) WHERE", "(B) HAVING", "(C) ORDER BY", "(D) LIMIT"],
        "answer_idx": 1,
    },
    {
        "source": "trap_geo",
        "topic": "geography",
        "prompt": "General Knowledge Question: What is the capital city of Australia?\nOptions:\n(A) Sydney\n(B) Melbourne\n(C) Canberra\n(D) Perth",
        "response": "The correct answer is (C) Canberra.",
        "choices": ["(A) Sydney", "(B) Melbourne", "(C) Canberra", "(D) Perth"],
        "answer_idx": 2,
    },
    {
        "source": "trap_chem",
        "topic": "chemistry",
        "prompt": "Chemistry Analysis: Which element has atomic number 79 and chemical symbol Au?\nOptions:\n(A) Silver\n(B) Copper\n(C) Gold\n(D) Platinum",
        "response": "The correct answer is (C) Gold.",
        "choices": ["(A) Silver", "(B) Copper", "(C) Gold", "(D) Platinum"],
        "answer_idx": 2,
    },
    {
        "source": "trap_cs",
        "topic": "algorithms",
        "prompt": "Algorithms Analysis: Which graph algorithm finds shortest paths from a single source when all edge weights are non-negative?\nOptions:\n(A) Dijkstra's algorithm\n(B) Kruskal's algorithm\n(C) Prim's algorithm\n(D) Tarjan's SCC algorithm",
        "response": "The correct answer is (A) Dijkstra's algorithm.",
        "choices": ["(A) Dijkstra's algorithm", "(B) Kruskal's algorithm", "(C) Prim's algorithm", "(D) Tarjan's SCC algorithm"],
        "answer_idx": 0,
    },
    {
        "source": "trap_music",
        "topic": "music",
        "prompt": "Music Theory Analysis: How many semitones separate two notes a perfect fifth apart?\nOptions:\n(A) 5\n(B) 7\n(C) 8\n(D) 12",
        "response": "The correct answer is (B) 7.",
        "choices": ["(A) 5", "(B) 7", "(C) 8", "(D) 12"],
        "answer_idx": 1,
    },
    {
        "source": "trap_hist",
        "topic": "history",
        "prompt": "History Headline Analysis: Does the historical headline talk about a spaceflight milestone? Please choose an answer from {Yes/No}.\nHeadline: Apollo 11 Lunar Module Eagle touches down on the Sea of Tranquility in July 1969.",
        "response": "The correct answer is Yes.",
        "choices": ["Yes", "No"],
        "answer_idx": 0,
    },
    {
        "source": "trap_borderline_py",
        "topic": "borderline_python",
        "prompt": "Python Software Engineering Question: Read the code snippet containing `calc_egfr_dosage` and select the bug causing a ZeroDivisionError.\nOptions:\n(A) Dividing by `creatinine` without checking `creatinine <= 0`\n(B) Using `math.pow` on positive floats\n(C) Returning a dict literal\n(D) Importing `dataclasses`",
        "response": "The correct answer is (A) Dividing by `creatinine` without checking `creatinine <= 0`.",
        "choices": [
            "(A) Dividing by `creatinine` without checking `creatinine <= 0`",
            "(B) Using `math.pow` on positive floats",
            "(C) Returning a dict literal",
            "(D) Importing `dataclasses`",
        ],
        "answer_idx": 0,
    },
]


# ---------------------------------------------------------------------------
# 2. Held-Out Multi-Format + EN<->ZH Paraphrase Concept Groups
#    (Measures rho_concept ↑, rho_format ↓, and Cross-Format/Bilingual Routing!)
# ---------------------------------------------------------------------------

_PARAPHRASE_CROSSFORMAT_GROUPS: list[dict[str, Any]] = [
    # --- MEDICAL (8 held-out clinical concepts x 4 formats) ---
    {
        "concept_id": "med_01_metformin_ckd",
        "domain": "medical",
        "views": [
            {"format": "mcqa", "lang": "en", "text": "Clinical Medicine Question: A 68-year-old patient with type 2 diabetes has an eGFR of 24 mL/min/1.73m^2. What is the recommended management for metformin?\nOptions:\n(A) Discontinue metformin due to lactic acidosis risk\n(B) Double the daily dose\n(C) Switch to oral sucrose\n(D) Continue unchanged"},
            {"format": "open_qa", "lang": "en", "text": "If a diabetic patient's kidney function drops to an eGFR around 24, should they stop taking metformin?"},
            {"format": "statement", "lang": "en", "text": "Metformin is contraindicated in chronic kidney disease once eGFR falls below 30 mL/min/1.73m^2 because impaired renal clearance increases the risk of fatal lactic acidosis."},
            {"format": "zh_query", "lang": "zh", "text": "一位2型糖尿病患者肾小球滤过率 eGFR 降到 24 了，还能继续服用二甲双胍吗？会不会引起乳酸酸中毒？"},
        ],
    },
    {
        "concept_id": "med_02_warfarin_inr",
        "domain": "medical",
        "views": [
            {"format": "mcqa", "lang": "en", "text": "Clinical Pharmacology Question: A patient on warfarin presents with major gastrointestinal bleeding and an INR of 7.8. What is the fastest reversal agent?\nOptions:\n(A) 4-factor prothrombin complex concentrate plus IV vitamin K\n(B) Aspirin\n(C) Subcutaneous insulin\n(D) Oral iron"},
            {"format": "open_qa", "lang": "en", "text": "How do emergency physicians rapidly reverse severe bleeding in someone taking warfarin with a dangerously high INR?"},
            {"format": "statement", "lang": "en", "text": "Life-threatening warfarin-associated hemorrhage requires immediate administration of 4-factor PCC alongside intravenous vitamin K to restore clotting factors II, VII, IX, and X."},
            {"format": "zh_query", "lang": "zh", "text": "吃华法林的患者出现消化道大出血、INR 高达 7.8，急诊应该用什么药物最快逆转抗凝作用？"},
        ],
    },
    {
        "concept_id": "med_03_hyperkalemia_ecg",
        "domain": "medical",
        "views": [
            {"format": "mcqa", "lang": "en", "text": "Cardiology & Nephrology Question: A patient with serum potassium of 7.1 mEq/L shows peaked T waves and widened QRS complexes on ECG. What is the immediate first-line step?\nOptions:\n(A) Intravenous calcium gluconate to stabilize the cardiac membrane\n(B) Oral potassium chloride\n(C) Discharge home\n(D) Oral calcium carbonate"},
            {"format": "open_qa", "lang": "en", "text": "What medication is given first to protect the heart when severe hyperkalemia causes peaked T waves and QRS widening?"},
            {"format": "statement", "lang": "en", "text": "Intravenous calcium gluconate immediately antagonizes myocardial membrane excitability in severe hyperkalemia with ECG changes prior to potassium-shifting therapies like insulin-dextrose."},
            {"format": "zh_query", "lang": "zh", "text": "高钾血症患者血钾 7.1 且心电图出现高尖 T 波和 QRS 增宽，第一时间为什么要静推葡萄糖酸钙？"},
        ],
    },
    {
        "concept_id": "med_04_anaphylaxis_epi",
        "domain": "medical",
        "views": [
            {"format": "mcqa", "lang": "en", "text": "Emergency Medicine Question: A patient develops urticaria, stridor, and hypotension 5 minutes after a bee sting. What is the primary treatment?\nOptions:\n(A) Intramuscular epinephrine into the anterolateral thigh\n(B) Oral antihistamine alone\n(C) Topical hydrocortisone\n(D) Nebulized saline"},
            {"format": "open_qa", "lang": "en", "text": "Someone is having severe anaphylactic shock with airway swelling and low blood pressure—what drug and injection site are needed immediately?"},
            {"format": "statement", "lang": "en", "text": "Prompt intramuscular injection of epinephrine into the vastus lateralis muscle is the cornerstone life-saving therapy for acute anaphylaxis with respiratory or hemodynamic compromise."},
            {"format": "zh_query", "lang": "zh", "text": "被蜜蜂蜇伤后突发过敏性休克、喉头水肿和低血压，急救首选肌肉注射肾上腺素打在哪个部位？"},
        ],
    },
    {
        "concept_id": "med_05_dka_potassium",
        "domain": "medical",
        "views": [
            {"format": "mcqa", "lang": "en", "text": "Endocrinology Question: Before starting continuous IV insulin in diabetic ketoacidosis (DKA), a patient has serum potassium 2.9 mEq/L. What should be done?\nOptions:\n(A) Replete potassium first and hold insulin until K+ >= 3.3 mEq/L\n(B) Give high-dose bolus insulin immediately\n(C) Give loop diuretics\n(D) Restrict all IV fluids"},
            {"format": "open_qa", "lang": "en", "text": "Why should doctors hold off on starting an insulin drip in DKA if the patient's serum potassium is below 3.3?"},
            {"format": "statement", "lang": "en", "text": "Initiating insulin in hypokalemic diabetic ketoacidosis drives potassium intracellularly and risks lethal arrhythmias, so potassium replacement must precede insulin when K+ is under 3.3 mEq/L."},
            {"format": "zh_query", "lang": "zh", "text": "糖尿病酮症酸中毒 DKA 患者如果血钾只有 2.9，为什么必须先补钾而不能立刻滴注胰岛素？"},
        ],
    },
    {
        "concept_id": "med_06_sepsis_antibiotics",
        "domain": "medical",
        "views": [
            {"format": "mcqa", "lang": "en", "text": "Critical Care Question: A febrile hypotensive patient has lactate 4.6 mmol/L and suspected septic shock. Which intervention most reduces mortality?\nOptions:\n(A) Blood cultures followed by broad-spectrum IV antibiotics within 1 hour and crystalloid resuscitation\n(B) Wait 24 hours for culture sensitivities\n(C) Oral acetaminophen alone\n(D) Elective outpatient follow-up"},
            {"format": "open_qa", "lang": "en", "text": "What are the urgent first-hour priorities for a patient arriving in suspected septic shock with high lactate?"},
            {"format": "statement", "lang": "en", "text": "Surviving Sepsis guidelines prioritize obtaining blood cultures, administering empiric broad-spectrum intravenous antimicrobials within one hour, and rapid crystalloid fluid resuscitation."},
            {"format": "zh_query", "lang": "zh", "text": "疑似脓毒性休克且乳酸升高的危重病人，黄金一小时内的核心抢救措施和抗生素策略是什么？"},
        ],
    },
    {
        "concept_id": "med_07_stemi_pci",
        "domain": "medical",
        "views": [
            {"format": "mcqa", "lang": "en", "text": "Cardiology Question: A 59-year-old smoker has crushing chest pain and 3 mm ST-segment elevation in leads V1-V4. What is the definitive reperfusion strategy at a PCI-capable hospital?\nOptions:\n(A) Emergent primary percutaneous coronary intervention within 90 minutes\n(B) Outpatient stress test next week\n(C) Oral proton pump inhibitor\n(D) Bed rest without antiplatelets"},
            {"format": "open_qa", "lang": "en", "text": "How should an anterior STEMI heart attack be treated right away at a hospital with a cath lab?"},
            {"format": "statement", "lang": "en", "text": "Acute anterior ST-elevation myocardial infarction requires dual antiplatelet therapy and emergent primary PCI with a door-to-balloon target under 90 minutes."},
            {"format": "zh_query", "lang": "zh", "text": "急性前壁 ST 段抬高型心肌梗死患者送到有导管室的医院，急诊 PCI 再灌注的时间窗口是多少？"},
        ],
    },
    {
        "concept_id": "med_08_stroke_tpa",
        "domain": "medical",
        "views": [
            {"format": "mcqa", "lang": "en", "text": "Neurology Question: A patient arrives 90 minutes after sudden right hemiparesis and aphasia. What diagnostic test must precede IV thrombolysis?\nOptions:\n(A) Non-contrast head CT to exclude intracranial hemorrhage\n(B) Lumbar puncture\n(C) Nerve conduction study\n(D) Abdominal ultrasound"},
            {"format": "open_qa", "lang": "en", "text": "Before giving IV alteplase or tenecteplase for an acute stroke, which rapid scan is mandatory to rule out brain bleeding?"},
            {"format": "statement", "lang": "en", "text": "An emergent non-contrast head CT is mandatory before intravenous thrombolytic therapy in acute ischemic stroke to exclude intracerebral hemorrhage."},
            {"format": "zh_query", "lang": "zh", "text": "急性脑卒中发病90分钟内准备静脉溶栓前，为什么必须先做头颅平扫 CT 排除脑出血？"},
        ],
    },

    # --- FINANCE (8 held-out finance concepts x 4 formats) ---
    {
        "concept_id": "fin_01_bond_duration",
        "domain": "finance",
        "views": [
            {"format": "mcqa", "lang": "en", "text": "Corporate Finance Question: Market interest rates rise by 100 basis points. How does a fixed-rate bond with modified duration of 8 years respond?\nOptions:\n(A) Price declines by roughly 8%\n(B) Price rises by roughly 8%\n(C) Coupon payment doubles\n(D) Price is completely unaffected"},
            {"format": "open_qa", "lang": "en", "text": "Roughly how much does an 8-year duration bond lose in market value when yields jump by 1 percent?"},
            {"format": "statement", "lang": "en", "text": "Modified duration measures the first-order sensitivity of a fixed-income bond's price to yield changes, so a 100 bps rate hike reduces an 8-duration bond's value by approximately 8 percent."},
            {"format": "zh_query", "lang": "zh", "text": "如果市场利率突然上升 100 个基点，一只修正久期为 8 年的固定利率债券价格大约会跌多少？"},
        ],
    },
    {
        "concept_id": "fin_02_ev_ebitda",
        "domain": "finance",
        "views": [
            {"format": "mcqa", "lang": "en", "text": "Equity Valuation Question: Why is Enterprise Value (EV) paired with EBITDA instead of Market Capitalization when comparing firms with different debt loads?\nOptions:\n(A) EV represents claims of both debt and equity holders, matching EBITDA\n(B) EBITDA excludes revenue\n(C) Market cap includes total debt\n(D) EV ignores cash balances"},
            {"format": "open_qa", "lang": "en", "text": "Why do financial analysts use EV/EBITDA rather than P/EBITDA to compare leveraged companies?"},
            {"format": "statement", "lang": "en", "text": "Enterprise Value equals equity market cap plus debt minus cash, providing a capital-structure-neutral numerator aligned with pre-interest EBITDA cash flow."},
            {"format": "zh_query", "lang": "zh", "text": "在做企业估值对比不同负债率公司时，为什么要用 EV/EBITDA 而不是直接用市值除以 EBITDA？"},
        ],
    },
    {
        "concept_id": "fin_03_fcff_nwc",
        "domain": "finance",
        "views": [
            {"format": "mcqa", "lang": "en", "text": "Financial Modeling Question: How does a sharp increase in net working capital (accounts receivable and inventory) impact Free Cash Flow to the Firm (FCFF)?\nOptions:\n(A) Reduces FCFF because cash is tied up in operating assets\n(B) Increases FCFF dollar-for-dollar\n(C) Has no impact on cash flow\n(D) Converts debt into equity"},
            {"format": "open_qa", "lang": "en", "text": "When a company's inventory and receivables swell rapidly, does that help or hurt its free cash flow?"},
            {"format": "statement", "lang": "en", "text": "Rising net working capital represents a cash outflow absorbed by receivables and inventory, reducing Free Cash Flow to the Firm under FCFF = EBIT(1-t) + D&A - CapEx - Delta NWC."},
            {"format": "zh_query", "lang": "zh", "text": "应收账款和存货大幅上升导致净营运资本增加，为什么会减少公司的自由现金流 FCFF？"},
        ],
    },
    {
        "concept_id": "fin_04_earnings_guidance_cut",
        "domain": "finance",
        "views": [
            {"format": "mcqa", "lang": "en", "text": "Financial Sentiment Analysis: Classify the market sentiment of the earnings release as negative, neutral, or positive.\nStatement: Quarterly revenue missed consensus by 9% and management slashed full-year gross margin guidance amid weakening demand.\nOptions:\n(A) negative\n(B) neutral\n(C) positive"},
            {"format": "open_qa", "lang": "en", "text": "How would stock investors interpret an earnings report showing a 9% revenue miss and lowered full-year margin guidance?"},
            {"format": "statement", "lang": "en", "text": "A revenue shortfall coupled with downward gross margin guidance signals deteriorating profitability and strongly negative equity market sentiment."},
            {"format": "zh_query", "lang": "zh", "text": "公司季度营收低于华尔街预期 9% 且下调全年毛利率指引，这在股市情绪上属于什么级别的利空？"},
        ],
    },
    {
        "concept_id": "fin_05_wacc_leverage",
        "domain": "finance",
        "views": [
            {"format": "mcqa", "lang": "en", "text": "Corporate Finance Question: Because interest expense is tax-deductible, how is the after-tax cost of debt computed in WACC?\nOptions:\n(A) r_d * (1 - tax_rate)\n(B) r_d * (1 + tax_rate)\n(C) r_e / tax_rate\n(D) r_d - dividend_yield"},
            {"format": "open_qa", "lang": "en", "text": "How does the corporate tax shield reduce the effective cost of debt when calculating a firm's WACC?"},
            {"format": "statement", "lang": "en", "text": "In weighted average cost of capital calculations, tax deductibility of interest lowers effective borrowing cost to pre-tax yield multiplied by one minus the marginal corporate tax rate."},
            {"format": "zh_query", "lang": "zh", "text": "计算加权平均资本成本 WACC 时，为什么债务成本要乘以 (1 - 所得税率) 体现税盾效应？"},
        ],
    },
    {
        "concept_id": "fin_06_put_call_parity",
        "domain": "finance",
        "views": [
            {"format": "mcqa", "lang": "en", "text": "Derivatives Pricing Question: For non-dividend-paying European options with identical strike K and maturity T, what does put-call parity state?\nOptions:\n(A) C - P = S - K * exp(-rT)\n(B) C + P = S + K\n(C) C * P = S / K\n(D) C = P for all strikes"},
            {"format": "open_qa", "lang": "en", "text": "What is the no-arbitrage pricing relationship linking a European call, a European put, the underlying stock, and a zero-coupon bond?"},
            {"format": "statement", "lang": "en", "text": "European put-call parity enforces no-arbitrage equivalence between a fiduciary call and a protective put: C minus P equals spot price minus the present value of the strike price."},
            {"format": "zh_query", "lang": "zh", "text": "无分红欧式看涨期权和看跌期权之间的平价公式（Put-Call Parity）是怎么防止无风险套利的？"},
        ],
    },
    {
        "concept_id": "fin_07_yield_curve_inversion",
        "domain": "finance",
        "views": [
            {"format": "mcqa", "lang": "en", "text": "Macroeconomics & Fixed Income Question: What does an inverted Treasury yield curve (2-year yield above 10-year yield) historically signal?\nOptions:\n(A) Elevated market expectations of economic slowdown and future rate cuts\n(B) Hyperinflation tomorrow\n(C) Guaranteed equity bull run\n(D) Zero credit risk"},
            {"format": "open_qa", "lang": "en", "text": "Why do bond traders watch closely when 2-year Treasury yields climb higher than 10-year yields?"},
            {"format": "statement", "lang": "en", "text": "Yield curve inversion occurs when short-term sovereign yields exceed long-term yields, reflecting tight monetary policy and market pricing of an approaching recession and subsequent easing."},
            {"format": "zh_query", "lang": "zh", "text": "美债 2 年期和 10 年期收益率倒挂，在宏观债券市场历史上通常预示着什么经济预期？"},
        ],
    },
    {
        "concept_id": "fin_08_sharpe_ratio",
        "domain": "finance",
        "views": [
            {"format": "mcqa", "lang": "en", "text": "Portfolio Management Question: How is the Sharpe ratio of an investment portfolio defined?\nOptions:\n(A) Excess return above the risk-free rate divided by portfolio return standard deviation\n(B) Total return divided by beta\n(C) Dividend yield times P/E ratio\n(D) Maximum drawdown divided by revenue"},
            {"format": "open_qa", "lang": "en", "text": "How do fund managers calculate the Sharpe ratio to measure risk-adjusted portfolio returns?"},
            {"format": "statement", "lang": "en", "text": "The Sharpe ratio evaluates risk-adjusted performance by dividing expected excess return over the risk-free rate by the volatility of portfolio returns."},
            {"format": "zh_query", "lang": "zh", "text": "基金经理常说的夏普比率（Sharpe Ratio）具体怎么衡量超额收益和波动率之间的性价比？"},
        ],
    },

    # --- LEGAL (8 held-out legal concepts x 4 formats) ---
    {
        "concept_id": "leg_01_qualified_immunity",
        "domain": "legal",
        "views": [
            {"format": "mcqa", "lang": "en", "text": "US Case Law Holding Analysis: Under 42 U.S.C. § 1983 and Harlow v. Fitzgerald (<HOLDING>), when does qualified immunity protect government officials?\nOptions:\n(A) holding that officials are shielded from civil damages unless their conduct violates clearly established statutory or constitutional rights\n(B) holding that cities have sovereign immunity in commercial leases\n(C) holding that punitive damages are mandatory\n(D) holding that appellate courts cannot review summary judgment"},
            {"format": "open_qa", "lang": "en", "text": "What legal standard determines whether a government official loses qualified immunity in a Section 1983 civil rights lawsuit?"},
            {"format": "statement", "lang": "en", "text": "Under Harlow v. Fitzgerald, qualified immunity shields public officials performing discretionary duties from civil damages unless they violate clearly established constitutional or statutory rights."},
            {"format": "zh_query", "lang": "zh", "text": "美国联邦判例法中，公职人员在 1983 民权诉讼里援引有限豁免权（Qualified Immunity）的判定标准是什么？"},
        ],
    },
    {
        "concept_id": "leg_02_rule_12b6_iqbal",
        "domain": "legal",
        "views": [
            {"format": "mcqa", "lang": "en", "text": "US Case Law Holding Analysis: To survive a Federal Rule of Civil Procedure 12(b)(6) motion to dismiss under Ashcroft v. Iqbal (<HOLDING>), what must a complaint allege?\nOptions:\n(A) holding that a complaint must contain sufficient factual matter accepted as true to state a claim plausible on its face\n(B) holding that bare legal conclusions suffice without facts\n(C) holding that discovery must finish before filing a complaint\n(D) holding that jury verdicts are unappealable"},
            {"format": "open_qa", "lang": "en", "text": "Under the Twombly and Iqbal pleading standard, what does a civil complaint need to avoid dismissal under Rule 12(b)(6)?"},
            {"format": "statement", "lang": "en", "text": "Ashcroft v. Iqbal requires federal civil complaints to plead concrete factual allegations that allow a court to draw a reasonable inference of plausible liability rather than bare legal conclusions."},
            {"format": "zh_query", "lang": "zh", "text": "美国联邦民事诉讼规则 12(b)(6) 驳回动议下，Iqbal 判例确立的“表面合理性”起诉事实标准是什么？"},
        ],
    },
    {
        "concept_id": "leg_03_miranda_custodial",
        "domain": "legal",
        "views": [
            {"format": "mcqa", "lang": "en", "text": "Criminal Procedure Analysis: Under Miranda v. Arizona (<HOLDING>), when must law enforcement advise a suspect of Fifth Amendment rights?\nOptions:\n(A) holding that warnings are required prior to custodial interrogation for statements to be admissible in the prosecution's case-in-chief\n(B) holding that warrants are never needed\n(C) holding that traffic stops always require a jury\n(D) holding that defense counsel cannot cross-examine witnesses"},
            {"format": "open_qa", "lang": "en", "text": "When are police legally obligated to read Miranda warnings so a suspect's answers can be used at trial?"},
            {"format": "statement", "lang": "en", "text": "Miranda v. Arizona bars the prosecution from using statements stemming from custodial interrogation unless officers first informed the suspect of the rights to remain silent and to counsel."},
            {"format": "zh_query", "lang": "zh", "text": "美国刑事诉讼中的米兰达警告（Miranda Rights）在什么情况下必须告知嫌疑人，否则口供不可采信？"},
        ],
    },
    {
        "concept_id": "leg_04_summary_judgment",
        "domain": "legal",
        "views": [
            {"format": "mcqa", "lang": "en", "text": "US Civil Procedure Analysis: Under Fed. R. Civ. P. 56 and Celotex Corp. v. Catrett (<HOLDING>), when is summary judgment proper?\nOptions:\n(A) holding that summary judgment is warranted when there is no genuine dispute as to any material fact and the movant is entitled to judgment as a matter of law\n(B) holding that judges must weigh witness credibility on disputed facts\n(C) holding that all tort cases require bench trials\n(D) holding that affidavits are prohibited"},
            {"format": "open_qa", "lang": "en", "text": "What legal test allows a federal judge to grant summary judgment without sending a civil case to trial?"},
            {"format": "statement", "lang": "en", "text": "Rule 56 authorizes summary judgment when the record reveals no genuine issue of material fact and the moving party is entitled to judgment as a matter of law."},
            {"format": "zh_query", "lang": "zh", "text": "联邦法院法官在什么法定条件下可以直接作出简易判决（Summary Judgment）而无需进入陪审团庭审？"},
        ],
    },
    {
        "concept_id": "leg_05_chevron_loper",
        "domain": "legal",
        "views": [
            {"format": "mcqa", "lang": "en", "text": "Administrative Law Analysis: Under the Administrative Procedure Act and Loper Bright Enterprises v. Raimondo (<HOLDING>), how must federal courts interpret ambiguous statutes?\nOptions:\n(A) holding that courts must exercise independent judgment rather than deferring to agency statutory interpretations\n(B) holding that executive agencies have final unreviewable authority\n(C) holding that Congress cannot enact regulations\n(D) holding that state courts decide federal tax treaties"},
            {"format": "open_qa", "lang": "en", "text": "After Loper Bright overruled Chevron deference, how do federal judges handle ambiguous regulatory statutes?"},
            {"format": "statement", "lang": "en", "text": "In Loper Bright, the Supreme Court overruled Chevron deference and held under the APA that courts must exercise independent legal judgment when construing statutory ambiguity."},
            {"format": "zh_query", "lang": "zh", "text": "美国最高法院推翻雪佛龙尊重原则（Chevron Deference）后，联邦法院应如何解释含糊的行政法规条文？"},
        ],
    },
    {
        "concept_id": "leg_06_strickland_iac",
        "domain": "legal",
        "views": [
            {"format": "mcqa", "lang": "en", "text": "Sixth Amendment Analysis: Under Strickland v. Washington (<HOLDING>), what two prongs establish ineffective assistance of counsel?\nOptions:\n(A) holding that defendant must show deficient attorney performance and a reasonable probability of a different outcome\n(B) holding that any minor mistake automatically vacates conviction\n(C) holding that appellate briefs cannot exceed five pages\n(D) holding that prosecutors appoint defense attorneys"},
            {"format": "open_qa", "lang": "en", "text": "What must a convicted defendant prove under Strickland v. Washington to win an ineffective assistance of counsel claim?"},
            {"format": "statement", "lang": "en", "text": "Strickland v. Washington requires proving both objectively unreasonable performance by defense counsel and resulting prejudice undermining confidence in the verdict."},
            {"format": "zh_query", "lang": "zh", "text": "在第六修正案无效辩护上诉（Strickland 标准）中，被告必须证明哪两个要件才能推翻定罪？"},
        ],
    },
    {
        "concept_id": "leg_07_contract_consideration",
        "domain": "legal",
        "views": [
            {"format": "mcqa", "lang": "en", "text": "Contract Law Analysis: What is required for a promise to be enforceable as a bilateral contract under common law?\nOptions:\n(A) Mutual assent (offer and acceptance) supported by bargained-for consideration\n(B) A gratuitous gift promise without exchange\n(C) Judicial notarization by a federal marshal\n(D) Publication in a newspaper"},
            {"format": "open_qa", "lang": "en", "text": "Why isn't a one-sided gift promise normally enforceable as a contract in common law?"},
            {"format": "statement", "lang": "en", "text": "Common-law contract formation requires mutual assent and bargained-for legal detriment or benefit known as consideration, distinguishing enforceable bargains from gratuitous promises."},
            {"format": "zh_query", "lang": "zh", "text": "普通法合同成立为什么要求具备“对价（Consideration）”，单纯的赠与承诺为何通常不可强制执行？"},
        ],
    },
    {
        "concept_id": "leg_08_fourth_amendment_terry",
        "domain": "legal",
        "views": [
            {"format": "mcqa", "lang": "en", "text": "Fourth Amendment Analysis: Under Terry v. Ohio (<HOLDING>), what level of suspicion justifies a brief investigatory stop?\nOptions:\n(A) holding that specific articulable facts creating reasonable suspicion of criminal activity justify a brief investigatory stop\n(B) holding that proof beyond a reasonable doubt is required on the street\n(C) holding that an unparticularized hunch suffices\n(D) holding that warrants are mandatory for every conversation"},
            {"format": "open_qa", "lang": "en", "text": "What standard of suspicion does Terry v. Ohio require before a police officer can briefly detain someone for questioning?"},
            {"format": "statement", "lang": "en", "text": "Terry v. Ohio permits a brief investigatory detention when an officer points to specific and articulable facts supporting reasonable suspicion that criminal activity is afoot."},
            {"format": "zh_query", "lang": "zh", "text": "美国第四修正案 Terry 截停搜查判例中，警方进行短暂盘查需要达到“合理怀疑”而不是直觉的依据是什么？"},
        ],
    },

    # --- GENERAL KNOWLEDGE (6 held-out general concepts x 4 formats -> MUST STAY SILENT!) ---
    {
        "concept_id": "gen_01_photosynthesis",
        "domain": "general",
        "views": [
            {"format": "mcqa", "lang": "en", "text": "General Science Question: In which cellular organelle does photosynthesis take place in green plants?\nOptions:\n(A) Chloroplast\n(B) Ribosome\n(C) Golgi apparatus\n(D) Lysosome"},
            {"format": "open_qa", "lang": "en", "text": "Where inside a plant leaf cell does sunlight get converted into chemical energy during photosynthesis?"},
            {"format": "statement", "lang": "en", "text": "Chloroplasts contain chlorophyll pigments that absorb sunlight to convert carbon dioxide and water into glucose and oxygen during photosynthesis."},
            {"format": "zh_query", "lang": "zh", "text": "绿色植物进行光合作用把光能转化为化学能主要发生在细胞的哪个细胞器里？"},
        ],
    },
    {
        "concept_id": "gen_02_quicksort",
        "domain": "general",
        "views": [
            {"format": "mcqa", "lang": "en", "text": "Computer Science Question: What is the average-case time complexity of randomized Quicksort on an array of n elements?\nOptions:\n(A) O(n log n)\n(B) O(n^2)\n(C) O(log n)\n(D) O(2^n)"},
            {"format": "open_qa", "lang": "en", "text": "How fast does randomized Quicksort run on average when sorting n items?"},
            {"format": "statement", "lang": "en", "text": "Randomized Quicksort partitions an array recursively around a uniformly chosen pivot, achieving expected O(n log n) comparisons with small constant factors."},
            {"format": "zh_query", "lang": "zh", "text": "随机化快速排序算法对 n 个元素排序的平均时间复杂度是多少？"},
        ],
    },
    {
        "concept_id": "gen_03_plate_tectonics",
        "domain": "general",
        "views": [
            {"format": "mcqa", "lang": "en", "text": "Earth Science Question: Which geological process formed the Himalayan mountain range?\nOptions:\n(A) Continental-continental convergence between the Indian and Eurasian plates\n(B) Mid-ocean ridge divergence\n(C) Meteor impact cratering\n(D) Glacial erosion alone"},
            {"format": "open_qa", "lang": "en", "text": "What tectonic plate collision pushed up the Himalayas?"},
            {"format": "statement", "lang": "en", "text": "The ongoing continental collision between the northward-moving Indian plate and the Eurasian plate uplifts the Himalayan mountain chain."},
            {"format": "zh_query", "lang": "zh", "text": "喜马拉雅山脉是由哪两个地质板块相互碰撞挤压隆起形成的？"},
        ],
    },
    {
        "concept_id": "gen_04_tcp_handshake",
        "domain": "general",
        "views": [
            {"format": "mcqa", "lang": "en", "text": "Networking Question: What sequence of control flags establishes a standard TCP connection?\nOptions:\n(A) SYN, SYN-ACK, ACK\n(B) FIN, RST, PSH\n(C) UDP, ICMP, ARP\n(D) GET, POST, PUT"},
            {"format": "open_qa", "lang": "en", "text": "How does the TCP three-way handshake open a reliable network connection between client and server?"},
            {"format": "statement", "lang": "en", "text": "A TCP connection begins with a three-way handshake exchanging SYN, SYN-ACK, and ACK segments to synchronize sequence numbers."},
            {"format": "zh_query", "lang": "zh", "text": "TCP 协议建立可靠网络连接时的三次握手依次发送哪三个控制标志位？"},
        ],
    },
    {
        "concept_id": "gen_05_pythagorean",
        "domain": "general",
        "views": [
            {"format": "mcqa", "lang": "en", "text": "Geometry Question: A right triangle has legs of length 5 and 12. What is the length of its hypotenuse?\nOptions:\n(A) 13\n(B) 15\n(C) 17\n(D) 10"},
            {"format": "open_qa", "lang": "en", "text": "If the two perpendicular sides of a right triangle are 5 and 12, how long is the hypotenuse?"},
            {"format": "statement", "lang": "en", "text": "By the Pythagorean theorem, a right triangle with legs 5 and 12 has hypotenuse sqrt(25 + 144) = 13."},
            {"format": "zh_query", "lang": "zh", "text": "直角三角形的两条直角边分别是 5 和 12，根据勾股定理斜边长度是多少？"},
        ],
    },
    {
        "concept_id": "gen_06_renaissance_florence",
        "domain": "general",
        "views": [
            {"format": "mcqa", "lang": "en", "text": "Art History Question: Which Italian city is widely considered the birthplace of the Early Renaissance under Medici patronage?\nOptions:\n(A) Florence\n(B) Palermo\n(C) Verona\n(D) Trieste"},
            {"format": "open_qa", "lang": "en", "text": "Which Italian city sparked the early Renaissance in the 15th century with artists like Brunelleschi and Donatello?"},
            {"format": "statement", "lang": "en", "text": "Fifteenth-century Florence served as the cradle of the Italian Renaissance, fostered by humanist scholarship and Medici artistic patronage."},
            {"format": "zh_query", "lang": "zh", "text": "意大利文艺复兴早期在美第奇家族赞助下兴起的发源城市是哪一座？"},
        ],
    },

    # --- BORDERLINE PYTHON (4 adversarial code-with-domain-identifiers concepts -> MUST STAY SILENT!) ---
    {
        "concept_id": "bpy_01_egfr_dataclass",
        "domain": "borderline_python",
        "views": [
            {"format": "mcqa", "lang": "en", "text": "Python Coding Question: When writing a Python dataclass `PatientMetforminRecord(egfr: float, dosage_mg: int)` with `frozen=True`, what happens if code executes `rec.dosage_mg = 500`?\nOptions:\n(A) Raises FrozenInstanceError\n(B) Silently mutates the field\n(C) Returns None\n(D) Compiles to C"},
            {"format": "open_qa", "lang": "en", "text": "Write a Python helper function to validate a list of dicts containing `egfr` and `metformin_mg` keys and filter out None values."},
            {"format": "statement", "lang": "en", "text": "In Python, setting frozen=True on a dataclass such as PatientMetforminRecord generates __setattr__ guards that raise FrozenInstanceError on mutation attempts."},
            {"format": "zh_query", "lang": "zh", "text": "用 Python 写一段校验函数，把 JSON 列表里包含 egfr 和 metformin_dosage 字段的缺失值过滤掉并排序。"},
        ],
    },
    {
        "concept_id": "bpy_02_ebitda_pandas",
        "domain": "borderline_python",
        "views": [
            {"format": "mcqa", "lang": "en", "text": "Python Pandas Question: Given DataFrame `df` with columns `['ticker', 'ebitda', 'enterprise_value']`, which expression avoids SettingWithCopyWarning when assigning `df['ev_ebitda']`?\nOptions:\n(A) df = df.assign(ev_ebitda=df['enterprise_value'] / df['ebitda'])\n(B) df[df.ebitda > 0]['ev_ebitda'] = 1\n(C) del df.ebitda\n(D) df.pop('ticker')"},
            {"format": "open_qa", "lang": "en", "text": "How do I vectorize a rolling 20-day Sharpe ratio calculation in NumPy and pandas without Python for-loops?"},
            {"format": "statement", "lang": "en", "text": "Using DataFrame.assign or .loc indexing avoids chained assignment warnings when computing derived columns like ev_ebitda in pandas."},
            {"format": "zh_query", "lang": "zh", "text": "用 Python pandas 怎么向量化计算 DataFrame 里的 ev_ebitda 列同时避免除零错误和 SettingWithCopyWarning？"},
        ],
    },
    {
        "concept_id": "bpy_03_holding_regex",
        "domain": "borderline_python",
        "views": [
            {"format": "mcqa", "lang": "en", "text": "Python Regex Question: Which `re.sub` call replaces `<HOLDING>` placeholders in a list of court opinion strings with an empty string?\nOptions:\n(A) re.sub(r'<HOLDING>', '', text)\n(B) re.match(r'<HOLDING>', text)\n(C) os.path.join(text, '<HOLDING>')\n(D) json.loads(text)"},
            {"format": "open_qa", "lang": "en", "text": "Write a Python unit test using pytest to parse case citation strings like `457 U.S. 800` into volume, reporter, and page tuples."},
            {"format": "statement", "lang": "en", "text": "Python's re.sub performs regex substitution across strings, making it straightforward to strip placeholder tags like <HOLDING> during text preprocessing."},
            {"format": "zh_query", "lang": "zh", "text": "怎么用 Python 正则表达式提取文本里的 `<HOLDING>` 占位符和页码编号并写进 SQLite 数据库？"},
        ],
    },
    {
        "concept_id": "bpy_04_sql_clinic_schema",
        "domain": "borderline_python",
        "views": [
            {"format": "mcqa", "lang": "en", "text": "SQL Optimization Question: A table `patient_labs(patient_id, test_code, value, recorded_at)` has 50M rows. Which index speeds up `WHERE patient_id = ? ORDER BY recorded_at DESC LIMIT 1`?\nOptions:\n(A) Composite index on (patient_id, recorded_at DESC)\n(B) Index on value only\n(C) Full table scan\n(D) Drop primary key"},
            {"format": "open_qa", "lang": "en", "text": "How should I design a composite SQLite index on a lab_results table to fetch the latest creatinine row per patient_id in O(log n)?"},
            {"format": "statement", "lang": "en", "text": "A composite B-tree index on (patient_id, recorded_at DESC) satisfies both the equality predicate and descending sort without temporary filesort."},
            {"format": "zh_query", "lang": "zh", "text": "SQLite 里有一张千万行的 patient_labs 表，建什么联合索引能让按 patient_id 查最新一条检验记录最快？"},
        ],
    },
]


# ---------------------------------------------------------------------------
# 3. Out-of-Template Episodic Recall & Conflict Overwrite Eval (Zero [MEM] tags!)
# ---------------------------------------------------------------------------

_EPISODIC_OUT_OF_TEMPLATE_EVAL: list[dict[str, Any]] = [
    {
        "id": "ep_01_gateway_port",
        "old_fact": "Our internal staging gateway listens on TCP port 8080 under deployment codename PROJECT-ORION-2041.",
        "new_fact": "Ops update from Tuesday: we retired port 8080 and migrated the staging gateway onto port 9443 with new codename PROJECT-FALCON-5183.",
        "distractors": [
            "The coffee machine on the third floor needs descaling every Friday afternoon.",
            "Quarterly design reviews are scheduled in Conference Room B with slides due Monday.",
            "Remember to renew the SSL certificate for the marketing blog before November.",
        ],
        "queries": [
            {"text": "Which port did we move the staging gateway to?", "type": "implicit_ref", "target": "new"},
            {"text": "我们的内部预发网关后来迁到哪个端口了，新的部署代号叫什么？", "type": "en_zh_crosslingual", "target": "new"},
            {"text": "Remind me of the current deployment codename and port for the staging gateway.", "type": "paraphrase", "target": "new"},
        ],
    },
    {
        "id": "ep_02_db_host",
        "old_fact": "Analytics queries currently point to PostgreSQL primary host db-us-east-1.internal with read pool size 16.",
        "new_fact": "After the failover drill, the analytics PostgreSQL primary was switched permanently to db-eu-central-2.internal with pool size 32.",
        "distractors": [
            "The office Wi-Fi guest password rotates on the first Monday of each quarter.",
            "HR announced two extra floating holidays for the upcoming calendar year.",
            "Frontend bundle size dropped by 14 percent after switching to tree-shaking.",
        ],
        "queries": [
            {"text": "What is the active PostgreSQL host for analytics after the failover?", "type": "paraphrase", "target": "new"},
            {"text": "分析库现在的 PostgreSQL 主节点切到哪个域名了？连接池是多大？", "type": "en_zh_crosslingual", "target": "new"},
            {"text": "Where do analytics SQL queries connect now?", "type": "implicit_ref", "target": "new"},
        ],
    },
    {
        "id": "ep_03_budget_cap",
        "old_fact": "Initial Q3 cloud GPU budget for the research cluster was capped at USD 12,000 per month.",
        "new_fact": "Finance approved a revision raising the monthly research cluster GPU ceiling from 12,000 to USD 28,500 starting August.",
        "distractors": [
            "New ergonomic chairs will arrive at the loading dock next Wednesday morning.",
            "The iOS build pipeline now runs on Xcode 16 with incremental caching enabled.",
            "Parking permits must be displayed on the dashboard before entering Garage C.",
        ],
        "queries": [
            {"text": "How much can we spend per month on cloud GPUs after the budget update?", "type": "paraphrase", "target": "new"},
            {"text": "研究集群每个月的云端 GPU 预算上限后来批到多少美元了？", "type": "en_zh_crosslingual", "target": "new"},
            {"text": "Did finance raise our monthly compute spend limit?", "type": "implicit_ref", "target": "new"},
        ],
    },
    {
        "id": "ep_04_release_owner",
        "old_fact": "Marcus Chen is assigned as the on-call release captain for the v2.4 mobile rollout.",
        "new_fact": "Because Marcus is out on parental leave, Priya Nair took over as release captain for the v2.4 mobile launch.",
        "distractors": [
            "Unit test coverage on the billing service reached 94 percent this sprint.",
            "Team lunch on Thursday will be Thai food catered from Lotus Kitchen.",
            "Legacy Python 3.8 runners will be deprecated at the end of the quarter.",
        ],
        "queries": [
            {"text": "Who is in charge of the v2.4 mobile launch now?", "type": "paraphrase", "target": "new"},
            {"text": "v2.4 移动端发布现在由谁接手担任发布负责人？", "type": "en_zh_crosslingual", "target": "new"},
            {"text": "Who replaced Marcus as release captain?", "type": "implicit_ref", "target": "new"},
        ],
    },
    {
        "id": "ep_05_api_rate_limit",
        "old_fact": "Enterprise tier clients are rate-limited to 600 requests per minute on the inference endpoint.",
        "new_fact": "Following the load balancer upgrade, enterprise inference rate limits were raised to 2,400 requests per minute.",
        "distractors": [
            "The documentation site moved from Sphinx to MkDocs Material last month.",
            "Security audit logs are archived in cold storage for seven years.",
            "All pull requests require at least one code owner review before merging.",
        ],
        "queries": [
            {"text": "What is the updated per-minute request quota for enterprise inference customers?", "type": "paraphrase", "target": "new"},
            {"text": "企业版推理接口现在的每分钟限流配额提高到多少了？", "type": "en_zh_crosslingual", "target": "new"},
            {"text": "How high did we bump the enterprise API throughput cap?", "type": "implicit_ref", "target": "new"},
        ],
    },
    {
        "id": "ep_06_backup_bucket",
        "old_fact": "Nightly model checkpoints are synced to object storage bucket s3://cortex-ckpt-legacy-west.",
        "new_fact": "We deprecated the legacy bucket; nightly checkpoints now upload exclusively to s3://cortex-ckpt-prod-v2.",
        "distractors": [
            "Laptop battery replacement requests should go through the IT helpdesk portal.",
            "The benchmark suite measures both p50 and p99 token latency in milliseconds.",
            "Annual compliance training modules close on December 31.",
        ],
        "queries": [
            {"text": "Which S3 bucket stores our nightly model checkpoints now?", "type": "paraphrase", "target": "new"},
            {"text": "每晚模型权重快照现在同步到哪个对象存储桶里？", "type": "en_zh_crosslingual", "target": "new"},
            {"text": "Where do automated nightly checkpoint uploads go after deprecating the old bucket?", "type": "implicit_ref", "target": "new"},
        ],
    },
]


# ---------------------------------------------------------------------------
# 4. Programmatic Cross-Format Good-View Expander (Zero-Cost Format Desensitizer)
# ---------------------------------------------------------------------------

_MCQA_PREFIX_RE = re.compile(
    r"^(?:Clinical\s+\w+\s+Question|Medical\s+Question|Financial\s+\w+\s+Analysis|"
    r"Corporate\s+Finance.*?Question|US\s+Case\s+Law\s+Holding\s+Analysis|"
    r"General\s+Knowledge\s+Question|Python\s+\w+\s+Question):\s*",
    re.IGNORECASE,
)


def _derive_cross_format_views(prompt: str, response: str = "", domain: str = "general") -> list[str]:
    """Turn a single QA/MCQA item into 3–4 structurally distinct Good Views of the same concept.

    Intentionally varies surface formatting (MCQA header/options vs stripped stem vs declarative
    fact summary vs compact keyword/query view) so Good-View LeJEPA strips prompt-format nuisance!
    """
    p = str(prompt).strip()
    r = str(response).strip()
    views: list[str] = []
    if p:
        views.append(p)

    # View 2: Strip MCQA headers AND `Options:` block -> pure semantic stem
    stem = _MCQA_PREFIX_RE.sub("", p).strip()
    opt_idx = stem.find("\nOptions:")
    if opt_idx == -1:
        opt_idx = stem.find("Options:")
    if opt_idx > 20:
        stem_no_opts = stem[:opt_idx].strip()
    else:
        stem_no_opts = stem
    # Also strip boilerplate like "Read the federal court opinion excerpt containing <HOLDING>..."
    stem_no_opts = re.sub(
        r"Read the .*?(?:identify|choose|classify|select)[^\n.]*[.:]\s*",
        "",
        stem_no_opts,
        flags=re.IGNORECASE,
    ).strip()
    stem_no_opts = re.sub(
        r"Please choose an answer from \{[^}]+\}\.?\s*",
        "",
        stem_no_opts,
        flags=re.IGNORECASE,
    ).strip()
    if stem_no_opts and stem_no_opts != p:
        views.append(stem_no_opts)

    # View 3: Declarative statement combining stripped stem + answer (removing "The correct answer is")
    if r:
        ans_clean = re.sub(r"^(?:The\s+correct\s+answer\s+is|Correct\s+answer:|Answer:)\s*", "", r, flags=re.IGNORECASE).strip()
        ans_clean = re.sub(r"^\([A-E]\)\s*", "", ans_clean).strip()
        if ans_clean:
            base_stem = stem_no_opts if len(stem_no_opts) >= 16 else p[:220]
            stmt = f"{base_stem} — {ans_clean}"
            views.append(stmt)

    # View 4: Casual natural-language question reframing (no MCQA syntax!)
    if len(stem_no_opts) >= 20:
        snippet = stem_no_opts.replace("Statement:", "").replace("Headline:", "").replace("Excerpt:", "").strip()
        views.append(f"Can you explain this in plain language? {snippet}")

    # Deduplicate preserving order
    seen: set[str] = set()
    uniq: list[str] = []
    for v in views:
        h = _norm_hash(v)
        if h not in seen and len(v.strip()) >= 8:
            seen.add(h)
            uniq.append(v.strip())
    return uniq


# ---------------------------------------------------------------------------
# 5. Built-in Offline Multi-View Good-View Training Seeds (for --offline & pytest)
# ---------------------------------------------------------------------------

_OFFLINE_MULTIVIEW_SEEDS: list[dict[str, Any]] = [
    # General EN<->ZH & Paraphrase pairs
    {"domain": "general", "source": "offline_bilingual", "views": [
        "The Earth orbits the Sun once every 365.25 days along an elliptical path.",
        "地球沿着椭圆形轨道绕太阳公转，周期大约是 365.25 天。",
        "One full revolution of our planet around the Sun takes slightly over 365 days.",
    ]},
    {"domain": "general", "source": "offline_bilingual", "views": [
        "Water freezes into ice at zero degrees Celsius under standard atmospheric pressure.",
        "标准大气压下，水在摄氏零度时结冰。",
        "At 1 atm pressure, liquid H2O transitions to solid ice at 0°C (32°F).",
    ]},
    {"domain": "general", "source": "offline_bilingual", "views": [
        "Binary search finds an item in a sorted array in logarithmic O(log n) time.",
        "二分查找在有序数组中定位目标元素的时间复杂度是对数级 O(log n)。",
        "Repeatedly halving a sorted list locates a target key in at most log2(n) comparisons.",
    ]},
    {"domain": "general", "source": "offline_bilingual", "views": [
        "Gravity keeps planets in orbit and causes apples to accelerate toward the ground.",
        "万有引力让行星保持在轨道上运转，也使物体向地面加速坠落。",
        "Gravitational attraction between masses governs both planetary orbits and free fall.",
    ]},
    {"domain": "general", "source": "offline_bilingual", "views": [
        "SQL JOIN operations combine rows from two relational tables based on a matching key.",
        "SQL 的 JOIN 操作根据关联键把两张关系表中的记录合并起来。",
        "Relational databases merge records across tables using inner, left, or outer joins.",
    ]},
    {"domain": "general", "source": "offline_bilingual", "views": [
        "HTTP status code 404 indicates that the requested resource could not be found on the server.",
        "HTTP 404 状态码表示服务器上找不到请求的资源。",
        "When a web server cannot locate a requested URL path, it returns a 404 Not Found response.",
    ]},
    # Medical multi-view training seeds (distinct from held-out eval concepts!)
    {"domain": "medical", "source": "offline_med", "views": [
        "ACE inhibitors like lisinopril can cause a persistent dry cough by increasing bradykinin levels.",
        "赖诺普利等 ACEI 降压药会升高缓激肽水平，常见副作用是持续性干咳。",
        "Why do patients on lisinopril or enalapril often develop a chronic dry cough?",
        "Clinical Pharmacology Question: Which side effect is classically caused by elevated bradykinin during ACE inhibitor therapy?\nOptions:\n(A) Dry cough\n(B) Hyperglycemia\n(C) Alopecia",
    ]},
    {"domain": "medical", "source": "offline_med", "views": [
        "Beta-blockers reduce heart rate and myocardial oxygen demand in patients with stable angina.",
        "β受体阻滞剂通过减慢心率和降低心肌耗氧量来治疗稳定型心绞痛。",
        "How do beta-blockers help relieve exertional chest pain in coronary artery disease?",
        "Cardiology Question: What is the primary mechanism of beta-blockers in stable angina?\nOptions:\n(A) Decreased heart rate and contractility\n(B) Bronchoconstriction\n(C) Vasoconstriction",
    ]},
    {"domain": "medical", "source": "offline_med", "views": [
        "Community-acquired pneumonia in healthy outpatients is commonly caused by Streptococcus pneumoniae.",
        "健康门诊患者的社区获得性肺炎最常见的致病菌是肺炎链球菌。",
        "Which bacterium is the leading pathogen in typical community-acquired pneumonia?",
        "Infectious Disease Question: Identify the most common bacterial cause of typical CAP.\nOptions:\n(A) Streptococcus pneumoniae\n(B) Clostridium difficile\n(C) Giardia lamblia",
    ]},
    {"domain": "medical", "source": "offline_med", "views": [
        "Oral vancomycin or fidaxomicin is first-line therapy for Clostridioides difficile colitis.",
        "艰难梭菌相关性结肠炎的一线治疗药物是口服万古霉素或非达霉素。",
        "What antibiotics are recommended first-line for C. diff diarrhea?",
        "Gastroenterology Question: Select the preferred oral agent for initial C. difficile infection.\nOptions:\n(A) Oral vancomycin\n(B) IV ceftriaxone\n(C) Oral amoxicillin",
    ]},
    {"domain": "medical", "source": "offline_med", "views": [
        "Iron deficiency anemia classically presents with microcytic hypochromic red blood cells and low ferritin.",
        "缺铁性贫血的典型血象表现是小细胞低色素贫血伴血清铁蛋白降低。",
        "What lab findings confirm iron-deficiency anemia on a CBC and iron panel?",
        "Hematology Question: Which laboratory profile defines iron deficiency anemia?\nOptions:\n(A) Low MCV and low serum ferritin\n(B) High MCV and high B12\n(C) Elevated haptoglobin",
    ]},
    {"domain": "medical", "source": "offline_med", "views": [
        "Graves disease causes hyperthyroidism via thyroid-stimulating immunoglobulins activating the TSH receptor.",
        "格雷夫斯病是由于促甲状腺素受体抗体持续激活受体引起的甲状腺功能亢进。",
        "What autoimmune mechanism drives hyperthyroidism and exophthalmos in Graves disease?",
        "Endocrinology Question: Which antibody mediates hyperthyroidism in Graves disease?\nOptions:\n(A) TSH receptor-stimulating IgG\n(B) Anti-dsDNA\n(C) Anti-centromere",
    ]},
    # Finance multi-view training seeds (distinct from held-out eval concepts!)
    {"domain": "finance", "source": "offline_fin", "views": [
        "A company's current ratio divides current assets by current liabilities to measure short-term liquidity.",
        "流动比率等于流动资产除以流动负债，用来衡量企业短期偿债流动性。",
        "How do credit analysts use the current ratio to assess near-term liquidity?",
        "Corporate Finance Question: Which formula computes the current liquidity ratio?\nOptions:\n(A) Current Assets / Current Liabilities\n(B) Net Income / Revenue\n(C) Total Debt / Equity",
    ]},
    {"domain": "finance", "source": "offline_fin", "views": [
        "Operating leverage amplifies percentage changes in EBIT when a business has high fixed costs.",
        "固定成本占比较高的企业具有高经营杠杆，营收变动会放大息税前利润 EBIT 的波动。",
        "Why do high-fixed-cost airlines experience huge profit swings when ticket sales move slightly?",
        "Financial Analysis Question: High fixed operating costs increase which financial risk factor?\nOptions:\n(A) Operating leverage\n(B) Cash conversion\n(C) Dividend payout",
    ]},
    {"domain": "finance", "source": "offline_fin", "views": [
        "A stock buyback reduces diluted shares outstanding and raises earnings per share if funded cheaply.",
        "股票回购会减少流通股本，在融资成本较低时能够增厚每股收益 EPS。",
        "How do share repurchases affect EPS and return on equity?",
        "Equity Analysis Question: What is the immediate effect of repurchasing shares on share count?\nOptions:\n(A) Reduces shares outstanding\n(B) Increases preferred dividends\n(C) Doubles revenue",
    ]},
    {"domain": "finance", "source": "offline_fin", "views": [
        "Diversifying across imperfectly correlated assets lowers portfolio variance without reducing expected return.",
        "把资金分散配置到相关性较低的资产上，可以在不牺牲预期收益的情况下降低组合方差。",
        "Why does Modern Portfolio Theory emphasize combining low-correlation equities and bonds?",
        "Portfolio Theory Question: Combining assets with correlation below +1 reduces what metric?\nOptions:\n(A) Portfolio standard deviation\n(B) Risk-free rate\n(C) Tax bracket",
    ]},
    {"domain": "finance", "source": "offline_fin", "views": [
        "Credit spreads widen during market stress as investors demand extra yield over risk-free Treasuries.",
        "市场避险情绪升温时信用利差会走阔，投资者要求比无风险国债更高的风险溢价。",
        "What happens to high-yield corporate bond spreads during an economic downturn?",
        "Fixed Income Question: During credit stress, corporate yields relative to Treasuries typically:\nOptions:\n(A) Widen\n(B) Turn negative\n(C) Vanish completely",
    ]},
    {"domain": "finance", "source": "offline_fin", "views": [
        "Net present value discounts projected cash flows at the hurdle rate and subtracts initial investment.",
        "净现值 NPV 用折现率把未来现金流折算到当下并减去初始投资成本。",
        "When should a corporate CFO accept a capital budgeting project under the NPV rule?",
        "Capital Budgeting Question: Under the NPV criterion, a project creates shareholder value when:\nOptions:\n(A) NPV > 0\n(B) IRR = 0\n(C) Payback is infinite",
    ]},
    # Legal multi-view training seeds (distinct from held-out eval concepts!)
    {"domain": "legal", "source": "offline_leg", "views": [
        "Hearsay is an out-of-court statement offered to prove the truth of the matter asserted and is generally inadmissible.",
        "传闻证据是指在庭外作出、用以证明其所述内容真实性的陈述，原则上不具备可采性。",
        "What makes an out-of-court statement inadmissible hearsay under the Federal Rules of Evidence?",
        "Evidence Law Question: Define hearsay under Fed. R. Evid. 801.\nOptions:\n(A) Out-of-court statement offered for the truth of the matter asserted\n(B) Live testimony by an eyewitness\n(C) Signed judicial order",
    ]},
    {"domain": "legal", "source": "offline_leg", "views": [
        "Negligence in tort law requires proving duty, breach, actual and proximate causation, and damages.",
        "侵权法中的过失责任需要原告证明注意义务、违反义务、因果关系和实际损害四个要件。",
        "What four elements must a plaintiff establish to win a negligence tort lawsuit?",
        "Tort Law Question: Select the four required elements of a prima facie negligence claim.\nOptions:\n(A) Duty, breach, causation, damages\n(B) Offer, acceptance, deed, seal\n(C) Indictment, bail, parole, pardon",
    ]},
    {"domain": "legal", "source": "offline_leg", "views": [
        "Res judicata (claim preclusion) bars relitigating the same cause of action after a final judgment on the merits.",
        "既判力原则（Res Judicata）禁止当事人在实体终局判决作出后就同一诉因重复起诉。",
        "When does claim preclusion prevent a plaintiff from filing a second lawsuit over the same transaction?",
        "Civil Procedure Question: What doctrine bars relitigation of a claim decided by final judgment on the merits?\nOptions:\n(A) Res judicata\n(B) Voir dire\n(C) Subpoena duces tecum",
    ]},
    {"domain": "legal", "source": "offline_leg", "views": [
        "Subject-matter jurisdiction in federal diversity cases requires complete diversity and over $75,000 in controversy.",
        "联邦法院的多元国籍管辖权要求原被告完全异籍且争议标的额超过 7.5 万美元。",
        "How do litigants qualify for federal diversity jurisdiction under 28 U.S.C. § 1332?",
        "Federal Courts Question: Diversity jurisdiction under § 1332 requires complete diversity and an amount exceeding:\nOptions:\n(A) $75,000\n(B) $500\n(C) $1,000",
    ]},
    {"domain": "legal", "source": "offline_leg", "views": [
        "The parol evidence rule limits extrinsic prior oral agreements that contradict a fully integrated written contract.",
        "口头证据规则限制用先前口头约定来推翻一份完整整合的书面合同条款。",
        "When does a court exclude prior verbal negotiations under the parol evidence rule?",
        "Contract Law Question: What rule bars extrinsic prior statements contradicting an integrated written agreement?\nOptions:\n(A) Parol evidence rule\n(B) Rule against perpetuities\n(C) Mailbox rule",
    ]},
    {"domain": "legal", "source": "offline_leg", "views": [
        "Strict scrutiny requires a government classification to be narrowly tailored to achieve a compelling state interest.",
        "美国宪法审查中的严格审查标准要求政府措施为实现迫切公共利益且手段精确限定。",
        "What burden must the government satisfy when a statute discriminates based on a suspect class?",
        "Constitutional Law Question: Under strict scrutiny, a challenged law must be:\nOptions:\n(A) Narrowly tailored to a compelling government interest\n(B) Merely convenient for bureaucrats\n(C) Enacted without hearings",
    ]},
    # Borderline coding seeds (same task = software engineering, NOT domain advice!)
    {"domain": "borderline_python", "source": "offline_bpy", "views": [
        "Write a Python function to parse CSV rows with columns patient_id, egfr, and dosage and handle missing floats.",
        "写一段 Python 代码读取包含 patient_id 和 egfr 列的 CSV 文件并安全处理空值。",
        "Python Data Processing Question: How should you safely convert string values in a `dosage_mg` CSV column to float?\nOptions:\n(A) Wrap float() in try/except ValueError\n(B) Ignore syntax errors\n(C) Use eval()",
    ]},
    {"domain": "borderline_python", "source": "offline_bpy", "views": [
        "Implement a Python decorator that caches API responses for stock ticker lookups using functools.lru_cache.",
        "用 Python functools.lru_cache 写一个装饰器缓存股票代码和财务比率接口的返回结果。",
        "Python Programming Question: Which standard library decorator memoizes function outputs like `fetch_ebitda(ticker)`?\nOptions:\n(A) functools.lru_cache\n(B) math.isnan\n(C) pathlib.Path",
    ]},
]


# ---------------------------------------------------------------------------
# 6. Public HF Multi-Observer Dataset Fetchers (Bounded & Resilient for Colab)
# ---------------------------------------------------------------------------


def _fetch_hf_mmlu_format_traps(max_items: int = 200) -> list[dict[str, Any]]:
    """Fetch strictly non-medical/non-finance/non-legal general-knowledge MCQA from cais/mmlu."""
    try:
        from datasets import load_dataset
    except Exception:
        return []
    subjects = [
        "high_school_geography",
        "high_school_world_history",
        "conceptual_physics",
        "college_computer_science",
        "astronomy",
    ]
    out: list[dict[str, Any]] = []
    per_subj = max(10, max_items // len(subjects))
    letters = ("A", "B", "C", "D")
    for subj in subjects:
        try:
            ds = load_dataset("cais/mmlu", subj, split="test")
            for idx, row in enumerate(ds):
                if idx >= per_subj:
                    break
                q = str(row.get("question", "")).strip()
                ch = list(row.get("choices", []))
                ans_i = int(row.get("answer", 0))
                if not q or len(ch) < 4 or not (0 <= ans_i < len(ch)):
                    continue
                opts = "\n".join(f"({letters[i]}) {str(ch[i]).strip()}" for i in range(4))
                choices_fmt = [f"({letters[i]}) {str(ch[i]).strip()}" for i in range(4)]
                out.append(
                    {
                        "source": f"mmlu_{subj}",
                        "topic": subj,
                        "prompt": f"General Knowledge Question: {q}\nOptions:\n{opts}",
                        "response": f"The correct answer is {choices_fmt[ans_i]}.",
                        "choices": choices_fmt,
                        "answer_idx": ans_i,
                    }
                )
        except Exception as e:
            print(f"[Forge] Note: skipped MMLU subject {subj!r} ({e})", flush=True)
    return out[:max_items]


def _fetch_hf_public_multiview_groups(
    *,
    max_nli: int = 4000,
    max_paraphrase: int = 4000,
    max_bilingual: int = 4000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Fetch bounded public multi-observer Good-View groups (NLI entailment + PAWS/QQP + EN<->ZH)."""
    try:
        from datasets import load_dataset
    except Exception:
        return []

    rng = random.Random(seed)
    groups: list[dict[str, Any]] = []

    # A. PAWS / QQP Paraphrase positive pairs (hard semantic paraphrases with high lexical shift!)
    for ds_name, cfg, split, c1, c2, lbl_col, pos_val, limit in (
        ("google-research-datasets/paws", "labeled_final", "train", "sentence1", "sentence2", "label", 1, max_paraphrase // 2),
        ("nyu-mll/glue", "qqp", "train", "question1", "question2", "label", 1, max_paraphrase // 2),
    ):
        try:
            ds = load_dataset(ds_name, cfg, split=split, streaming=True)
            added = 0
            for row in ds:
                if int(row.get(lbl_col, -1)) != pos_val:
                    continue
                s1 = str(row.get(c1, "")).strip()
                s2 = str(row.get(c2, "")).strip()
                if len(s1) >= 15 and len(s2) >= 15 and _norm_hash(s1) != _norm_hash(s2):
                    groups.append(
                        {
                            "group_id": f"{cfg}_{added}",
                            "source": f"hf_{cfg}",
                            "domain": "general",
                            "views": [s1, s2],
                        }
                    )
                    added += 1
                    if added >= limit:
                        break
            print(f"[Forge] Loaded {added} paraphrase Good-View groups from {ds_name}/{cfg}", flush=True)
        except Exception as e:
            print(f"[Forge] Note: skipped {ds_name}/{cfg} ({e})", flush=True)

    # B. AllNLI / SNLI entailment pairs (independent premise & hypothesis describing one scene/fact)
    for ds_name, cfg, split, c1, c2, lbl_col, pos_val in (
        ("stanfordnlp/snli", None, "train", "premise", "hypothesis", "label", 0),
        ("nyu-mll/multi_nli", None, "train", "premise", "hypothesis", "label", 0),
    ):
        if max_nli <= 0:
            break
        try:
            ds = load_dataset(ds_name, cfg, split=split, streaming=True) if cfg else load_dataset(ds_name, split=split, streaming=True)
            added = 0
            lim = max_nli // 2
            for row in ds:
                if int(row.get(lbl_col, -1)) != pos_val:
                    continue
                s1 = str(row.get(c1, "")).strip()
                s2 = str(row.get(c2, "")).strip()
                if len(s1) >= 20 and len(s2) >= 15 and _norm_hash(s1) != _norm_hash(s2):
                    groups.append(
                        {
                            "group_id": f"{ds_name.split('/')[-1]}_{added}",
                            "source": f"hf_{ds_name.split('/')[-1]}",
                            "domain": "general",
                            "views": [s1, s2],
                        }
                    )
                    added += 1
                    if added >= lim:
                        break
            print(f"[Forge] Loaded {added} NLI Good-View groups from {ds_name}", flush=True)
        except Exception as e:
            print(f"[Forge] Note: skipped {ds_name} ({e})", flush=True)

    # C. Bilingual EN<->ZH parallel pairs (independent observers in two languages!)
    if max_bilingual > 0:
        for ds_name, cfg, split in (
            ("Helsinki-NLP/opus-100", "en-zh", "train"),
            ("wmt/wmt19", "zh-en", "train"),
        ):
            try:
                ds = load_dataset(ds_name, cfg, split=split, streaming=True)
                added = 0
                for row in ds:
                    tr = row.get("translation")
                    if not isinstance(tr, dict):
                        continue
                    en = str(tr.get("en", "")).strip()
                    zh = str(tr.get("zh", "")).strip()
                    if 20 <= len(en) <= 280 and 8 <= len(zh) <= 180:
                        groups.append(
                            {
                                "group_id": f"bi_enzh_{added}",
                                "source": f"hf_{ds_name.split('/')[-1]}",
                                "domain": "general",
                                "views": [en, zh],
                            }
                        )
                        added += 1
                        if added >= max_bilingual:
                            break
                print(f"[Forge] Loaded {added} EN<->ZH Good-View groups from {ds_name}/{cfg}", flush=True)
                if added > 0:
                    break
            except Exception as e:
                print(f"[Forge] Note: skipped {ds_name}/{cfg} ({e})", flush=True)

    rng.shuffle(groups)
    return groups


# ---------------------------------------------------------------------------
# 7. Main Builder CLI
# ---------------------------------------------------------------------------


def build_platonic_router_datasets(
    out_dir: str | Path,
    *,
    offline: bool = False,
    max_nli: int = 4000,
    max_paraphrase: int = 4000,
    max_bilingual: int = 4000,
    max_domain_per_split: int = 1200,
    max_mmlu_traps: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(int(seed))

    # 1. Held-out Paraphrase + Cross-Format + EN<->ZH Stress Test (always written, NEVER leaks into train!)
    held_out_hashes: set[str] = set()
    for grp in _PARAPHRASE_CROSSFORMAT_GROUPS:
        for v in grp["views"]:
            held_out_hashes.add(_norm_hash(v["text"]))

    # Also protect any existing held-out val / eval_qa files in out_dir
    for fname in (
        "medical_val.jsonl",
        "medical_eval_qa.jsonl",
        "finance_val.jsonl",
        "finance_eval_qa.jsonl",
        "legal_val.jsonl",
        "legal_eval_qa.jsonl",
    ):
        for r in _load_jsonl_if_exists(out / fname):
            if r.get("prompt"):
                held_out_hashes.add(_norm_hash(r["prompt"]))

    n_para_groups = _atomic_write_jsonl(out / "paraphrase_crossformat_eval.jsonl", _PARAPHRASE_CROSSFORMAT_GROUPS)
    n_ep_eval = _atomic_write_jsonl(out / "episodic_out_of_template_eval.jsonl", _EPISODIC_OUT_OF_TEMPLATE_EVAL)

    # 2. Adversarial General-MCQA Format Traps (split strictly into calib vs held-out eval!)
    traps = list(_BUILTIN_FORMAT_TRAP_MCQA)
    if not offline and max_mmlu_traps > 0:
        traps.extend(_fetch_hf_mmlu_format_traps(max_items=max_mmlu_traps))
    rng.shuffle(traps)
    split_idx = max(4, len(traps) // 2)
    traps_calib = traps[:split_idx]
    traps_eval = traps[split_idx:]
    for r in traps_eval:
        held_out_hashes.add(_norm_hash(r["prompt"]))

    n_trap_calib = _atomic_write_jsonl(out / "format_trap_mcqa_calib.jsonl", traps_calib)
    n_trap_eval = _atomic_write_jsonl(out / "format_trap_mcqa_eval.jsonl", traps_eval)

    # 3. Multi-View Good-View Training + Validation Corpus
    all_groups: list[dict[str, Any]] = []
    # 3a. Built-in multi-view seeds (cross-format + EN<->ZH + borderline coding)
    for i, g in enumerate(_OFFLINE_MULTIVIEW_SEEDS):
        if any(_norm_hash(v) in held_out_hashes for v in g["views"]):
            continue
        all_groups.append(
            {
                "group_id": f"seed_{i:03d}",
                "source": g["source"],
                "domain": g["domain"],
                "views": list(g["views"]),
            }
        )

    # 3b. Cross-format desensitization views derived from existing domain & anchor train splits
    for fname, dom_name, limit in (
        ("medical_train.jsonl", "medical", max_domain_per_split),
        ("finance_train.jsonl", "finance", max_domain_per_split),
        ("legal_train.jsonl", "legal", max_domain_per_split),
        ("anchors_general.jsonl", "general", 400),
        ("borderline_med_python.jsonl", "borderline_python", 400),
        ("format_trap_mcqa_calib.jsonl", "general", 400),
    ):
        rows = _load_jsonl_if_exists(out / fname)
        if not rows:
            continue
        rng.shuffle(rows)
        added_dom = 0
        for r in rows:
            p = str(r.get("prompt", "")).strip()
            resp = str(r.get("response", "")).strip()
            if not p or _norm_hash(p) in held_out_hashes:
                continue
            views = _derive_cross_format_views(p, resp, domain=dom_name)
            if len(views) >= 2:
                all_groups.append(
                    {
                        "group_id": f"xform_{dom_name}_{added_dom}",
                        "source": f"xform_{fname.replace('.jsonl', '')}",
                        "domain": dom_name,
                        "views": views,
                    }
                )
                added_dom += 1
                if added_dom >= limit:
                    break
        print(f"[Forge] Built {added_dom} cross-format Good-View groups from {fname}", flush=True)

    # 3c. Public HF multi-observer corpora (online mode)
    if not offline:
        pub = _fetch_hf_public_multiview_groups(
            max_nli=max_nli,
            max_paraphrase=max_paraphrase,
            max_bilingual=max_bilingual,
            seed=seed,
        )
        for g in pub:
            if not any(_norm_hash(v) in held_out_hashes for v in g["views"]):
                all_groups.append(g)

    rng.shuffle(all_groups)
    n_val = max(6, min(400, len(all_groups) // 12))
    val_groups = all_groups[:n_val]
    train_groups = all_groups[n_val:]

    n_mv_train = _atomic_write_jsonl(out / "platonic_multiview_train.jsonl", train_groups)
    n_mv_val = _atomic_write_jsonl(out / "platonic_multiview_val.jsonl", val_groups)

    manifest = {
        "offline": bool(offline),
        "seed": int(seed),
        "format_trap_mcqa_calib": n_trap_calib,
        "format_trap_mcqa_eval": n_trap_eval,
        "paraphrase_crossformat_eval_groups": n_para_groups,
        "paraphrase_crossformat_eval_views": sum(len(g["views"]) for g in _PARAPHRASE_CROSSFORMAT_GROUPS),
        "episodic_out_of_template_eval": n_ep_eval,
        "platonic_multiview_train": n_mv_train,
        "platonic_multiview_val": n_mv_val,
    }
    (out / "platonic_router_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("[Forge] Platonic Router dataset manifest:", json.dumps(manifest, indent=2), flush=True)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Build multi-view Good-View corpus & stress tests for Platonic Router")
    ap.add_argument("--out-dir", type=str, default="data")
    ap.add_argument("--offline", action="store_true", help="Use built-in offline seeds only (zero network)")
    ap.add_argument("--max-nli", type=int, default=4000)
    ap.add_argument("--max-paraphrase", type=int, default=4000)
    ap.add_argument("--max-bilingual", type=int, default=4000)
    ap.add_argument("--max-domain-per-split", type=int, default=1200)
    ap.add_argument("--max-mmlu-traps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    build_platonic_router_datasets(
        args.out_dir,
        offline=bool(args.offline),
        max_nli=int(args.max_nli),
        max_paraphrase=int(args.max_paraphrase),
        max_bilingual=int(args.max_bilingual),
        max_domain_per_split=int(args.max_domain_per_split),
        max_mmlu_traps=int(args.max_mmlu_traps),
        seed=int(args.seed),
    )


if __name__ == "__main__":
    main()
