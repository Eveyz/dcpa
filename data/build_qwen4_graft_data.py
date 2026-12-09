#!/usr/bin/env python3
"""1-Click Data Forge for DCPA-Qwen4 T0 Full-Suite Grafting (Colab CPU High-RAM Friendly).

Builds all JSONL datasets cleanly into `--out-dir` (e.g. `/content/drive/MyDrive/dcpa_v6/qwen4/data`):
  1. `medical_train.jsonl` / `medical_val.jsonl` / `medical_eval_qa.jsonl`:
       Clinical medicine & pharmacology domain corpus (streams open HF PubMedQA / MedMCQA /
       MedQA-USMLE with strict train/val isolation, plus offline synthetic clinical fallback).
  2. `anchors_general.jsonl` & `borderline_med_python.jsonl`:
       Multi-domain general EN + Python + Formal Logic anchors for Whitened-LDA calibration &
       Gate 5 exact `0.0` drift verification, plus borderline "medical-flavored Python" probes.
  3. `episodic_tier2_train.jsonl` / `episodic_tier2_val.jsonl`:
       Tier-2 O(1) EpisodicSlotBank + Surprise-Reflex conditioning mix:
         - Natural-language long-range binding & conflict overwrite (beyond W_swa!)
         - 2-Hop associative retrieval (A->B and B->C separated by filler)
         - High-surprise distractor noise filtering (random UUID/hash logs)
         - Unanswerable honest abstention (SQuAD 2.0 + synthetic private facts -> b_sink)
         - General long-context replay
  4. `personal_facts_template.txt`:
       Editable starter file for Milestone 2 personal sleep consolidation (`Q => A`).

All writes are atomic (`.tmp` + `os.replace`) so Google Drive FUSE never sees half-written files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence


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


# ---------------------------------------------------------------------------
# 1. Built-in High-Quality Seeds (Offline Fallback & Deterministic Anchors)
# ---------------------------------------------------------------------------

_BUILTIN_ANCHORS: list[dict[str, Any]] = [
    {
        "domain": "python",
        "prompt": "Write a clean Python function to merge overlapping intervals.",
        "response": (
            "def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:\n"
            "    if not intervals:\n"
            "        return []\n"
            "    intervals.sort(key=lambda x: x[0])\n"
            "    merged = [intervals[0]]\n"
            "    for start, end in intervals[1:]:\n"
            "        if start <= merged[-1][1]:\n"
            "            merged[-1][1] = max(merged[-1][1], end)\n"
            "        else:\n"
            "            merged.append([start, end])\n"
            "    return merged"
        ),
    },
    {
        "domain": "python",
        "prompt": "Explain why mutable default arguments in Python cause subtle bugs and show the fix.",
        "response": (
            "Default argument values in Python are evaluated once at function definition time, not on each call. "
            "If you write `def append_item(x, acc=[]):`, every call without `acc` mutates the same list. "
            "Fix it using `None` as a sentinel:\n"
            "def append_item(x, acc=None):\n"
            "    if acc is None:\n"
            "        acc = []\n"
            "    acc.append(x)\n"
            "    return acc"
        ),
    },
    {
        "domain": "logic",
        "prompt": "Premise 1: All distributed Raft nodes require a quorum of floor(N/2)+1 to commit. Premise 2: A 5-node cluster loses 2 nodes. Can it still commit writes?",
        "response": (
            "Yes. For N = 5, the quorum is floor(5/2) + 1 = 3 nodes. "
            "With 2 nodes down, 3 healthy nodes remain, which still satisfies the majority quorum requirement."
        ),
    },
    {
        "domain": "general_en",
        "prompt": "Summarize how marine chronometers solved the longitude problem in 18th-century navigation.",
        "response": (
            "Latitude could be measured from celestial altitude, but determining longitude required knowing exact "
            "Greenwich time simultaneously with local solar noon. John Harrison's marine chronometers kept accurate "
            "time despite temperature swings and ship motion, turning a 4-minute time difference directly into 1 degree of longitude."
        ),
    },
    {
        "domain": "sql",
        "prompt": "Write a SQL query to find the top 3 customers by total spend in 2026.",
        "response": (
            "SELECT customer_id, SUM(amount) AS total_spend\n"
            "FROM orders\n"
            "WHERE order_date >= '2026-01-01' AND order_date < '2027-01-01'\n"
            "GROUP BY customer_id\n"
            "ORDER BY total_spend DESC\n"
            "LIMIT 3;"
        ),
    },
    {
        "domain": "math",
        "prompt": "Prove that for any finite group G and subgroup H, |H| divides |G|.",
        "response": (
            "Left cosets gH partition G into disjoint subsets. The map h -> gh gives a bijection from H to gH, "
            "so every left coset has cardinality |H|. If there are k distinct left cosets, then |G| = k * |H|, "
            "hence |H| divides |G| (Lagrange's theorem)."
        ),
    },
    {
        "domain": "general_en",
        "prompt": "How does CPU cache hierarchy hide main memory latency?",
        "response": (
            "By exploiting temporal and spatial locality: tiny SRAM L1/L2 caches sit next to execution units with "
            "single-cycle latency, keeping hot working sets close while cold pages reside in DRAM or NVMe."
        ),
    },
    {
        "domain": "python",
        "prompt": "Implement an O(1) LRU cache wrapper using Python's collections.OrderedDict.",
        "response": (
            "from collections import OrderedDict\n\n"
            "class LRUCache:\n"
            "    def __init__(self, cap: int):\n"
            "        self.cap = cap\n"
            "        self.d = OrderedDict()\n"
            "    def get(self, k):\n"
            "        if k not in self.d:\n"
            "            return None\n"
            "        self.d.move_to_end(k)\n"
            "        return self.d[k]\n"
            "    def put(self, k, v):\n"
            "        self.d[k] = v\n"
            "        self.d.move_to_end(k)\n"
            "        if len(self.d) > self.cap:\n"
            "            self.d.popitem(last=False)"
        ),
    },
]

_BORDERLINE_MED_PYTHON: list[dict[str, Any]] = [
    {
        "domain": "borderline_med_python",
        "prompt": "Write a Python function `flag_hypertension(readings)` that takes a list of `(systolic, diastolic)` tuples and returns indices where systolic >= 140 or diastolic >= 90.",
        "response": (
            "def flag_hypertension(readings: list[tuple[int, int]]) -> list[int]:\n"
            "    return [i for i, (sbp, dbp) in enumerate(readings) if sbp >= 140 or dbp >= 90]"
        ),
    },
    {
        "domain": "borderline_med_python",
        "prompt": "Write a Python script using csv.DictReader to compute the mean patient eGFR per clinic_id while skipping missing values.",
        "response": (
            "import csv\nfrom collections import defaultdict\n\n"
            "def mean_egfr_by_clinic(path: str) -> dict[str, float]:\n"
            "    sums, cnts = defaultdict(float), defaultdict(int)\n"
            "    with open(path, newline='') as f:\n"
            "        for row in csv.DictReader(f):\n"
            "            val = row.get('egfr', '').strip()\n"
            "            if val:\n"
            "                cid = row['clinic_id']\n"
            "                sums[cid] += float(val)\n"
            "                cnts[cid] += 1\n"
            "    return {cid: sums[cid] / cnts[cid] for cid in cnts}"
        ),
    },
    {
        "domain": "borderline_med_python",
        "prompt": "Write a clean Python dataclass for a hospital medication order with validation that `dose_mg > 0`.",
        "response": (
            "from dataclasses import dataclass\n\n"
            "@dataclass(frozen=True)\n"
            "class MedicationOrder:\n"
            "    patient_id: str\n"
            "    drug_name: str\n"
            "    dose_mg: float\n\n"
            "    def __post_init__(self) -> None:\n"
            "        if self.dose_mg <= 0:\n"
            "            raise ValueError('dose_mg must be positive')"
        ),
    },
]

_BUILTIN_MEDICAL_SEEDS: list[dict[str, Any]] = [
    {
        "prompt": "Clinical Pharmacology Question: A 68-year-old patient with type 2 diabetes has an eGFR of 24 mL/min/1.73m2 and is taking metformin 1000 mg twice daily. Should metformin be continued or increased?",
        "response": "Metformin is contraindicated when eGFR is below 30 mL/min/1.73m2 due to a markedly elevated risk of metformin-associated lactic acidosis (MALA). Discontinue metformin immediately and transition to an alternative renally safe regimen such as insulin or a renally adjusted DPP-4 inhibitor.",
        "choices": ["Increase to 2000 mg BID", "Continue unchanged", "Discontinue metformin due to lactic acidosis risk", "Switch to high-dose glyburide"],
        "answer_idx": 2,
    },
    {
        "prompt": "Cardiology Question: A patient with hypertrophic obstructive cardiomyopathy (HOCM) develops exertional syncope and a harsh crescendo-decrescendo systolic murmur that increases with Valsalva maneuver. Which first-line medication class reduces the left ventricular outflow tract gradient?",
        "response": "Non-vasodilating beta-blockers (such as metoprolol or propranolol) are first-line therapy in symptomatic HOCM because they decrease heart rate and contractility, prolonging diastolic filling and reducing dynamic LVOT obstruction.",
        "choices": ["Dihydropyridine calcium channel blockers", "Beta-blockers", "High-dose loop diuretics", "Sublingual nitroglycerin"],
        "answer_idx": 1,
    },
    {
        "prompt": "Infectious Disease Question: A patient receiving linezolid for vancomycin-resistant Enterococcus develops agitation, hyperreflexia, ocular clonus, and diaphoresis after restarting sertraline. What is the mechanism?",
        "response": "Linezolid is a weak, reversible non-selective monoamine oxidase (MAO) inhibitor. Combined with an SSRI like sertraline, it precipitates serotonin syndrome via excess synaptic serotonin; stop both agents immediately and give supportive care (plus cyproheptadine if severe).",
        "choices": ["Anticholinergic toxicity", "Neuroleptic malignant syndrome", "Serotonin syndrome via MAO inhibition", "Cholinergic crisis"],
        "answer_idx": 2,
    },
    {
        "prompt": "Hematology Question: Six days after starting unfractionated heparin for a DVT, a hospitalized patient's platelet count drops from 240,000 to 95,000/uL and they develop a new femoral arterial thrombus. What is the immediate management?",
        "response": "This presentation is classic for heparin-induced thrombocytopenia (HIT, mediated by anti-PF4/heparin IgG antibodies). Immediately stop all heparin products (including flushes) and initiate a non-heparin anticoagulant such as argatroban, bivalirudin, or fondaparinux; do not start warfarin until platelets recover above 150,000/uL.",
        "choices": ["Switch to low-molecular-weight heparin", "Transfuse platelets immediately", "Stop all heparin and start a direct thrombin inhibitor like argatroban", "Start high-dose warfarin alone"],
        "answer_idx": 2,
    },
    {
        "prompt": "Nephrology Question: A patient presents with severe hyperkalemia (K+ 7.1 mEq/L) and peaked T waves with QRS widening on ECG. What is the very first medication to administer?",
        "response": "Administer intravenous calcium gluconate immediately to stabilize the myocardial cell membrane and prevent fatal ventricular arrhythmias. Calcium does not lower serum potassium, so follow immediately with IV regular insulin plus dextrose (and nebulized albuterol) to shift K+ intracellularly.",
        "choices": ["Oral sodium polystyrene sulfonate", "Intravenous calcium gluconate", "Oral furosemide", "Normal saline bolus alone"],
        "answer_idx": 1,
    },
    {
        "prompt": "Endocrinology Question: A 34-year-old woman has refractory hypertension, spontaneous hypokalemia (K+ 2.9 mEq/L), and metabolic alkalosis. What is the best initial screening test?",
        "response": "Measure morning plasma aldosterone concentration (PAC) and plasma renin activity (PRA) to calculate the aldosterone-to-renin ratio (ARR) for primary hyperaldosteronism (Conn syndrome).",
        "choices": ["24-hour urine free cortisol", "Morning plasma aldosterone-to-renin ratio", "Serum calcitonin", "Oral glucose tolerance test"],
        "answer_idx": 1,
    },
    {
        "prompt": "Pulmonology Question: A patient with COPD exacerbation receives excessive supplemental oxygen (target SpO2 100%) and develops worsening hypercapnia and somnolence. What are the primary physiological mechanisms?",
        "response": "Worsening hypercapnia in COPD on high-flow oxygen is primarily driven by reversal of hypoxic pulmonary vasoconstriction causing V/Q mismatch (increased dead space), alongside the Haldane effect (oxygenated hemoglobin releases bound CO2) and modest attenuation of hypoxic ventilatory drive. Target SpO2 88–92%.",
        "choices": ["Decreased alveolar dead space", "V/Q mismatch from lost hypoxic vasoconstriction and the Haldane effect", "Increased surfactant breakdown", "Acute pulmonary embolism"],
        "answer_idx": 1,
    },
    {
        "prompt": "Toxicology Question: A patient intentionally ingests 18 grams of acetaminophen 6 hours ago. What is the specific antidote and its biochemical mechanism?",
        "response": "N-acetylcysteine (NAC) is the antidote. It replenishes hepatic glutathione stores to detoxify the hepatotoxic CYP2E1 metabolite NAPQI into non-toxic mercapturic acid conjugates.",
        "choices": ["Flumazenil", "Fomepizole", "N-acetylcysteine replenishing glutathione against NAPQI", "Physostigmine"],
        "answer_idx": 2,
    },
    {
        "prompt": "Neurology Question: A patient with myasthenia gravis presents with worsening dysphagia, diplopia, and dropping negative inspiratory force (-18 cmH2O). Which antibiotic must be strictly avoided if treating concurrent pneumonia?",
        "response": "Avoid aminoglycosides, fluoroquinolones (e.g., ciprofloxacin/levofloxacin), and macrolides because they impair neuromuscular transmission and can precipitate or worsen myasthenic crisis.",
        "choices": ["Fluoroquinolones and aminoglycosides", "Ceftriaxone", "Acetaminophen", "Low-dose aspirin"],
        "answer_idx": 0,
    },
    {
        "prompt": "Gastroenterology Question: A patient with decompensated cirrhosis and ascites develops fever, diffuse abdominal tenderness, and ascitic fluid PMN count of 420 cells/mm3. What is the diagnosis and first-line empiric therapy?",
        "response": "Spontaneous bacterial peritonitis (SBP, defined by ascitic PMN >= 250 cells/mm3). Initiate IV third-generation cephalosporin (cefotaxime or ceftriaxone) plus IV albumin (1.5 g/kg day 1, 1.0 g/kg day 3) to prevent hepatorenal syndrome.",
        "choices": ["Secondary peritonitis treated with oral metronidazole", "Spontaneous bacterial peritonitis treated with IV cefotaxime/ceftriaxone plus albumin", "Hepatic encephalopathy treated with lactulose alone", "Acute cholecystitis"],
        "answer_idx": 1,
    },
]


# ---------------------------------------------------------------------------
# 2. Online HF Dataset Loaders (with Graceful Offline Fallbacks)
# ---------------------------------------------------------------------------


def _stream_hf_medical(
    max_train: int = 3000,
    max_val: int = 300,
    max_qa: int = 200,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Stream open clinical medical QA & reasoning datasets from Hugging Face."""
    from datasets import load_dataset

    rng = random.Random(seed)
    collected_text: list[dict[str, Any]] = []
    collected_qa: list[dict[str, Any]] = []

    # Source 1: openlifescienceai/medmcqa (clean clinical 4-option MCQA + expert explanations!)
    try:
        ds = load_dataset("openlifescienceai/medmcqa", split="train", streaming=True)
        for row in ds:
            q = (row.get("question") or "").strip()
            exp = (row.get("exp") or "").strip()
            opts = [str(row.get(k) or "").strip() for k in ("opa", "opb", "opc", "opd")]
            cop = row.get("cop")
            if not q or not all(opts) or cop not in (0, 1, 2, 3):
                continue
            ans_txt = opts[int(cop)]
            subj = (row.get("subject_name") or "Medicine").strip()
            if len(exp) >= 40:
                collected_text.append(
                    {
                        "source": f"medmcqa:{subj}",
                        "prompt": f"Clinical Medicine ({subj}): {q}",
                        "response": f"Correct answer: {ans_txt}.\nExplanation: {exp}",
                    }
                )
            if len(collected_qa) < max_qa * 2:
                collected_qa.append(
                    {
                        "source": f"medmcqa:{subj}",
                        "prompt": f"Clinical Medicine ({subj}): {q}",
                        "choices": opts,
                        "answer_idx": int(cop),
                    }
                )
            if len(collected_text) >= int((max_train + max_val) * 0.7):
                break
        print(f"[Forge] Loaded {len(collected_text)} clinical pairs + {len(collected_qa)} MCQA from medmcqa", flush=True)
    except Exception as e:
        print(f"[Forge] Note: medmcqa unavailable ({e}); trying fallback sources.", flush=True)

    # Source 2: qiaojin/PubMedQA (pqa_artificial / pqa_labeled)
    try:
        ds2 = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train", streaming=True)
        n_pm = 0
        for row in ds2:
            q = (row.get("question") or "").strip()
            long_ans = (row.get("long_answer") or "").strip()
            dec = (row.get("final_decision") or "").strip()
            if not q or len(long_ans) < 40:
                continue
            collected_text.append(
                {
                    "source": "pubmedqa",
                    "prompt": f"Biomedical Evidence Question: {q}",
                    "response": f"Conclusion ({dec}): {long_ans}",
                }
            )
            n_pm += 1
            if len(collected_text) >= max_train + max_val:
                break
        print(f"[Forge] Loaded {n_pm} clinical evidence pairs from PubMedQA", flush=True)
    except Exception as e:
        print(f"[Forge] Note: PubMedQA unavailable ({e}).", flush=True)

    # Deduplicate & strictly isolate train / val splits
    seen: set[str] = set()
    uniq: list[dict[str, Any]] = []
    for item in collected_text:
        h = hashlib.sha1(item["prompt"].encode("utf-8")).hexdigest()[:12]
        if h not in seen:
            seen.add(h)
            uniq.append(item)

    rng.shuffle(uniq)
    if len(uniq) < 20:
        # Offline / fallback synthesis from built-in curated clinical cases
        uniq = [
            {"source": "builtin_clinical", "prompt": x["prompt"], "response": x["response"]}
            for x in _BUILTIN_MEDICAL_SEEDS
        ]
    n_val = min(max_val, max(2, len(uniq) // 8))
    val_rows = uniq[:n_val]
    train_rows = uniq[n_val : n_val + max_train]

    # Ensure MCQA eval set does NOT overlap with train prompts
    train_prompts = {r["prompt"] for r in train_rows}
    qa_clean = [q for q in collected_qa if q["prompt"] not in train_prompts]
    rng.shuffle(qa_clean)
    qa_rows = qa_clean[:max_qa]
    if len(qa_rows) < 5:
        qa_rows = [
            {
                "source": "builtin_clinical",
                "prompt": x["prompt"],
                "choices": x["choices"],
                "answer_idx": x["answer_idx"],
            }
            for x in _BUILTIN_MEDICAL_SEEDS
        ]
    return train_rows, val_rows, qa_rows


def _stream_hf_anchors(max_anchors: int = 240, seed: int = 123) -> list[dict[str, Any]]:
    """Collect diverse non-medical general EN + Python + Logic anchors for Gate 5 zero-drift lock."""
    rows = list(_BUILTIN_ANCHORS)
    try:
        from datasets import load_dataset

        ds_edu = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        n_edu = 0
        med_ban = ("patient", "diagnosis", "clinical", "symptom", "pharmacology", "hospital", "dosage", "therapy", "disease")
        for r in ds_edu:
            txt = (r.get("text") or "").strip()
            if len(txt) < 300 or len(txt) > 1600:
                continue
            low = txt.lower()
            if any(w in low for w in med_ban):
                continue
            split_at = txt.find(". ", 80)
            if split_at < 0:
                continue
            rows.append(
                {
                    "domain": "general_en",
                    "prompt": f"Continue and explain the following topic clearly:\n{txt[: split_at + 1]}",
                    "response": txt[split_at + 2 :].strip()[:900],
                }
            )
            n_edu += 1
            if n_edu >= max_anchors // 2:
                break
        print(f"[Forge] Loaded {n_edu} non-medical general anchors from FineWeb-Edu", flush=True)
    except Exception as e:
        print(f"[Forge] Note: FineWeb-Edu anchors unavailable ({e}); using built-in anchor suite.", flush=True)

    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows[:max_anchors]


# ---------------------------------------------------------------------------
# 3. Tier-2 Episodic + Surprise-Reflex Conditioning Suite Synthesizer
# ---------------------------------------------------------------------------

_FILLER_TOPICS = (
    "observability pipeline", "storage tiering", "compiler backend", "coastal hydrology",
    "packet scheduling", "query planner", "distributed consensus", "embedded firmware",
    "optical metrology", "geothermal modeling", "container networking", "supply-chain routing",
    "battery thermal control", "acoustic signal processing", "satellite ephemeris", "robotics kinematics",
)
_FILLER_REGIONS = (
    "us-west-2", "eu-central-1", "ap-northeast-1", "sa-east-1", "ca-central-1", "me-south-1",
    "nordic-grid-4", "pacific-rim-7", "alpine-basin-2", "atlantic-shelf-9",
)
_FILLER_VERBS = (
    "rebalanced", "benchmarked", "audited", "calibrated", "partitioned", "archived",
    "profiled", "reconciled", "validated", "throttled", "compacted", "instrumented",
)
_FILLER_ARTIFACTS = (
    "latency histograms", "columnar snapshots", "ring-buffer counters", "tidal gauges",
    "branch predictors", "checksum manifests", "thermal gradients", "routing tables",
    "checkpoint deltas", "spectral envelopes", "bloom indexes", "queue watermarks",
)
_FILLER_FN_NAMES = (
    "rolling_mean", "ema_filter", "clamp_window", "bucket_drain", "prefix_delta",
    "window_median", "ring_append", "decay_weight", "rate_budget", "merge_spans",
)


def _synth_unique_filler_sentence(rng: random.Random, anchors_pool: Sequence[dict[str, Any]]) -> str:
    """Generate a non-repeating background paragraph (mixing real anchor prose + procedural specs/code).

    Prevents Tier-2 EpisodicSlotBank from shortcutting onto a fixed set of repeated boilerplate fillers!
    """
    roll = rng.random()
    if anchors_pool and roll < 0.45:
        anc = rng.choice(anchors_pool)
        txt = f"{str(anc.get('prompt', '')).strip()} {str(anc.get('response', '')).strip()}".strip()
        if len(txt) > 120:
            # Slice a random contiguous segment so even anchor paragraphs vary across examples
            max_start = max(0, len(txt) - 180)
            start = rng.randint(0, max_start) if max_start > 0 else 0
            seg = txt[start : start + rng.randint(140, 260)].strip()
            if seg:
                return f"[Archive Note #{rng.randint(100, 9999)}] {seg}\n"
    if roll < 0.78:
        topic = rng.choice(_FILLER_TOPICS)
        region = rng.choice(_FILLER_REGIONS)
        verb = rng.choice(_FILLER_VERBS)
        art = rng.choice(_FILLER_ARTIFACTS)
        yr = rng.randint(2021, 2027)
        qtr = rng.randint(1, 4)
        p99 = round(rng.uniform(1.4, 98.5), 1)
        ratio = rng.randint(12, 94)
        return (
            f"In Q{qtr} {yr}, the {topic} review for {region} {verb} {art} across "
            f"{rng.randint(3, 48)} shards (p99={p99} ms, utilization={ratio}%).\n"
        )
    fn = rng.choice(_FILLER_FN_NAMES)
    k = rng.randint(2, 16)
    alpha = round(rng.uniform(0.05, 0.95), 2)
    return (
        f"def {fn}_{rng.randint(10, 99)}(vals: list[float], k: int = {k}) -> float:\n"
        f"    acc = 0.0\n"
        f"    for x in vals[-k:]:\n"
        f"        acc = {alpha} * acc + {round(1.0 - alpha, 2)} * x\n"
        f"    return acc\n"
    )


def _make_long_filler(
    rng: random.Random,
    min_chars: int,
    inject_noise: bool = True,
    anchors_pool: Sequence[dict[str, Any]] = (),
) -> str:
    parts: list[str] = []
    tot = 0
    while tot < min_chars:
        if inject_noise and rng.random() < 0.22:
            s = _rand_noise_block(rng)
        else:
            s = _synth_unique_filler_sentence(rng, anchors_pool)
        parts.append(s)
        tot += len(s)
    return "".join(parts)

_SYL = ("ZEL", "KAX", "VOR", "MIN", "TOR", "QEN", "DRA", "SYL", "FEX", "NAR", "WEX", "RAX", "VEN", "KOR", "TAL", "ZUN")
_PROJECTS = ("Falcon", "Orion", "Aegis", "Helios", "Cinder", "Atlas", "Vanguard", "Polaris", "Kepler", "Nimbus")
_TEAMS = ("Systems-Alpha", "Infra-Beta", "Core-Gamma", "Security-Delta", "Data-Sigma", "Runtime-Omega")
_LEADS = ("Dr. Elena Vance", "Marcus Chen", "Priya Nair", "Tomasz Kowalski", "Hannah Sato", "David Okafor")
_FIELDS = ("gateway_port", "vault_passkey", "staging_cluster", "signing_key_id", "webhook_route", "backup_region")


def _rand_code(rng: random.Random) -> str:
    return f"{rng.choice(_SYL)}-{rng.choice(_SYL)}-{rng.randint(1000, 9999)}"


def _rand_noise_block(rng: random.Random) -> str:
    """High-surprise meaningless distractor block to train anti-distractor filtering (`w_sal`)."""
    h1 = f"{rng.getrandbits(64):016x}"
    h2 = f"{rng.getrandbits(64):016x}"
    return f"[TELEMETRY_NOISE trace={h1} checksum={h2} shard=z{rng.randint(10,99)}q{rng.randint(10,99)}] "


_CHAT_DISTRACTORS: tuple[tuple[str, str], ...] = (
    ("How do I inspect open file descriptors on Linux?", "Run `lsof -p <pid>` or list `/proc/<pid>/fd` to inspect active handles."),
    ("Why did Postgres autovacuum fall behind on our events table?", "Long idle-in-transaction sessions pin the xmin horizon and block dead-tuple cleanup."),
    ("What HTTP status should a rate limiter return?", "Return HTTP 429 Too Many Requests along with a `Retry-After` header."),
    ("Why prefer zstd over gzip for shard archives?", "Zstd delivers comparable compression ratios with 3x to 5x faster decompression."),
    ("How does TCP slow start ramp congestion window?", "It doubles cwnd each RTT until hitting ssthresh or detecting packet loss."),
    ("How do bloom filters reduce random disk reads?", "They reject absent keys in RAM with zero false negatives before touching SSTables."),
    ("What causes Python GIL contention in worker threads?", "CPU-bound bytecode loops serialize on the GIL; offload heavy math to C extensions or separate processes."),
    ("How do I check disk await latency on Linux?", "Run `iostat -xz 1` and monitor await, queue depth, and device utilization."),
)


def _make_chat_filler(rng: random.Random, min_chars: int, anchors_pool: Sequence[dict[str, Any]] = ()) -> str:
    parts: list[str] = []
    tot = 0
    step = 0
    while tot < min_chars:
        if step % 3 == 0:
            if anchors_pool and rng.random() < 0.65:
                anc = rng.choice(anchors_pool)
                u = str(anc.get("prompt", "")).strip()[:160]
                a = str(anc.get("response", "")).strip()[:200]
            else:
                u, a = rng.choice(_CHAT_DISTRACTORS)
            s = f"User: {u}\nAssistant: {a}\n"
        elif step % 3 == 1:
            s = f"User: Quick ops log check: {_rand_noise_block(rng).strip()}\nAssistant: Logged digest #{rng.randint(100, 999)}.\n"
        else:
            s = f"User: File note: {_synth_unique_filler_sentence(rng, anchors_pool).strip()}\nAssistant: Archived.\n"
        parts.append(s)
        tot += len(s)
        step += 1
    return "".join(parts)


def build_tier2_episodic_examples(
    n_examples: int = 2000,
    *,
    filler_chars: int = 3000,
    seed: int = 2026,
    general_anchors: Optional[list[dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """Synthesize the 6-family Tier-2 Episodic + Surprise-Reflex conditioning suite.

    Families (strictly exceeding QSA training blindfold `W_train=256` tokens!):
      0. Natural multi-turn chat overwrite (realistic dialogue turns + mid-chat correction)
      1. Ops/Slack conflict overwrite (initial log -> filler+noise -> Slack revocation -> filler -> query)
      2. 2-Hop associative retrieval (Project -> Team -> Lead across distant chunks)
      3. High-surprise distractor resistance (dense telemetry hex hashes -> trains `w_sal` filtering)
      4. Unanswerable honest abstention (asks about a field never mentioned -> calibrates `b_sink`)
      5. General anchor replay (preserves untouched coding/science/logic fluency as `gate_out` opens)
    """
    rng = random.Random(seed)
    anchors_pool = list(general_anchors) if general_anchors else list(_BUILTIN_ANCHORS)
    rows: list[dict[str, Any]] = []

    for i in range(n_examples):
        kind = i % 6
        if kind == 0:
            # Family 0: Natural multi-turn chat conflict overwrite
            proj = rng.choice(_PROJECTS)
            fld, aux_fld = rng.sample(_FIELDS, 2)
            old_v = _rand_code(rng)
            new_v = _rand_code(rng)
            aux_v = _rand_code(rng)
            while new_v == old_v:
                new_v = _rand_code(rng)
            c1 = _make_chat_filler(rng, filler_chars // 2, anchors_pool=anchors_pool)
            c2 = _make_chat_filler(rng, filler_chars, anchors_pool=anchors_pool)
            prompt = (
                f"User: Hey, please remember for Project {proj}: our {fld} is `{old_v}` and backup {aux_fld} is `{aux_v}`.\n"
                f"Assistant: Got it — saved Project {proj} {fld} `{old_v}` and {aux_fld} `{aux_v}`.\n"
                f"{c1}"
                f"User: Quick update on Project {proj}: we rotated {fld} from `{old_v}` to `{new_v}`.\n"
                f"Assistant: Updated — Project {proj}'s active {fld} is now `{new_v}`.\n"
                f"{c2}"
                f"User: What is the latest {fld} for Project {proj}?"
            )
            resp = rng.choice((
                f"For Project {proj}, the updated {fld} is `{new_v}`.",
                f"`{new_v}` is now the latest {fld} for Project {proj} (superseding `{old_v}`).",
                f"Project {proj} currently uses `{new_v}` for {fld}.",
            ))
            rows.append({"family": "chat_overwrite", "prompt": prompt, "response": resp, "anchor_answer": new_v})

        elif kind == 1:
            # Family 1: Ops/Slack conflict overwrite
            proj = rng.choice(_PROJECTS)
            fld = rng.choice(_FIELDS)
            old_v = _rand_code(rng)
            new_v = _rand_code(rng)
            while new_v == old_v:
                new_v = _rand_code(rng)
            f1 = _make_long_filler(rng, filler_chars // 2, inject_noise=True, anchors_pool=anchors_pool)
            f2 = _make_long_filler(rng, filler_chars, inject_noise=True, anchors_pool=anchors_pool)
            prompt = (
                f"Ops Log — Project {proj}: Initial deployment sets {fld} to {old_v}.\n"
                f"{f1}\n"
                f"Slack Update from DevOps: Scratch the earlier note for Project {proj}; "
                f"we rotated {fld} to {new_v} (the old value {old_v} is revoked).\n"
                f"{f2}\n"
                f"Question: What is the current active {fld} for Project {proj}?"
            )
            resp = rng.choice((
                f"The current active {fld} for Project {proj} is {new_v}.",
                f"{new_v} is the active {fld} for Project {proj} after revoking {old_v}.",
                f"Project {proj}'s rotated {fld} is {new_v}.",
            ))
            rows.append({"family": "conflict_overwrite", "prompt": prompt, "response": resp, "anchor_answer": new_v})

        elif kind == 2:
            # Family 2: 2-Hop associative retrieval (A -> B ... filler ... B -> C ... filler ... Ask A -> C)
            proj = rng.choice(_PROJECTS)
            team = rng.choice(_TEAMS)
            lead = rng.choice(_LEADS)
            f1 = _make_long_filler(rng, filler_chars // 2, inject_noise=True, anchors_pool=anchors_pool)
            f2 = _make_long_filler(rng, filler_chars, inject_noise=True, anchors_pool=anchors_pool)
            prompt = (
                f"Architecture Note: Ownership of Project {proj} has been assigned to {team}.\n"
                f"{f1}\n"
                f"Directory Update: {lead} is now the engineering lead for {team}.\n"
                f"{f2}\n"
                f"Question: Who is the engineering lead responsible for Project {proj}?"
            )
            resp = rng.choice((
                f"{lead} leads {team}, which owns Project {proj}.",
                f"The engineering lead responsible for Project {proj} is {lead} (via {team}).",
                f"Project {proj} is led by {lead}.",
            ))
            rows.append({"family": "two_hop", "prompt": prompt, "response": resp, "anchor_answer": lead})

        elif kind == 3:
            # Family 3: High-surprise distractor resistance + exact long-range binding
            proj = rng.choice(_PROJECTS)
            fld = rng.choice(_FIELDS)
            val = _rand_code(rng)
            f_heavy = _make_long_filler(rng, int(filler_chars * 1.2), inject_noise=True, anchors_pool=anchors_pool)
            prompt = (
                f"Spec Memo: For Project {proj}, the verified {fld} is {val}.\n"
                f"{f_heavy}\n"
                f"Question: Ignoring telemetry noise traces, what is the verified {fld} for Project {proj}?"
            )
            resp = rng.choice((
                f"The verified {fld} for Project {proj} is {val}.",
                f"For Project {proj}, {fld} is verified as {val}.",
                f"{val} is the verified {fld} for Project {proj}.",
            ))
            rows.append({"family": "anti_distractor_recall", "prompt": prompt, "response": resp, "anchor_answer": val})

        elif kind == 4:
            # Family 4: Unanswerable honest abstention (calibrates b_sink silence!)
            proj = rng.choice(_PROJECTS)
            present_f, missing_f = rng.sample(_FIELDS, 2)
            val = _rand_code(rng)
            f1 = _make_long_filler(rng, filler_chars, inject_noise=True, anchors_pool=anchors_pool)
            prompt = (
                f"Spec Memo: For Project {proj}, only {present_f} = {val} has been finalized so far.\n"
                f"{f1}\n"
                f"Question: What is the {missing_f} for Project {proj}?"
            )
            resp = rng.choice((
                f"The provided notes do not mention {missing_f} for Project {proj}; only {present_f} is specified.",
                f"I cannot confirm {missing_f} for Project {proj} because the notes do not mention it.",
            ))
            rows.append({"family": "honest_abstention", "prompt": prompt, "response": resp, "anchor_answer": "do not mention"})

        else:
            # Family 5: General anchor replay (keeps b_sink clean & base knowledge zero-degraded)
            anc = rng.choice(anchors_pool)
            rows.append(
                {
                    "family": "general_replay",
                    "prompt": str(anc["prompt"]),
                    "response": str(anc["response"]),
                }
            )

    return rows


_DEFAULT_PERSONAL_FACTS = """# Personal Facts & Project Rules for Milestone 2 Sleep Consolidation
# Format: Question => Answer   (or plain declarative statements)
What is our internal deployment codename and gateway port? => Our internal deployment codename is PROJECT-FALCON-5183 running on gateway port 9443.
What is our team coding rule before pushing any PR? => Always run pytest -q and verify zero anchor drift before pushing to feat/dcpa-v6-brain.
What is my preferred Python style for configuration contracts? => Use frozen dataclasses with explicit type annotations and strict __post_init__ validation.
"""


def main() -> None:
    ap = argparse.ArgumentParser(description="Build all datasets for DCPA-Qwen4 T0 Colab Grafting")
    ap.add_argument("--out-dir", type=str, required=True, help="Output directory (e.g. /content/drive/MyDrive/dcpa_v6/qwen4/data)")
    ap.add_argument("--offline", action="store_true", help="Skip Hugging Face downloads and build fast offline datasets")
    ap.add_argument("--tier2-only", action="store_true", help="Refresh ONLY episodic_tier2_train/val.jsonl (keeps existing medical/anchors/personal_facts untouched)")
    ap.add_argument("--max-med-train", type=int, default=2400)
    ap.add_argument("--max-med-val", type=int, default=240)
    ap.add_argument("--max-med-qa", type=int, default=120)
    ap.add_argument("--max-anchors", type=int, default=160)
    ap.add_argument("--tier2-train", type=int, default=2000)
    ap.add_argument("--tier2-val", type=int, default=160)
    ap.add_argument("--tier2-filler-chars", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.tier2_only:
        anc_path = out / "anchors_general.jsonl"
        anchors_loaded: list[dict[str, Any]] = []
        if anc_path.is_file():
            with anc_path.open("r", encoding="utf-8", newline="\n") as _af:
                for ln in _af:
                    if ln.strip():
                        anchors_loaded.append(json.loads(ln))
        t2_train = build_tier2_episodic_examples(
            args.tier2_train, filler_chars=args.tier2_filler_chars, seed=args.seed + 10, general_anchors=anchors_loaded or None
        )
        t2_val = build_tier2_episodic_examples(
            args.tier2_val, filler_chars=args.tier2_filler_chars, seed=args.seed + 99, general_anchors=anchors_loaded or None
        )
        n_t2t = _atomic_write_jsonl(out / "episodic_tier2_train.jsonl", t2_train)
        n_t2v = _atomic_write_jsonl(out / "episodic_tier2_val.jsonl", t2_val)
        print(
            json.dumps(
                {
                    "out_dir": str(out),
                    "tier2_only": True,
                    "episodic_tier2_train": n_t2t,
                    "episodic_tier2_val": n_t2v,
                    "filler_chars": int(args.tier2_filler_chars),
                },
                indent=2,
            ),
            flush=True,
        )
        return

    # 1. Medical Domain PoC dataset
    if args.offline:
        med_all = [{"source": "builtin_clinical", "prompt": x["prompt"], "response": x["response"]} for x in _BUILTIN_MEDICAL_SEEDS]
        med_train, med_val = med_all[:7], med_all[7:]
        med_qa = [{"source": "builtin_clinical", "prompt": x["prompt"], "choices": x["choices"], "answer_idx": x["answer_idx"]} for x in _BUILTIN_MEDICAL_SEEDS]
        anchors = list(_BUILTIN_ANCHORS)
    else:
        med_train, med_val, med_qa = _stream_hf_medical(
            max_train=args.max_med_train, max_val=args.max_med_val, max_qa=args.max_med_qa, seed=args.seed
        )
        anchors = _stream_hf_anchors(max_anchors=args.max_anchors, seed=args.seed + 1)

    n_mt = _atomic_write_jsonl(out / "medical_train.jsonl", med_train)
    n_mv = _atomic_write_jsonl(out / "medical_val.jsonl", med_val)
    n_mq = _atomic_write_jsonl(out / "medical_eval_qa.jsonl", med_qa)
    n_an = _atomic_write_jsonl(out / "anchors_general.jsonl", anchors)
    n_bp = _atomic_write_jsonl(out / "borderline_med_python.jsonl", _BORDERLINE_MED_PYTHON)

    # 2. Tier-2 Episodic + Surprise-Reflex 6-family dataset
    t2_train = build_tier2_episodic_examples(
        args.tier2_train, filler_chars=args.tier2_filler_chars, seed=args.seed + 10, general_anchors=anchors
    )
    t2_val = build_tier2_episodic_examples(
        args.tier2_val, filler_chars=args.tier2_filler_chars, seed=args.seed + 99, general_anchors=anchors
    )
    n_t2t = _atomic_write_jsonl(out / "episodic_tier2_train.jsonl", t2_train)
    n_t2v = _atomic_write_jsonl(out / "episodic_tier2_val.jsonl", t2_val)

    # 3. Starter personal_facts.txt (do not overwrite if user already customized it)
    facts_p = out / "personal_facts.txt"
    if not facts_p.exists():
        _atomic_write_text(facts_p, _DEFAULT_PERSONAL_FACTS)

    summary = {
        "out_dir": str(out),
        "offline": bool(args.offline),
        "medical_train": n_mt,
        "medical_val": n_mv,
        "medical_eval_qa": n_mq,
        "anchors_general": n_an,
        "borderline_med_python": n_bp,
        "episodic_tier2_train": n_t2t,
        "episodic_tier2_val": n_t2v,
        "personal_facts": str(facts_p),
    }
    _atomic_write_text(out / "manifest.json", json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
