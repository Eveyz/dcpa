#!/usr/bin/env python3
"""Direction 1 Falsification Suite (`train/falsify_direction1.py`).

Three cheap, pre-registered experiments that decide whether the Platonic Concept Router
(Good-View LeJEPA post-training) is worth any GPU at all. NOTHING is trained on Qwen here
except (optionally) missing LoRA baselines; all experiments reuse the archived
`medical/finance/legal_expert` DCPA packs and `lora_{domain}` baselines.

  Exp 1 — Does the problem exist? (statistical power)
      Large held-out MCQA sets (MedMCQA dev, CaseHOLD test, FiQA-SA test + FinGPT-headline test),
      per-item paired results for: Bare, DCPA single pack (== oracle-routed 3-in-1), DCPA 3-in-1
      with the v1.0 NTP Pass-1 probe. McNemar exact test + paired bootstrap CI.
  Exp 2 — Do off-the-shelf routers already fix it?
      TF-IDF softmax regression and a FROZEN pretrained encoder (`multilingual-e5-small`) linear
      probe, used as hard sequence routers in front of the same 3 packs. Compared to the oracle
      router (upper bound) and the v1.0 probe. Routing accuracy, held-out FPR on general anchors /
      adversarial MCQA format traps / borderline Python, cross-format & EN<->ZH routing recall.
  Exp 3 — Is DCPA's zero-drift advantage unique?
      Classifier-gated LoRA (router -> mount `lora_{domain}` or run the bare base) vs DCPA packs,
      on both domain accuracy and exact drift on held-out negatives.

Router outcomes are computed EXACTLY by lookup: a hard router either stays silent (== Bare) or
picks one pack (== that single pack mounted), so each item only needs the configs actually chosen.

Pre-registered decision rules (also printed in the report):
  R1  Interference is real on domain d  iff  acc(3in1_probe) - acc(single) <= -2pp AND McNemar p < 0.05.
  R2  A pack helps on domain d          iff  acc(single) - acc(bare) > 0 AND McNemar p < 0.05.
  R3  Router r "recovers" domain d      iff  acc(r) - acc(oracle) >= -1pp AND NOT (p < 0.05 with acc(r) < acc(oracle)).
  R4  LeJEPA post-training is warranted iff  R1 holds somewhere AND neither frozen router recovers all
      domains with held-out negative FPR <= 1%.
  R5  DCPA zero-drift is NOT unique     iff  gated-LoRA (same router) is not significantly worse than DCPA
      single on every domain (p >= 0.05 or higher) — its drift is exactly 0 whenever the router is silent.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "dcpa-train-py")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dcpa.platonic_jepa import PlatonicTextEncoder, extract_causal_user_prompt
from dcpa.qwen4_graft import (
    DCPA_Qwen4_GraftWrapper,
    amp_autocast,
    atomic_write_text,
    format_qwen4_chat_prompt,
    load_qwen4_plugin_safetensors,
    save_qwen4_plugin_safetensors,
    train_qwen4_plugin,
)
from train.train_qwen4_t0 import _load_model_from_args, load_jsonl, tokenize_qa_batches
from train.train_skill_packs_bench import MultiLoRAMountContext, StandardLoRAPack, train_standard_lora_baseline

DOMAINS: tuple[str, ...] = ("medical", "finance", "legal")
CLASSES: tuple[str, ...] = ("general",) + DOMAINS
PACK_ID: dict[str, str] = {d: f"{d}_expert" for d in DOMAINS}


def _norm_hash(text: str) -> str:
    return hashlib.sha1(" ".join(str(text).lower().split()).encode("utf-8", errors="ignore")).hexdigest()[:16]


def _split_by_hash(rows: Sequence[dict[str, Any]], key: str = "prompt") -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic 50/50 split (router-train half, held-out eval half)."""
    a: list[dict[str, Any]] = []
    b: list[dict[str, Any]] = []
    for r in rows:
        (a if int(_norm_hash(str(r.get(key, "")))[:4], 16) % 2 == 0 else b).append(r)
    if not a or not b:
        half = max(1, len(rows) // 2)
        return list(rows[:half]), list(rows[half:]) or list(rows[:half])
    return a, b


# ---------------------------------------------------------------------------
# 1. Statistics (pure python / torch, no scipy)
# ---------------------------------------------------------------------------


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, center - half), min(1.0, center + half))


def mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar test on discordant counts `b`, `c`."""
    n = int(b) + int(c)
    if n == 0:
        return 1.0
    k = min(int(b), int(c))
    log_half = n * math.log(0.5)
    cdf = 0.0
    for i in range(k + 1):
        cdf += math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half)
    return float(min(1.0, 2.0 * cdf))


def paired_compare(a: Sequence[int], b: Sequence[int], *, n_boot: int = 2000, seed: int = 0) -> dict[str, float]:
    """Compare per-item correctness `b` (treatment) vs `a` (reference) on the SAME items."""
    n = len(a)
    if n == 0 or n != len(b):
        return {"n": float(n), "acc_a": 0.0, "acc_b": 0.0, "diff": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "b_gain": 0.0, "c_loss": 0.0, "p": 1.0}
    ta = torch.tensor(list(a), dtype=torch.float32)
    tb = torch.tensor(list(b), dtype=torch.float32)
    d = tb - ta
    g = torch.Generator().manual_seed(int(seed))
    idx = torch.randint(0, n, (int(n_boot), n), generator=g)
    boots = d[idx].mean(dim=1).sort().values
    gain = int(((tb == 1) & (ta == 0)).sum().item())
    loss = int(((tb == 0) & (ta == 1)).sum().item())
    return {
        "n": float(n),
        "acc_a": float(ta.mean().item()),
        "acc_b": float(tb.mean().item()),
        "diff": float(d.mean().item()),
        "ci_lo": float(boots[int(0.025 * n_boot)].item()),
        "ci_hi": float(boots[max(0, int(0.975 * n_boot) - 1)].item()),
        "b_gain": float(gain),
        "c_loss": float(loss),
        "p": mcnemar_exact_p(gain, loss),
    }


# ---------------------------------------------------------------------------
# 2. Large Held-Out Eval Sets (Exp 1 statistical power)
# ---------------------------------------------------------------------------


def build_large_eval_sets(
    data_dir: str | Path,
    *,
    max_per_domain: int = 1500,
    offline: bool = False,
    seed: int = 7,
) -> dict[str, int]:
    """Write `falsify_{domain}_eval.jsonl` (prompt/choices/answer_idx/domain), hash-deduped against `{domain}_train.jsonl`."""
    d = Path(data_dir)
    rng = random.Random(int(seed))
    from data.build_skill_packs_data import (
        _format_casehold_prompt,
        _format_fin_headline_prompt,
        _format_fin_sentiment_prompt,
    )

    out_counts: dict[str, int] = {}
    for dom in DOMAINS:
        train_p = d / f"{dom}_train.jsonl"
        train_h = {_norm_hash(r.get("prompt", "")) for r in (load_jsonl(train_p) if train_p.is_file() else [])}
        rows: list[dict[str, Any]] = []

        if offline:
            qp = d / f"{dom}_eval_qa.jsonl"
            rows = [dict(r) for r in (load_jsonl(qp) if qp.is_file() else [])]
            print(f"[Falsify:Data] OFFLINE mode: reusing {len(rows)} {dom}_eval_qa rows (NO train dedupe; smoke only!)", flush=True)
        else:
            from datasets import load_dataset

            if dom == "medical":
                ds = load_dataset("openlifescienceai/medmcqa", split="validation")
                for r in ds:
                    q = str(r.get("question") or "").strip()
                    opts = [str(r.get(k) or "").strip() for k in ("opa", "opb", "opc", "opd")]
                    cop = r.get("cop")
                    if not q or not all(opts) or cop not in (0, 1, 2, 3):
                        continue
                    subj = str(r.get("subject_name") or "Medicine").strip()
                    rows.append({"source": f"medmcqa_dev:{subj}", "prompt": f"Clinical Medicine ({subj}): {q}", "choices": opts, "answer_idx": int(cop)})
            elif dom == "legal":
                ds = load_dataset("coastalcph/lex_glue", "case_hold", split="test")
                for r in ds:
                    ctx = str(r.get("context") or "").strip()
                    endings = list(r.get("endings") or [])
                    lbl = r.get("label")
                    if not ctx or len(endings) != 5 or lbl not in (0, 1, 2, 3, 4):
                        continue
                    prompt, choices = _format_casehold_prompt(ctx, endings)
                    rows.append({"source": "casehold_test", "prompt": prompt, "choices": choices, "answer_idx": int(lbl)})
            else:
                try:
                    ds_f = load_dataset("ChanceFocus/flare-fiqasa", split="test")
                    for r in ds_f:
                        txt = str(r.get("text") or "").strip()
                        ans = str(r.get("answer") or "").strip().lower()
                        if txt and ans in ("negative", "neutral", "positive"):
                            ch = ["negative", "neutral", "positive"]
                            rows.append({"source": "fiqasa_test", "prompt": _format_fin_sentiment_prompt(txt), "choices": ch, "answer_idx": ch.index(ans)})
                except Exception as e:
                    print(f"[Falsify:Data] flare-fiqasa unavailable ({e})", flush=True)
                try:
                    ds_h = load_dataset("FinGPT/fingpt-headline", split="test", streaming=True)
                    n_h = 0
                    for r in ds_h:
                        inp = str(r.get("input") or "").strip()
                        instr = str(r.get("instruction") or "").strip()
                        out = str(r.get("output") or "").strip()
                        if not inp or not instr or out not in ("Yes", "No"):
                            continue
                        rows.append({"source": "fingpt_headline_test", "prompt": _format_fin_headline_prompt(instr, inp), "choices": ["Yes", "No"], "answer_idx": 0 if out == "Yes" else 1})
                        n_h += 1
                        if n_h >= max_per_domain * 3:
                            break
                except Exception as e:
                    print(f"[Falsify:Data] fingpt-headline test unavailable ({e})", flush=True)

            # Strict dedupe vs train + within-set duplicates
            seen: set[str] = set()
            clean: list[dict[str, Any]] = []
            n_leak = 0
            for r in rows:
                h = _norm_hash(r["prompt"])
                if h in train_h:
                    n_leak += 1
                    continue
                if h in seen:
                    continue
                seen.add(h)
                clean.append(r)
            print(f"[Falsify:Data] {dom}: {len(rows)} raw -> {len(clean)} after dedupe ({n_leak} train-overlap removed)", flush=True)
            rows = clean

        # Keep all FiQA-SA (small, 3-way) first for finance, then fill with headline; random sample otherwise
        if dom == "finance" and not offline:
            fq = [r for r in rows if r["source"] == "fiqasa_test"]
            hl = [r for r in rows if r["source"] != "fiqasa_test"]
            rng.shuffle(hl)
            rows = fq + hl
            rows = rows[: max_per_domain if max_per_domain > 0 else len(rows)]
        else:
            rng.shuffle(rows)
            if max_per_domain > 0:
                rows = rows[:max_per_domain]
        for r in rows:
            r["domain"] = dom
        out_p = d / f"falsify_{dom}_eval.jsonl"
        with out_p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        out_counts[dom] = len(rows)
    (d / "falsify_eval_manifest.json").write_text(json.dumps({"offline": offline, "counts": out_counts}, indent=2), encoding="utf-8")
    print(f"[Falsify:Data] Wrote large eval sets: {out_counts}", flush=True)
    return out_counts


# ---------------------------------------------------------------------------
# 3. Off-the-Shelf Routers (Exp 2): TF-IDF softmax & Frozen-Encoder linear probe
# ---------------------------------------------------------------------------


_TOK_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]")


class _SoftmaxRouterBase:
    """Hard sequence router: argmax over (general, medical, finance, legal); `general` => silent."""

    name: str = "router"

    def __init__(self, *, min_confidence: float = 0.0) -> None:
        self.min_confidence = float(min_confidence)

    def predict_proba(self, texts: Sequence[str]) -> torch.Tensor:  # pragma: no cover - abstract
        raise NotImplementedError

    def predict_domain(self, texts: Sequence[str]) -> list[str]:
        if not texts:
            return []
        probs = self.predict_proba([extract_causal_user_prompt(t) for t in texts])
        out: list[str] = []
        for row in probs:
            j = int(row.argmax().item())
            if j == 0 or float(row[j].item()) < self.min_confidence:
                out.append("general")
            else:
                out.append(CLASSES[j])
        return out

    def route_texts(self, texts: Sequence[str], *, pack_order: Sequence[str]) -> dict[str, Any]:
        """Wrapper-compatible interface (`DCPA_Qwen4_GraftWrapper.attach_platonic_router`)."""
        doms = self.predict_domain(texts)
        p_ids = list(pack_order)
        elig = torch.zeros((len(texts), len(p_ids)), dtype=torch.bool)
        for i, dmn in enumerate(doms):
            if dmn != "general" and PACK_ID.get(dmn) in p_ids:
                elig[i, p_ids.index(PACK_ID[dmn])] = True
        return {"eligible_mask": elig, "margins": elig.float(), "gates": elig.float(), "embeddings": torch.zeros((len(texts), 1))}

    @staticmethod
    def _fit_softmax(
        x: torch.Tensor,
        y: torch.Tensor,
        *,
        n_classes: int,
        sparse: bool,
        steps: int = 300,
        lr: float = 0.05,
        l2: float = 1e-4,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        d = int(x.shape[1])
        w = torch.zeros((d, n_classes), dtype=torch.float32, requires_grad=True)
        b = torch.zeros((n_classes,), dtype=torch.float32, requires_grad=True)
        counts = torch.bincount(y, minlength=n_classes).float().clamp_min(1.0)
        cls_w = (counts.sum() / (n_classes * counts)).float()
        opt = torch.optim.Adam([w, b], lr=lr)
        for _ in range(int(steps)):
            opt.zero_grad(set_to_none=True)
            logits = (torch.sparse.mm(x, w) if sparse else x @ w) + b
            loss = F.cross_entropy(logits, y, weight=cls_w) + float(l2) * w.pow(2).sum()
            loss.backward()
            opt.step()
        return w.detach(), b.detach()


class TfidfSoftmaxRouter(_SoftmaxRouterBase):
    """Word uni+bigram TF-IDF (sublinear tf, l2-normalized) + class-balanced softmax regression (pure torch)."""

    name = "tfidf_softmax"

    def __init__(self, *, max_features: int = 50000, min_df: int = 2, min_confidence: float = 0.0) -> None:
        super().__init__(min_confidence=min_confidence)
        self.max_features = int(max_features)
        self.min_df = int(min_df)
        self.vocab: dict[str, int] = {}
        self.idf: Optional[torch.Tensor] = None
        self.w: Optional[torch.Tensor] = None
        self.b: Optional[torch.Tensor] = None

    @staticmethod
    def _terms(text: str) -> list[str]:
        toks = _TOK_RE.findall(str(text).lower())
        return toks + [f"{a}__{b}" for a, b in zip(toks, toks[1:])]

    def _vectorize(self, texts: Sequence[str]) -> torch.Tensor:
        assert self.idf is not None
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        for i, t in enumerate(texts):
            tf: dict[int, int] = {}
            for term in self._terms(t):
                j = self.vocab.get(term)
                if j is not None:
                    tf[j] = tf.get(j, 0) + 1
            if not tf:
                continue
            ws = {j: (1.0 + math.log(c)) * float(self.idf[j].item()) for j, c in tf.items()}
            nrm = math.sqrt(sum(v * v for v in ws.values())) or 1.0
            for j, v in ws.items():
                rows.append(i)
                cols.append(j)
                vals.append(v / nrm)
        idx = torch.tensor([rows, cols], dtype=torch.long) if rows else torch.zeros((2, 0), dtype=torch.long)
        return torch.sparse_coo_tensor(idx, torch.tensor(vals, dtype=torch.float32), (len(texts), max(1, len(self.vocab)))).coalesce()

    def fit(self, texts: Sequence[str], labels: Sequence[int]) -> "TfidfSoftmaxRouter":
        clean = [extract_causal_user_prompt(t) for t in texts]
        df: dict[str, int] = {}
        for t in clean:
            for term in set(self._terms(t)):
                df[term] = df.get(term, 0) + 1
        min_df = self.min_df if len(clean) >= 50 else 1
        items = sorted(((c, term) for term, c in df.items() if c >= min_df), reverse=True)[: self.max_features]
        self.vocab = {term: j for j, (_, term) in enumerate(items)}
        n = float(len(clean))
        self.idf = torch.tensor([math.log((1.0 + n) / (1.0 + c)) + 1.0 for c, _ in items], dtype=torch.float32)
        x = self._vectorize(clean)
        y = torch.tensor(list(labels), dtype=torch.long)
        self.w, self.b = self._fit_softmax(x, y, n_classes=len(CLASSES), sparse=True, steps=300, lr=0.5, l2=1e-6)
        return self

    def predict_proba(self, texts: Sequence[str]) -> torch.Tensor:
        assert self.w is not None and self.b is not None
        x = self._vectorize(texts)
        return torch.softmax(torch.sparse.mm(x, self.w) + self.b, dim=-1)


class FrozenEncoderSoftmaxRouter(_SoftmaxRouterBase):
    """FROZEN pretrained sentence encoder (no fine-tuning) + class-balanced softmax linear probe."""

    def __init__(
        self,
        encoder: PlatonicTextEncoder,
        *,
        device: Optional[torch.device | str] = None,
        use_bf16: bool = False,
        min_confidence: float = 0.0,
        name: str = "frozen_encoder_probe",
    ) -> None:
        super().__init__(min_confidence=min_confidence)
        self.encoder = encoder.eval()
        self.device = torch.device(device) if device is not None else next(encoder.parameters()).device
        self.use_bf16 = bool(use_bf16)
        self.name = name
        self.w: Optional[torch.Tensor] = None
        self.b: Optional[torch.Tensor] = None

    def _embed(self, texts: Sequence[str]) -> torch.Tensor:
        return self.encoder.encode_texts(list(texts), batch_size=64, normalize=True, device=self.device, use_bf16=self.use_bf16)

    def fit(self, texts: Sequence[str], labels: Sequence[int]) -> "FrozenEncoderSoftmaxRouter":
        x = self._embed([extract_causal_user_prompt(t) for t in texts])
        y = torch.tensor(list(labels), dtype=torch.long)
        self.w, self.b = self._fit_softmax(x, y, n_classes=len(CLASSES), sparse=False, steps=400, lr=0.05, l2=1e-4)
        return self

    def predict_proba(self, texts: Sequence[str]) -> torch.Tensor:
        assert self.w is not None and self.b is not None
        return torch.softmax(self._embed(texts) @ self.w + self.b, dim=-1)


def collect_router_training_data(
    data_dir: Path,
    *,
    max_per_domain: int = 1500,
) -> tuple[list[str], list[int], dict[str, list[dict[str, Any]]]]:
    """Router train set = domain train prompts + router-train halves of negatives. Returns held-out negatives too."""
    texts: list[str] = []
    labels: list[int] = []
    for j, dom in enumerate(DOMAINS, start=1):
        p = data_dir / f"{dom}_train.jsonl"
        rows = load_jsonl(p)[:max_per_domain] if p.is_file() else []
        texts.extend(str(r["prompt"]) for r in rows if r.get("prompt"))
        labels.extend([j] * sum(1 for r in rows if r.get("prompt")))

    held_out: dict[str, list[dict[str, Any]]] = {}
    for name, fname in (("anchors_general", "anchors_general.jsonl"), ("borderline_python", "borderline_med_python.jsonl")):
        p = data_dir / fname
        rows = [r for r in (load_jsonl(p) if p.is_file() else []) if r.get("prompt")]
        tr, ho = _split_by_hash(rows)
        texts.extend(str(r["prompt"]) for r in tr)
        labels.extend([0] * len(tr))
        held_out[name] = ho
    tc = data_dir / "format_trap_mcqa_calib.jsonl"
    if tc.is_file():
        rows = [r for r in load_jsonl(tc) if r.get("prompt")]
        texts.extend(str(r["prompt"]) for r in rows)
        labels.extend([0] * len(rows))
    te = data_dir / "format_trap_mcqa_eval.jsonl"
    held_out["format_trap_mcqa_eval"] = [r for r in (load_jsonl(te) if te.is_file() else []) if r.get("prompt")]
    return texts, labels, held_out


def evaluate_router_quality(
    router: _SoftmaxRouterBase,
    eval_rows_by_dom: dict[str, list[dict[str, Any]]],
    held_out_neg: dict[str, list[dict[str, Any]]],
    paraphrase_groups: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    res: dict[str, Any] = {"domain_acc": {}, "neg_fpr": {}, "crossformat_recall": {}}
    for dom, rows in eval_rows_by_dom.items():
        preds = router.predict_domain([r["prompt"] for r in rows])
        res["domain_acc"][dom] = float(sum(p == dom for p in preds) / max(len(preds), 1))
    for name, rows in held_out_neg.items():
        preds = router.predict_domain([r["prompt"] for r in rows])
        res["neg_fpr"][name] = float(sum(p != "general" for p in preds) / max(len(preds), 1)) if preds else None
    by_fmt: dict[str, list[int]] = {}
    for g in paraphrase_groups:
        dom = str(g.get("domain"))
        for v in g.get("views", []):
            fmt = str(v.get("format"))
            pred = router.predict_domain([str(v.get("text", ""))])[0]
            exp = dom if dom in DOMAINS else "general"
            by_fmt.setdefault(f"{'domain' if dom in DOMAINS else 'negative'}:{fmt}", []).append(int(pred == exp))
    res["crossformat_recall"] = {k: float(sum(v) / max(len(v), 1)) for k, v in sorted(by_fmt.items())}
    return res


# ---------------------------------------------------------------------------
# 4. Batched Per-Item MCQA Scorer (exact same length-normalized choice NLL as v1.0)
# ---------------------------------------------------------------------------


@torch.no_grad()
def score_mcqa_items(
    wrapper: DCPA_Qwen4_GraftWrapper,
    tokenizer: Any,
    rows: Sequence[dict[str, Any]],
    *,
    use_bf16: bool = True,
    force_legacy_prompt: bool = False,
    score_batch: int = 8,
    record_probe: bool = False,
    tag: str = "",
    log_every: int = 250,
) -> list[dict[str, Any]]:
    """Score each MCQA item in ONE forward (all choices batched, right-padded; causal => identical to per-choice scoring)."""
    ref_dev = wrapper._layer_device(wrapper.info.plugin_layer_indices[0])
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0) or 0
    out: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for i_row, row in enumerate(rows):
        p_head, _ = format_qwen4_chat_prompt(tokenizer, str(row["prompt"]).strip(), enable_thinking=False, force_legacy=force_legacy_prompt)
        p_ids = tokenizer(f"{p_head}The correct answer is ", add_special_tokens=False)["input_ids"]
        c_ids_all = [tokenizer(str(ch).strip(), add_special_tokens=False)["input_ids"] for ch in row["choices"]]
        scores = [-1e9] * len(c_ids_all)
        probe_rows: list[torch.Tensor] = []
        valid = [j for j, c in enumerate(c_ids_all) if c]
        for s0 in range(0, len(valid), max(1, int(score_batch))):
            sub = valid[s0 : s0 + int(score_batch)]
            seqs = [p_ids + c_ids_all[j] for j in sub]
            max_l = max(len(s) for s in seqs)
            ids = torch.full((len(seqs), max_l), int(pad_id), dtype=torch.long)
            am = torch.zeros((len(seqs), max_l), dtype=torch.long)
            for k, s in enumerate(seqs):
                ids[k, : len(s)] = torch.tensor(s, dtype=torch.long)
                am[k, : len(s)] = 1
            ids = ids.to(ref_dev)
            am = am.to(ref_dev)
            with amp_autocast(ref_dev, enabled=use_bf16):
                logits = wrapper(ids, attention_mask=am, use_cache=False).logits
            if record_probe and getattr(wrapper, "last_probe_eligible", None) is not None:
                probe_rows.append(wrapper.last_probe_eligible.float())
            start = max(0, len(p_ids) - 1)
            for k, j in enumerate(sub):
                n_c = len(c_ids_all[j])
                sl = logits[k, start : start + n_c, :].float()
                tgt = ids[k, len(p_ids) : len(p_ids) + n_c]
                scores[j] = -float(F.cross_entropy(sl, tgt, reduction="mean").item())
            del logits
        pred = int(max(range(len(scores)), key=lambda idx: scores[idx]))
        rec: dict[str, Any] = {"pred": pred, "correct": int(pred == int(row["answer_idx"]))}
        if record_probe:
            rec["probe_elig"] = torch.cat(probe_rows, dim=0).mean(dim=0).tolist() if probe_rows else None
        out.append(rec)
        if log_every > 0 and (i_row + 1) % log_every == 0:
            el = time.perf_counter() - t0
            acc = sum(r["correct"] for r in out) / len(out)
            print(f"    [{tag}] {i_row + 1}/{len(rows)} | acc={acc:.3f} | {el / (i_row + 1) * 1000:.0f} ms/item", flush=True)
    return out


# ---------------------------------------------------------------------------
# 5. Config Runners with Resumable Per-Item Cache
# ---------------------------------------------------------------------------


class ResultCache:
    """Resumable `{config|domain -> {item_idx: record}}` cache (survives Colab disconnects)."""

    def __init__(self, path: Optional[Path], fingerprint: str) -> None:
        self.path = path
        self.data: dict[str, Any] = {"fingerprint": fingerprint, "results": {}}
        if path is not None and path.is_file():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if loaded.get("fingerprint") == fingerprint:
                    self.data = loaded
                    print(f"[Falsify:Cache] Resumed {sum(len(v) for v in self.data['results'].values())} cached item results from {path}", flush=True)
                else:
                    print("[Falsify:Cache] Fingerprint changed; starting a fresh cache.", flush=True)
            except Exception as e:
                print(f"[Falsify:Cache] Could not read cache ({e}); starting fresh.", flush=True)

    def get(self, key: str) -> dict[str, Any]:
        return self.data["results"].setdefault(key, {})

    def save(self) -> None:
        if self.path is not None:
            atomic_write_text(json.dumps(self.data), self.path)


def _clear_wrapper(wrapper: DCPA_Qwen4_GraftWrapper) -> None:
    wrapper.detach_platonic_router()
    for pid in list(wrapper.list_mounted_plugins()):
        wrapper.unmount_plugin(pid)


def run_config_on_items(
    wrapper: DCPA_Qwen4_GraftWrapper,
    tokenizer: Any,
    cache: ResultCache,
    *,
    config: str,
    domain: str,
    rows: Sequence[dict[str, Any]],
    item_idx: Sequence[int],
    dcpa_packs: dict[str, Any],
    lora_packs: dict[str, StandardLoRAPack],
    use_bf16: bool,
    force_legacy_prompt: bool,
    score_batch: int,
) -> dict[int, dict[str, Any]]:
    """Run one config (`bare`, `dcpa:<dom>`, `dcpa:3in1_probe`, `lora:<dom>`) on the needed items only (cached)."""
    key = f"{config}|{domain}"
    store = cache.get(key)
    todo = [i for i in item_idx if str(i) not in store]
    if todo:
        _clear_wrapper(wrapper)
        print(f"  [Run] {key}: scoring {len(todo)} items ({len(item_idx) - len(todo)} cached)", flush=True)
        sub_rows = [rows[i] for i in todo]
        record_probe = config == "dcpa:3in1_probe"
        if config == "bare":
            res = score_mcqa_items(wrapper, tokenizer, sub_rows, use_bf16=use_bf16, force_legacy_prompt=force_legacy_prompt, score_batch=score_batch, tag=key)
        elif config == "dcpa:3in1_probe":
            for pk in dcpa_packs.values():
                wrapper.mount_plugin(pk)
            res = score_mcqa_items(wrapper, tokenizer, sub_rows, use_bf16=use_bf16, force_legacy_prompt=force_legacy_prompt, score_batch=score_batch, record_probe=True, tag=key)
        elif config.startswith("dcpa:"):
            wrapper.mount_plugin(dcpa_packs[config.split(":", 1)[1]])
            res = score_mcqa_items(wrapper, tokenizer, sub_rows, use_bf16=use_bf16, force_legacy_prompt=force_legacy_prompt, score_batch=score_batch, tag=key)
        elif config.startswith("lora:"):
            with MultiLoRAMountContext(wrapper, [lora_packs[config.split(":", 1)[1]]], merge_scale=1.0):
                res = score_mcqa_items(wrapper, tokenizer, sub_rows, use_bf16=use_bf16, force_legacy_prompt=force_legacy_prompt, score_batch=score_batch, tag=key)
        else:
            raise ValueError(f"Unknown config {config!r}")
        _ = record_probe
        for i, r in zip(todo, res):
            store[str(i)] = r
        _clear_wrapper(wrapper)
        cache.save()
    return {i: store[str(i)] for i in item_idx}


@torch.no_grad()
def evaluate_negative_drift(
    wrapper: DCPA_Qwen4_GraftWrapper,
    tokenizer: Any,
    neg_sets: dict[str, list[dict[str, Any]]],
    *,
    routers: dict[str, _SoftmaxRouterBase],
    dcpa_packs: dict[str, Any],
    lora_packs: dict[str, StandardLoRAPack],
    use_bf16: bool,
    force_legacy_prompt: bool,
    max_items: int = 200,
) -> dict[str, Any]:
    """Exact max-|logit| drift vs bare on held-out negatives for: v1.0 probe, router-gated DCPA, router-gated LoRA, always-on LoRA."""
    ref_dev = wrapper._layer_device(wrapper.info.plugin_layer_indices[0])
    out: dict[str, Any] = {}

    def _fwd(b: dict[str, torch.Tensor]) -> torch.Tensor:
        with amp_autocast(ref_dev, enabled=use_bf16):
            return wrapper(b["input_ids"].to(ref_dev), attention_mask=b["attention_mask"].to(ref_dev), use_cache=False).logits.detach().float().cpu()

    for name, rows_all in neg_sets.items():
        rows = [r for r in rows_all if str(r.get("response", "")).strip()][:max_items]
        if not rows:
            continue
        batches = tokenize_qa_batches(rows, tokenizer, batch_size=1, max_seq_len=512, force_legacy_prompt=force_legacy_prompt)
        if len(batches) != len(rows):
            rows = rows[: len(batches)]
        _clear_wrapper(wrapper)
        bare = [_fwd(b) for b in batches]
        entry: dict[str, Any] = {"n": len(rows)}

        # v1.0 3-in-1 probe
        if len(dcpa_packs) >= 2:
            for pk in dcpa_packs.values():
                wrapper.mount_plugin(pk)
            drifts = []
            fired = 0
            for b, ref in zip(batches, bare):
                cur = _fwd(b)
                drifts.append(float((cur - ref).abs().max().item()))
                el = getattr(wrapper, "last_probe_eligible", None)
                fired += int(bool(el is not None and bool(el.any())))
            entry["dcpa_3in1_probe"] = {"max_drift": max(drifts) if drifts else 0.0, "fire_rate": fired / len(batches), "nonzero_drift_rate": sum(d > 0 for d in drifts) / len(drifts)}
            _clear_wrapper(wrapper)

        # Router-gated DCPA & LoRA (silent => exactly bare)
        for r_name, rtr in routers.items():
            preds = rtr.predict_domain([r["prompt"] for r in rows])
            fpr = sum(p != "general" for p in preds) / len(preds)
            d_dcpa: list[float] = [0.0]
            d_lora: list[float] = [0.0]
            for b, ref, p in zip(batches, bare, preds):
                if p == "general":
                    continue
                if p in dcpa_packs:
                    _clear_wrapper(wrapper)
                    wrapper.mount_plugin(dcpa_packs[p])
                    d_dcpa.append(float((_fwd(b) - ref).abs().max().item()))
                    _clear_wrapper(wrapper)
                if p in lora_packs:
                    with MultiLoRAMountContext(wrapper, [lora_packs[p]], merge_scale=1.0):
                        d_lora.append(float((_fwd(b) - ref).abs().max().item()))
            entry[f"gated_dcpa:{r_name}"] = {"fpr": fpr, "max_drift": max(d_dcpa)}
            if lora_packs:
                entry[f"gated_lora:{r_name}"] = {"fpr": fpr, "max_drift": max(d_lora)}

        # Always-on LoRA (reference: drifts by construction)
        for dom, lp in lora_packs.items():
            with MultiLoRAMountContext(wrapper, [lp], merge_scale=1.0):
                drifts = [float((_fwd(b) - ref).abs().max().item()) for b, ref in zip(batches, bare)]
            entry[f"always_on_lora:{dom}"] = {"max_drift": max(drifts) if drifts else 0.0}
        out[name] = entry
    _clear_wrapper(wrapper)
    return out


# ---------------------------------------------------------------------------
# 6. Full Falsification Pipeline + Verdicts + Report
# ---------------------------------------------------------------------------


def run_falsification(
    wrapper: DCPA_Qwen4_GraftWrapper,
    tokenizer: Any,
    *,
    data_dir: Path,
    dcpa_packs: dict[str, Any],
    lora_packs: dict[str, StandardLoRAPack],
    routers: dict[str, _SoftmaxRouterBase],
    held_out_neg: dict[str, list[dict[str, Any]]],
    exps: set[int],
    max_items_per_domain: int,
    use_bf16: bool,
    force_legacy_prompt: bool,
    score_batch: int,
    cache_path: Optional[Path],
    max_neg_items: int = 200,
    n_boot: int = 2000,
) -> dict[str, Any]:
    eval_rows: dict[str, list[dict[str, Any]]] = {}
    for dom in DOMAINS:
        p = data_dir / f"falsify_{dom}_eval.jsonl"
        if not p.is_file():
            p = data_dir / f"{dom}_eval_qa.jsonl"
            print(f"[Falsify] WARNING: falsify_{dom}_eval.jsonl missing; falling back to small {p.name}", flush=True)
        rows = load_jsonl(p) if p.is_file() else []
        eval_rows[dom] = rows[: max_items_per_domain] if max_items_per_domain > 0 else rows
    eval_rows = {d: r for d, r in eval_rows.items() if r and d in dcpa_packs}
    para_p = data_dir / "paraphrase_crossformat_eval.jsonl"
    para_groups = load_jsonl(para_p) if para_p.is_file() else []

    fp = hashlib.sha1(
        json.dumps(
            {
                "model": wrapper.info.model_id,
                "fp": wrapper.info.arch_fingerprint(),
                "packs": sorted(dcpa_packs.keys()),
                "loras": sorted(lora_packs.keys()),
                "n": {d: len(r) for d, r in eval_rows.items()},
                "h": {d: _norm_hash("".join(x["prompt"][:64] for x in r[:50])) for d, r in eval_rows.items()},
                "legacy": force_legacy_prompt,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()[:16]
    cache = ResultCache(cache_path, fp)

    # Routing decisions (cheap) BEFORE expensive scoring, so we only score configs a router actually picks
    route_preds: dict[str, dict[str, list[str]]] = {r: {} for r in routers}
    router_quality: dict[str, Any] = {}
    if 2 in exps or 3 in exps:
        for r_name, rtr in routers.items():
            for dom, rows in eval_rows.items():
                route_preds[r_name][dom] = rtr.predict_domain([x["prompt"] for x in rows])
            router_quality[r_name] = evaluate_router_quality(rtr, eval_rows, held_out_neg, para_groups)
            print(f"[Falsify:Router] {r_name}: {json.dumps(router_quality[r_name]['domain_acc'])} | FPR {json.dumps(router_quality[r_name]['neg_fpr'])}", flush=True)

    common = dict(dcpa_packs=dcpa_packs, lora_packs=lora_packs, use_bf16=use_bf16, force_legacy_prompt=force_legacy_prompt, score_batch=score_batch)
    per_item: dict[str, dict[str, list[int]]] = {}
    probe_cofire: dict[str, dict[str, float]] = {}

    for dom, rows in eval_rows.items():
        all_idx = list(range(len(rows)))
        print(f"\n[Falsify] ===== Domain {dom}: {len(rows)} items =====", flush=True)
        res: dict[str, dict[int, dict[str, Any]]] = {}
        res["bare"] = run_config_on_items(wrapper, tokenizer, cache, config="bare", domain=dom, rows=rows, item_idx=all_idx, **common)
        res[f"dcpa:{dom}"] = run_config_on_items(wrapper, tokenizer, cache, config=f"dcpa:{dom}", domain=dom, rows=rows, item_idx=all_idx, **common)
        if 1 in exps and len(dcpa_packs) >= 2:
            res["dcpa:3in1_probe"] = run_config_on_items(wrapper, tokenizer, cache, config="dcpa:3in1_probe", domain=dom, rows=rows, item_idx=all_idx, **common)
            elig = [r.get("probe_elig") for r in res["dcpa:3in1_probe"].values() if r.get("probe_elig")]
            p_order = [PACK_ID[d] for d in DOMAINS if d in dcpa_packs]
            if elig:
                probe_cofire[dom] = {p_order[j]: float(sum(e[j] for e in elig) / len(elig)) for j in range(min(len(p_order), len(elig[0])))}
        if 3 in exps and dom in lora_packs:
            res[f"lora:{dom}"] = run_config_on_items(wrapper, tokenizer, cache, config=f"lora:{dom}", domain=dom, rows=rows, item_idx=all_idx, **common)

        # Off-domain singles needed by router mistakes (exact lookup semantics)
        for r_name, preds_by_dom in route_preds.items():
            preds = preds_by_dom.get(dom, [])
            for other in DOMAINS:
                if other == dom:
                    continue
                need = [i for i, p in enumerate(preds) if p == other]
                if not need:
                    continue
                if 2 in exps and other in dcpa_packs:
                    k = f"dcpa:{other}"
                    got = run_config_on_items(wrapper, tokenizer, cache, config=k, domain=dom, rows=rows, item_idx=need, **common)
                    res.setdefault(k, {}).update(got)
                if 3 in exps and other in lora_packs:
                    k = f"lora:{other}"
                    got = run_config_on_items(wrapper, tokenizer, cache, config=k, domain=dom, rows=rows, item_idx=need, **common)
                    res.setdefault(k, {}).update(got)

        cols: dict[str, list[int]] = {
            "Bare": [res["bare"][i]["correct"] for i in all_idx],
            "DCPA single (= oracle router)": [res[f"dcpa:{dom}"][i]["correct"] for i in all_idx],
        }
        if "dcpa:3in1_probe" in res:
            cols["DCPA 3-in-1 (v1.0 NTP probe)"] = [res["dcpa:3in1_probe"][i]["correct"] for i in all_idx]
        for r_name, preds_by_dom in route_preds.items():
            preds = preds_by_dom.get(dom, [])
            if 2 in exps:
                cols[f"DCPA 3-in-1 + {r_name}"] = [
                    res["bare"][i]["correct"] if p == "general" else (res[f"dcpa:{p}"][i]["correct"] if f"dcpa:{p}" in res else res["bare"][i]["correct"])
                    for i, p in enumerate(preds)
                ]
            if 3 in exps and lora_packs:
                cols[f"Gated LoRA + {r_name}"] = [
                    res["bare"][i]["correct"] if p == "general" else (res[f"lora:{p}"][i]["correct"] if f"lora:{p}" in res else res["bare"][i]["correct"])
                    for i, p in enumerate(preds)
                ]
        if f"lora:{dom}" in res:
            cols["LoRA single always-on"] = [res[f"lora:{dom}"][i]["correct"] for i in all_idx]
        per_item[dom] = cols

    # Negative-set drift (held-out halves never used for router training)
    neg_drift: dict[str, Any] = {}
    if held_out_neg:
        print("\n[Falsify] Measuring exact drift on held-out negatives ...", flush=True)
        neg_drift = evaluate_negative_drift(
            wrapper, tokenizer, held_out_neg, routers=routers if (2 in exps or 3 in exps) else {},
            dcpa_packs=dcpa_packs, lora_packs=lora_packs if 3 in exps else {},
            use_bf16=use_bf16, force_legacy_prompt=force_legacy_prompt, max_items=max_neg_items,
        )

    # Statistics
    acc_table: dict[str, dict[str, Any]] = {}
    comparisons: dict[str, list[dict[str, Any]]] = {}
    for dom, cols in per_item.items():
        acc_table[dom] = {}
        for name, v in cols.items():
            k = sum(v)
            lo, hi = wilson_ci(k, len(v))
            acc_table[dom][name] = {"n": len(v), "acc": k / max(len(v), 1), "ci_lo": lo, "ci_hi": hi}
        pairs: list[tuple[str, str, str]] = [("Bare", "DCPA single (= oracle router)", "R2 pack gain")]
        if "DCPA 3-in-1 (v1.0 NTP probe)" in cols:
            pairs.append(("DCPA single (= oracle router)", "DCPA 3-in-1 (v1.0 NTP probe)", "R1 3-in-1 interference"))
        for r_name in routers:
            if f"DCPA 3-in-1 + {r_name}" in cols:
                pairs.append(("DCPA single (= oracle router)", f"DCPA 3-in-1 + {r_name}", f"R3 {r_name} vs oracle"))
                if "DCPA 3-in-1 (v1.0 NTP probe)" in cols:
                    pairs.append(("DCPA 3-in-1 (v1.0 NTP probe)", f"DCPA 3-in-1 + {r_name}", f"{r_name} vs v1.0 probe"))
            if f"Gated LoRA + {r_name}" in cols:
                pairs.append(("DCPA single (= oracle router)", f"Gated LoRA + {r_name}", f"R5 gated LoRA ({r_name}) vs DCPA"))
        if "LoRA single always-on" in cols:
            pairs.append(("DCPA single (= oracle router)", "LoRA single always-on", "always-on LoRA vs DCPA"))
        comparisons[dom] = []
        for a, b, label in pairs:
            st = paired_compare(cols[a], cols[b], n_boot=n_boot, seed=17)
            comparisons[dom].append({"label": label, "ref": a, "treat": b, **st})

    verdicts = derive_verdicts(comparisons, router_quality, neg_drift, routers=list(routers.keys()), exps=exps)
    payload = {
        "base_model_id": wrapper.info.model_id,
        "n_items": {d: len(r) for d, r in eval_rows.items()},
        "accuracy": acc_table,
        "comparisons": comparisons,
        "router_quality": router_quality,
        "probe_cofire": probe_cofire,
        "negative_drift": neg_drift,
        "verdicts": verdicts,
    }
    payload["report_md"] = format_falsification_report(payload)
    return payload


def _find(comps: list[dict[str, Any]], label: str) -> Optional[dict[str, Any]]:
    return next((c for c in comps if c["label"] == label), None)


def derive_verdicts(
    comparisons: dict[str, list[dict[str, Any]]],
    router_quality: dict[str, Any],
    neg_drift: dict[str, Any],
    *,
    routers: Sequence[str],
    exps: set[int],
) -> dict[str, Any]:
    v: dict[str, Any] = {"per_domain": {}}
    interference_any = False
    for dom, comps in comparisons.items():
        d: dict[str, Any] = {}
        g = _find(comps, "R2 pack gain")
        if g:
            d["R2_pack_helps"] = bool(g["diff"] > 0 and g["p"] < 0.05)
        it = _find(comps, "R1 3-in-1 interference")
        if it:
            d["R1_interference_real"] = bool(it["diff"] <= -0.02 and it["p"] < 0.05)
            interference_any = interference_any or d["R1_interference_real"]
        for r in routers:
            c = _find(comps, f"R3 {r} vs oracle")
            if c:
                d[f"R3_{r}_recovers"] = bool(c["diff"] >= -0.01 and not (c["p"] < 0.05 and c["diff"] < 0))
            c5 = _find(comps, f"R5 gated LoRA ({r}) vs DCPA")
            if c5:
                d[f"R5_gated_lora_{r}_not_worse"] = bool(not (c5["p"] < 0.05 and c5["diff"] < 0))
        v["per_domain"][dom] = d

    v["R1_interference_real_anywhere"] = interference_any
    max_fpr: dict[str, float] = {}
    for r in routers:
        fprs = [x for x in router_quality.get(r, {}).get("neg_fpr", {}).values() if x is not None]
        max_fpr[r] = max(fprs) if fprs else 0.0
    v["router_max_heldout_fpr"] = max_fpr
    good_routers = [
        r for r in routers
        if all(v["per_domain"][dm].get(f"R3_{r}_recovers", False) for dm in v["per_domain"]) and max_fpr.get(r, 1.0) <= 0.01
    ]
    v["routers_that_recover_all_domains_with_fpr_le_1pct"] = good_routers
    if 2 in exps:
        v["R4_lejepa_warranted"] = bool(interference_any and not good_routers)
    r5_detail: dict[str, dict[str, list[str]]] = {}
    if 3 in exps:
        r5: dict[str, bool] = {}
        for r in routers:
            key = f"R5_gated_lora_{r}_not_worse"
            doms_with = [dm for dm in v["per_domain"] if key in v["per_domain"][dm]]
            if not doms_with:
                continue
            not_worse = [dm for dm in doms_with if v["per_domain"][dm][key]]
            worse = [dm for dm in doms_with if not v["per_domain"][dm][key]]
            missing = [dm for dm in v["per_domain"] if dm not in doms_with]
            # R5 ("not significantly worse on EVERY domain") holds only if no measured domain is
            # significantly worse and no domain comparison is missing.
            r5[r] = bool(not worse and not missing)
            r5_detail[r] = {
                "not_worse_domains": not_worse,
                "significantly_worse_domains": worse,
                "missing_domains": missing,
            }
        v["R5_dcpa_zero_drift_not_unique"] = r5
        v["R5_details"] = r5_detail

    lines: list[str] = []
    lines.append(
        "Exp1: 3-in-1 interference is REAL on " + ", ".join(dm for dm, x in v["per_domain"].items() if x.get("R1_interference_real"))
        if interference_any
        else "Exp1: NO statistically real 3-in-1 interference (R1 fails everywhere) -> the original Direction 1 motivation does not hold."
    )
    if 2 in exps:
        lines.append(
            ("Exp2: off-the-shelf router(s) " + ", ".join(good_routers) + " already recover every domain with FPR<=1% -> LeJEPA router post-training NOT warranted.")
            if good_routers
            else "Exp2: no off-the-shelf router recovers all domains with FPR<=1%."
        )
        lines.append(f"R4 (LeJEPA warranted): {v.get('R4_lejepa_warranted')}")
    if 3 in exps and v.get("R5_dcpa_zero_drift_not_unique"):
        for r, ok in v["R5_dcpa_zero_drift_not_unique"].items():
            det = r5_detail.get(r, {})
            worse = det.get("significantly_worse_domains", [])
            not_worse = det.get("not_worse_domains", [])
            missing = det.get("missing_domains", [])
            if ok:
                lines.append(
                    f"Exp3 ({r}): gated LoRA is NOT significantly worse than DCPA on every domain "
                    "-> DCPA zero-drift advantage is NOT unique (R5 holds)."
                )
            elif worse:
                # `all(not_worse)` being False only means gated LoRA is significantly worse on AT LEAST
                # ONE domain, NOT on every domain: scope the conclusion to the domains that differ.
                lines.append(
                    f"Exp3 ({r}): R5 does NOT hold: gated LoRA is significantly worse than DCPA on "
                    f"{', '.join(worse)}"
                    + (f" (not significantly worse on {', '.join(not_worse)})" if not_worse else "")
                    + (f"; missing comparison on {', '.join(missing)}" if missing else "")
                    + " -> DCPA keeps an accuracy edge on the significantly-worse domain(s) only."
                )
            else:
                lines.append(
                    f"Exp3 ({r}): R5 undetermined: gated LoRA is not significantly worse than DCPA on any measured domain, "
                    f"but comparison(s) are missing on {', '.join(missing) if missing else 'unknown'}."
                )
            per_dom = [
                f"{dm}={'LoRA sig. worse' if not v['per_domain'][dm][f'R5_gated_lora_{r}_not_worse'] else 'not-worse'}"
                for dm in v["per_domain"]
                if f"R5_gated_lora_{r}_not_worse" in v["per_domain"][dm]
            ]
            if per_dom:
                lines.append(f"  R5 per-domain ({r}): " + "; ".join(per_dom))
    v["summary_lines"] = lines
    return v


def format_falsification_report(payload: dict[str, Any]) -> str:
    L: list[str] = [
        "# Direction 1 Falsification Report",
        "",
        f"- **Base model**: `{payload['base_model_id']}`  ·  **Items per domain**: `{payload['n_items']}`",
        "",
        "## Pre-registered decision rules",
        "",
        "- **R1** interference real on d ⇔ acc(3-in-1 probe) − acc(single) ≤ −2pp AND McNemar p < 0.05",
        "- **R2** pack helps on d ⇔ acc(single) − acc(bare) > 0 AND p < 0.05",
        "- **R3** router recovers d ⇔ acc(router) − acc(oracle) ≥ −1pp AND not significantly lower",
        "- **R4** LeJEPA warranted ⇔ R1 somewhere AND no frozen router recovers all domains with held-out FPR ≤ 1%",
        "- **R5** DCPA zero-drift not unique ⇔ gated LoRA not significantly worse than DCPA on every domain",
        "",
        "## Verdicts",
        "",
    ]
    for line in payload["verdicts"].get("summary_lines", []):
        L.append(f"- {line}")
    L.append("")

    L += ["## A. Accuracy per configuration (Wilson 95% CI)", ""]
    for dom, tab in payload["accuracy"].items():
        L += [f"### {dom}", "", "| Configuration | n | Accuracy | 95% CI |", "|---|---:|---:|---|"]
        for name, s in tab.items():
            L.append(f"| {name} | {s['n']} | **{s['acc'] * 100:.2f}%** | [{s['ci_lo'] * 100:.1f}, {s['ci_hi'] * 100:.1f}] |")
        L.append("")

    L += ["## B. Paired tests (treatment − reference)", "", "| Domain | Test | Δ acc | 95% bootstrap CI | gained / lost | McNemar p |", "|---|---|---:|---|---:|---:|"]
    for dom, comps in payload["comparisons"].items():
        for c in comps:
            sig = " ✱" if c["p"] < 0.05 else ""
            L.append(
                f"| {dom} | {c['label']} | {c['diff'] * 100:+.2f}pp | [{c['ci_lo'] * 100:+.1f}, {c['ci_hi'] * 100:+.1f}] | "
                f"{int(c['b_gain'])} / {int(c['c_loss'])} | {c['p']:.4f}{sig} |"
            )
    L.append("")

    if payload.get("router_quality"):
        L += ["## C. Router quality (held-out)", ""]
        for r, q in payload["router_quality"].items():
            L.append(f"- **{r}** · domain routing acc: " + ", ".join(f"{d}={v * 100:.1f}%" for d, v in q["domain_acc"].items()))
            L.append("  · held-out negative FPR: " + ", ".join(f"{k}={'n/a' if v is None else f'{v * 100:.1f}%'}" for k, v in q["neg_fpr"].items()))
            if q.get("crossformat_recall"):
                L.append("  · cross-format routing correctness: " + ", ".join(f"{k}={v * 100:.0f}%" for k, v in q["crossformat_recall"].items()))
        L.append("")

    if payload.get("probe_cofire"):
        L += ["## D. v1.0 NTP probe pack eligibility on domain items (co-firing diagnostic)", "", "| Domain items | " + " | ".join(next(iter(payload["probe_cofire"].values())).keys()) + " |", "|---|" + "---:|" * len(next(iter(payload["probe_cofire"].values()))) ]
        for dom, m in payload["probe_cofire"].items():
            L.append(f"| {dom} | " + " | ".join(f"{v * 100:.1f}%" for v in m.values()) + " |")
        L.append("")

    if payload.get("negative_drift"):
        L += ["## E. Exact drift on held-out negatives (max |Δlogit| vs bare)", ""]
        for name, e in payload["negative_drift"].items():
            L.append(f"- **{name}** (n={e.get('n')}):")
            for k, val in e.items():
                if k == "n":
                    continue
                parts = ", ".join(f"{kk}={vv:.4g}" for kk, vv in val.items())
                L.append(f"  - `{k}`: {parts}")
        L.append("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# 7. Loading helpers & CLI
# ---------------------------------------------------------------------------


def load_dcpa_and_lora_packs(plugins_dir: Path, lora_dir: Path) -> tuple[dict[str, Any], dict[str, StandardLoRAPack]]:
    dcpa: dict[str, Any] = {}
    lora: dict[str, StandardLoRAPack] = {}
    for dom in DOMAINS:
        pp = plugins_dir / f"{dom}_expert.dcpa_expert.safetensors"
        if pp.is_file():
            dcpa[dom], _ = load_qwen4_plugin_safetensors(pp)
        lp = lora_dir / f"lora_{dom}.safetensors"
        if lp.is_file():
            lora[dom] = StandardLoRAPack.load_safetensors(lp)
    print(f"[Falsify] Loaded DCPA packs={sorted(dcpa)} | LoRA packs={sorted(lora)}", flush=True)
    return dcpa, lora


def build_routers(
    data_dir: Path,
    *,
    encoder_name: str,
    device: torch.device,
    use_bf16: bool,
    which: Sequence[str] = ("tfidf", "frozen_encoder"),
) -> tuple[dict[str, _SoftmaxRouterBase], dict[str, list[dict[str, Any]]]]:
    texts, labels, held_out = collect_router_training_data(data_dir)
    print(f"[Falsify:Router] Router train set: {len(texts)} prompts | class counts={torch.bincount(torch.tensor(labels), minlength=4).tolist()}", flush=True)
    routers: dict[str, _SoftmaxRouterBase] = {}
    if "tfidf" in which:
        routers["tfidf_softmax"] = TfidfSoftmaxRouter().fit(texts, labels)
    if "frozen_encoder" in which:
        enc = PlatonicTextEncoder(backbone_name=encoder_name, max_length=256).to(device).eval()
        short = "stub" if encoder_name == "tiny_stub" else encoder_name.split("/")[-1]
        routers[f"frozen_{short}"] = FrozenEncoderSoftmaxRouter(enc, device=device, use_bf16=use_bf16, name=f"frozen_{short}").fit(texts, labels)
    return routers, held_out


def _ensure_platonic_router_data(data_dir: Path, offline: bool) -> None:
    if not (data_dir / "format_trap_mcqa_calib.jsonl").is_file():
        from data.build_platonic_router_data import build_platonic_router_datasets

        build_platonic_router_datasets(data_dir, offline=offline, max_nli=0, max_paraphrase=0, max_bilingual=0)


def _run_smoke() -> None:
    from train.train_qwen4_t0 import _ByteStubTokenizer, _MockQwen4Model

    print("[Smoke] Direction 1 falsification suite (offline CPU)...", flush=True)
    torch.manual_seed(3)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        data_d = td_p / "data"
        subprocess.run([sys.executable, str(_REPO_ROOT / "data" / "build_skill_packs_data.py"), "--offline", "--ensure-medical-and-anchors", "--out-dir", str(data_d)], check=True)
        _ensure_platonic_router_data(data_d, offline=True)
        build_large_eval_sets(data_d, max_per_domain=6, offline=True)

        base = _MockQwen4Model(vocab_size=256, hidden_size=64, n_layers=8).eval()
        tok = _ByteStubTokenizer()
        wrapper = DCPA_Qwen4_GraftWrapper(base, model_id="mock/falsify", plugin_layers="back_half", enable_episodic=False)
        anc_b = tokenize_qa_batches(load_jsonl(data_d / "anchors_general.jsonl"), tok, batch_size=2, max_seq_len=128)
        dcpa: dict[str, Any] = {}
        lora: dict[str, StandardLoRAPack] = {}
        for dom in DOMAINS:
            tr_b = tokenize_qa_batches(load_jsonl(data_d / f"{dom}_train.jsonl"), tok, batch_size=2, max_seq_len=128)
            pk, rep = train_qwen4_plugin(wrapper, pack_id=PACK_ID[dom], train_batches=tr_b, anchor_batches=anc_b, steps=8, polish_steps=3, experts_per_layer=2, hidden_dim=16, lr=5e-3, use_bf16=False, log_every=0)
            assert rep.passed_zero_drift
            dcpa[dom] = pk
            wrapper.unmount_plugin(pk.pack_id)
            lp, _ = train_standard_lora_baseline(wrapper, pack_id=f"lora_{dom}", train_batches=tr_b, rank=4, alpha=8.0, steps=4, lr=5e-3, use_bf16=False, log_every=0)
            lora[dom] = lp

        routers, held_out = build_routers(data_d, encoder_name="tiny_stub", device=torch.device("cpu"), use_bf16=False)
        payload = run_falsification(
            wrapper, tok, data_dir=data_d, dcpa_packs=dcpa, lora_packs=lora, routers=routers, held_out_neg=held_out,
            exps={1, 2, 3}, max_items_per_domain=6, use_bf16=False, force_legacy_prompt=False, score_batch=4,
            cache_path=td_p / "cache.json", max_neg_items=6, n_boot=200,
        )
        # Re-run must be fully served from cache
        payload2 = run_falsification(
            wrapper, tok, data_dir=data_d, dcpa_packs=dcpa, lora_packs=lora, routers=routers, held_out_neg=held_out,
            exps={1, 2, 3}, max_items_per_domain=6, use_bf16=False, force_legacy_prompt=False, score_batch=4,
            cache_path=td_p / "cache.json", max_neg_items=6, n_boot=200,
        )
        assert payload["accuracy"] == payload2["accuracy"], "Cache replay changed results!"
        for name, e in payload["negative_drift"].items():
            for k, val in e.items():
                if k.startswith("gated_") and val.get("fpr", 1.0) == 0.0:
                    assert val["max_drift"] == 0.0, f"Silent router produced drift on {name}/{k}"
        print(payload["report_md"], flush=True)
        print("[Smoke] PASSED! Direction 1 falsification pipeline (Exp 1-3, cache replay, exact silent-router zero drift).", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Direction 1 falsification suite (Exp 1-3)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--task", type=str, default="", choices=["", "build_eval", "run"])
    ap.add_argument("--exps", type=str, default="1,2,3")
    ap.add_argument("--max-items-per-domain", type=int, default=1500, help="-1 = full held-out sets")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--router-encoder", type=str, default="intfloat/multilingual-e5-small")
    ap.add_argument("--routers", type=str, default="tfidf,frozen_encoder")
    ap.add_argument("--score-batch", type=int, default=8)
    ap.add_argument("--max-neg-items", type=int, default=200)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--model-path", type=str, default="Qwen/Qwen3.5-4B")
    ap.add_argument("--model-id", type=str, default="")
    ap.add_argument("--data-dir", type=str, default="data")
    ap.add_argument("--plugins-dir", type=str, default="plugins")
    ap.add_argument("--lora-dir", type=str, default="loras")
    ap.add_argument("--runs-dir", type=str, default="runs")
    ap.add_argument("--reports-dir", type=str, default="reports")
    ap.add_argument("--plugin-layers", type=str, default="back_half")
    ap.add_argument("--device-map", type=str, default="auto")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--dequantize-fp8", action="store_true")
    ap.add_argument("--no-fp8-autograd-bridge", action="store_true")
    ap.add_argument("--offload-ple-cpu", type=str, default="auto")
    ap.add_argument("--recompress-fp8-sm80", type=str, default="auto")
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--legacy-prompt", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        _run_smoke()
        return
    if not args.task:
        ap.error("Specify --smoke or --task build_eval|run")

    data_dir = Path(args.data_dir)
    if args.task == "build_eval":
        _ensure_platonic_router_data(data_dir, offline=bool(args.offline))
        build_large_eval_sets(data_dir, max_per_domain=int(args.max_items_per_domain), offline=bool(args.offline))
        return

    exps = {int(x) for x in str(args.exps).split(",") if x.strip()}
    reports_dir = Path(args.reports_dir)
    runs_dir = Path(args.runs_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    _ensure_platonic_router_data(data_dir, offline=bool(args.offline))
    if not (data_dir / "falsify_legal_eval.jsonl").is_file():
        build_large_eval_sets(data_dir, max_per_domain=int(args.max_items_per_domain), offline=bool(args.offline))

    eff_bf16 = not bool(args.no_bf16)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    routers, held_out = build_routers(
        data_dir, encoder_name=args.router_encoder, device=dev, use_bf16=eff_bf16,
        which=[x.strip() for x in args.routers.split(",") if x.strip()],
    )
    gc.collect()

    model, tok = _load_model_from_args(args)
    wrapper = DCPA_Qwen4_GraftWrapper(model, model_id=args.model_id or args.model_path, plugin_layers=args.plugin_layers, enable_episodic=False)
    dcpa, lora = load_dcpa_and_lora_packs(Path(args.plugins_dir), Path(args.lora_dir))
    if 3 in exps and not lora:
        print("[Falsify] WARNING: no LoRA packs found -> Exp 3 rows will be skipped (train them with train_skill_packs_bench.py --task train_lora_single).", flush=True)

    payload = run_falsification(
        wrapper, tok, data_dir=data_dir, dcpa_packs=dcpa, lora_packs=lora, routers=routers, held_out_neg=held_out,
        exps=exps, max_items_per_domain=int(args.max_items_per_domain), use_bf16=eff_bf16,
        force_legacy_prompt=bool(args.legacy_prompt), score_batch=int(args.score_batch),
        cache_path=runs_dir / "falsify_direction1_cache.json", max_neg_items=int(args.max_neg_items), n_boot=int(args.n_boot),
    )
    md = payload.pop("report_md")
    atomic_write_text(json.dumps(payload, indent=2, ensure_ascii=False), reports_dir / "falsify_direction1.json")
    atomic_write_text(md, reports_dir / "falsify_direction1_report.md")
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
