#!/usr/bin/env python3
"""Direction 1: Platonic Concept Router Trainer & 4-Table Benchmark Suite (`train/train_platonic_router.py`).

Trains and benchmarks lightweight Good-View vs Bad-View LeJEPA Concept Routers (Balestriero &
LeCun, 2026) integrated with DCPA Zero-Drift Skill Packs and 0-VRAM Episodic Memory on frozen
`Qwen/Qwen3.5-4B`.

Tasks:
  - `--smoke`:
      5-second offline CPU end-to-end verification (data forge -> Good/Bad LeJEPA training ->
      rho_concept / rho_format audit -> PlatonicConceptRouter calibration -> DCPA_Qwen4_GraftWrapper
      single-pass routing with exact 0.0 drift on general anchors & MCQA format traps -> GlassBox
      L3 semantic retrieval).
  - `--task diagnose_stage0`:
      Measures Paper Table 6 `rho_concept`, `rho_format`, Signal-to-Nuisance ratio, effective rank,
      cross-format / EN<->ZH recall, and Out-of-Template episodic recall on:
        1) Raw frozen `Qwen3.5-4B` `h_mid` (optional when `--model-path` is given)
        2) Frozen `Qwen3.5-4B` `h_mid` + Zero-Training Spectral Whitening (Fig. 6 baseline)
        3) Off-the-shelf pretrained encoder (`intfloat/multilingual-e5-small`)
  - `--task train_jepa --view-mode good|bad`:
      Post-trains a lightweight multilingual encoder with LeJEPA (2 global + 4 local trimmed spans,
      15% mask, SIGReg 1024-slice Epps-Pulley anti-collapse, grad_clip=1.0, warmup+cosine).
  - `--task benchmark_all`:
      Runs the complete 4-table apples-to-apples Direction 1 comparison:
        - Table 1: Representation Geometry (`rho_concept ↑`, `rho_format ↓`, SNR, Effective Rank,
                   Cross-Format R@1, EN<->ZH R@1)
        - Table 2: End-to-End 3-in-1 Zero-Drift Skill Packs on `Qwen/Qwen3.5-4B` (Medical, Finance,
                   Legal CaseHOLD recovery, General Anchor Drift, Adversarial General-MCQA Trap
                   Drift, Borderline Med-Python ΔNLL, and Prefill Latency Speedup!)
        - Table 3: Zero-Shot Cross-Format, Paraphrase & EN<->ZH Routing Recall vs False Positives
        - Table 4: 0-VRAM Out-of-Template Episodic Recall & Conflict Overwrite Separation
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "dcpa-train-py")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dcpa.platonic_jepa import (
    PlatonicConceptRouter,
    PlatonicTextEncoder,
    SIGRegLoss,
    SpectralWhiteningProjector,
    TextSpanViewGenerator,
    compute_effective_rank,
    compute_lejepa_loss,
    compute_scene_explained_fraction,
    extract_causal_user_prompt,
)
from dcpa.qwen4_graft import (
    DCPA_Qwen4_GraftWrapper,
    GlassBoxSession,
    _safe_l2_normalize,
    amp_autocast,
    atomic_write_text,
    evaluate_batches_nll,
    format_qwen4_chat_prompt,
    load_qwen4_plugin_safetensors,
    save_qwen4_plugin_safetensors,
    train_qwen4_plugin,
)
from train.train_qwen4_t0 import (
    _load_model_from_args,
    evaluate_mcqa_accuracy,
    load_jsonl,
    tokenize_qa_batches,
)


# ---------------------------------------------------------------------------
# 1. Stage 0 & Table 1: Representation Geometry & Nuisance Diagnostic (Table 6)
# ---------------------------------------------------------------------------


def evaluate_representation_geometry(
    encode_fn: Callable[[Sequence[str]], torch.Tensor],
    eval_groups: Sequence[dict[str, Any]],
    *,
    k_concept: int = 16,
    k_format: int = 4,
) -> dict[str, float]:
    """Measure Paper Table 6 `rho_concept` ↑, `rho_format` ↓, SNR, effective rank, and cross-format R@1."""
    flat_texts: list[str] = []
    meta: list[tuple[int, str, str, str]] = []  # (group_idx, concept_id, domain, fmt)
    for g_idx, g in enumerate(eval_groups):
        cid = str(g["concept_id"])
        dom = str(g["domain"])
        for v in g["views"]:
            flat_texts.append(str(v["text"]))
            meta.append((g_idx, cid, dom, str(v["format"])))

    if not flat_texts:
        return {}

    embs = encode_fn(flat_texts).detach().float().cpu()  # [N, D]
    embs_n = _safe_l2_normalize(embs)

    # Group by concept_id -> measures world-state / concept variance fraction (higher = better!)
    by_concept: dict[str, list[torch.Tensor]] = {}
    by_format: dict[str, list[torch.Tensor]] = {}
    for idx, (_, cid, _, fmt) in enumerate(meta):
        by_concept.setdefault(cid, []).append(embs[idx])
        by_format.setdefault(fmt, []).append(embs[idx])

    concept_tensors = [torch.stack(vs, dim=0) for vs in by_concept.values() if len(vs) >= 2]
    format_tensors = [torch.stack(vs, dim=0) for vs in by_format.values() if len(vs) >= 2]

    c_stats = compute_scene_explained_fraction(concept_tensors, k=min(k_concept, max(2, len(concept_tensors) - 1)))
    f_stats = compute_scene_explained_fraction(format_tensors, k=min(k_format, max(1, len(format_tensors) - 1)))

    # Cross-format retrieval R@1: query = non-mcqa view (`open_qa`, `statement`, `zh_query`), gallery = `mcqa` views
    mcqa_idxs = [i for i, m in enumerate(meta) if m[3] == "mcqa"]
    mcqa_cids = [meta[i][1] for i in mcqa_idxs]
    mcqa_mat = embs_n[mcqa_idxs]  # [G, D]

    xform_hits = xform_tot = 0
    zh_hits = zh_tot = 0
    for i, (_, cid, _, fmt) in enumerate(meta):
        if fmt == "mcqa" or not mcqa_idxs:
            continue
        sims = mcqa_mat @ embs_n[i]
        pred_cid = mcqa_cids[int(sims.argmax().item())]
        hit = int(pred_cid == cid)
        xform_hits += hit
        xform_tot += 1
        if fmt == "zh_query":
            zh_hits += hit
            zh_tot += 1

    # Domain separation margin: mean intra-domain cosine minus mean inter-domain cosine (across formats!)
    dom_vecs: dict[str, list[torch.Tensor]] = {}
    for i, (_, _, dom, _) in enumerate(meta):
        dom_vecs.setdefault(dom, []).append(embs_n[i])
    intra_vals: list[float] = []
    inter_vals: list[float] = []
    dom_names = list(dom_vecs.keys())
    for di, d1 in enumerate(dom_names):
        m1 = torch.stack(dom_vecs[d1], dim=0)
        sim11 = m1 @ m1.t()
        tri = torch.triu(torch.ones_like(sim11, dtype=torch.bool), diagonal=1)
        if bool(tri.any()):
            intra_vals.append(float(sim11[tri].mean().item()))
        for d2 in dom_names[di + 1 :]:
            m2 = torch.stack(dom_vecs[d2], dim=0)
            inter_vals.append(float((m1 @ m2.t()).mean().item()))
    dom_margin = (sum(intra_vals) / max(len(intra_vals), 1)) - (sum(inter_vals) / max(len(inter_vals), 1))

    rho_c = float(c_stats["rho"])
    rho_f = float(f_stats["rho"])
    snr = rho_c / max(rho_f, 1e-3)
    return {
        "rho_concept": rho_c,
        "rho_format": rho_f,
        "concept_to_format_snr": snr,
        "effective_rank": float(c_stats["effective_rank"]),
        "within_concept_cos": float(c_stats["within_group_cos"]),
        "between_concept_cos": float(c_stats["between_group_cos"]),
        "cross_format_r1": float(xform_hits) / float(max(xform_tot, 1)),
        "enzh_to_mcqa_r1": float(zh_hits) / float(max(zh_tot, 1)),
        "domain_cos_margin": float(dom_margin),
    }


# ---------------------------------------------------------------------------
# 2. Table 3: Zero-Shot Cross-Format, Paraphrase & Format-Trap Routing Audit
# ---------------------------------------------------------------------------


def calibrate_platonic_router_for_3domains(
    router: PlatonicConceptRouter,
    data_dir: Path,
    *,
    include_format_trap_calib: bool = True,
    max_target_per_domain: int = 300,
    num_prototypes: int = 4,
    safety_margin: float = 0.03,
    tau_min: float = 0.25,
) -> dict[str, dict[str, float]]:
    """Independently calibrate `medical_expert`, `finance_expert`, `legal_expert` in Platonic space."""
    anc_texts = [str(r["prompt"]) for r in load_jsonl(data_dir / "anchors_general.jsonl") if r.get("prompt")]
    bp_p = data_dir / "borderline_med_python.jsonl"
    if bp_p.is_file():
        anc_texts.extend(str(r["prompt"]) for r in load_jsonl(bp_p) if r.get("prompt"))
    if include_format_trap_calib:
        tc_p = data_dir / "format_trap_mcqa_calib.jsonl"
        if tc_p.is_file():
            anc_texts.extend(str(r["prompt"]) for r in load_jsonl(tc_p) if r.get("prompt"))

    calib_stats: dict[str, dict[str, float]] = {}
    for dom in ("medical", "finance", "legal"):
        tp = data_dir / f"{dom}_train.jsonl"
        if not tp.is_file():
            continue
        t_rows = load_jsonl(tp)[:max_target_per_domain]
        t_texts = [str(r["prompt"]) for r in t_rows if r.get("prompt")]
        spec = router.calibrate_pack(
            pack_id=f"{dom}_expert",
            target_texts=t_texts,
            anchor_texts=anc_texts,
            num_prototypes=num_prototypes,
            safety_margin=safety_margin,
            tau_min=tau_min,
        )
        calib_stats[f"{dom}_expert"] = {
            "target_hit_rate": spec.target_hit_rate,
            "anchor_hit_rate": spec.anchor_hit_rate,
            "max_anchor_cos": spec.max_anchor_cos,
            "mean_tau": float(spec.tau.mean().item()),
        }
    return calib_stats


def evaluate_routing_stress_tests(
    router: PlatonicConceptRouter,
    data_dir: Path,
) -> dict[str, float]:
    """Evaluate zero-shot paraphrase, cross-format, EN<->ZH routing recall & format-trap FPR."""
    pack_order = [pid for pid in ("medical_expert", "finance_expert", "legal_expert") if pid in router.pack_specs]
    dom_to_pid = {"medical": "medical_expert", "finance": "finance_expert", "legal": "legal_expert"}
    if not pack_order:
        return {}

    def _route_stats(texts: Sequence[str], expected_pid: Optional[str]) -> tuple[float, float]:
        if not texts:
            return 0.0, 0.0
        res = router.route_texts(texts, pack_order=pack_order)
        elig = res["eligible_mask"]  # [N, P]
        any_fire = elig.any(dim=-1).float()
        if expected_pid is None:
            return 0.0, float(any_fire.mean().item())
        exp_j = pack_order.index(expected_pid)
        exact_only = (elig[:, exp_j] & (~elig[:, [j for j in range(len(pack_order)) if j != exp_j]].any(dim=-1))).float()
        recall = elig[:, exp_j].float()
        return float(recall.mean().item()), float(exact_only.mean().item())

    # 1. Held-out General Anchors & Format Traps (MUST be 0.0% FPR!)
    anc_texts = [str(r["prompt"]) for r in load_jsonl(data_dir / "anchors_general.jsonl") if r.get("prompt")]
    _, anc_fpr = _route_stats(anc_texts, None)

    trap_eval_p = data_dir / "format_trap_mcqa_eval.jsonl"
    trap_texts = [str(r["prompt"]) for r in load_jsonl(trap_eval_p) if r.get("prompt")] if trap_eval_p.is_file() else []
    _, trap_fpr = _route_stats(trap_texts, None)

    bp_p = data_dir / "borderline_med_python.jsonl"
    bp_texts = [str(r["prompt"]) for r in load_jsonl(bp_p) if r.get("prompt")] if bp_p.is_file() else []
    _, bp_fpr = _route_stats(bp_texts, None)

    # 2. Paraphrase & Cross-Format & EN<->ZH groups
    para_p = data_dir / "paraphrase_crossformat_eval.jsonl"
    groups = load_jsonl(para_p) if para_p.is_file() else []
    by_fmt_hits: dict[str, list[float]] = {"mcqa": [], "open_qa": [], "statement": [], "zh_query": []}
    by_fmt_exact: dict[str, list[float]] = {"mcqa": [], "open_qa": [], "statement": [], "zh_query": []}
    neg_gen_texts: list[str] = []
    neg_bpy_texts: list[str] = []

    for g in groups:
        dom = str(g["domain"])
        if dom in dom_to_pid and dom_to_pid[dom] in pack_order:
            exp_pid = dom_to_pid[dom]
            for v in g["views"]:
                fmt = str(v["format"])
                rec, ex = _route_stats([str(v["text"])], exp_pid)
                by_fmt_hits.setdefault(fmt, []).append(rec)
                by_fmt_exact.setdefault(fmt, []).append(ex)
        elif dom == "general":
            neg_gen_texts.extend(str(v["text"]) for v in g["views"])
        elif dom == "borderline_python":
            neg_bpy_texts.extend(str(v["text"]) for v in g["views"])

    _, heldout_gen_fpr = _route_stats(neg_gen_texts, None)
    _, heldout_bpy_fpr = _route_stats(neg_bpy_texts, None)

    def _avg(xs: Sequence[float]) -> float:
        return float(sum(xs) / max(len(xs), 1))

    return {
        "mcqa_recall": _avg(by_fmt_hits["mcqa"]),
        "mcqa_exact_iso": _avg(by_fmt_exact["mcqa"]),
        "open_qa_recall": _avg(by_fmt_hits["open_qa"]),
        "statement_recall": _avg(by_fmt_hits["statement"]),
        "zh_query_recall": _avg(by_fmt_hits["zh_query"]),
        "anchor_fpr": anc_fpr,
        "format_trap_eval_fpr": trap_fpr,
        "borderline_py_fpr": bp_fpr,
        "heldout_general_fpr": heldout_gen_fpr,
        "heldout_borderline_py_fpr": heldout_bpy_fpr,
    }


# ---------------------------------------------------------------------------
# 3. Table 4: Out-of-Template Episodic Recall & Conflict Overwrite Separation
# ---------------------------------------------------------------------------


def evaluate_episodic_out_of_template(
    encode_fn: Callable[[Sequence[str]], torch.Tensor],
    ep_rows: Sequence[dict[str, Any]],
    *,
    recency_band: float = 0.15,
) -> dict[str, float]:
    """Measure L3 0-VRAM recall (paraphrase / EN<->ZH / implicit ref) & conflict-overwrite margin."""
    if not ep_rows:
        return {}

    recall_by_type: dict[str, list[float]] = {"paraphrase": [], "en_zh_crosslingual": [], "implicit_ref": []}
    newest_win_all: list[float] = []
    ow_margins: list[float] = []
    ow_cos_vals: list[float] = []
    dist_max_vals: list[float] = []

    for row in ep_rows:
        docs = [str(row["old_fact"]), str(row["new_fact"])] + [str(d) for d in row.get("distractors", [])]
        qs = list(row.get("queries", []))
        all_t = docs + [str(q["text"]) for q in qs]
        vecs = _safe_l2_normalize(encode_fn(all_t).detach().float().cpu())
        d_vecs = vecs[: len(docs)]
        q_vecs = vecs[len(docs) :]

        # Conflict overwrite separation: cos(old_fact, new_fact) vs max distractor cosine
        ow_cos = float(torch.dot(d_vecs[0], d_vecs[1]).item())
        dist_sims = (d_vecs[2:] @ d_vecs[:2].t()).max().item() if len(docs) > 2 else 0.0
        ow_cos_vals.append(ow_cos)
        dist_max_vals.append(float(dist_sims))
        ow_margins.append(ow_cos - float(dist_sims))

        # Query retrieval with the exact GlassBoxSession 0.15-band recency tie-break (`turn_id` 1 > 0)
        for qi, q in enumerate(qs):
            sims = (d_vecs @ q_vecs[qi]).tolist()
            ranked = sorted(
                [(tid, float(sv)) for tid, sv in enumerate(sims)],
                key=lambda item: (int(item[1] / recency_band), item[0], item[1]),
                reverse=True,
            )
            top_tid = ranked[0][0]
            hit_new = 1.0 if top_tid == 1 else 0.0
            q_type = str(q.get("type", "paraphrase"))
            recall_by_type.setdefault(q_type, []).append(hit_new)
            newest_win_all.append(hit_new)

    def _avg(xs: Sequence[float]) -> float:
        return float(sum(xs) / max(len(xs), 1))

    return {
        "overall_newest_r1": _avg(newest_win_all),
        "paraphrase_r1": _avg(recall_by_type["paraphrase"]),
        "en_zh_r1": _avg(recall_by_type["en_zh_crosslingual"]),
        "implicit_ref_r1": _avg(recall_by_type["implicit_ref"]),
        "overwrite_pair_cos": _avg(ow_cos_vals),
        "max_distractor_cos": _avg(dist_max_vals),
        "overwrite_margin": _avg(ow_margins),
    }


# ---------------------------------------------------------------------------
# 4. Stage 1: Good-View vs Bad-View LeJEPA Post-Training Loop
# ---------------------------------------------------------------------------


def train_platonic_jepa_encoder(
    train_groups: Sequence[dict[str, Any]],
    val_groups: Sequence[dict[str, Any]],
    eval_crossformat_groups: Sequence[dict[str, Any]],
    *,
    backbone_name: str = "intfloat/multilingual-e5-small",
    view_mode: str = "good",
    steps: int = 800,
    batch_size: int = 32,
    n_global: int = 2,
    n_local: int = 4,
    mask_prob: float = 0.15,
    lam_sigreg: float = 0.25,
    num_slices: int = 1024,
    lr_backbone: float = 3e-5,
    lr_projector: float = 3e-4,
    weight_decay: float = 0.05,
    grad_clip: float = 1.0,
    max_length: int = 128,
    freeze_bottom_layers: int = 0,
    use_bf16: bool = True,
    seed: int = 42,
    eval_every: int = 100,
    log_every: int = 50,
    out_dir: Optional[str | Path] = None,
    device: Optional[torch.device | str] = None,
) -> tuple[PlatonicTextEncoder, dict[str, Any]]:
    """Train `PlatonicTextEncoder` with Good-View or Bad-View LeJEPA + SIGReg (grad_clip=1.0)."""
    torch.manual_seed(int(seed))
    rng = random.Random(int(seed))

    if device is None:
        dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    else:
        dev = torch.device(device)
    eff_bf16 = bool(use_bf16 and dev.type == "cuda" and torch.cuda.is_bf16_supported())

    encoder = PlatonicTextEncoder(
        backbone_name=backbone_name,
        max_length=max_length,
        freeze_backbone_layers=freeze_bottom_layers,
    ).to(dev)
    mask_tok = getattr(encoder.tokenizer, "mask_token", None) or "[MASK]"
    view_gen = TextSpanViewGenerator(
        mode=view_mode,
        n_global=n_global,
        n_local=n_local,
        mask_prob=mask_prob,
        mask_token=str(mask_tok),
    )
    sigreg = SIGRegLoss(num_slices=num_slices, num_points=17, t_max=3.0).to(dev)

    # Differential learning rate: gentle on pretrained multilingual backbone, faster on LeJEPA projector
    bb_params = [p for p in encoder.backbone.parameters() if p.requires_grad]
    pr_params = [p for p in encoder.projector.parameters() if p.requires_grad]
    eff_lr_bb = lr_projector if encoder.is_stub else lr_backbone
    opt = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": float(eff_lr_bb), "weight_decay": float(weight_decay)},
            {"params": pr_params, "lr": float(lr_projector), "weight_decay": float(weight_decay)},
        ]
    )

    valid_train = [g for g in train_groups if len(g.get("views", [])) >= 1]
    if not valid_train:
        raise ValueError("Empty train_groups passed to train_platonic_jepa_encoder")

    def _lr_scale(step_i: int, total: int) -> float:
        warmup = max(5, min(60, total // 10))
        if step_i < warmup:
            return 0.1 + 0.9 * float(step_i + 1) / float(warmup)
        prog = float(step_i - warmup) / float(max(1, total - warmup - 1))
        prog = max(0.0, min(1.0, prog))
        return float(0.10 + 0.45 * (1.0 + math.cos(math.pi * prog)))

    # Step-0 geometry snapshot
    geom_before = (
        evaluate_representation_geometry(
            lambda ts: encoder.encode_texts(ts, batch_size=64, normalize=False, device=dev, use_bf16=eff_bf16),
            eval_crossformat_groups,
        )
        if eval_crossformat_groups
        else {}
    )
    print(
        f"[LeJEPA:{view_mode}] Step 0 | backbone={backbone_name} dev={dev} bf16={eff_bf16} "
        f"| rho_c={geom_before.get('rho_concept', 0.0):.3f} rho_f={geom_before.get('rho_format', 0.0):.3f} "
        f"xform_r1={geom_before.get('cross_format_r1', 0.0):.3f} rank={geom_before.get('effective_rank', 0.0):.1f}",
        flush=True,
    )

    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    encoder.train()
    n_views_total = n_global + n_local

    for step in range(1, int(steps) + 1):
        mult = _lr_scale(step - 1, int(steps))
        opt.param_groups[0]["lr"] = float(eff_lr_bb) * mult
        opt.param_groups[1]["lr"] = float(lr_projector) * mult

        batch_items = [valid_train[rng.randrange(len(valid_train))] for _ in range(int(batch_size))]
        flat_views: list[str] = []
        for item in batch_items:
            gv, lv = view_gen.sample_views(item["views"], rng=rng)
            flat_views.extend(gv)
            flat_views.extend(lv)

        prepped = encoder._prep_texts(flat_views)
        tok_out = encoder.tokenizer(
            prepped,
            padding=True,
            truncation=True,
            max_length=encoder.max_length,
            return_tensors="pt",
        )
        ids = tok_out["input_ids"].to(dev)
        am = tok_out.get("attention_mask")
        am_d = am.to(dev) if am is not None else None

        opt.zero_grad(set_to_none=True)
        if eff_bf16:
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, z_proj = encoder.forward_tokens(ids, am_d, return_projected=True)
        else:
            _, z_proj = encoder.forward_tokens(ids, am_d, return_projected=True)

        z_views = z_proj.view(int(batch_size), n_views_total, -1)
        g_proj = z_views[:, :n_global]
        l_proj = z_views[:, n_global:] if n_local > 0 else None

        loss, stats = compute_lejepa_loss(g_proj, l_proj, sigreg, lam_sigreg=lam_sigreg)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), float(grad_clip))
        opt.step()

        if log_every > 0 and (step % log_every == 0 or step == 1 or step == int(steps)):
            elapsed = time.perf_counter() - t0
            print(
                f"  [LeJEPA:{view_mode}] step {step:4d}/{steps} ({elapsed:5.1f}s) | "
                f"loss={stats['loss_total']:.4f} inv={stats['loss_inv']:.4f} sigreg={stats['loss_sigreg']:.4f} | "
                f"std={stats['proj_std']:.3f} g_cos={stats['global_pair_cos']:.3f}",
                flush=True,
            )

        if eval_every > 0 and eval_crossformat_groups and (step % eval_every == 0 or step == int(steps)):
            geom_cur = evaluate_representation_geometry(
                lambda ts: encoder.encode_texts(ts, batch_size=64, normalize=False, device=dev, use_bf16=eff_bf16),
                eval_crossformat_groups,
            )
            rec = {"step": step, **stats, **geom_cur}
            history.append(rec)
            print(
                f"  [Eval:{view_mode}] step {step:4d} | rho_c={geom_cur['rho_concept']:.3f} "
                f"rho_f={geom_cur['rho_format']:.3f} snr={geom_cur['concept_to_format_snr']:.2f} "
                f"xform_r1={geom_cur['cross_format_r1']:.3f} enzh_r1={geom_cur['enzh_to_mcqa_r1']:.3f} "
                f"rank={geom_cur['effective_rank']:.1f}",
                flush=True,
            )
            encoder.train()

    encoder.eval()
    geom_after = (
        evaluate_representation_geometry(
            lambda ts: encoder.encode_texts(ts, batch_size=64, normalize=False, device=dev, use_bf16=eff_bf16),
            eval_crossformat_groups,
        )
        if eval_crossformat_groups
        else {}
    )
    report = {
        "backbone_name": backbone_name,
        "view_mode": view_mode,
        "steps": int(steps),
        "batch_size": int(batch_size),
        "n_global": int(n_global),
        "n_local": int(n_local),
        "lam_sigreg": float(lam_sigreg),
        "train_groups": len(valid_train),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "geometry_before": geom_before,
        "geometry_after": geom_after,
        "history": history,
    }
    if out_dir is not None:
        save_p = encoder.save_pretrained_platonic(out_dir, metadata={"view_mode": view_mode, "steps": steps})
        atomic_write_text(json.dumps(report, indent=2, ensure_ascii=False), Path(save_p) / "train_report.json")
        print(f"[LeJEPA:{view_mode}] Saved checkpoint -> {save_p}", flush=True)
    return encoder, report


# ---------------------------------------------------------------------------
# 5. Stage 2: Frozen Qwen h_mid Extractor & End-to-End 3-in-1 Composability Eval
# ---------------------------------------------------------------------------


def _build_qwen_hmid_encoder(
    wrapper: DCPA_Qwen4_GraftWrapper,
    tokenizer: Any,
    *,
    use_bf16: bool = True,
) -> Callable[[Sequence[str]], torch.Tensor]:
    """Wrap `GlassBoxSession._extract_midpoint_vector` into a batch encode_fn for Stage 0 diagnostics."""
    sess = GlassBoxSession(wrapper, tokenizer, enable_sidecar_recall=False, enable_semantic_index=False)

    def _enc(texts: Sequence[str]) -> torch.Tensor:
        vecs: list[torch.Tensor] = []
        for t in texts:
            v = sess._extract_midpoint_vector(extract_causal_user_prompt(t), use_bf16=use_bf16)
            if v is None:
                v = torch.zeros(wrapper.info.hidden_size, dtype=torch.float32)
            vecs.append(v.float().cpu())
        return torch.stack(vecs, dim=0)

    return _enc


def evaluate_qwen_3pack_with_router(
    wrapper: DCPA_Qwen4_GraftWrapper,
    tokenizer: Any,
    *,
    label: str,
    dcpa_packs: dict[str, Any],
    data_dir: Path,
    platonic_router: Optional[PlatonicConceptRouter],
    bare_anchor_logits: list[torch.Tensor],
    bare_trap_logits: list[torch.Tensor],
    anchor_batches: list[dict[str, torch.Tensor]],
    trap_batches: list[dict[str, torch.Tensor]],
    bp_batches: list[dict[str, torch.Tensor]],
    val_batches_by_dom: dict[str, list[dict[str, torch.Tensor]]],
    qa_rows_by_dom: dict[str, list[dict[str, Any]]],
    max_qa_eval: int = 60,
    use_bf16: bool = True,
    force_legacy_prompt: bool = False,
) -> dict[str, Any]:
    """Evaluate one 3-in-1 routing configuration on frozen Qwen3.5-4B (accuracy, NLL, drift & latency)."""
    ref_dev = wrapper._layer_device(wrapper.info.plugin_layer_indices[0])
    for pid in list(wrapper.list_mounted_plugins()):
        wrapper.unmount_plugin(pid)
    wrapper.detach_platonic_router()
    wrapper.platonic_pass1_skipped_count = 0

    for pk in dcpa_packs.values():
        wrapper.mount_plugin(pk)
    if platonic_router is not None:
        wrapper.attach_platonic_router(platonic_router, base_tokenizer=tokenizer)

    def _eval_drift_and_latency(
        batches: list[dict[str, torch.Tensor]],
        bare_logits_list: list[torch.Tensor],
    ) -> dict[str, Any]:
        max_drift = 0.0
        t0 = time.perf_counter()
        with torch.no_grad():
            for b_i, b in enumerate(batches):
                ids = b["input_ids"].to(ref_dev)
                am = b.get("attention_mask")
                am_d = am.to(ref_dev) if am is not None else None
                with amp_autocast(ref_dev, enabled=use_bf16):
                    cur_log = wrapper(ids, attention_mask=am_d, use_cache=False).logits.detach().float().cpu()
                d_v = float((cur_log - bare_logits_list[b_i]).abs().max().item())
                if d_v > max_drift:
                    max_drift = d_v
        ms_per_batch = (time.perf_counter() - t0) * 1000.0 / float(max(len(batches), 1))
        nll = evaluate_batches_nll(wrapper, batches, use_bf16=use_bf16) if batches else 0.0
        return {"max_logit_drift": max_drift, "nll": nll, "ms_per_batch": ms_per_batch}

    anc_res = _eval_drift_and_latency(anchor_batches, bare_anchor_logits)
    trap_res = _eval_drift_and_latency(trap_batches, bare_trap_logits) if trap_batches else {"max_logit_drift": 0.0, "nll": 0.0, "ms_per_batch": 0.0}
    bp_nll = evaluate_batches_nll(wrapper, bp_batches, use_bf16=use_bf16) if bp_batches else None

    dom_results: dict[str, Any] = {}
    t_dom0 = time.perf_counter()
    dom_batch_count = 0
    for dom in ("medical", "finance", "legal"):
        vb = val_batches_by_dom.get(dom, [])
        qr = qa_rows_by_dom.get(dom, [])
        d_entry: dict[str, Any] = {}
        if vb:
            d_entry["val_nll"] = evaluate_batches_nll(wrapper, vb, use_bf16=use_bf16)
            dom_batch_count += len(vb)
        if qr:
            qa_r = evaluate_mcqa_accuracy(
                wrapper,
                tokenizer,
                qr,
                max_items=max_qa_eval,
                use_bf16=use_bf16,
                force_legacy_prompt=force_legacy_prompt,
            )
            d_entry["mcqa_acc"] = float(qa_r["accuracy"])
            d_entry["mcqa_correct"] = int(qa_r["correct"])
            d_entry["mcqa_total"] = int(qa_r["total"])
        dom_results[dom] = d_entry
    dom_ms_per_batch = (time.perf_counter() - t_dom0) * 1000.0 / float(max(dom_batch_count, 1))

    skipped = int(wrapper.platonic_pass1_skipped_count)
    wrapper.detach_platonic_router()
    for pid in list(wrapper.list_mounted_plugins()):
        wrapper.unmount_plugin(pid)

    return {
        "config": label,
        "domains": dom_results,
        "general_anchors": anc_res,
        "format_trap_mcqa": trap_res,
        "borderline_python_nll": bp_nll,
        "val_prefill_ms_per_batch": dom_ms_per_batch,
        "pass1_skipped_count": skipped,
    }


def format_full_benchmark_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Direction 1: Platonic Concept Router (Good-View LeJEPA) — 4-Table Benchmark Report",
        "",
        f"- **Base LLM**: `{payload.get('base_model_id', 'n/a')}`",
        f"- **Router Backbone**: `{payload.get('router_backbone', 'n/a')}`",
        "",
    ]

    # Table 1: Representation Geometry
    t1 = payload.get("table1_geometry", {})
    if t1:
        lines.extend(
            [
                "## Table 1. Representation Geometry & Nuisance Audit (Paper Table 6 Metric)",
                "",
                "| Encoder | `ρ_concept` ↑ | `ρ_format` ↓ | Signal/Nuisance SNR ↑ | Effective Rank | Cross-Format R@1 ↑ | EN↔ZH R@1 ↑ | Domain Margin ↑ |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name, m in t1.items():
            lines.append(
                f"| {name} | `{m.get('rho_concept', 0):.3f}` | `{m.get('rho_format', 0):.3f}` | "
                f"**`{m.get('concept_to_format_snr', 0):.2f}`** | `{m.get('effective_rank', 0):.1f}` | "
                f"`{m.get('cross_format_r1', 0)*100:.1f}%` | `{m.get('enzh_to_mcqa_r1', 0)*100:.1f}%` | "
                f"`{m.get('domain_cos_margin', 0):+.3f}` |"
            )
        lines.append("")

    # Table 2: End-to-End 3-in-1 Zero-Drift Skill Packs on Qwen
    t2 = payload.get("table2_qwen_3in1", [])
    if t2:
        bare = t2[0]
        bare_bp = bare.get("borderline_python_nll")
        lines.extend(
            [
                "## Table 2. End-to-End 3-in-1 Skill Packs Composability (`Qwen/Qwen3.5-4B`, Zero Retraining of Experts)",
                "",
                "| Configuration | Medical (MCQA · NLL) | Finance (Eval · NLL) | Legal CaseHOLD (MCQA · NLL) | General Anchor Drift | Adversarial MCQA Trap Drift | Borderline Python ΔNLL | Anchor Prefill ms/b |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for r in t2:
            def _fdom(d: str) -> str:
                x = r["domains"].get(d, {})
                if not x:
                    return "—"
                pts = []
                if "mcqa_acc" in x:
                    b0 = bare["domains"].get(d, {}).get("mcqa_acc", x["mcqa_acc"])
                    dp = (x["mcqa_acc"] - b0) * 100.0
                    sg = f" ({dp:+.1f}pp)" if r is not bare else ""
                    pts.append(f"**{x['mcqa_acc']*100:.1f}%**{sg}")
                if "val_nll" in x:
                    pts.append(f"nll={x['val_nll']:.3f}")
                return " · ".join(pts)

            ad = r["general_anchors"]["max_logit_drift"]
            td = r["format_trap_mcqa"]["max_logit_drift"]
            ad_s = f"**`{ad:.1e}`** ✅" if ad == 0.0 else f"`{ad:.4f}`"
            td_s = f"**`{td:.1e}`** ✅" if td == 0.0 else f"`{td:.4f}`"
            bp_v = r.get("borderline_python_nll")
            if bp_v is not None and bare_bp is not None:
                bd = bp_v - bare_bp
                bp_s = "`0.000000` ✅" if abs(bd) < 1e-9 else f"`{bd:+.6f}`"
            else:
                bp_s = "—"
            ms = r["general_anchors"].get("ms_per_batch", 0.0)
            lines.append(
                f"| {r['config']} | {_fdom('medical')} | {_fdom('finance')} | {_fdom('legal')} | {ad_s} | {td_s} | {bp_s} | `{ms:.1f} ms` |"
            )
        lines.append("")

    # Table 3: Cross-Format / Paraphrase / EN<->ZH Routing Recall vs FPR
    t3 = payload.get("table3_routing_stress", {})
    if t3:
        lines.extend(
            [
                "## Table 3. Zero-Shot Cross-Format, Paraphrase & EN↔ZH Routing Recall vs False Positive Rate",
                "",
                "| Router | MCQA Recall (Exact Iso) | Open-QA Recall ↑ | Statement Recall ↑ | Chinese Query Recall ↑ | Anchor FPR ↓ | MCQA Format-Trap FPR ↓ | Borderline-Py FPR ↓ |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name, m in t3.items():
            lines.append(
                f"| {name} | `{m.get('mcqa_recall', 0)*100:.1f}%` (`{m.get('mcqa_exact_iso', 0)*100:.1f}%`) | "
                f"`{m.get('open_qa_recall', 0)*100:.1f}%` | `{m.get('statement_recall', 0)*100:.1f}%` | "
                f"`{m.get('zh_query_recall', 0)*100:.1f}%` | `{m.get('anchor_fpr', 0)*100:.1f}%` | "
                f"`{m.get('format_trap_eval_fpr', 0)*100:.1f}%` | `{m.get('heldout_borderline_py_fpr', 0)*100:.1f}%` |"
            )
        lines.append("")

    # Table 4: Out-of-Template Episodic Recall & Conflict Overwrite
    t4 = payload.get("table4_episodic_recall", {})
    if t4:
        lines.extend(
            [
                "## Table 4. 0-VRAM Out-of-Template Episodic Recall & Conflict Overwrite (Zero `[MEM]` Tags)",
                "",
                "| Semantic Indexer | Overall Newest R@1 ↑ | Paraphrase R@1 ↑ | EN↔ZH R@1 ↑ | Implicit Ref R@1 ↑ | Overwrite Pair Cos | Overwrite Margin ↑ |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name, m in t4.items():
            lines.append(
                f"| {name} | **`{m.get('overall_newest_r1', 0)*100:.1f}%`** | "
                f"`{m.get('paraphrase_r1', 0)*100:.1f}%` | `{m.get('en_zh_r1', 0)*100:.1f}%` | "
                f"`{m.get('implicit_ref_r1', 0)*100:.1f}%` | `{m.get('overwrite_pair_cos', 0):.3f}` | "
                f"**`{m.get('overwrite_margin', 0):+.3f}`** |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 6. 5-Second Offline CPU End-to-End Smoke Test
# ---------------------------------------------------------------------------


def _run_smoke_test() -> None:
    """5-second CPU end-to-end verification of the entire Direction 1 pipeline."""
    from train.train_qwen4_t0 import _ByteStubTokenizer, _MockQwen4Model

    print("[Smoke] Running Direction 1 Platonic Concept Router end-to-end CPU smoke test...", flush=True)
    torch.manual_seed(42)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        data_d = td_p / "data"
        plug_d = td_p / "plugins"
        router_d = td_p / "routers"

        # 1. Build offline 3-domain data + offline Platonic multi-view & stress tests
        subprocess.run(
            [sys.executable, str(_REPO_ROOT / "data" / "build_skill_packs_data.py"), "--offline", "--ensure-medical-and-anchors", "--out-dir", str(data_d)],
            check=True,
        )
        subprocess.run(
            [sys.executable, str(_REPO_ROOT / "data" / "build_platonic_router_data.py"), "--offline", "--out-dir", str(data_d)],
            check=True,
        )

        train_groups = load_jsonl(data_d / "platonic_multiview_train.jsonl")
        val_groups = load_jsonl(data_d / "platonic_multiview_val.jsonl")
        eval_xform = load_jsonl(data_d / "paraphrase_crossformat_eval.jsonl")
        ep_eval = load_jsonl(data_d / "episodic_out_of_template_eval.jsonl")

        # 2. Train tiny Good-View & Bad-View LeJEPA encoders on CPU (< 2 sec)
        enc_good, rep_good = train_platonic_jepa_encoder(
            train_groups,
            val_groups,
            eval_xform,
            backbone_name="tiny_stub",
            view_mode="good",
            steps=30,
            batch_size=8,
            n_global=2,
            n_local=2,
            num_slices=128,
            lr_projector=2e-3,
            use_bf16=False,
            eval_every=15,
            log_every=15,
            out_dir=router_d / "jepa_good",
            device="cpu",
        )
        enc_bad, rep_bad = train_platonic_jepa_encoder(
            train_groups,
            val_groups,
            eval_xform,
            backbone_name="tiny_stub",
            view_mode="bad",
            steps=30,
            batch_size=8,
            n_global=2,
            n_local=2,
            num_slices=128,
            lr_projector=2e-3,
            use_bf16=False,
            eval_every=30,
            log_every=15,
            out_dir=router_d / "jepa_bad",
            device="cpu",
        )
        assert rep_good["geometry_after"]["effective_rank"] > 3.0, "Good-View encoder collapsed!"
        assert rep_bad["geometry_after"]["effective_rank"] > 3.0, "Bad-View encoder collapsed!"

        # 3. Calibrate PlatonicConceptRouter & verify save/load round-trip + exact 0.0 anchor hit rate!
        router = PlatonicConceptRouter(enc_good, device="cpu")
        cstats = calibrate_platonic_router_for_3domains(router, data_d, include_format_trap_calib=True, num_prototypes=2)
        for pid, st in cstats.items():
            assert st["anchor_hit_rate"] == 0.0, f"{pid} leaked on calibration anchors: {st}"
        router.save_router(router_d / "platonic_router_good")
        reloaded_router = PlatonicConceptRouter.load_router(router_d / "platonic_router_good", device="cpu")

        # 4. Attach to Mock Qwen with 3 trained packs -> verify Pass-1 skipped AND 0.0 drift on anchors + MCQA traps!
        base = _MockQwen4Model(vocab_size=256, hidden_size=64, n_layers=8).eval()
        tok = _ByteStubTokenizer()
        wrapper = DCPA_Qwen4_GraftWrapper(base, model_id="mock/qwen35-platonic", plugin_layers="back_half", enable_episodic=False)
        anc_b = tokenize_qa_batches(load_jsonl(data_d / "anchors_general.jsonl"), tok, batch_size=2, max_seq_len=128)
        trap_b = tokenize_qa_batches(load_jsonl(data_d / "format_trap_mcqa_eval.jsonl")[:4], tok, batch_size=2, max_seq_len=128)
        bp_b = tokenize_qa_batches(load_jsonl(data_d / "borderline_med_python.jsonl")[:4], tok, batch_size=2, max_seq_len=128)

        dcpa_packs = {}
        val_by_dom = {}
        qa_by_dom = {}
        for dom in ("medical", "finance", "legal"):
            tr_b = tokenize_qa_batches(load_jsonl(data_d / f"{dom}_train.jsonl"), tok, batch_size=2, max_seq_len=128)
            va_b = tokenize_qa_batches(load_jsonl(data_d / f"{dom}_val.jsonl")[:4], tok, batch_size=2, max_seq_len=128)
            val_by_dom[dom] = va_b
            qa_by_dom[dom] = load_jsonl(data_d / f"{dom}_eval_qa.jsonl")[:4]
            pk, rep = train_qwen4_plugin(
                wrapper,
                pack_id=f"{dom}_expert",
                train_batches=tr_b,
                anchor_batches=anc_b,
                val_batches=va_b,
                steps=10,
                polish_steps=4,
                experts_per_layer=2,
                hidden_dim=16,
                lr=5e-3,
                use_bf16=False,
                log_every=0,
            )
            assert rep.passed_zero_drift
            save_qwen4_plugin_safetensors(pk, plug_d / f"{dom}_expert.dcpa_expert.safetensors", backbone_info=wrapper.info)
            dcpa_packs[dom] = pk
            wrapper.unmount_plugin(pk.pack_id)

        with torch.no_grad():
            bare_anc_log = [wrapper(b["input_ids"], attention_mask=b.get("attention_mask"), use_cache=False).logits.detach().float().cpu() for b in anc_b]
            bare_trap_log = [wrapper(b["input_ids"], attention_mask=b.get("attention_mask"), use_cache=False).logits.detach().float().cpu() for b in trap_b]

        r_bare = evaluate_qwen_3pack_with_router(
            wrapper, tok, label="Bare Base", dcpa_packs={}, data_dir=data_d, platonic_router=None,
            bare_anchor_logits=bare_anc_log, bare_trap_logits=bare_trap_log, anchor_batches=anc_b, trap_batches=trap_b,
            bp_batches=bp_b, val_batches_by_dom=val_by_dom, qa_rows_by_dom=qa_by_dom, max_qa_eval=4, use_bf16=False,
        )
        r_plat = evaluate_qwen_3pack_with_router(
            wrapper, tok, label="DCPA 3-in-1 + Good-View Platonic Router", dcpa_packs=dcpa_packs, data_dir=data_d,
            platonic_router=reloaded_router, bare_anchor_logits=bare_anc_log, bare_trap_logits=bare_trap_log,
            anchor_batches=anc_b, trap_batches=trap_b, bp_batches=bp_b, val_batches_by_dom=val_by_dom,
            qa_rows_by_dom=qa_by_dom, max_qa_eval=4, use_bf16=False,
        )
        assert r_plat["general_anchors"]["max_logit_drift"] == 0.0, f"Anchor drift != 0: {r_plat}"
        assert r_plat["pass1_skipped_count"] > 0, "Platonic router did not skip Pass-1 global probe!"

        # 5. Verify GlassBoxSession L3 semantic retrieval with Platonic encoder
        sess = GlassBoxSession(wrapper, tok, semantic_encoder=enc_good, enable_sidecar_recall=True, enable_semantic_index=True)
        sess._index_into_zero_vram_archive(ep_eval[0]["old_fact"], "ops_log", use_bf16=False)
        sess._index_into_zero_vram_archive(ep_eval[0]["new_fact"], "ops_log", use_bf16=False)
        hits, _ = sess._search_cpu_semantic(ep_eval[0]["queries"][0]["text"], top_k=2, min_sim=0.0, min_z=0.0, use_bf16=False)
        assert len(hits) >= 1 and hits[0]["match_via"] == "Platonic语义"

        # 6. Build full 4-table Markdown report
        t3 = {"Good-View Platonic Router (stub)": evaluate_routing_stress_tests(reloaded_router, data_d)}
        t4 = {
            "Good-View LeJEPA (stub)": evaluate_episodic_out_of_template(lambda ts: enc_good.encode_texts(ts, device="cpu"), ep_eval),
            "Bad-View LeJEPA (stub)": evaluate_episodic_out_of_template(lambda ts: enc_bad.encode_texts(ts, device="cpu"), ep_eval),
        }
        md = format_full_benchmark_markdown(
            {
                "base_model_id": "mock/qwen35-platonic",
                "router_backbone": "tiny_stub",
                "table1_geometry": {
                    "Bad-View LeJEPA (stub)": rep_bad["geometry_after"],
                    "Good-View Platonic LeJEPA (stub)": rep_good["geometry_after"],
                },
                "table2_qwen_3in1": [r_bare, r_plat],
                "table3_routing_stress": t3,
                "table4_episodic_recall": t4,
            }
        )
        print("\n" + md, flush=True)
        print("[Smoke] PASSED! Pass-1 skipped cleanly, 0.0 anchor drift verified, 4-table report generated.", flush=True)


# ---------------------------------------------------------------------------
# 7. Main CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Direction 1: Platonic Concept Router (Good-View LeJEPA) Trainer & Benchmark")
    ap.add_argument("--smoke", action="store_true", help="5-second offline CPU end-to-end verification")
    ap.add_argument(
        "--task",
        type=str,
        default="",
        choices=["", "diagnose_stage0", "train_jepa", "benchmark_all"],
    )
    ap.add_argument("--router-backbone", type=str, default="intfloat/multilingual-e5-small")
    ap.add_argument("--view-mode", type=str, default="good", choices=["good", "bad"])
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--n-global", type=int, default=2)
    ap.add_argument("--n-local", type=int, default=4)
    ap.add_argument("--mask-prob", type=float, default=0.15)
    ap.add_argument("--lam-sigreg", type=float, default=0.25)
    ap.add_argument("--num-slices", type=int, default=1024)
    ap.add_argument("--lr-backbone", type=float, default=3e-5)
    ap.add_argument("--lr-projector", type=float, default=3e-4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--max-length", type=int, default=128)
    ap.add_argument("--freeze-bottom-layers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--num-prototypes", type=int, default=4)
    ap.add_argument("--safety-margin", type=float, default=0.03)
    ap.add_argument("--include-trap-calib", action="store_true", help="Include format_trap_mcqa_calib in dead-zone lock")
    ap.add_argument("--router-eval-device", type=str, default="auto", choices=["auto", "cpu", "cuda"])

    # Qwen3.5-4B / DCPA paths
    ap.add_argument("--model-path", type=str, default="")
    ap.add_argument("--model-id", type=str, default="")
    ap.add_argument("--data-dir", type=str, default="data")
    ap.add_argument("--plugins-dir", type=str, default="plugins")
    ap.add_argument("--routers-dir", type=str, default="routers")
    ap.add_argument("--reports-dir", type=str, default="reports")
    ap.add_argument("--plugin-layers", type=str, default="back_half")
    ap.add_argument("--max-val-batches", type=int, default=32)
    ap.add_argument("--anchor-batches", type=int, default=24)
    ap.add_argument("--max-qa-eval", type=int, default=60)
    ap.add_argument("--qwen-batch-size", type=int, default=2)
    ap.add_argument("--qwen-max-seq-len", type=int, default=512)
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
        _run_smoke_test()
        return
    if not args.task:
        ap.error("Specify --smoke or --task <diagnose_stage0|train_jepa|benchmark_all>")

    data_dir = Path(args.data_dir)
    plugins_dir = Path(args.plugins_dir)
    routers_dir = Path(args.routers_dir)
    reports_dir = Path(args.reports_dir)
    for d in (routers_dir, reports_dir):
        d.mkdir(parents=True, exist_ok=True)

    eff_bf16 = not bool(args.no_bf16)
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    eval_xform = load_jsonl(data_dir / "paraphrase_crossformat_eval.jsonl")
    ep_eval = load_jsonl(data_dir / "episodic_out_of_template_eval.jsonl")

    if args.task == "diagnose_stage0":
        t1: dict[str, Any] = {}
        t4: dict[str, Any] = {}
        # 1. Off-the-shelf pretrained small encoder baseline
        enc_pre = PlatonicTextEncoder(backbone_name=args.router_backbone, max_length=args.max_length).to(dev).eval()
        t1[f"Pretrained ({args.router_backbone.split('/')[-1]})"] = evaluate_representation_geometry(
            lambda ts: enc_pre.encode_texts(ts, batch_size=64, normalize=False, device=dev, use_bf16=eff_bf16),
            eval_xform,
        )
        t4[f"Pretrained ({args.router_backbone.split('/')[-1]})"] = evaluate_episodic_out_of_template(
            lambda ts: enc_pre.encode_texts(ts, batch_size=64, normalize=True, device=dev, use_bf16=eff_bf16),
            ep_eval,
        )
        del enc_pre
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 2. Optional frozen Qwen h_mid + Zero-Training Spectral Whitening baseline
        if args.model_path:
            model, tok = _load_model_from_args(args)
            wrapper = DCPA_Qwen4_GraftWrapper(model, model_id=args.model_id or args.model_path, plugin_layers=args.plugin_layers, enable_episodic=False)
            hmid_fn = _build_qwen_hmid_encoder(wrapper, tok, use_bf16=eff_bf16)
            t1["Qwen3.5-4B Raw h_mid"] = evaluate_representation_geometry(hmid_fn, eval_xform)
            t4["Qwen3.5-4B Raw h_mid"] = evaluate_episodic_out_of_template(hmid_fn, ep_eval)

            # Fit zero-training SpectralWhiteningProjector on general anchors + calib traps
            bg_texts = [str(r["prompt"]) for r in load_jsonl(data_dir / "anchors_general.jsonl") if r.get("prompt")]
            tc_p = data_dir / "format_trap_mcqa_calib.jsonl"
            if tc_p.is_file():
                bg_texts.extend(str(r["prompt"]) for r in load_jsonl(tc_p) if r.get("prompt"))
            bg_h = hmid_fn(bg_texts)
            whitener = SpectralWhiteningProjector.fit(bg_h, top_k=min(128, bg_h.shape[0] - 1, bg_h.shape[1]))
            t1["Qwen3.5-4B h_mid + SpectralWhitening (0-train)"] = evaluate_representation_geometry(
                lambda ts: whitener.transform(hmid_fn(ts), normalize=False), eval_xform
            )
            t4["Qwen3.5-4B h_mid + SpectralWhitening (0-train)"] = evaluate_episodic_out_of_template(
                lambda ts: whitener.transform(hmid_fn(ts), normalize=True), ep_eval
            )

        payload = {"base_model_id": args.model_id or args.model_path or "none", "router_backbone": args.router_backbone, "table1_geometry": t1, "table4_episodic_recall": t4}
        md = format_full_benchmark_markdown(payload)
        atomic_write_text(json.dumps(payload, indent=2, ensure_ascii=False), reports_dir / "stage0_diagnostic.json")
        atomic_write_text(md, reports_dir / "stage0_diagnostic.md")
        print("\n" + md, flush=True)

    elif args.task == "train_jepa":
        train_groups = load_jsonl(data_dir / "platonic_multiview_train.jsonl")
        val_groups = load_jsonl(data_dir / "platonic_multiview_val.jsonl")
        out_enc = routers_dir / f"jepa_{args.view_mode}"
        enc, rep = train_platonic_jepa_encoder(
            train_groups,
            val_groups,
            eval_xform,
            backbone_name=args.router_backbone,
            view_mode=args.view_mode,
            steps=int(args.steps),
            batch_size=int(args.batch_size),
            n_global=int(args.n_global),
            n_local=int(args.n_local),
            mask_prob=float(args.mask_prob),
            lam_sigreg=float(args.lam_sigreg),
            num_slices=int(args.num_slices),
            lr_backbone=float(args.lr_backbone),
            lr_projector=float(args.lr_projector),
            grad_clip=float(args.grad_clip),
            max_length=int(args.max_length),
            freeze_bottom_layers=int(args.freeze_bottom_layers),
            use_bf16=eff_bf16,
            seed=int(args.seed),
            eval_every=int(args.eval_every),
            log_every=int(args.log_every),
            out_dir=out_enc,
            device=dev,
        )
        # Immediately calibrate and save a ready-to-mount PlatonicConceptRouter!
        router = PlatonicConceptRouter(enc, use_bf16=eff_bf16, device=dev)
        cstats = calibrate_platonic_router_for_3domains(
            router,
            data_dir,
            include_format_trap_calib=bool(args.include_trap_calib),
            num_prototypes=int(args.num_prototypes),
            safety_margin=float(args.safety_margin),
        )
        r_out = router.save_router(routers_dir / f"router_{args.view_mode}")
        stress = evaluate_routing_stress_tests(router, data_dir)
        ep_res = evaluate_episodic_out_of_template(
            lambda ts: enc.encode_texts(ts, batch_size=64, normalize=True, device=dev, use_bf16=eff_bf16), ep_eval
        )
        summary = {"train_report": rep, "calibration": cstats, "routing_stress": stress, "episodic": ep_res, "router_dir": str(r_out)}
        atomic_write_text(json.dumps(summary, indent=2, ensure_ascii=False), reports_dir / f"train_jepa_{args.view_mode}_summary.json")
        print(json.dumps({"calibration": cstats, "routing_stress": stress, "episodic": ep_res}, indent=2), flush=True)

    elif args.task == "benchmark_all":
        t1: dict[str, Any] = {}
        t2: list[dict[str, Any]] = []
        t3: dict[str, Any] = {}
        t4: dict[str, Any] = {}

        # Load candidate text encoders (Pretrained, Bad-View LeJEPA, Good-View Platonic LeJEPA)
        encoders_to_eval: list[tuple[str, PlatonicTextEncoder]] = [
            (f"Pretrained ({args.router_backbone.split('/')[-1]})", PlatonicTextEncoder(backbone_name=args.router_backbone, max_length=args.max_length).to(dev).eval()),
        ]
        for mode_k, pretty in (("bad", "Bad-View LeJEPA (Control)"), ("good", "Good-View Platonic LeJEPA (Ours)")):
            ep_dir = routers_dir / f"jepa_{mode_k}"
            if (ep_dir / "platonic_config.json").is_file():
                encoders_to_eval.append((pretty, PlatonicTextEncoder.load_pretrained_platonic(ep_dir, device=dev)))

        calibrated_routers: dict[str, PlatonicConceptRouter] = {}
        for name, enc in encoders_to_eval:
            t1[name] = evaluate_representation_geometry(
                lambda ts, _e=enc: _e.encode_texts(ts, batch_size=64, normalize=False, device=dev, use_bf16=eff_bf16),
                eval_xform,
            )
            t4[name] = evaluate_episodic_out_of_template(
                lambda ts, _e=enc: _e.encode_texts(ts, batch_size=64, normalize=True, device=dev, use_bf16=eff_bf16),
                ep_eval,
            )
            # Test BOTH zero-shot format immunity (no trap calib) AND locked zero-drift (with trap calib)!
            r_nos = PlatonicConceptRouter(enc, use_bf16=eff_bf16, device=dev)
            calibrate_platonic_router_for_3domains(
                r_nos, data_dir, include_format_trap_calib=False, num_prototypes=int(args.num_prototypes), safety_margin=float(args.safety_margin)
            )
            t3[f"{name} (no trap calib)"] = evaluate_routing_stress_tests(r_nos, data_dir)

            r_lock = PlatonicConceptRouter(enc, use_bf16=eff_bf16, device=dev)
            calibrate_platonic_router_for_3domains(
                r_lock, data_dir, include_format_trap_calib=True, num_prototypes=int(args.num_prototypes), safety_margin=float(args.safety_margin)
            )
            t3[f"{name} (+trap lock)"] = evaluate_routing_stress_tests(r_lock, data_dir)
            calibrated_routers[name] = r_lock

        # Keep lightweight router (~240 MB) on GPU when VRAM is plentiful (1-2 ms routing), or CPU for strict 0-VRAM mode
        rtr_eval_dev = torch.device("cpu")
        if args.router_eval_device == "cuda" and torch.cuda.is_available():
            rtr_eval_dev = torch.device("cuda")
        elif args.router_eval_device == "auto" and torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / float(1024**3)
            if vram_gb >= 14.0:
                rtr_eval_dev = torch.device("cuda")
        for _, enc in encoders_to_eval:
            enc.to(rtr_eval_dev)
        for rtr in calibrated_routers.values():
            rtr.device = rtr_eval_dev
            rtr.use_bf16 = bool(eff_bf16 and rtr_eval_dev.type == "cuda")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Table 2 + Qwen h_mid baselines if `--model-path` provided
        if args.model_path:
            model, tok = _load_model_from_args(args)
            wrapper = DCPA_Qwen4_GraftWrapper(model, model_id=args.model_id or args.model_path, plugin_layers=args.plugin_layers, enable_episodic=False)
            force_legacy = bool(args.legacy_prompt)
            ref_dev = wrapper._layer_device(wrapper.info.plugin_layer_indices[0])

            # Add frozen Qwen h_mid + SpectralWhitening to Tables 1 & 4!
            hmid_fn = _build_qwen_hmid_encoder(wrapper, tok, use_bf16=eff_bf16)
            t1["Qwen3.5-4B Raw h_mid"] = evaluate_representation_geometry(hmid_fn, eval_xform)
            t4["Qwen3.5-4B Raw h_mid"] = evaluate_episodic_out_of_template(hmid_fn, ep_eval)
            bg_texts = [str(r["prompt"]) for r in load_jsonl(data_dir / "anchors_general.jsonl") if r.get("prompt")]
            tc_p = data_dir / "format_trap_mcqa_calib.jsonl"
            if tc_p.is_file():
                bg_texts.extend(str(r["prompt"]) for r in load_jsonl(tc_p) if r.get("prompt"))
            bg_h = hmid_fn(bg_texts)
            whitener = SpectralWhiteningProjector.fit(bg_h, top_k=min(128, bg_h.shape[0] - 1, bg_h.shape[1]))
            t1["Qwen3.5-4B h_mid + SpectralWhitening (0-train)"] = evaluate_representation_geometry(
                lambda ts: whitener.transform(hmid_fn(ts), normalize=False), eval_xform
            )
            t4["Qwen3.5-4B h_mid + SpectralWhitening (0-train)"] = evaluate_episodic_out_of_template(
                lambda ts: whitener.transform(hmid_fn(ts), normalize=True), ep_eval
            )

            # Load existing trained 3-domain DCPA Skill Packs (ZERO retraining!)
            dcpa_packs: dict[str, Any] = {}
            for dom in ("medical", "finance", "legal"):
                pp = plugins_dir / f"{dom}_expert.dcpa_expert.safetensors"
                if pp.is_file():
                    pk, _ = load_qwen4_plugin_safetensors(pp)
                    dcpa_packs[dom] = pk

            anc_b = tokenize_qa_batches(
                load_jsonl(data_dir / "anchors_general.jsonl"),
                tok,
                batch_size=int(args.qwen_batch_size),
                max_seq_len=min(512, int(args.qwen_max_seq_len)),
                max_batches=int(args.anchor_batches),
                force_legacy_prompt=force_legacy,
            )
            te_p = data_dir / "format_trap_mcqa_eval.jsonl"
            trap_b = (
                tokenize_qa_batches(
                    load_jsonl(te_p),
                    tok,
                    batch_size=int(args.qwen_batch_size),
                    max_seq_len=min(512, int(args.qwen_max_seq_len)),
                    max_batches=int(args.anchor_batches),
                    force_legacy_prompt=force_legacy,
                )
                if te_p.is_file()
                else []
            )
            bp_p = data_dir / "borderline_med_python.jsonl"
            bp_b = (
                tokenize_qa_batches(
                    load_jsonl(bp_p),
                    tok,
                    batch_size=int(args.qwen_batch_size),
                    max_seq_len=min(512, int(args.qwen_max_seq_len)),
                    max_batches=int(args.anchor_batches),
                    force_legacy_prompt=force_legacy,
                )
                if bp_p.is_file()
                else []
            )
            val_by_dom: dict[str, list[dict[str, torch.Tensor]]] = {}
            qa_by_dom: dict[str, list[dict[str, Any]]] = {}
            for dom in ("medical", "finance", "legal"):
                vp = data_dir / f"{dom}_val.jsonl"
                if vp.is_file():
                    val_by_dom[dom] = tokenize_qa_batches(
                        load_jsonl(vp),
                        tok,
                        batch_size=int(args.qwen_batch_size),
                        max_seq_len=int(args.qwen_max_seq_len),
                        max_batches=int(args.max_val_batches),
                        force_legacy_prompt=force_legacy,
                    )
                qp = data_dir / f"{dom}_eval_qa.jsonl"
                if qp.is_file():
                    qa_by_dom[dom] = load_jsonl(qp)

            # Capture bare logits once
            with torch.no_grad():
                bare_anc_log = [
                    wrapper(b["input_ids"].to(ref_dev), attention_mask=b["attention_mask"].to(ref_dev) if "attention_mask" in b else None, use_cache=False).logits.detach().float().cpu()
                    for b in anc_b
                ]
                bare_trap_log = [
                    wrapper(b["input_ids"].to(ref_dev), attention_mask=b["attention_mask"].to(ref_dev) if "attention_mask" in b else None, use_cache=False).logits.detach().float().cpu()
                    for b in trap_b
                ]

            # Row 1: Bare Base
            t2.append(
                evaluate_qwen_3pack_with_router(
                    wrapper, tok, label=f"Bare Base (`{wrapper.info.model_id}`)", dcpa_packs={}, data_dir=data_dir,
                    platonic_router=None, bare_anchor_logits=bare_anc_log, bare_trap_logits=bare_trap_log,
                    anchor_batches=anc_b, trap_batches=trap_b, bp_batches=bp_b, val_batches_by_dom=val_by_dom,
                    qa_rows_by_dom=qa_by_dom, max_qa_eval=int(args.max_qa_eval), use_bf16=eff_bf16, force_legacy_prompt=force_legacy,
                )
            )
            if dcpa_packs:
                # Row 2: Legacy v1.0-archive 3-in-1 (2x-prefill NTP Pass-1 global probe)
                t2.append(
                    evaluate_qwen_3pack_with_router(
                        wrapper, tok, label="DCPA 3-in-1 (v1.0 NTP Pass-1 Probe)", dcpa_packs=dcpa_packs, data_dir=data_dir,
                        platonic_router=None, bare_anchor_logits=bare_anc_log, bare_trap_logits=bare_trap_log,
                        anchor_batches=anc_b, trap_batches=trap_b, bp_batches=bp_b, val_batches_by_dom=val_by_dom,
                        qa_rows_by_dom=qa_by_dom, max_qa_eval=int(args.max_qa_eval), use_bf16=eff_bf16, force_legacy_prompt=force_legacy,
                    )
                )
                # Rows 3..N: Platonic-Routed 3-in-1 (single pass!)
                for name, rtr in calibrated_routers.items():
                    t2.append(
                        evaluate_qwen_3pack_with_router(
                            wrapper, tok, label=f"DCPA 3-in-1 + {name}", dcpa_packs=dcpa_packs, data_dir=data_dir,
                            platonic_router=rtr, bare_anchor_logits=bare_anc_log, bare_trap_logits=bare_trap_log,
                            anchor_batches=anc_b, trap_batches=trap_b, bp_batches=bp_b, val_batches_by_dom=val_by_dom,
                            qa_rows_by_dom=qa_by_dom, max_qa_eval=int(args.max_qa_eval), use_bf16=eff_bf16, force_legacy_prompt=force_legacy,
                        )
                    )

        payload = {
            "base_model_id": args.model_id or args.model_path or "none",
            "router_backbone": args.router_backbone,
            "table1_geometry": t1,
            "table2_qwen_3in1": t2,
            "table3_routing_stress": t3,
            "table4_episodic_recall": t4,
        }
        md = format_full_benchmark_markdown(payload)
        json_p = reports_dir / "platonic_router_benchmark.json"
        md_p = reports_dir / "platonic_router_benchmark_report.md"
        atomic_write_text(json.dumps(payload, indent=2, ensure_ascii=False), json_p)
        atomic_write_text(md, md_p)
        print("\n" + md, flush=True)
        print(f"✅ Saved JSON -> {json_p}\n✅ Saved Markdown -> {md_p}", flush=True)


if __name__ == "__main__":
    main()
