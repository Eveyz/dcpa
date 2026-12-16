#!/usr/bin/env python3
"""Direction 2: Code Good-View JEPA trainer & evaluation suite (`train/train_code_jepa.py`).

Objectives (identical backbone / tokenizer / data / steps / sequences-per-step):
  - `jepa_good`          : LeJEPA (invariance to mean of global views + SIGReg, paper scaling, lam=0.02);
                           views = DIFFERENT correct solutions of one problem (good views)
  - `jepa_bad`           : LeJEPA; views = crops/masks of ONE solution (bad views)
  - `jepa_bad_transform` : LeJEPA; views = independently alpha-renamed (Python) + cropped copies of ONE solution
                           (ContraCode-style semantics-preserving transforms)
  - `supcon_good`        : multi-positive InfoNCE on the SAME good views (separates "which positives" from "LeJEPA")
  - `ntp`                : next-token prediction on single solutions (same backbone made causal)
  - `ntp_grouped`        : NTP on several solutions of one problem concatenated (NTP gets the grouping signal too)
`--train-langs python` trains a language-specific encoder -> pair-free cross-language PRH test (Hypothesis H3).
`--good-fraction q` mixes good/bad views per item (paper Sec. 4.4 scaling law, Hypothesis H4).

Tasks: `--smoke` | `--task build_data` | `--task train` | `--task eval_all`
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "dcpa-train-py")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dcpa.code_jepa import (
    DEFAULT_BASELINES,
    CodeViewGenerator,
    HFCodeEncoderAdapter,
    ScratchCodeEncoder,
    TfidfCodeEncoder,
    baseline_is_llm_hidden,
    canon_lang,
    crop_code_lines,
    evaluate_code_representation,
    evaluate_cross_encoder_alignment,
    normalize_code_surface,
    supcon_loss,
)
from dcpa.platonic_jepa import PlatonicTextEncoder, SIGRegLoss, atomic_write_text, compute_effective_rank, compute_lejepa_loss

OBJECTIVES = ("jepa_good", "jepa_bad", "jepa_bad_transform", "supcon_good", "ntp", "ntp_grouped")


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        return []
    with p.open("r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def filter_groups_by_lang(groups: Sequence[dict[str, Any]], langs: Sequence[str]) -> list[dict[str, Any]]:
    ls = {canon_lang(l) for l in langs}
    out: list[dict[str, Any]] = []
    for g in groups:
        sols = [s for s in g.get("solutions", []) if canon_lang(s.get("lang", "")) in ls]
        if sols:
            out.append({**g, "solutions": sols})
    return out


def run_name(
    objective: str,
    train_langs: Sequence[str],
    good_fraction: Optional[float],
    seed: int,
    size: str,
    tag: str = "",
) -> str:
    lg = "+".join(sorted(canon_lang(l) for l in train_langs))
    q = "" if good_fraction is None else f"_q{good_fraction:g}"
    t = f"_{tag.strip()}" if tag and tag.strip() else ""
    return f"{objective}{q}{t}__{lg}__{size}__s{seed}"


# ---------------------------------------------------------------------------
# 1. Training
# ---------------------------------------------------------------------------


def train_code_encoder(
    train_groups: Sequence[dict[str, Any]],
    eval_groups: Sequence[dict[str, Any]],
    *,
    objective: str,
    tokenizer_name: str = "microsoft/unixcoder-base",
    size: str = "small",
    max_length: int = 256,
    steps: int = 6000,
    batch_size: int = 64,
    n_global: int = 2,
    n_local: int = 2,
    mask_prob: float = 0.15,
    lam_sigreg: float = 0.02,
    num_slices: int = 1024,
    temperature: float = 0.1,
    proj_hidden: int = 1024,
    proj_out: int = 256,
    proj_norm: str = "ln",
    tag: str = "",
    lr: float = 3e-4,
    weight_decay: float = 0.05,
    grad_clip: float = 1.0,
    good_fraction: Optional[float] = None,
    train_langs: Sequence[str] = ("python", "cpp", "java"),
    seed: int = 0,
    eval_every: int = 1000,
    log_every: int = 100,
    out_dir: Optional[str | Path] = None,
    device: Optional[torch.device | str] = None,
    use_bf16: bool = True,
    tokenizer: Optional[Any] = None,
) -> tuple[ScratchCodeEncoder, dict[str, Any]]:
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}")
    torch.manual_seed(int(seed))
    rng = random.Random(int(seed))
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eff_bf16 = bool(use_bf16 and dev.type == "cuda" and torch.cuda.is_bf16_supported())
    causal = objective.startswith("ntp")

    groups = filter_groups_by_lang(train_groups, train_langs)
    ev_groups = filter_groups_by_lang(eval_groups, train_langs)
    if not groups:
        raise ValueError(f"No training groups for langs={train_langs}")
    n_multi = sum(1 for g in groups if len(g["solutions"]) >= 2)

    enc = ScratchCodeEncoder(
        tokenizer_name=tokenizer_name, size=size, max_length=max_length, causal=causal,
        proj_hidden=proj_hidden, proj_out=proj_out, proj_norm=proj_norm, tokenizer=tokenizer,
    ).to(dev)
    mode = {"jepa_good": "good", "supcon_good": "good", "jepa_bad": "bad", "jepa_bad_transform": "bad_transform"}.get(objective, "bad")
    gen = CodeViewGenerator(
        mode=mode, n_global=n_global, n_local=n_local, mask_prob=mask_prob, mask_token=enc.mask_token,
        good_fraction=good_fraction if objective.startswith("jepa") else None,
        bad_mode_for_mix="bad",
    )
    sigreg = SIGRegLoss(num_slices=num_slices, num_points=17, t_max=3.0, scale_by_n=True).to(dev)
    opt = torch.optim.AdamW(enc.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    n_views = gen.n_views

    def _lr_mult(i: int) -> float:
        warm = max(10, int(steps) // 10)
        if i < warm:
            return float(i + 1) / warm
        prog = min(1.0, (i - warm) / max(1, int(steps) - warm))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    def _monitor() -> dict[str, Any]:
        if not ev_groups:
            return {}
        sub = ev_groups[: min(len(ev_groups), 200)]
        m = evaluate_code_representation(
            lambda ts: enc.encode_texts(ts, batch_size=64, normalize=False, device=dev, use_bf16=eff_bf16), sub,
            langs=tuple(sorted({canon_lang(l) for l in train_langs})),
        )
        return {k: m.get(k) for k in ("rho_problem", "rho_language", "effective_rank", "xlang_map_at_r_mean", "all_map_at_r")}

    print(
        f"[CodeJEPA:{objective}] groups={len(groups)} (multi-solution {n_multi}) langs={list(train_langs)} q={good_fraction} "
        f"views={n_global}+{n_local} proj_norm={proj_norm}" + (f" tag={tag}" if tag else "")
        + f" | params(backbone)={enc.num_backbone_params() / 1e6:.1f}M | dev={dev} bf16={eff_bf16}",
        flush=True,
    )
    hist: list[dict[str, Any]] = [{"step": 0, **_monitor()}]
    print(f"  [Eval] step 0 | {hist[-1]}", flush=True)
    enc.train()
    t0 = time.perf_counter()
    tokens_seen = 0
    mode_counts: dict[str, int] = {}
    for step in range(1, int(steps) + 1):
        for g_ in opt.param_groups:
            g_["lr"] = float(lr) * _lr_mult(step - 1)
        batch = [groups[rng.randrange(len(groups))] for _ in range(int(batch_size))]
        opt.zero_grad(set_to_none=True)
        ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) if eff_bf16 else torch.autocast(device_type="cpu", enabled=False)
        with ctx:
            if objective == "ntp":
                seqs = [rng.choice(g["solutions"])["code"] for g in batch for _ in range(n_views)]
                ids, am = enc.tokenize(seqs, dev)
                loss = enc.ntp_loss(ids, am)
                stats = {"loss": float(loss.item())}
            elif objective == "ntp_grouped":
                seqs = []
                for g in batch:
                    for _ in range(n_views):
                        sols = list(g["solutions"])
                        rng.shuffle(sols)
                        seqs.append("\n\n// ---- another solution ----\n\n".join(crop_code_lines(s["code"], (0.5, 1.0), rng) for s in sols[:3]))
                ids, am = enc.tokenize(seqs, dev)
                loss = enc.ntp_loss(ids, am)
                stats = {"loss": float(loss.item())}
            else:
                flat: list[str] = []
                for g in batch:
                    gv, lv, m = gen.sample_views(g["solutions"], rng)
                    mode_counts[m] = mode_counts.get(m, 0) + 1
                    flat.extend(gv + lv)
                ids, am = enc.tokenize(flat, dev)
                _, z = enc.forward_tokens(ids, am, return_projected=True)
                zv = z.float().view(int(batch_size), n_views, -1)
                if objective == "supcon_good":
                    loss = supcon_loss(zv, temperature=temperature)
                    stats = {"loss": float(loss.item())}
                else:
                    loss, stats = compute_lejepa_loss(zv[:, :n_global], zv[:, n_global:] if n_local > 0 else None, sigreg, lam_sigreg=lam_sigreg)
        tokens_seen += int(am.sum().item())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(enc.parameters(), float(grad_clip))
        opt.step()
        if not math.isfinite(float(loss.item())):
            raise RuntimeError(f"Non-finite loss at step {step}")
        if log_every > 0 and (step % log_every == 0 or step == 1):
            el = time.perf_counter() - t0
            print(f"  [CodeJEPA:{objective}] step {step}/{steps} ({el:.0f}s, {el / step:.2f}s/it) | " + " ".join(f"{k}={v:.4f}" for k, v in stats.items()), flush=True)
        if eval_every > 0 and (step % eval_every == 0 or step == int(steps)):
            hist.append({"step": step, **stats, **_monitor()})
            print(f"  [Eval] step {step} | {hist[-1]}", flush=True)
            if (hist[-1].get("effective_rank") or 99.0) < 2.0:
                print("  [WARN] effective rank < 2 -> representation collapse!", flush=True)
            enc.train()
    enc.eval()
    report = {
        "objective": objective,
        "train_langs": [canon_lang(l) for l in train_langs],
        "good_fraction": good_fraction,
        "seed": int(seed),
        "size": size,
        "tokenizer_name": tokenizer_name,
        "steps": int(steps),
        "batch_size": int(batch_size),
        "n_global": int(n_global),
        "n_local": int(n_local),
        "n_views": n_views,
        "proj_norm": str(proj_norm),
        "proj_hidden": int(proj_hidden),
        "proj_out": int(proj_out),
        "tag": str(tag or ""),
        "sequences_seen": int(steps) * int(batch_size) * n_views,
        "tokens_seen": tokens_seen,
        "lam_sigreg": lam_sigreg,
        "view_modes": mode_counts,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "backbone_params": enc.num_backbone_params(),
        "history": hist,
    }
    if out_dir is not None:
        enc.save(
            out_dir,
            metadata={k: report[k] for k in ("objective", "train_langs", "good_fraction", "seed", "size", "steps", "tokens_seen", "proj_norm", "tag")},
        )
        atomic_write_text(json.dumps(report, indent=2), Path(out_dir) / "train_report.json")
        print(f"[CodeJEPA:{objective}] saved -> {out_dir}", flush=True)
    return enc, report


# ---------------------------------------------------------------------------
# 2. Evaluation suite (all encoders, same zero-shot protocol) + pre-registered hypotheses
# ---------------------------------------------------------------------------


def _aggregate(rows: list[dict[str, Any]], keys: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in keys:
        vals = [r[k] for r in rows if isinstance(r.get(k), (int, float)) and r.get(k) is not None and not (isinstance(r.get(k), float) and math.isnan(r[k]))]
        if vals:
            out[k] = {"mean": sum(vals) / len(vals), "min": min(vals), "max": max(vals), "n": len(vals)}
    return out


METRIC_KEYS = (
    "rho_problem", "rho_language", "effective_rank", "xlang_map_at_r_mean", "xlang_map_at_r_norm", "xlang_r1_mean",
    "all_map_at_r", "poj104_map_at_r", "poj104_map_at_r_norm", "correct_vs_incorrect_auc",
    "code_nl_mutual_knn10", "nl_to_code_procrustes_r1", "rho_problem_norm", "rho_language_norm",
)


class _CachedMultiLayerEncoder:
    """Single-pass multi-layer embedding cache for `llm_hidden` baselines (avoids reloading/re-encoding per layer)."""

    def __init__(self, adapter: HFCodeEncoderAdapter, layers: Sequence[str]) -> None:
        self.adapter = adapter
        self.layers = [str(l) for l in layers]
        self._cache: dict[tuple[str, ...], dict[str, torch.Tensor]] = {}

    def for_layer(self, layer: str) -> Callable[[Sequence[str]], torch.Tensor]:
        lk = str(layer)

        def _enc(texts: Sequence[str]) -> torch.Tensor:
            key = tuple(str(t) for t in texts)
            if key not in self._cache:
                self._cache[key] = self.adapter.encode_texts_multilayer(
                    list(key), self.layers, batch_size=self.adapter.default_batch_size
                )
            return self._cache[key][lk]

        return _enc


def evaluate_all(
    *,
    runs_dir: Path,
    eval_groups: list[dict[str, Any]],
    poj_rows: list[dict[str, Any]],
    text_encoder: Optional[Any],
    baselines: Sequence[str],
    llm_layers: Sequence[str],
    device: torch.device,
    use_bf16: bool,
    random_init_tokenizer: Optional[str],
    random_init_size: str,
    tokenizer_override: Optional[Any] = None,
    eval_surface_normalized: bool = True,
) -> dict[str, Any]:
    text_fn = (lambda ts: text_encoder.encode_texts(list(ts), batch_size=32, normalize=True, device=device, use_bf16=use_bf16)) if text_encoder is not None else None
    results: dict[str, dict[str, Any]] = {}
    meta: dict[str, dict[str, Any]] = {}
    encoders: dict[str, Any] = {}

    run_dirs = sorted(p.parent for p in runs_dir.glob("*/code_encoder_config.json")) if runs_dir.is_dir() else []
    for rd in run_dirs:
        cfg = json.loads((rd / "code_encoder_config.json").read_text(encoding="utf-8"))
        enc = ScratchCodeEncoder.load(rd, device=device, tokenizer=tokenizer_override)
        encoders[rd.name] = enc
        meta[rd.name] = {**cfg.get("metadata", {}), "kind": "trained"}

    if random_init_tokenizer:
        torch.manual_seed(1234)
        encoders["random_init"] = ScratchCodeEncoder(tokenizer_name=random_init_tokenizer, size=random_init_size, tokenizer=tokenizer_override).to(device).eval()
        meta["random_init"] = {"kind": "floor", "objective": "random_init"}
    raw_corpus = (
        [s["code"] for g in eval_groups for s in list(g.get("solutions", [])) + list(g.get("incorrect", []) or [])]
        + [r["code"] for r in poj_rows]
    )
    encoders["tfidf_lexical"] = TfidfCodeEncoder().fit(raw_corpus)
    meta["tfidf_lexical"] = {"kind": "floor", "objective": "tfidf"}
    tfidf_norm_enc: Optional[TfidfCodeEncoder] = None
    if eval_surface_normalized:
        norm_corpus = (
            [
                normalize_code_surface(s["code"], s.get("lang", ""))
                for g in eval_groups
                for s in list(g.get("solutions", [])) + list(g.get("incorrect", []) or [])
            ]
            + [normalize_code_surface(r["code"], str(r.get("lang", "cpp"))) for r in poj_rows]
        )
        tfidf_norm_enc = TfidfCodeEncoder().fit(norm_corpus)

    def _fn(e: Any) -> Callable[[Sequence[str]], torch.Tensor]:
        if isinstance(e, ScratchCodeEncoder):
            return lambda ts: e.encode_texts(list(ts), batch_size=64, normalize=False, device=device, use_bf16=use_bf16)
        return lambda ts: e.encode_texts(list(ts), batch_size=32, normalize=True)

    for name, enc in encoders.items():
        print(f"[CodeEval] {name} ...", flush=True)
        t0 = time.perf_counter()
        nfn = (lambda ts, _te=tfidf_norm_enc: _te.encode_texts(list(ts), normalize=True)) if (name == "tfidf_lexical" and tfidf_norm_enc is not None) else None
        results[name] = evaluate_code_representation(
            _fn(enc), eval_groups, poj_rows=poj_rows, text_encode_fn=text_fn,
            eval_surface_normalized=eval_surface_normalized, norm_encode_fn=nfn,
        )
        print(f"  -> {time.perf_counter() - t0:.0f}s | " + " ".join(f"{k}={results[name].get(k):.3f}" for k in METRIC_KEYS if isinstance(results[name].get(k), float)), flush=True)

    for bname in baselines:
        is_llm = baseline_is_llm_hidden(bname)
        short = bname.split("/")[-1]
        if is_llm:
            layers = [str(l) for l in (llm_layers or ["mid", "last"])]
            try:
                ad = HFCodeEncoderAdapter(bname, device=device, use_bf16=use_bf16, layer=layers[0])
                cache = _CachedMultiLayerEncoder(ad, layers)
                for layer in layers:
                    label = f"{short}@{layer}"
                    results[label] = evaluate_code_representation(
                        cache.for_layer(layer),
                        eval_groups, poj_rows=poj_rows, text_encode_fn=text_fn,
                        eval_surface_normalized=eval_surface_normalized,
                    )
                    meta[label] = {"kind": "pretrained", "objective": "pretrained", "family": "llm_hidden", "base_model": short, "pooling": ad.pooling, "layer": layer}
                    print(f"  [Baseline] {label}: " + " ".join(f"{k}={results[label].get(k):.3f}" for k in METRIC_KEYS if isinstance(results[label].get(k), float)), flush=True)
                del cache, ad
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception as e:
                print(f"  [Baseline] {short}@[{','.join(layers)}] skipped ({type(e).__name__}: {e})", flush=True)
        else:
            label = short
            try:
                ad = HFCodeEncoderAdapter(bname, device=device, use_bf16=use_bf16, layer="last")
                results[label] = evaluate_code_representation(
                    lambda ts, _a=ad: _a.encode_texts(list(ts), batch_size=_a.default_batch_size),
                    eval_groups, poj_rows=poj_rows, text_encode_fn=text_fn,
                    eval_surface_normalized=eval_surface_normalized,
                )
                meta[label] = {"kind": "pretrained", "objective": "pretrained", "family": ad.spec.family, "base_model": short, "pooling": ad.pooling, "layer": "last"}
                print(f"  [Baseline] {label}: " + " ".join(f"{k}={results[label].get(k):.3f}" for k in METRIC_KEYS if isinstance(results[label].get(k), float)), flush=True)
                del ad
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception as e:
                print(f"  [Baseline] {label} skipped ({type(e).__name__}: {e})", flush=True)

    # Pair-free cross-language PRH test between language-specific encoders of the SAME objective/seed
    pair_free: list[dict[str, Any]] = []
    single = {n: m for n, m in meta.items() if m.get("kind") == "trained" and len(m.get("train_langs", [])) == 1}
    for na, ma in single.items():
        for nb, mb in single.items():
            if na >= nb:
                continue
            same = (
                all(ma.get(k) == mb.get(k) for k in ("objective", "good_fraction", "seed", "size"))
                and (ma.get("tag") or "") == (mb.get("tag") or "")
            )
            la, lb = ma["train_langs"][0], mb["train_langs"][0]
            if not same or la == lb:
                continue
            r = evaluate_cross_encoder_alignment(_fn(encoders[na]), _fn(encoders[nb]), eval_groups, lang_a=la, lang_b=lb)
            if r:
                pair_free.append({
                    "objective": ma.get("objective"), "good_fraction": ma.get("good_fraction"),
                    "tag": ma.get("tag") or "", "seed": ma.get("seed"), "pair": f"{la}-enc vs {lb}-enc", **r,
                })

    # Aggregate trained runs over seeds
    agg: dict[str, Any] = {}
    for name, m in meta.items():
        if m.get("kind") != "trained":
            continue
        q_part = "" if m.get("good_fraction") is None else "_q" + format(m.get("good_fraction"), "g")
        t_part = f"_{m['tag']}" if m.get("tag") else ""
        key = f"{m.get('objective')}{q_part}{t_part}__{'+'.join(sorted(m.get('train_langs', [])))}__{m.get('size')}"
        agg.setdefault(key, []).append(results[name])
    agg_stats = {k: _aggregate(v, METRIC_KEYS) for k, v in agg.items()}

    hyps = derive_code_hypotheses(agg_stats, pair_free, results)
    payload = {"results": results, "meta": meta, "aggregate": agg_stats, "pair_free": pair_free, "hypotheses": hyps, "llm_layers": list(llm_layers)}
    payload["report_md"] = format_code_report(payload)
    return payload


def _mean(agg_stats: dict[str, Any], prefix: str, metric: str, langs: str = "cpp+java+python") -> Optional[float]:
    for k, v in agg_stats.items():
        if k.startswith(prefix + "__" + langs) and metric in v:
            return float(v[metric]["mean"])
    return None


def derive_code_hypotheses(agg_stats: dict[str, Any], pair_free: list[dict[str, Any]], results: dict[str, Any]) -> list[str]:
    out: list[str] = []
    good = _mean(agg_stats, "jepa_good", "xlang_map_at_r_mean")
    others = {o: _mean(agg_stats, o, "xlang_map_at_r_mean") for o in ("jepa_bad", "jepa_bad_transform", "ntp", "ntp_grouped", "supcon_good")}
    others = {k: v for k, v in others.items() if v is not None}
    if good is not None and others:
        best_o = max(others, key=lambda k: others[k])
        non_supcon = [v for k, v in others.items() if k != "supcon_good"]
        verdict = "SUPPORTED" if (not non_supcon or good > max(non_supcon)) else "FALSIFIED"
        out.append(f"H1 (good views > bad views & NTP, same data/arch): jepa_good xlang MAP@R={good:.3f} vs " + ", ".join(f"{k}={v:.3f}" for k, v in others.items()) + f" -> {verdict} (best other: {best_o}; check seed ranges)")
        rg = _mean(agg_stats, "jepa_good", "rho_problem")
        rn = _mean(agg_stats, "ntp", "rho_problem")
        if rg is not None and rn is not None:
            out.append(f"H1b (nuisance): rho_problem good={rg:.3f} vs ntp={rn:.3f}")
    # Surface-shortcut-free check (identifiers & constants stripped)
    g_norm = _mean(agg_stats, "jepa_good", "xlang_map_at_r_norm")
    sc_norm = _mean(agg_stats, "supcon_good", "xlang_map_at_r_norm")
    ntp_norm = _mean(agg_stats, "ntp", "xlang_map_at_r_norm")
    tf_norm = results.get("tfidf_lexical", {}).get("xlang_map_at_r_norm")
    if g_norm is not None:
        parts = [f"jepa_good={g_norm:.3f}"]
        if sc_norm is not None:
            parts.append(f"supcon_good={sc_norm:.3f}")
        if ntp_norm is not None:
            parts.append(f"ntp={ntp_norm:.3f}")
        if isinstance(tf_norm, float):
            parts.append(f"tfidf_lexical={tf_norm:.3f}")
        out.append("H1-norm (surface-shortcut-free xlang MAP@R, ids/constants/comments stripped): " + ", ".join(parts))
    # Tuned jepa_good variants (tagged)
    for k, v in sorted(agg_stats.items()):
        if k.startswith("jepa_good_") and not k.startswith("jepa_good_q") and "__cpp+java+python__" in k and "xlang_map_at_r_mean" in v:
            nm = f", norm={v['xlang_map_at_r_norm']['mean']:.3f}" if "xlang_map_at_r_norm" in v else ""
            er = f", eff_rank={v['effective_rank']['mean']:.1f}" if "effective_rank" in v else ""
            out.append(f"Tuned JEPA ({k.split('__')[0]}): xlang MAP@R={v['xlang_map_at_r_mean']['mean']:.3f}{nm}, rho_problem={v['rho_problem']['mean']:.3f}{er}")
    g_nl = _mean(agg_stats, "jepa_good", "code_nl_mutual_knn10")
    n_nl = _mean(agg_stats, "ntp", "code_nl_mutual_knn10")
    llm = {k: v.get("code_nl_mutual_knn10") for k, v in results.items() if "@" in k and v.get("code_nl_mutual_knn10") is not None}
    if g_nl is not None:
        out.append(
            f"H2 (code<->NL alignment without ever seeing NL): jepa_good={g_nl:.3f}" + (f", ntp={n_nl:.3f}" if n_nl is not None else "")
            + ("; code LLMs: " + ", ".join(f"{k}={v:.3f}" for k, v in llm.items()) if llm else "")
        )
    if pair_free:
        by_obj_knn: dict[str, list[float]] = {}
        by_obj_pr: dict[str, list[float]] = {}
        for r in pair_free:
            lbl = str(r["objective"]) + ("" if r.get("good_fraction") is None else f"_q{r['good_fraction']:g}") + (f"_{r['tag']}" if r.get("tag") else "")
            by_obj_knn.setdefault(lbl, []).append(r["mutual_knn"])
            by_obj_pr.setdefault(lbl, []).append(r.get("procrustes_r1_mean", r["procrustes_r1_a_to_b"]))
        out.append(
            "H3 (pair-free cross-language PRH, separately trained per-language encoders) mutual-kNN: "
            + ", ".join(f"{k}={sum(v) / len(v):.3f} (ProcR@1={sum(by_obj_pr[k]) / len(by_obj_pr[k]) * 100:.1f}%)" for k, v in by_obj_knn.items())
            + f" (chance~{pair_free[0]['chance']:.3f})"
        )
    qs = sorted(
        ((float(k.split("_q")[1].split("__")[0]), v["xlang_map_at_r_mean"]["mean"]) for k, v in agg_stats.items() if k.startswith("jepa_good_q") and "xlang_map_at_r_mean" in v),
        key=lambda t: t[0],
    )
    if len(qs) >= 3:
        mono = all(b[1] >= a[1] - 0.005 for a, b in zip(qs, qs[1:]))
        out.append("H4 (good-view fraction scaling): " + ", ".join(f"q={q:g}:{m:.3f}" for q, m in qs) + f" -> {'monotone' if mono else 'NOT monotone'}")
    return out


def format_code_report(payload: dict[str, Any]) -> str:
    L = [
        "# Direction 2: Code Good-View JEPA — Evaluation Report",
        "",
        "## Pre-registered hypotheses",
        "",
        "- **H1** Same data/arch/steps: `jepa_good` > `jepa_bad`, `jepa_bad_transform`, `ntp`, `ntp_grouped` on cross-language MAP@R and ρ_problem (both raw and surface-normalized).",
        "- **H2** Code↔NL mutual-kNN (code encoder never sees descriptions; NL side = frozen text encoder): `jepa_good` > `ntp`; compare with code-LLM hidden states.",
        "- **H3** Pair-free PRH: separately trained Python-only and C++-only encoders align (mutual-kNN, one rotation) far above chance, more for good views (`jepa_good` vs `supcon_good` vs `jepa_bad` vs `ntp`).",
        "- **H4** Alignment increases monotonically with the good-view fraction q at fixed steps.",
        "",
        "## Verdicts (auto)",
        "",
    ]
    L += [f"- {h}" for h in payload["hypotheses"]] or ["- (not enough runs yet)"]
    L += [
        "",
        "## Table 1. Per-encoder zero-shot metrics",
        "",
        "| Encoder | ρ_problem ↑ | ρ_language ↓ | Eff. rank | X-lang MAP@R ↑ | Norm X-lang ↑ | X-lang R@1 ↑ | All MAP@R ↑ | POJ-104 ↑ | Norm POJ-104 ↑ | Correct>Inc AUC | Code↔NL m10NN ↑ | NL→Code Proc R@1 ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def f(v: Any, pct: bool = False) -> str:
        if not isinstance(v, (int, float)) or (isinstance(v, float) and math.isnan(v)):
            return "—"
        return f"{v * 100:.1f}" if pct else f"{v:.3f}"

    for name, r in payload["results"].items():
        L.append(
            f"| {name} | {f(r.get('rho_problem'))} | {f(r.get('rho_language'))} | {f(r.get('effective_rank'))} | "
            f"{f(r.get('xlang_map_at_r_mean'), True)} | {f(r.get('xlang_map_at_r_norm'), True)} | "
            f"{f(r.get('xlang_r1_mean'), True)} | {f(r.get('all_map_at_r'), True)} | "
            f"{f(r.get('poj104_map_at_r'), True)} | {f(r.get('poj104_map_at_r_norm'), True)} | "
            f"{f(r.get('correct_vs_incorrect_auc'))} | {f(r.get('code_nl_mutual_knn10'))} | {f(r.get('nl_to_code_procrustes_r1'), True)} |"
        )
    if payload.get("aggregate"):
        L += [
            "",
            "## Table 2. Trained runs aggregated over seeds (mean [min, max])",
            "",
            "| Run group | X-lang MAP@R | Norm X-lang | ρ_problem | Code↔NL m10NN | POJ-104 MAP@R | Norm POJ-104 |",
            "|---|---|---|---|---|---|---|",
        ]
        for k, v in payload["aggregate"].items():
            def g(m: str, pct: bool = False) -> str:
                if m not in v:
                    return "—"
                s = 100.0 if pct else 1.0
                return f"{v[m]['mean'] * s:.2f} [{v[m]['min'] * s:.2f}, {v[m]['max'] * s:.2f}] (n={v[m]['n']})"
            L.append(
                f"| {k} | {g('xlang_map_at_r_mean', True)} | {g('xlang_map_at_r_norm', True)} | {g('rho_problem')} | "
                f"{g('code_nl_mutual_knn10')} | {g('poj104_map_at_r', True)} | {g('poj104_map_at_r_norm', True)} |"
            )
    if payload.get("pair_free"):
        L += [
            "",
            "## Table 3. Pair-free cross-language alignment (separately trained per-language encoders)",
            "",
            "| Objective | Pair | n | mutual-kNN | chance | Procrustes R@1 (A→B / B→A) | chance |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for r in payload["pair_free"]:
            q = "" if r.get("good_fraction") is None else f" (q={r['good_fraction']:g})"
            t = f" [{r['tag']}]" if r.get("tag") else ""
            p_ab = r["procrustes_r1_a_to_b"] * 100
            p_ba = r.get("procrustes_r1_b_to_a", r["procrustes_r1_a_to_b"]) * 100
            L.append(f"| {r['objective']}{q}{t} s{r['seed']} | {r['pair']} | {int(r['n_pairs'])} | {r['mutual_knn']:.3f} | {r['chance']:.3f} | {p_ab:.1f}% / {p_ba:.1f}% | {r['procrustes_chance'] * 100:.2f}% |")

    # Table 4: Layer-wise nuisance trajectory for code LLMs (when >=2 layers evaluated for a model)
    llm_by_model: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for label, m in payload.get("meta", {}).items():
        if m.get("family") == "llm_hidden" or ("@" in label and m.get("kind") == "pretrained"):
            base = m.get("base_model") or label.split("@")[0]
            lyr = str(m.get("layer") or (label.split("@", 1)[1] if "@" in label else "last"))
            llm_by_model.setdefault(base, []).append((lyr, payload["results"][label]))
    multi_layer_llms = {k: v for k, v in llm_by_model.items() if len(v) >= 2}
    if multi_layer_llms:
        L += [
            "",
            "## Table 4. Code-LLM layer-wise nuisance trajectory (NTP mid-to-last collapse)",
            "",
            "| Model | Layer | ρ_problem ↑ | ρ_language ↓ | Eff. rank | X-lang MAP@R ↑ | Norm X-lang ↑ | POJ-104 ↑ | Norm POJ-104 ↑ | Code↔NL m10NN ↑ |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for base, rows in multi_layer_llms.items():
            for lyr, r in rows:
                L.append(
                    f"| {base} | {lyr} | {f(r.get('rho_problem'))} | {f(r.get('rho_language'))} | {f(r.get('effective_rank'))} | "
                    f"{f(r.get('xlang_map_at_r_mean'), True)} | {f(r.get('xlang_map_at_r_norm'), True)} | "
                    f"{f(r.get('poj104_map_at_r'), True)} | {f(r.get('poj104_map_at_r_norm'), True)} | {f(r.get('code_nl_mutual_knn10'))} |"
                )

    L += ["", "Notes: X-lang MAP@R averages all ordered language pairs; Norm columns strip comments, mask string/numeric literals, and canonically rename user identifiers (`id0, id1, ...`) with TF-IDF re-fitted on the normalized corpus; Correct>Inc AUC is diagnostic only (incorrect attempts target the same problem). Pretrained baselines likely saw Codeforces/POJ solutions during pretraining (contamination favours them).", ""]
    return "\n".join(L)


# ---------------------------------------------------------------------------
# 3. Smoke test & CLI
# ---------------------------------------------------------------------------


def _run_smoke() -> None:
    print("[Smoke] Direction 2 Code JEPA (offline CPU)...", flush=True)
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "code"
        subprocess.run([sys.executable, str(_REPO_ROOT / "data" / "build_code_jepa_data.py"), "--offline", "--out-dir", str(d)], check=True)
        tr = load_jsonl(d / "code_train_groups.jsonl")
        ev = load_jsonl(d / "code_eval_groups.jsonl")
        poj = load_jsonl(d / "poj104_eval.jsonl")
        runs = Path(td) / "runs"
        common = dict(tokenizer_name="hash", size="tiny", max_length=96, steps=12, batch_size=4, num_slices=64, lr=2e-3, eval_every=12, log_every=6, device="cpu", use_bf16=False)
        for obj in OBJECTIVES:
            train_code_encoder(tr, ev, objective=obj, out_dir=runs / run_name(obj, ("python", "cpp", "java"), None, 0, "tiny"), **common)
        for lang in ("python", "cpp"):
            for obj_pf in ("jepa_good", "supcon_good"):
                train_code_encoder(tr, ev, objective=obj_pf, train_langs=(lang,), out_dir=runs / run_name(obj_pf, (lang,), None, 0, "tiny"), **common)
        train_code_encoder(tr, ev, objective="jepa_good", proj_norm="bn", tag="bn", out_dir=runs / run_name("jepa_good", ("python", "cpp", "java"), None, 0, "tiny", tag="bn"), **common)
        train_code_encoder(tr, ev, objective="jepa_good", good_fraction=0.5, out_dir=runs / run_name("jepa_good", ("python", "cpp", "java"), 0.5, 0, "tiny"), **common)
        text_enc = PlatonicTextEncoder(backbone_name="tiny_stub").eval()
        payload = evaluate_all(
            runs_dir=runs, eval_groups=ev, poj_rows=poj, text_encoder=text_enc, baselines=[], llm_layers=["q25", "mid", "q75", "last"],
            device=torch.device("cpu"), use_bf16=False, random_init_tokenizer="hash", random_init_size="tiny",
        )
        assert len(payload["pair_free"]) >= 2, "pair-free cross-language evaluation did not cover jepa_good + supcon_good"
        assert "procrustes_r1_b_to_a" in payload["pair_free"][0]
        assert "jepa_good__cpp+java+python__tiny__s0" in payload["results"]
        assert "xlang_map_at_r_norm" in payload["results"]["jepa_good__cpp+java+python__tiny__s0"]
        assert "jepa_good_bn__cpp+java+python__tiny__s0" in payload["results"]
        print(payload["report_md"], flush=True)
        print("[Smoke] PASSED! 6 objectives + BN projector + per-language jepa/supcon + q-mix trained; raw & surface-normalized eval + pair-free PRH table generated.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Direction 2: Code Good-View JEPA")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--task", type=str, default="", choices=["", "build_data", "train", "eval_all"])
    ap.add_argument("--data-dir", type=str, default="data/code")
    ap.add_argument("--runs-dir", type=str, default="runs/code_jepa")
    ap.add_argument("--reports-dir", type=str, default="reports/code_jepa")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--max-train-problems", type=int, default=8000)
    ap.add_argument("--poj-per-label", type=int, default=120)
    ap.add_argument("--objective", type=str, default="jepa_good", choices=list(OBJECTIVES))
    ap.add_argument("--train-langs", type=str, default="python,cpp,java")
    ap.add_argument("--good-fraction", type=float, default=None)
    ap.add_argument("--tokenizer", type=str, default="microsoft/unixcoder-base")
    ap.add_argument("--size", type=str, default="small", choices=["tiny", "small", "bert_s", "bert_b"])
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--n-global", type=int, default=2)
    ap.add_argument("--n-local", type=int, default=2)
    ap.add_argument("--lam-sigreg", type=float, default=0.02)
    ap.add_argument("--proj-norm", type=str, default="ln", choices=["ln", "bn"])
    ap.add_argument("--proj-hidden", type=int, default=1024)
    ap.add_argument("--proj-out", type=int, default=256)
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--text-encoder", type=str, default="intfloat/multilingual-e5-small")
    ap.add_argument("--baselines", type=str, default=",".join(DEFAULT_BASELINES))
    ap.add_argument("--llm-layers", type=str, default="q25,mid,q75,last")
    ap.add_argument("--no-surface-norm", action="store_true")
    ap.add_argument("--no-bf16", action="store_true")
    a = ap.parse_args()

    if a.smoke:
        _run_smoke()
        return
    if not a.task:
        ap.error("Specify --smoke or --task build_data|train|eval_all")
    data_dir, runs_dir, rep_dir = Path(a.data_dir), Path(a.runs_dir), Path(a.reports_dir)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = not a.no_bf16

    if a.task == "build_data":
        from data.build_code_jepa_data import build_code_jepa_datasets

        build_code_jepa_datasets(data_dir, offline=a.offline, max_train_problems=a.max_train_problems, poj_per_label=a.poj_per_label)
        return

    tr = load_jsonl(data_dir / "code_train_groups.jsonl")
    ev = load_jsonl(data_dir / "code_eval_groups.jsonl")
    if a.task == "train":
        langs = tuple(x.strip() for x in a.train_langs.split(",") if x.strip())
        name = run_name(a.objective, langs, a.good_fraction, a.seed, a.size, tag=a.tag)
        out = runs_dir / name
        if (out / "code_encoder_config.json").is_file():
            print(f"[CodeJEPA] {name} already trained -> skip (delete the folder to retrain)", flush=True)
            return
        train_code_encoder(
            tr, ev, objective=a.objective, tokenizer_name=a.tokenizer, size=a.size, max_length=a.max_length, steps=a.steps,
            batch_size=a.batch_size, n_global=a.n_global, n_local=a.n_local, lam_sigreg=a.lam_sigreg,
            proj_hidden=a.proj_hidden, proj_out=a.proj_out, proj_norm=a.proj_norm, tag=a.tag, lr=a.lr,
            good_fraction=a.good_fraction, train_langs=langs, seed=a.seed, eval_every=a.eval_every, log_every=a.log_every,
            out_dir=out, device=dev, use_bf16=use_bf16,
        )
    elif a.task == "eval_all":
        poj = load_jsonl(data_dir / "poj104_eval.jsonl")
        text_enc = None
        if a.text_encoder:
            text_enc = PlatonicTextEncoder(backbone_name=a.text_encoder, max_length=512).to(dev).eval()
        payload = evaluate_all(
            runs_dir=runs_dir, eval_groups=ev, poj_rows=poj, text_encoder=text_enc,
            baselines=[x.strip() for x in a.baselines.split(",") if x.strip()], llm_layers=[x.strip() for x in a.llm_layers.split(",") if x.strip()],
            device=dev, use_bf16=use_bf16, random_init_tokenizer=a.tokenizer, random_init_size=a.size,
            eval_surface_normalized=not a.no_surface_norm,
        )
        md = payload.pop("report_md")
        rep_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_text(json.dumps(payload, indent=2, default=str), rep_dir / "code_jepa_eval.json")
        atomic_write_text(md, rep_dir / "code_jepa_report.md")
        print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
