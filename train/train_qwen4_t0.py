#!/usr/bin/env python3
"""Unified CLI for DCPA-Qwen4 T0 Full-Suite Grafting (Download, Domain MoE, Sleep, Tier-2 O(1) Episodic, Demo).

Tasks (`--task`):
  1. `download`:        Download `Qwen/Qwen4-35B-A3B-FP8` (Apache 2.0) from Hugging Face to Drive/local dir.
  2. `domain_plugin`:   Tier-1 frozen-base vertical Pluggable MoE training (e.g. Medical) + held-out val NLL,
                        MCQA before/after accuracy, Gate 5 `0.0` anchor drift & borderline med-Python check.
  3. `sleep_plugin`:    Tier-1 Milestone 2 offline sleep consolidation (`personal_facts.txt` -> `personal_sleep.dcpa_expert.safetensors`).
  4. `episodic_graft`:  Tier-2 zero-init Midpoint `Qwen4EpisodicSlotBank` + Surprise gate + optional O(1) SWA cap.
  5. `eval_demo`:       Before-vs-after evaluation + Glass-Box Heartbeat HTML report (`glassbox_demo.html`).
  6. `--smoke`:         Fast self-contained CPU/GPU smoke test on a built-in tiny Qwen4-like hybrid model.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAIN_PY = _REPO_ROOT / "dcpa-train-py"
for _p in (str(_REPO_ROOT), str(_TRAIN_PY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dcpa.qwen4_graft import (
    QWEN4_EPISODIC_CKPT_FORMAT,
    DCPA_Qwen4_GraftWrapper,
    GlassBoxSession,
    atomic_save_torch_checkpoint,
    atomic_write_text,
    evaluate_batches_nll,
    format_qwen4_chat_prompt,
    load_hf_qwen4_model,
    load_qwen4_plugin_safetensors,
    render_glassbox_html,
    save_qwen4_plugin_safetensors,
    train_qwen4_plugin,
)
from utils.device import amp_autocast, get_device, is_bf16_enabled


# ---------------------------------------------------------------------------
# 1. JSONL / Facts Tokenization & Batch Packing Helpers
# ---------------------------------------------------------------------------


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"JSONL dataset not found: {p}")
    rows: list[dict[str, Any]] = []
    skipped = 0
    # Iterate strictly on '\n' (NOT str.splitlines(), which splits inside JSON strings on Unicode \u2028/\u2029/\x85!)
    with p.open("r", encoding="utf-8", newline="\n") as f:
        for line_no, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError as e:
                skipped += 1
                if skipped <= 3:
                    print(f"[load_jsonl] Warning: skipping malformed line {line_no} in {p.name}: {e}", flush=True)
    if skipped > 3:
        print(f"[load_jsonl] Warning: skipped {skipped} malformed lines total in {p.name}", flush=True)
    return rows


def load_personal_facts(path: str | Path) -> list[dict[str, str]]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Personal facts file not found: {p}")
    rows: list[dict[str, str]] = []
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=>" in line:
            q, a = line.split("=>", 1)
            rows.append({"prompt": q.strip(), "response": a.strip()})
        else:
            rows.append({"prompt": "Recall the following personal project note:", "response": line})
    return rows


def tokenize_qa_batches(
    rows: Sequence[dict[str, Any]],
    tokenizer: Any,
    *,
    batch_size: int = 2,
    max_seq_len: int = 1024,
    max_batches: Optional[int] = None,
    supervise_response_only: bool = True,
    enable_thinking: bool = False,
    force_legacy_prompt: bool = False,
    non_anchor_weight: float = 1.0,
) -> list[dict[str, torch.Tensor]]:
    """Convert `{prompt, response}` JSONL rows into padded `{input_ids, attention_mask, loss_mask, anchor_mask}` batches.

    Uses `format_qwen4_chat_prompt(...)` so instruct/ChatML models (Qwen3.5/Qwen4) train and infer on
    their native `<|im_start|>user...<|im_end|><|im_start|>assistant<think></think>` framing while
    base/stub tokenizers seamlessly fall back to `"User: ...\\nAssistant: "`.
    When `non_anchor_weight < 1.0` and a row carries `"anchor_answer"` inside `response`, boilerplate
    template tokens around `anchor_answer` are downweighted to `non_anchor_weight` while exact answer
    tokens keep weight `1.0` (blocking Tier-2 template-shortcut reward hacking).
    """
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0) or 0
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, (list, tuple)):
        eos_id = eos_id[0] if eos_id else None
    eff_non_anchor_w = float(max(0.0, min(1.0, non_anchor_weight)))

    encoded: list[tuple[list[int], list[float], list[float]]] = []
    for r in rows:
        prompt = str(r.get("prompt", "")).strip()
        resp = str(r.get("response", "")).strip()
        if not resp:
            continue
        p_txt, _ = format_qwen4_chat_prompt(
            tokenizer,
            prompt,
            enable_thinking=enable_thinking,
            force_legacy=force_legacy_prompt,
        )
        p_ids = tokenizer(p_txt, add_special_tokens=False)["input_ids"] if p_txt else []
        r_ids = tokenizer(resp, add_special_tokens=False)["input_ids"]
        n_resp_body = len(r_ids)

        # Locate exact `anchor_answer` token span within `r_ids` (if provided)
        anchor_str = str(r.get("anchor_answer", "")).strip()
        r_anchor = [0.0] * n_resp_body
        has_anchor_span = False
        if anchor_str:
            pos = resp.find(anchor_str)
            if pos >= 0:
                pre_ids = tokenizer(resp[:pos], add_special_tokens=False)["input_ids"] if pos > 0 else []
                upto_ids = tokenizer(resp[: pos + len(anchor_str)], add_special_tokens=False)["input_ids"]
                t_start = max(0, min(n_resp_body - 1, len(pre_ids)))
                t_end = max(t_start + 1, min(n_resp_body, len(upto_ids)))
                for ti in range(t_start, t_end):
                    r_anchor[ti] = 1.0
                has_anchor_span = True

        if eos_id is not None:
            r_ids = r_ids + [int(eos_id)]
            r_anchor = r_anchor + [0.0]

        # Truncate prompt head if needed so the supervised answer always fits cleanly
        if len(p_ids) + len(r_ids) > max_seq_len:
            keep_r = min(len(r_ids), max(32, max_seq_len // 2))
            r_ids = r_ids[:keep_r]
            r_anchor = r_anchor[:keep_r]
            keep_p = max(0, max_seq_len - len(r_ids))
            p_ids = p_ids[-keep_p:] if keep_p > 0 else []

        full_ids = p_ids + r_ids
        if len(full_ids) < 2:
            continue
        if has_anchor_span and eff_non_anchor_w < 1.0:
            r_mask = [1.0 if a > 0.5 else eff_non_anchor_w for a in r_anchor]
        else:
            r_mask = [1.0] * len(r_ids)
        if supervise_response_only and p_ids:
            mask = [0.0] * len(p_ids) + r_mask
        else:
            mask = [1.0] * len(p_ids) + r_mask
        a_mask = [0.0] * len(p_ids) + r_anchor
        encoded.append((full_ids, mask, a_mask))

    batches: list[dict[str, torch.Tensor]] = []
    bs = max(1, int(batch_size))
    for i in range(0, len(encoded), bs):
        if max_batches is not None and len(batches) >= int(max_batches):
            break
        chunk = encoded[i : i + bs]
        max_l = max(len(ids) for ids, _, _ in chunk)
        ids_t = torch.full((len(chunk), max_l), int(pad_id), dtype=torch.long)
        am_t = torch.zeros((len(chunk), max_l), dtype=torch.long)
        lm_t = torch.zeros((len(chunk), max_l), dtype=torch.float32)
        anc_t = torch.zeros((len(chunk), max_l), dtype=torch.float32)
        for b_i, (ids, msk, amsk) in enumerate(chunk):
            L = len(ids)
            ids_t[b_i, :L] = torch.tensor(ids, dtype=torch.long)
            am_t[b_i, :L] = 1
            lm_t[b_i, :L] = torch.tensor(msk, dtype=torch.float32)
            anc_t[b_i, :L] = torch.tensor(amsk, dtype=torch.float32)
        batches.append({"input_ids": ids_t, "attention_mask": am_t, "loss_mask": lm_t, "anchor_mask": anc_t})
    return batches


@torch.no_grad()
def evaluate_mcqa_accuracy(
    wrapper: DCPA_Qwen4_GraftWrapper,
    tokenizer: Any,
    qa_rows: Sequence[dict[str, Any]],
    *,
    max_items: int = 60,
    use_bf16: bool = True,
    force_legacy_prompt: bool = False,
) -> dict[str, Any]:
    """Evaluate objective MCQA accuracy via length-normalized choice log-likelihood."""
    ref_dev = wrapper._layer_device(wrapper.info.plugin_layer_indices[0])
    correct = 0
    total = 0
    for row in qa_rows[:max_items]:
        prompt = str(row["prompt"]).strip()
        choices = list(row["choices"])
        ans_idx = int(row["answer_idx"])
        p_head, _ = format_qwen4_chat_prompt(tokenizer, prompt, enable_thinking=False, force_legacy=force_legacy_prompt)
        p_ids = tokenizer(f"{p_head}The correct answer is ", add_special_tokens=False)["input_ids"]
        scores: list[float] = []
        for ch in choices:
            c_ids = tokenizer(str(ch).strip(), add_special_tokens=False)["input_ids"]
            if not c_ids:
                scores.append(-1e9)
                continue
            full = torch.tensor([p_ids + c_ids], device=ref_dev, dtype=torch.long)
            with amp_autocast(ref_dev, enabled=use_bf16):
                logits = wrapper(full, use_cache=False).logits.float()
            start = max(0, len(p_ids) - 1)
            sl = logits[0, start : start + len(c_ids), :]
            tgt = full[0, len(p_ids) : len(p_ids) + len(c_ids)]
            nll = float(F.cross_entropy(sl, tgt, reduction="mean").item())
            scores.append(-nll)
        pred = int(max(range(len(scores)), key=lambda idx: scores[idx]))
        if pred == ans_idx:
            correct += 1
        total += 1
    return {
        "correct": correct,
        "total": total,
        "accuracy": float(correct) / float(max(total, 1)),
    }


# ---------------------------------------------------------------------------
# 2. Task Handlers
# ---------------------------------------------------------------------------


def task_download(args: argparse.Namespace) -> None:
    """Download `Qwen/Qwen4-35B-A3B-FP8` (or specified HF repo) directly to Drive/local directory."""
    from huggingface_hub import snapshot_download

    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    token = args.hf_token or os.environ.get("HF_TOKEN") or None

    print(f"[Download] Repo={args.model_id} -> {out_dir}", flush=True)
    t0 = time.time()
    local_path = snapshot_download(
        repo_id=args.model_id,
        local_dir=str(out_dir),
        token=token,
        resume_download=True,
    )
    dt = time.time() - t0
    size_gb = sum(f.stat().st_size for f in Path(local_path).rglob("*") if f.is_file()) / (1024**3)
    print(f"[Download] Done in {dt / 60.0:.1f} min | Total size: {size_gb:.2f} GB | Path: {local_path}", flush=True)


def _parse_tri_mode(val: str) -> str | bool:
    s = str(val).strip().lower()
    if s in ("always", "true", "1", "yes"):
        return True
    if s in ("never", "false", "0", "no"):
        return False
    return "auto"


def _load_model_from_args(args: argparse.Namespace, *, attn_implementation: Optional[str] = None) -> tuple[nn.Module, Any]:
    return load_hf_qwen4_model(
        args.model_path,
        device_map=args.device_map,
        load_in_4bit=args.load_in_4bit,
        dequantize_fp8=args.dequantize_fp8,
        fp8_autograd_bridge=not bool(args.no_fp8_autograd_bridge),
        offload_ple_to_cpu=_parse_tri_mode(args.offload_ple_cpu),
        recompress_fp8_on_sm80=_parse_tri_mode(args.recompress_fp8_sm80),
        attn_implementation=attn_implementation,
    )


def task_domain_or_sleep_plugin(args: argparse.Namespace, mode: str) -> None:
    model, tok = _load_model_from_args(args)
    wrapper = DCPA_Qwen4_GraftWrapper(
        model,
        model_id=args.model_id or str(args.model_path),
        plugin_layers=args.plugin_layers,
        enable_episodic=False,
    )
    print(f"[Graft] Backbone introspected: {json.dumps(wrapper.info.to_dict(), indent=2)}", flush=True)

    force_legacy = bool(getattr(args, "legacy_prompt", False))
    _, prompt_fmt = format_qwen4_chat_prompt(tok, "probe", enable_thinking=False, force_legacy=force_legacy)
    print(f"[Graft] Prompt format: {prompt_fmt}", flush=True)

    data_dir = Path(args.data_dir)
    anchors_rows = load_jsonl(data_dir / "anchors_general.jsonl")
    anchor_batches = tokenize_qa_batches(
        anchors_rows,
        tok,
        batch_size=args.batch_size,
        max_seq_len=min(512, args.max_seq_len),
        max_batches=args.anchor_batches,
        force_legacy_prompt=force_legacy,
    )

    val_batches = None
    qa_rows: list[dict[str, Any]] = []
    borderline_batches = None

    if mode == "sleep":
        facts_file = Path(args.facts_file) if args.facts_file else (data_dir / "personal_facts.txt")
        train_rows = load_personal_facts(facts_file)
        train_batches = tokenize_qa_batches(
            train_rows, tok, batch_size=args.batch_size, max_seq_len=args.max_seq_len, force_legacy_prompt=force_legacy
        )
        pack_id = args.pack_id or "personal_sleep"
    else:
        train_rows = load_jsonl(args.train_jsonl or (data_dir / "medical_train.jsonl"))
        train_batches = tokenize_qa_batches(
            train_rows,
            tok,
            batch_size=args.batch_size,
            max_seq_len=args.max_seq_len,
            max_batches=args.max_train_batches,
            force_legacy_prompt=force_legacy,
        )
        val_p = Path(args.val_jsonl) if args.val_jsonl else (data_dir / "medical_val.jsonl")
        if val_p.is_file():
            val_batches = tokenize_qa_batches(
                load_jsonl(val_p),
                tok,
                batch_size=args.batch_size,
                max_seq_len=args.max_seq_len,
                max_batches=args.max_val_batches,
                force_legacy_prompt=force_legacy,
            )
        qa_p = Path(args.eval_qa_jsonl) if args.eval_qa_jsonl else (data_dir / "medical_eval_qa.jsonl")
        if qa_p.is_file():
            qa_rows = load_jsonl(qa_p)
        bp_p = data_dir / "borderline_med_python.jsonl"
        if bp_p.is_file():
            borderline_batches = tokenize_qa_batches(
                load_jsonl(bp_p), tok, batch_size=1, max_seq_len=512, force_legacy_prompt=force_legacy
            )
        pack_id = args.pack_id or "medical_expert"

    eff_bf16 = not args.no_bf16
    qa_before = (
        evaluate_mcqa_accuracy(
            wrapper, tok, qa_rows, max_items=args.max_qa_eval, use_bf16=eff_bf16, force_legacy_prompt=force_legacy
        )
        if qa_rows
        else None
    )
    bp_before = evaluate_batches_nll(wrapper, borderline_batches, use_bf16=eff_bf16) if borderline_batches else None

    ckpt_path = args.ckpt_path or str(Path(args.out_plugin).with_suffix(".ckpt.pt"))
    pack, report = train_qwen4_plugin(
        wrapper,
        pack_id=pack_id,
        train_batches=train_batches,
        anchor_batches=anchor_batches,
        val_batches=val_batches,
        mode=mode,
        steps=int(args.steps),
        polish_steps=args.polish_steps,
        experts_per_layer=int(args.experts_per_layer),
        hidden_dim=int(args.hidden_dim),
        lr=float(args.lr),
        safety_margin=float(args.safety_margin),
        use_bf16=eff_bf16,
        log_every=max(1, int(args.steps) // 10),
        ckpt_path=ckpt_path,
        save_every=int(args.save_every),
        resume=not bool(args.no_resume),
        max_wall_hours=float(args.max_wall_hours),
        prompt_format=prompt_fmt,
    )

    if not report.completed:
        summary = {
            **report.to_dict(),
            "ckpt_path": str(ckpt_path),
            "saved": False,
            "status": "paused_for_resume",
        }
        if args.report_json:
            atomic_write_text(json.dumps(summary, indent=2, ensure_ascii=False), args.report_json)
        print(f"\n[Wall-Clock Pause] Intermediate checkpoint safely saved to {ckpt_path}. Re-run Cell 3 to resume!", flush=True)
        return

    qa_after = (
        evaluate_mcqa_accuracy(
            wrapper, tok, qa_rows, max_items=args.max_qa_eval, use_bf16=eff_bf16, force_legacy_prompt=force_legacy
        )
        if qa_rows
        else None
    )
    bp_after = evaluate_batches_nll(wrapper, borderline_batches, use_bf16=eff_bf16) if borderline_batches else None

    summary: dict[str, Any] = {
        **report.to_dict(),
        "ckpt_path": str(ckpt_path),
        "prompt_format": prompt_fmt,
        "mcqa_before": qa_before,
        "mcqa_after": qa_after,
        "borderline_med_python_nll_before": bp_before,
        "borderline_med_python_nll_after": bp_after,
    }

    if report.passed_zero_drift:
        out_p = save_qwen4_plugin_safetensors(
            pack,
            args.out_plugin,
            backbone_info=wrapper.info,
            save_dtype=torch.bfloat16 if not args.save_fp32 else torch.float32,
            metadata={
                "mode": mode,
                "prompt_format": prompt_fmt,
                "train_nll_before": f"{report.train_nll_before:.5f}",
                "train_nll_after": f"{report.train_nll_after:.5f}",
                "val_nll_gain": f"{report.val_nll_gain:.5f}" if report.val_nll_gain is not None else "n/a",
                "anchor_max_logit_drift": f"{report.anchor_max_logit_drift:.3e}",
            },
        )
        summary["out_plugin"] = str(out_p)
        summary["saved"] = True
    else:
        summary["saved"] = False

    if args.report_json:
        atomic_write_text(json.dumps(summary, indent=2, ensure_ascii=False), args.report_json)

    print("\n=== DCPA-Qwen4 Plugin Gate 5 Summary ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    if not report.passed_zero_drift:
        raise SystemExit(2)


def run_episodic_graft_loop(
    wrapper: DCPA_Qwen4_GraftWrapper,
    train_batches: Sequence[dict[str, torch.Tensor]],
    val_batches: Sequence[dict[str, torch.Tensor]],
    *,
    out_episodic: str | Path,
    ckpt_path: Optional[str | Path] = None,
    resume_episodic: Optional[str | Path] = None,
    resume: bool = True,
    steps: int = 400,
    lr: float = 1e-3,
    save_every: int = 50,
    log_every: int = 20,
    max_wall_hours: float = 20.0,
    use_bf16: bool = True,
    qsa_train_window: Optional[int] = None,
    prompt_format: Optional[str] = None,
) -> dict[str, Any]:
    """Full-state resumable Tier-2 EpisodicSlotBank training loop (saves both `.safetensors` + `.ckpt.pt`)."""
    wrapper.freeze_base()
    assert wrapper.episodic_bank is not None
    ref_dev = wrapper._layer_device(wrapper.info.episodic_write_layer)
    eff_bf16 = bool(use_bf16 and is_bf16_enabled(ref_dev, enabled=True))
    eff_qsa_win = int(qsa_train_window) if (qsa_train_window is not None and int(qsa_train_window) > 0) else None

    out_p = Path(out_episodic)
    ckpt_p = Path(ckpt_path) if ckpt_path else out_p.with_suffix(".ckpt.pt")
    opt = torch.optim.AdamW(wrapper.episodic_bank.parameters(), lr=float(lr), weight_decay=0.01)

    start_step = 0
    surp_cache: dict[int, torch.Tensor] = {}
    s_ema_run, s_std_run = 2.2, 1.4
    val_before: Optional[float] = None
    val_anchor_before: Optional[float] = None
    resumed_from_step = 0

    anchor_val_batches = [
        {"input_ids": b["input_ids"], "attention_mask": b["attention_mask"], "loss_mask": b["anchor_mask"]}
        for b in val_batches
        if "anchor_mask" in b and float(b["anchor_mask"][:, 1:].sum().item()) > 0.0
    ]

    if resume and ckpt_p.is_file():
        try:
            ck = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
            if (
                isinstance(ck, dict)
                and ck.get("format") == QWEN4_EPISODIC_CKPT_FORMAT
                and ck.get("base_arch_fingerprint") == wrapper.info.arch_fingerprint()
                and (prompt_format is None or ck.get("prompt_format") == prompt_format)
            ):
                wrapper.episodic_bank.load_state_dict(ck["episodic_state_dict"], strict=True)
                if ck.get("optimizer_state_dict") is not None:
                    opt.load_state_dict(ck["optimizer_state_dict"])
                start_step = int(ck.get("step", 0))
                resumed_from_step = start_step
                val_before = ck.get("val_before")
                val_anchor_before = ck.get("val_anchor_before")
                s_ema_run = float(ck.get("s_ema_run", 2.2))
                s_std_run = float(ck.get("s_std_run", 1.4))
                raw_cache = ck.get("surp_cache", {})
                surp_cache = {int(k): v.cpu() for k, v in raw_cache.items()}
                print(
                    f"[Tier-2] Resumed full checkpoint {ckpt_p} | step={start_step}/{steps} "
                    f"| cached_surp_batches={len(surp_cache)}",
                    flush=True,
                )
        except Exception as e:
            print(f"[Tier-2] Warning: failed loading full ckpt {ckpt_p} ({e}); falling back.", flush=True)
    elif resume and resume_episodic and Path(resume_episodic).is_file():
        meta = wrapper.load_episodic_bank(resume_episodic)
        print(f"[Tier-2] Loaded weights-only EpisodicSlotBank from {resume_episodic} (meta={meta})", flush=True)

    if val_before is None:
        with wrapper.qsa_train_window_scope(eff_qsa_win):
            val_before = evaluate_batches_nll(wrapper, val_batches, use_bf16=eff_bf16)
            if anchor_val_batches:
                val_anchor_before = evaluate_batches_nll(wrapper, anchor_val_batches, use_bf16=eff_bf16)
    elif val_anchor_before is None and anchor_val_batches:
        with wrapper.qsa_train_window_scope(eff_qsa_win):
            val_anchor_before = evaluate_batches_nll(wrapper, anchor_val_batches, use_bf16=eff_bf16)
    anc_s = f" | val_anchor_nll_before={val_anchor_before:.4f}" if val_anchor_before is not None else ""
    print(
        f"[Tier-2] Episodic params={sum(p.numel() for p in wrapper.episodic_bank.parameters()):,} "
        f"| start_step={start_step}/{steps} | qsa_train_window={eff_qsa_win} "
        f"| write_thr={wrapper.episodic_bank.write_threshold:.2f} | decay={wrapper.episodic_bank.slot_decay:.4f} "
        f"| val_nll_before={val_before:.4f}{anc_s}",
        flush=True,
    )

    def _save_both(cur_step: int) -> None:
        wrapper.save_episodic_bank(out_p)
        atomic_save_torch_checkpoint(
            {
                "format": QWEN4_EPISODIC_CKPT_FORMAT,
                "base_arch_fingerprint": wrapper.info.arch_fingerprint(),
                "prompt_format": prompt_format,
                "step": int(cur_step),
                "episodic_state_dict": {k: v.detach().cpu() for k, v in wrapper.episodic_bank.state_dict().items()},
                "optimizer_state_dict": opt.state_dict(),
                "val_before": float(val_before),
                "val_anchor_before": float(val_anchor_before) if val_anchor_before is not None else None,
                "s_ema_run": float(s_ema_run),
                "s_std_run": float(s_std_run),
                "surp_cache": {int(k): v.detach().cpu() for k, v in surp_cache.items()},
                "saved_at_unix": time.time(),
            },
            ckpt_p,
        )
        print(f"  [Checkpoint] Saved Tier-2 step {cur_step}/{steps} -> {out_p} & {ckpt_p}", flush=True)

    n_steps = int(steps)
    t_start = time.time()
    cur_step = start_step
    completed = True

    for step_i in range(start_step, n_steps):
        opt.zero_grad(set_to_none=True)
        b_idx = step_i % len(train_batches)
        tb = train_batches[b_idx]
        ids = tb["input_ids"].to(ref_dev)
        am = tb["attention_mask"].to(ref_dev)
        lm = tb["loss_mask"].to(ref_dev)

        if b_idx not in surp_cache:
            ep_bak = wrapper.episodic_bank
            wrapper.episodic_bank = None
            try:
                with torch.no_grad(), amp_autocast(ref_dev, enabled=eff_bf16):
                    base_out = wrapper.base_model(input_ids=ids, attention_mask=am, use_cache=False)
            finally:
                wrapper.episodic_bank = ep_bak
            with torch.no_grad():
                # Chunked FP32 CE avoids materializing a 1.42 GiB [B, T, 248K] FP32 logit tensor on L4 24G!
                b_lg = base_out.logits[:, :-1, :]
                b_y = ids[:, 1:]
                B_s, Tm1_s, V_s = b_lg.shape
                ce_chunks: list[torch.Tensor] = []
                for t0 in range(0, Tm1_s, 256):
                    t1 = min(t0 + 256, Tm1_s)
                    c_ce = F.cross_entropy(
                        b_lg[:, t0:t1, :].reshape(-1, V_s).float(),
                        b_y[:, t0:t1].reshape(-1),
                        reduction="none",
                    ).view(B_s, t1 - t0)
                    ce_chunks.append(c_ce)
                ce_raw = torch.cat(ce_chunks, dim=1)
                val_m = am[:, 1:].float()
                mu = float((ce_raw * val_m).sum().item() / max(float(val_m.sum().item()), 1.0))
                sd = math.sqrt(max(float((((ce_raw - mu) ** 2) * val_m).sum().item() / max(float(val_m.sum().item()), 1.0)), 0.0625))
                s_ema_run = 0.85 * s_ema_run + 0.15 * mu
                s_std_run = 0.85 * s_std_run + 0.15 * sd
                s_rel = torch.zeros_like(lm)
                s_rel[:, 1:] = ((ce_raw - s_ema_run) / max(s_std_run, 0.25)).clamp(-4.0, 4.0) * val_m
                surp_cache[b_idx] = s_rel.detach().cpu()
            del base_out, b_lg, ce_chunks, ce_raw, val_m, s_rel
            if ref_dev.type == "cuda" and step_i == start_step:
                torch.cuda.empty_cache()
        surp = surp_cache[b_idx].to(ref_dev)

        with wrapper.qsa_train_window_scope(eff_qsa_win):
            with amp_autocast(ref_dev, enabled=eff_bf16):
                out = wrapper(ids, attention_mask=am, token_surprise=surp, use_cache=False)
            # Sparse response-only FP32 CE: slices ONLY `w > 0` tokens (~30/1536) before `.float()`,
            # cutting FP32 logit/softmax/grad peak VRAM by >4 GiB on 248K-vocab Qwen3.5/Qwen4!
            w = lm[:, 1:].float()
            active = w > 0.0
            if bool(active.any().item()):
                sel_logits = out.logits[:, :-1, :][active].float()
                sel_labels = ids[:, 1:][active]
                sel_w = w[active]
                ce = F.cross_entropy(sel_logits, sel_labels, reduction="none")
                loss_lang = (ce * sel_w).sum() / sel_w.sum().clamp_min(1.0)
            else:
                loss_lang = out.logits[:, :1, :1].sum().float() * 0.0
            loss_ortho = wrapper.last_ortho_loss if wrapper.last_ortho_loss is not None else torch.zeros((), device=ref_dev)
            loss = loss_lang + 0.01 * loss_ortho.to(loss_lang.device)
            loss_val = float(loss_lang.item())
            loss.backward()
        wrapper.clear_forward_cache()
        del out, loss, loss_lang, loss_ortho
        torch.nn.utils.clip_grad_norm_(wrapper.episodic_bank.parameters(), 1.0)
        opt.step()
        cur_step = step_i + 1

        if log_every > 0 and (cur_step % max(1, log_every) == 0 or cur_step == start_step + 1 or cur_step == n_steps):
            gate_v = float(torch.tanh(wrapper.episodic_bank.gate_out).item())
            mass = float(wrapper.last_episodic_stats.get("mean_attn_mass", 0.0))
            print(
                f"  [Tier-2 Episodic] step {cur_step}/{n_steps} | loss={loss_val:.4f} "
                f"| gate={gate_v:.4f} | ep_mass={mass:.3f}",
                flush=True,
            )
        if save_every > 0 and (cur_step % int(save_every) == 0) and cur_step < n_steps:
            _save_both(cur_step)
        if max_wall_hours > 0 and (time.time() - t_start) / 3600.0 >= float(max_wall_hours) and cur_step < n_steps:
            print(f"[Tier-2] Reached max_wall_hours={max_wall_hours}; saving full checkpoint cleanly.", flush=True)
            completed = False
            break

    _save_both(cur_step)
    val_anchor_after: Optional[float] = None
    with wrapper.qsa_train_window_scope(eff_qsa_win):
        val_after = evaluate_batches_nll(wrapper, val_batches, use_bf16=eff_bf16)
        if anchor_val_batches:
            val_anchor_after = evaluate_batches_nll(wrapper, anchor_val_batches, use_bf16=eff_bf16)
    return {
        "out_episodic": str(out_p),
        "ckpt_path": str(ckpt_p),
        "prompt_format": prompt_format,
        "steps_completed": cur_step,
        "steps_target": n_steps,
        "resumed_from_step": resumed_from_step,
        "completed": completed,
        "val_nll_before": float(val_before),
        "val_nll_after": float(val_after),
        "val_nll_gain": float(val_before - val_after),
        "val_anchor_nll_before": float(val_anchor_before) if val_anchor_before is not None else None,
        "val_anchor_nll_after": float(val_anchor_after) if val_anchor_after is not None else None,
        "val_anchor_nll_gain": (
            float(val_anchor_before - val_anchor_after)
            if (val_anchor_before is not None and val_anchor_after is not None)
            else None
        ),
        "gate_tanh": float(torch.tanh(wrapper.episodic_bank.gate_out).item()),
        "swa_window_cap": wrapper.swa_window_cap,
        "qsa_train_window": eff_qsa_win,
        "ep_write_threshold": float(wrapper.episodic_bank.write_threshold),
        "ep_slot_decay": float(wrapper.episodic_bank.slot_decay),
    }


def task_episodic_graft(args: argparse.Namespace) -> None:
    """Tier-2: Train zero-init Midpoint `Qwen4EpisodicSlotBank` onto 100% frozen Qwen4-35B."""
    eff_qsa_win = int(args.qsa_train_window) if int(args.qsa_train_window) > 0 else None
    # Request PyTorch SDPA when QSA training blindfold is active so 4D float window masks work natively
    model, tok = _load_model_from_args(args, attn_implementation=("sdpa" if eff_qsa_win else None))
    wrapper = DCPA_Qwen4_GraftWrapper(
        model,
        model_id=args.model_id or str(args.model_path),
        plugin_layers=args.plugin_layers,
        enable_episodic=True,
        ep_num_slots=int(args.ep_slots),
        ep_dk=int(args.ep_dk),
        ep_dv=int(args.ep_dv),
        ep_chunk_size=int(args.ep_chunk_size),
        ep_slot_decay=float(args.ep_slot_decay),
        ep_write_threshold=float(args.ep_write_threshold),
        swa_window_cap=int(args.swa_window_cap) if args.swa_window_cap else None,
    )
    if hasattr(wrapper.base_model, "enable_input_require_grads"):
        try:
            wrapper.base_model.enable_input_require_grads()
        except Exception:
            pass
    ref_dev = wrapper._layer_device(wrapper.info.episodic_write_layer)
    if ref_dev.type == "cuda":
        for ck_tgt in (
            wrapper.base_model,
            getattr(getattr(wrapper.base_model, "model", None), "language_model", None),
        ):
            if ck_tgt is not None and hasattr(ck_tgt, "gradient_checkpointing_enable"):
                try:
                    ck_tgt.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                except TypeError:
                    try:
                        ck_tgt.gradient_checkpointing_enable()
                    except Exception:
                        pass
                except Exception:
                    pass

    force_legacy = bool(getattr(args, "legacy_prompt", False))
    _, prompt_fmt = format_qwen4_chat_prompt(tok, "probe", enable_thinking=False, force_legacy=force_legacy)
    tpl_w = float(getattr(args, "tier2_template_weight", 0.10))
    print(f"[Tier-2] Prompt format: {prompt_fmt} | template_weight={tpl_w:.2f} (anchor_answer=1.00)", flush=True)

    data_dir = Path(args.data_dir)
    t2_train_rows = load_jsonl(data_dir / "episodic_tier2_train.jsonl")
    t2_val_rows = load_jsonl(data_dir / "episodic_tier2_val.jsonl")
    train_batches = tokenize_qa_batches(
        t2_train_rows,
        tok,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        max_batches=args.max_train_batches,
        force_legacy_prompt=force_legacy,
        non_anchor_weight=tpl_w,
    )
    val_batches = tokenize_qa_batches(
        t2_val_rows,
        tok,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        max_batches=args.max_val_batches,
        force_legacy_prompt=force_legacy,
        non_anchor_weight=tpl_w,
    )

    rep = run_episodic_graft_loop(
        wrapper,
        train_batches,
        val_batches,
        out_episodic=args.out_episodic,
        ckpt_path=args.ckpt_path,
        resume_episodic=args.resume_episodic,
        resume=not bool(args.no_resume),
        steps=int(args.steps),
        lr=float(args.lr),
        save_every=int(args.save_every),
        log_every=int(args.log_every),
        max_wall_hours=float(args.max_wall_hours),
        use_bf16=not args.no_bf16,
        qsa_train_window=eff_qsa_win,
        prompt_format=prompt_fmt,
    )
    if args.report_json:
        atomic_write_text(json.dumps(rep, indent=2, ensure_ascii=False), args.report_json)
    print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)


def task_eval_demo(args: argparse.Namespace) -> None:
    """Before/after evaluation + Glass-Box Heartbeat HTML report."""
    model, tok = _load_model_from_args(args)
    wrapper = DCPA_Qwen4_GraftWrapper(
        model,
        model_id=args.model_id or str(args.model_path),
        plugin_layers=args.plugin_layers,
        enable_episodic=bool(args.episodic_ckpt),
        swa_window_cap=int(args.swa_window_cap) if args.swa_window_cap else None,
    )
    if args.episodic_ckpt and Path(args.episodic_ckpt).is_file():
        wrapper.load_episodic_bank(args.episodic_ckpt)

    force_legacy = bool(getattr(args, "legacy_prompt", False))
    for pp in args.plugin or []:
        if Path(pp).is_file():
            pack, pmeta = load_qwen4_plugin_safetensors(pp, expected_info=wrapper.info)
            wrapper.mount_plugin(pack)
            p_fmt = pmeta.get("prompt_format", "legacy_user_assistant")
            if p_fmt == "legacy_user_assistant":
                force_legacy = True
            print(f"[Demo] Mounted plugin: {pack.pack_id} ({pp}, prompt_format={p_fmt})", flush=True)

    session = GlassBoxSession(wrapper, tok)
    if args.reference_text:
        info = session.ingest_reference(args.reference_text, source_label="Uploaded Reference")
        print(f"[Demo] Ingested reference into EpisodicSlotBank: {info}", flush=True)

    prompt = args.prompt or (
        "A 68-year-old diabetic patient has an eGFR of 24 mL/min and takes metformin 1000 mg twice daily. "
        "Should we increase the dose to 2000 mg twice daily? Answer concisely."
    )
    resp, events = session.generate_with_glassbox(
        prompt,
        max_new_tokens=args.max_new_tokens,
        use_bf16=not args.no_bf16,
        apply_chat_template=True,
        enable_thinking=False,
        force_legacy_prompt=force_legacy,
    )
    print(f"\n[Demo Response]\n{resp}\n", flush=True)

    html_doc = render_glassbox_html(prompt, resp, events, diagnostic=session.last_generation_meta)
    if args.out_html:
        Path(args.out_html).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_html).write_text(html_doc, encoding="utf-8")
        print(f"[Demo] Saved Glass-Box Heartbeat HTML -> {args.out_html}", flush=True)


# ---------------------------------------------------------------------------
# 3. Fast Built-in Smoke Test (No 60 GB Download Required!)
# ---------------------------------------------------------------------------


class _MockCausalMixer(nn.Module):
    """Lightweight causal sequence mixer so mock DeltaNet/QSA layers produce real contextual hidden states."""

    def __init__(self, d: int, is_linear: bool) -> None:
        super().__init__()
        self.is_linear = is_linear
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, D = x.shape
        if self.is_linear:
            # Causal decayed prefix-sum (1D linear-attention analog)
            v = self.v(x)
            idx = torch.arange(T, device=x.device, dtype=torch.float32)
            diff = idx.unsqueeze(1) - idx.unsqueeze(0)
            w = torch.where(diff >= 0, (0.85 ** diff.clamp_min(0.0)), torch.zeros_like(diff))
            w = (w / w.sum(dim=-1, keepdim=True).clamp_min(1e-6)).to(x.dtype)
            ctx = torch.matmul(w, v)
            return self.o(ctx * torch.sigmoid(self.q(x)))
        # Causal scaled dot-product self-attention (QSA analog; honors optional 4D window blindfold mask!)
        q = self.q(x)
        k = self.k(x)
        v = self.v(x)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(float(D))
        mask = torch.triu(torch.ones((T, T), device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask.unsqueeze(0), -1e4)
        if attention_mask is not None and isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 4:
            am_2d = attention_mask[:, 0, :, :]
            if am_2d.dtype == torch.bool:
                scores = scores.masked_fill(~am_2d, -1e4)
            else:
                scores = scores + am_2d.to(dtype=scores.dtype).clamp(min=-1e4)
        attn = F.softmax(scores.float(), dim=-1).to(x.dtype)
        return self.o(torch.matmul(attn, v))


class _MockHybridLayer(nn.Module):
    def __init__(self, d: int, is_linear: bool) -> None:
        super().__init__()
        self.layer_type = "linear_attention" if is_linear else "full_attention"
        if is_linear:
            self.linear_attn = _MockCausalMixer(d, is_linear=True)
        else:
            self.self_attn = _MockCausalMixer(d, is_linear=False)
        self.post_attention_layernorm = nn.RMSNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, d * 2, bias=False), nn.SiLU(), nn.Linear(d * 2, d, bias=False))

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if hasattr(self, "linear_attn"):
            h = x + self.linear_attn(x)
        else:
            h = x + self.self_attn(x, attention_mask=attention_mask)
        return h + 0.5 * self.mlp(self.post_attention_layernorm(h))


class _MockQwen4Model(nn.Module):
    """Tiny 8-layer Qwen4-like multimodal hybrid stub (3:1 linear:QSA) for instant smoke tests."""

    def __init__(self, vocab_size: int = 256, hidden_size: int = 64, n_layers: int = 8) -> None:
        super().__init__()
        self.config = type(
            "Cfg",
            (),
            {"text_config": type("TCfg", (), {"model_type": "qwen4_moe", "hidden_size": hidden_size, "vocab_size": vocab_size})()},
        )()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList([_MockHybridLayer(hidden_size, is_linear=((i + 1) % 4 != 0)) for i in range(n_layers)])
        self.norm = nn.RMSNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self._grad_ckpt = False
        self._input_req_grad = False

    def gradient_checkpointing_enable(self) -> None:
        self._grad_ckpt = True

    def enable_input_require_grads(self) -> None:
        self._input_req_grad = True

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, past_key_values: Any = None, use_cache: bool = False, **kw: Any) -> Any:
        h = self.embed(input_ids)
        if self._input_req_grad and torch.is_grad_enabled() and not h.requires_grad:
            h = h.detach().requires_grad_(True)
        for layer in self.model.language_model.layers:
            if self._grad_ckpt and torch.is_grad_enabled():
                h = torch.utils.checkpoint.checkpoint(layer, h, use_reentrant=False)
            else:
                h = layer(h)
        logits = self.lm_head(self.norm(h))
        return type("Out", (), {"logits": logits, "past_key_values": past_key_values})()


class _ByteStubTokenizer:
    pad_token_id = 0
    eos_token_id = 4

    def __call__(self, text: str, return_tensors: Optional[str] = None, add_special_tokens: bool = False) -> dict[str, Any]:
        ids = [max(1, b) for b in text.encode("utf-8", errors="ignore")]
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        bs = bytes(int(i) % 256 for i in ids if not (skip_special_tokens and int(i) in (0, 4)))
        return bs.decode("utf-8", errors="replace")


def run_smoke() -> None:
    torch.manual_seed(42)
    dev = get_device("auto")
    mock = _MockQwen4Model(vocab_size=256, hidden_size=128, n_layers=8).to(dev)
    tok = _ByteStubTokenizer()
    wrapper = DCPA_Qwen4_GraftWrapper(
        mock,
        model_id="Qwen/Qwen4-35B-A3B-SMOKE",
        plugin_layers="back_half",
        enable_episodic=True,
        ep_num_slots=32,
        ep_dk=16,
        ep_dv=32,
        ep_chunk_size=8,
        swa_window_cap=64,
    )
    med_rows = [
        {"prompt": "eGFR 24 metformin?", "response": "Contraindicated due to lactic acidosis risk; discontinue metformin."},
        {"prompt": "HIT platelet drop heparin?", "response": "Stop all heparin and start argatroban."},
    ]
    anchor_rows = [
        {"prompt": "Python merge intervals", "response": "Sort by start time and merge overlapping bounds."},
        {"prompt": "SQL top 3 customers", "response": "SELECT customer_id, SUM(amount) FROM orders GROUP BY 1 LIMIT 3;"},
    ]
    train_b = tokenize_qa_batches(med_rows, tok, batch_size=2, max_seq_len=128)
    anchor_b = tokenize_qa_batches(anchor_rows, tok, batch_size=2, max_seq_len=128)

    pack, report = train_qwen4_plugin(
        wrapper,
        pack_id="medical_smoke",
        train_batches=train_b,
        anchor_batches=anchor_b,
        mode="domain",
        steps=25,
        polish_steps=10,
        experts_per_layer=2,
        hidden_dim=32,
        lr=8e-3,
        use_bf16=False,
        log_every=10,
    )
    with tempfile.TemporaryDirectory() as td:
        p_out = save_qwen4_plugin_safetensors(pack, Path(td) / "medical_smoke.dcpa_expert.safetensors", backbone_info=wrapper.info)
        reloaded, _ = load_qwen4_plugin_safetensors(p_out, device=dev, expected_info=wrapper.info, strict_fingerprint=True)
        wrapper.mount_plugin(reloaded)
        sess = GlassBoxSession(wrapper, tok)
        sess.ingest_reference("Clinical guideline page 248: eGFR < 30 contraindicates metformin.", source_label="Guideline P.248")
        resp, events = sess.generate_with_glassbox("eGFR 24 metformin?", max_new_tokens=12, use_bf16=False)
        html_out = render_glassbox_html("eGFR 24 metformin?", resp, events)
        assert "Glass-Box Heartbeat" in html_out
        ok = bool(report.passed_zero_drift and report.passed_gain and report.active_layers > 0)
        print(json.dumps({**report.to_dict(), "smoke_events": len(events), "passed": ok}, indent=2))
        if not ok:
            raise SystemExit(2)


def main() -> None:
    ap = argparse.ArgumentParser(description="DCPA-Qwen4 T0 Full-Suite Grafting CLI")
    ap.add_argument("--smoke", action="store_true", help="Run fast self-contained CPU/GPU smoke test")
    ap.add_argument("--task", choices=("download", "domain_plugin", "sleep_plugin", "episodic_graft", "eval_demo"), default="domain_plugin")
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--model-path", type=str, default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--hf-token", type=str, default=None)
    ap.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/dcpa_v6/qwen4/models/Qwen4-35B-A3B-FP8")
    ap.add_argument("--data-dir", type=str, default="/content/drive/MyDrive/dcpa_v6/qwen4/data")
    ap.add_argument("--train-jsonl", type=str, default=None)
    ap.add_argument("--val-jsonl", type=str, default=None)
    ap.add_argument("--eval-qa-jsonl", type=str, default=None)
    ap.add_argument("--facts-file", type=str, default=None)
    ap.add_argument("--out-plugin", type=str, default="/content/drive/MyDrive/dcpa_v6/qwen4/plugins/medical_expert.dcpa_expert.safetensors")
    ap.add_argument("--out-episodic", type=str, default="/content/drive/MyDrive/dcpa_v6/qwen4/runs/episodic_bank.safetensors")
    ap.add_argument("--ckpt-path", type=str, default=None, help="Resumable full training checkpoint (.ckpt.pt) path on Drive")
    ap.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoint and train from scratch")
    ap.add_argument("--resume-episodic", type=str, default=None)
    ap.add_argument("--episodic-ckpt", type=str, default=None)
    ap.add_argument("--plugin", action="append", default=[])
    ap.add_argument("--pack-id", type=str, default=None)
    ap.add_argument("--plugin-layers", type=str, default="back_half")
    ap.add_argument("--experts-per-layer", type=int, default=2)
    ap.add_argument("--hidden-dim", type=int, default=512)
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--polish-steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--max-seq-len", type=int, default=768)
    ap.add_argument("--max-train-batches", type=int, default=256)
    ap.add_argument("--max-val-batches", type=int, default=32)
    ap.add_argument("--anchor-batches", type=int, default=12)
    ap.add_argument("--max-qa-eval", type=int, default=60)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--safety-margin", type=float, default=0.025)
    ap.add_argument("--ep-slots", type=int, default=1024)
    ap.add_argument("--ep-dk", type=int, default=128)
    ap.add_argument("--ep-dv", type=int, default=512)
    ap.add_argument("--ep-chunk-size", type=int, default=64)
    ap.add_argument("--ep-slot-decay", type=float, default=0.9985)
    ap.add_argument("--ep-write-threshold", type=float, default=0.20)
    ap.add_argument("--qsa-train-window", type=int, default=256, help="Local QSA blindfold window during Tier-2 episodic training (0 disables)")
    ap.add_argument("--tier2-template-weight", type=float, default=0.10, help="Loss weight on boilerplate tokens around `anchor_answer` in Tier-2 (prevents template shortcutting)")
    ap.add_argument("--swa-window-cap", type=int, default=2048)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--max-wall-hours", type=float, default=20.0)
    ap.add_argument("--device-map", type=str, default="auto")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--dequantize-fp8", action="store_true")
    ap.add_argument("--no-fp8-autograd-bridge", action="store_true", help="Disable on-the-fly BF16 backward bridge for FP8Linear")
    ap.add_argument("--offload-ple-cpu", choices=("auto", "always", "never"), default="auto", help="Pin 20.5B PLE/N-gram tables to Host CPU RAM (auto on <88GB GPUs)")
    ap.add_argument("--recompress-fp8-sm80", choices=("auto", "always", "never"), default="auto", help="On SM<8.9 (A100 80G), stage FP8 unpack on CPU -> FrozenFP8Linear + PLE CPU pin -> GPU")
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--save-fp32", action="store_true")
    ap.add_argument("--legacy-prompt", action="store_true", help="Force legacy 'User: ...\\nAssistant: ' framing instead of HF ChatML template")
    ap.add_argument("--report-json", type=str, default=None)
    ap.add_argument("--prompt", type=str, default=None)
    ap.add_argument("--reference-text", type=str, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--out-html", type=str, default=None)
    args = ap.parse_args()

    if args.smoke:
        run_smoke()
        return
    if args.task == "download":
        task_download(args)
    elif args.task == "domain_plugin":
        task_domain_or_sleep_plugin(args, mode="domain")
    elif args.task == "sleep_plugin":
        task_domain_or_sleep_plugin(args, mode="sleep")
    elif args.task == "episodic_graft":
        task_episodic_graft(args)
    elif args.task == "eval_demo":
        task_eval_demo(args)


if __name__ == "__main__":
    main()
