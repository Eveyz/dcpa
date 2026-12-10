#!/usr/bin/env python3
"""3-Domain Zero-Drift Composable Skill Packs vs Standard LoRA Benchmark (`train/train_skill_packs_bench.py`).

Trains, audits, and benchmarks three independent zero-drift sparse expert Skill Packs
(`medical_expert`, `finance_expert`, `legal_expert`) simultaneously hot-mounted on a single
frozen `Qwen/Qwen3.5-4B` (or any HF hybrid/causal LM), head-to-head against:
  - Single-domain Standard LoRAs (`lora_medical`, `lora_finance`, `lora_legal`)
  - Continual Sequential LoRA (`Med -> Fin -> Leg`, testing catastrophic forgetting)
  - 3-Way Merged LoRA (`1/3 * (Med + Fin + Leg)`, testing merge interference & anchor drift)

Also supports training a Zero-Drift Skill Pack directly from raw `.txt/.md` documents (`--text-dir`)
in addition to structured JSONL QA pairs!

Tasks:
  - `--smoke`: 5-second CPU end-to-end verification (DCPA packs + LoRA + 3-pack matrix + Markdown report)
  - `--task train_pack --domain medical|finance|legal` (or `--text-dir /path/to/docs`)
  - `--task train_lora_single --domain medical|finance|legal`
  - `--task train_lora_sequential` (Continual LoRA: Medical -> Finance -> Legal)
  - `--task eval_composability_matrix` (Full 8x6 Benchmark Table + 3x4 Cross-Pack Activation Matrix)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "dcpa-train-py")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dcpa.qwen4_graft import (
    DCPA_Qwen4_GraftWrapper,
    Qwen4PluginPack,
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
# 1. Plain-Text Document Loader (enables training Skill Packs from raw .md/.txt!)
# ---------------------------------------------------------------------------


def load_plain_text_chunks(
    text_dir: str | Path,
    tokenizer: Any,
    *,
    batch_size: int = 2,
    max_seq_len: int = 512,
    stride: int = 448,
    max_batches: Optional[int] = None,
) -> list[dict[str, torch.Tensor]]:
    """Chunk raw `.txt` / `.md` documents into causal next-token batches (no QA formatting required!)."""
    root = Path(text_dir)
    files = sorted([p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in (".txt", ".md")])
    if not files:
        raise FileNotFoundError(f"No .txt or .md files found under {root}")

    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0) or 0

    chunks: list[list[int]] = []
    for fp in files:
        txt = fp.read_text(encoding="utf-8", errors="ignore").strip()
        if not txt:
            continue
        try:
            ids = tokenizer(txt, add_special_tokens=False)["input_ids"]
        except TypeError:
            ids = tokenizer(txt)["input_ids"]
        if len(ids) < 16:
            continue
        step = max(32, min(int(stride), int(max_seq_len)))
        for off in range(0, len(ids), step):
            seg = ids[off : off + int(max_seq_len)]
            if len(seg) >= 16:
                chunks.append(list(seg))
            if off + int(max_seq_len) >= len(ids):
                break

    batches: list[dict[str, torch.Tensor]] = []
    bs = max(1, int(batch_size))
    for i in range(0, len(chunks), bs):
        if max_batches is not None and len(batches) >= int(max_batches):
            break
        sub = chunks[i : i + bs]
        ml = max(len(x) for x in sub)
        ids_t = torch.full((len(sub), ml), int(pad_id), dtype=torch.long)
        am_t = torch.zeros((len(sub), ml), dtype=torch.long)
        lm_t = torch.zeros((len(sub), ml), dtype=torch.float32)
        for bi, seg in enumerate(sub):
            L = len(seg)
            ids_t[bi, :L] = torch.tensor(seg, dtype=torch.long)
            am_t[bi, :L] = 1
            lm_t[bi, :L] = 1.0
        batches.append({"input_ids": ids_t, "attention_mask": am_t, "loss_mask": lm_t})
    return batches


# ---------------------------------------------------------------------------
# 2. Pure-PyTorch Textbook Standard LoRA Baseline (Zero `peft` version bugs!)
# ---------------------------------------------------------------------------


def _find_mlp_target_linears(layer_mod: nn.Module) -> list[tuple[str, nn.Module]]:
    """Find standard MLP projection `nn.Linear` submodules inside a decoder layer (fallback to any Linear)."""
    mlp = getattr(layer_mod, "mlp", None)
    root = mlp if isinstance(mlp, nn.Module) else layer_mod
    preferred = ("gate_proj", "up_proj", "down_proj", "w1", "w2", "w3", "fc1", "fc2")
    found: list[tuple[str, nn.Module]] = []
    for name in preferred:
        sub = getattr(root, name, None)
        if isinstance(sub, nn.Linear):
            found.append((name, sub))
    if found:
        return found
    for name, sub in root.named_modules():
        if isinstance(sub, nn.Linear) and name:
            found.append((name.replace(".", "_"), sub))
    return found


@dataclass
class StandardLoRAPack:
    """Portable pure-PyTorch LoRA adapter pack hooked onto the exact same layers as DCPA Skill Packs."""

    pack_id: str
    layer_indices: tuple[int, ...]
    rank: int
    alpha: float
    # keys: f"L{abs_idx}.{proj_name}" -> (A [rank, in_dim], B [out_dim, rank]) on CPU
    weights: dict[str, tuple[torch.Tensor, torch.Tensor]]

    def total_params(self) -> int:
        return sum(int(a.numel() + b.numel()) for a, b in self.weights.values())

    def save_safetensors(self, out_path: str | Path, *, metadata: Optional[dict[str, str]] = None) -> Path:
        from safetensors.torch import save_file

        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tensors: dict[str, torch.Tensor] = {}
        for k, (a, b) in self.weights.items():
            tensors[f"{k}.A"] = a.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            tensors[f"{k}.B"] = b.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        meta = {
            "format": "dcpa_lora_baseline_v1",
            "pack_id": self.pack_id,
            "layer_indices": ",".join(str(i) for i in self.layer_indices),
            "rank": str(self.rank),
            "alpha": f"{self.alpha:.4f}",
        }
        if metadata:
            meta.update({str(k): str(v) for k, v in metadata.items()})
        tmp = p.with_name(f".{p.name}.tmp.{os.getpid()}")
        save_file(tensors, str(tmp), metadata=meta)
        os.replace(tmp, p)
        return p

    @classmethod
    def load_safetensors(cls, path: str | Path) -> "StandardLoRAPack":
        from safetensors import safe_open

        p = Path(path)
        with safe_open(str(p), framework="pt", device="cpu") as f:
            meta = dict(f.metadata() or {})
            raw = {k: f.get_tensor(k) for k in f.keys()}
        pack_id = meta.get("pack_id", p.stem)
        layer_indices = tuple(int(x) for x in meta.get("layer_indices", "").split(",") if x.strip())
        rank = int(meta.get("rank", "32"))
        alpha = float(meta.get("alpha", "64.0"))
        bases = sorted({k[:-2] for k in raw.keys() if k.endswith(".A")})
        weights = {bk: (raw[f"{bk}.A"].float().cpu(), raw[f"{bk}.B"].float().cpu()) for bk in bases}
        return cls(pack_id=pack_id, layer_indices=layer_indices, rank=rank, alpha=alpha, weights=weights)


class MultiLoRAMountContext:
    """Non-invasive forward-hook manager supporting 1 LoRA OR exact equal-weight Task-Arithmetic N-LoRA merge."""

    def __init__(
        self,
        wrapper: DCPA_Qwen4_GraftWrapper,
        packs: Sequence[StandardLoRAPack],
        *,
        merge_scale: Optional[float] = None,
    ) -> None:
        self.wrapper = wrapper
        self.packs = list(packs)
        self.merge_scale = float(merge_scale) if merge_scale is not None else (1.0 / max(len(self.packs), 1))
        self._hooks: list[Any] = []
        self._dev_cache: dict[tuple[str, str], list[tuple[torch.Tensor, torch.Tensor, float]]] = {}

    def __enter__(self) -> "MultiLoRAMountContext":
        # Map every hooked layer's target Linear modules
        layer_set = sorted({li for pk in self.packs for li in pk.layer_indices})
        for abs_idx in layer_set:
            layer_mod = self.wrapper.decoder_layers[abs_idx]
            for proj_name, lin in _find_mlp_target_linears(layer_mod):
                key = f"L{abs_idx}.{proj_name}"
                entries = []
                for pk in self.packs:
                    if key in pk.weights:
                        a_cpu, b_cpu = pk.weights[key]
                        scale = (float(pk.alpha) / float(max(pk.rank, 1))) * self.merge_scale
                        entries.append((a_cpu, b_cpu, scale))
                if not entries:
                    continue

                def _make_hook(k_name: str, items: list[tuple[torch.Tensor, torch.Tensor, float]]):
                    def _hk(mod: nn.Module, inp: tuple[Any, ...], out: Any) -> Any:
                        if not inp or not isinstance(inp[0], torch.Tensor) or not isinstance(out, torch.Tensor):
                            return out
                        x = inp[0]
                        dev_key = (k_name, f"{x.device}:{x.dtype}")
                        cached = self._dev_cache.get(dev_key)
                        if cached is None:
                            cached = [
                                (a.to(device=x.device, dtype=x.dtype), b.to(device=x.device, dtype=x.dtype), sc)
                                for a, b, sc in items
                            ]
                            self._dev_cache[dev_key] = cached
                        delta = None
                        for a_d, b_d, sc in cached:
                            d_i = F.linear(F.linear(x, a_d), b_d) * sc
                            delta = d_i if delta is None else (delta + d_i)
                        return out + delta if delta is not None else out

                    return _hk

                self._hooks.append(lin.register_forward_hook(_make_hook(key, entries)))
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._dev_cache.clear()


def train_standard_lora_baseline(
    wrapper: DCPA_Qwen4_GraftWrapper,
    *,
    pack_id: str,
    train_batches: Sequence[dict[str, torch.Tensor]],
    val_batches: Optional[Sequence[dict[str, torch.Tensor]]] = None,
    init_pack: Optional[StandardLoRAPack] = None,
    rank: int = 32,
    alpha: float = 64.0,
    steps: int = 400,
    lr: float = 2e-4,
    weight_decay: float = 0.01,
    use_bf16: bool = True,
    log_every: int = 40,
) -> tuple[StandardLoRAPack, dict[str, Any]]:
    """Train a fair textbook MLP LoRA baseline on the exact same `plugin_layer_indices` & gradient checkpointing."""
    if not train_batches:
        raise ValueError("train_batches cannot be empty.")

    # Freeze base model & temporarily disable any mounted DCPA plugins
    saved_dcpa = dict(wrapper._mounted_packs)
    for pid in list(saved_dcpa.keys()):
        wrapper.unmount_plugin(pid)
    for p in wrapper.base_model.parameters():
        p.requires_grad_(False)

    # Enable gradient checkpointing on large HF models (same L4 24GB protection as DCPA plugin trainer!)
    gc_target = getattr(getattr(wrapper.base_model, "model", None), "language_model", None) or wrapper.base_model
    prev_gc = bool(getattr(gc_target, "is_gradient_checkpointing", False))
    if hasattr(gc_target, "gradient_checkpointing_enable") and not prev_gc:
        try:
            gc_target.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            gc_target.gradient_checkpointing_enable()
    if hasattr(wrapper.base_model, "enable_input_require_grads"):
        try:
            wrapper.base_model.enable_input_require_grads()
        except Exception:
            pass

    layer_indices = tuple(wrapper.info.plugin_layer_indices)
    scale = float(alpha) / float(max(rank, 1))
    param_A: dict[str, nn.Parameter] = {}
    param_B: dict[str, nn.Parameter] = {}
    hooks: list[Any] = []

    for abs_idx in layer_indices:
        layer_mod = wrapper.decoder_layers[abs_idx]
        dev = wrapper._layer_device(abs_idx)
        for proj_name, lin in _find_mlp_target_linears(layer_mod):
            key = f"L{abs_idx}.{proj_name}"
            in_d = int(lin.in_features)
            out_d = int(lin.out_features)
            if init_pack is not None and key in init_pack.weights:
                a0, b0 = init_pack.weights[key]
                pa = nn.Parameter(a0.detach().to(device=dev, dtype=torch.float32).clone())
                pb = nn.Parameter(b0.detach().to(device=dev, dtype=torch.float32).clone())
            else:
                pa = nn.Parameter(torch.empty((rank, in_d), device=dev, dtype=torch.float32))
                nn.init.kaiming_uniform_(pa, a=math.sqrt(5))
                pb = nn.Parameter(torch.zeros((out_d, rank), device=dev, dtype=torch.float32))
            param_A[key] = pa
            param_B[key] = pb

            def _make_train_hook(a_p: nn.Parameter, b_p: nn.Parameter, sc: float):
                def _hk(mod: nn.Module, inp: tuple[Any, ...], out: Any) -> Any:
                    if not inp or not isinstance(inp[0], torch.Tensor) or not isinstance(out, torch.Tensor):
                        return out
                    x = inp[0]
                    d_out = F.linear(F.linear(x, a_p.to(dtype=x.dtype)), b_p.to(dtype=x.dtype)) * sc
                    return out + d_out

                return _hk

            hooks.append(lin.register_forward_hook(_make_train_hook(pa, pb, scale)))

    all_params = list(param_A.values()) + list(param_B.values())
    n_params = sum(int(p.numel()) for p in all_params)
    opt = torch.optim.AdamW(all_params, lr=float(lr), weight_decay=float(weight_decay))

    ref_dev = wrapper._layer_device(0)
    val_before = evaluate_batches_nll(wrapper, val_batches, use_bf16=use_bf16) if val_batches else None
    train_nll_start = None
    train_nll_end = None

    warmup = max(1, min(20, int(steps) // 10))
    t0 = time.time()
    try:
        for step in range(1, int(steps) + 1):
            # Identical warmup + cosine LR decay schedule as `train_qwen4_plugin`
            if step <= warmup:
                lr_mult = float(step) / float(warmup)
            else:
                prog = float(step - warmup) / float(max(1, int(steps) - warmup))
                lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in opt.param_groups:
                pg["lr"] = float(lr) * lr_mult

            batch = train_batches[(step - 1) % len(train_batches)]
            ids = batch["input_ids"].to(ref_dev)
            am = batch["attention_mask"].to(ref_dev)
            lm = batch["loss_mask"].to(ref_dev)

            opt.zero_grad(set_to_none=True)
            with amp_autocast(ref_dev, enabled=use_bf16):
                out = wrapper(ids, attention_mask=am, use_cache=False)
                logits = out.logits[:, :-1, :].float()
                targets = ids[:, 1:]
                tok_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none").reshape(targets.shape)
                w = lm[:, 1:].float()
                loss = (tok_loss * w).sum() / w.sum().clamp_min(1.0)
            loss_val = float(loss.item())
            if train_nll_start is None:
                train_nll_start = loss_val
            train_nll_end = loss_val
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            opt.step()
            del out, logits, tok_loss, loss

            if log_every > 0 and (step == 1 or step % log_every == 0 or step == int(steps)):
                print(
                    f"  [LoRA:{pack_id}] step {step}/{steps} | nll={loss_val:.4f} | lr={float(lr)*lr_mult:.2e}",
                    flush=True,
                )

        val_after = evaluate_batches_nll(wrapper, val_batches, use_bf16=use_bf16) if val_batches else None
    finally:
        for h in hooks:
            h.remove()
        if hasattr(gc_target, "gradient_checkpointing_disable") and not prev_gc:
            try:
                gc_target.gradient_checkpointing_disable()
            except Exception:
                pass
        for pk in saved_dcpa.values():
            wrapper.mount_plugin(pk)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    pack = StandardLoRAPack(
        pack_id=pack_id,
        layer_indices=layer_indices,
        rank=int(rank),
        alpha=float(alpha),
        weights={k: (param_A[k].detach().cpu().clone(), param_B[k].detach().cpu().clone()) for k in param_A},
    )
    report = {
        "pack_id": pack_id,
        "adapter_type": "standard_mlp_lora",
        "rank": int(rank),
        "alpha": float(alpha),
        "lora_params": n_params,
        "steps": int(steps),
        "lr": float(lr),
        "elapsed_sec": round(time.time() - t0, 1),
        "train_nll_before": train_nll_start,
        "train_nll_after": train_nll_end,
        "val_nll_before": val_before,
        "val_nll_after": val_after,
        "val_nll_gain": (float(val_before - val_after) if (val_before is not None and val_after is not None) else None),
    }
    return pack, report


# ---------------------------------------------------------------------------
# 3. Exact Logit Drift & Cross-Pack Activation Auditors
# ---------------------------------------------------------------------------


@torch.no_grad()
def capture_anchor_reference_logits(
    wrapper: DCPA_Qwen4_GraftWrapper,
    anchor_batches: Sequence[dict[str, torch.Tensor]],
    *,
    max_batches: int = 8,
    use_bf16: bool = True,
) -> list[torch.Tensor]:
    """Capture frozen bare-base logits on general anchor batches for exact bit-level drift measurement."""
    ref_dev = wrapper._layer_device(0)
    refs: list[torch.Tensor] = []
    for batch in list(anchor_batches)[:max_batches]:
        ids = batch["input_ids"].to(ref_dev)
        am = batch["attention_mask"].to(ref_dev)
        with amp_autocast(ref_dev, enabled=use_bf16):
            logits = wrapper(ids, attention_mask=am, use_cache=False).logits.detach().float().cpu()
        refs.append(logits)
    return refs


@torch.no_grad()
def measure_anchor_drift_and_activations(
    wrapper: DCPA_Qwen4_GraftWrapper,
    batches: Sequence[dict[str, torch.Tensor]],
    *,
    ref_logits: Optional[Sequence[torch.Tensor]] = None,
    max_batches: int = 8,
    use_bf16: bool = True,
) -> dict[str, Any]:
    """Measure NLL, max absolute logit drift vs bare base (if `ref_logits` given), and per-pack activation rates."""
    ref_dev = wrapper._layer_device(0)
    tot_loss = 0.0
    tot_tok = 0.0
    max_drift = 0.0
    plug_sums: dict[str, float] = {pid: 0.0 for pid in wrapper.list_mounted_plugins()}
    n_seen = 0

    for idx, batch in enumerate(list(batches)[:max_batches]):
        ids = batch["input_ids"].to(ref_dev)
        am = batch["attention_mask"].to(ref_dev)
        lm = batch["loss_mask"].to(ref_dev)
        with amp_autocast(ref_dev, enabled=use_bf16):
            out = wrapper(ids, attention_mask=am, use_cache=False, record_telemetry=True)
            logits = out.logits.float()
        if ref_logits is not None and idx < len(ref_logits):
            diff = float((logits.cpu() - ref_logits[idx]).abs().max().item())
            if diff > max_drift:
                max_drift = diff
        sl = logits[:, :-1, :]
        tg = ids[:, 1:]
        w = lm[:, 1:].float()
        tl = F.cross_entropy(sl.reshape(-1, sl.shape[-1]), tg.reshape(-1), reduction="none").reshape(tg.shape)
        tot_loss += float((tl * w).sum().item())
        tot_tok += float(w.sum().item())
        act_map = getattr(wrapper, "last_plugin_mean_activation", None) or wrapper.last_plugin_attribution
        for pid, val in act_map.items():
            plug_sums[pid] = plug_sums.get(pid, 0.0) + float(val)
        n_seen += 1

    return {
        "nll": tot_loss / max(tot_tok, 1.0),
        "max_logit_drift": (max_drift if ref_logits is not None else None),
        "plugin_mean_activation": {pid: round(v / max(n_seen, 1), 5) for pid, v in plug_sums.items()},
    }


def evaluate_full_composability_matrix(
    wrapper: DCPA_Qwen4_GraftWrapper,
    tokenizer: Any,
    *,
    data_dir: Path,
    plugins_dir: Path,
    lora_dir: Path,
    max_val_batches: int = 32,
    max_qa_eval: int = 60,
    anchor_batches_limit: int = 12,
    batch_size: int = 2,
    max_seq_len: int = 512,
    use_bf16: bool = True,
    force_legacy_prompt: bool = False,
) -> tuple[dict[str, Any], str]:
    """Run the complete 3-Domain Composability & Zero-Forgetting Benchmark Matrix against LoRA baselines."""
    domains = ("medical", "finance", "legal")
    val_sets: dict[str, list[dict[str, torch.Tensor]]] = {}
    qa_sets: dict[str, list[dict[str, Any]]] = {}

    for dom in domains:
        vp = data_dir / f"{dom}_val.jsonl"
        if vp.is_file():
            val_sets[dom] = tokenize_qa_batches(
                load_jsonl(vp),
                tokenizer,
                batch_size=batch_size,
                max_seq_len=max_seq_len,
                max_batches=max_val_batches,
                force_legacy_prompt=force_legacy_prompt,
            )
        qp = data_dir / f"{dom}_eval_qa.jsonl"
        if qp.is_file():
            qa_sets[dom] = load_jsonl(qp)

    anc_rows = load_jsonl(data_dir / "anchors_general.jsonl")
    anchor_batches = tokenize_qa_batches(
        anc_rows,
        tokenizer,
        batch_size=batch_size,
        max_seq_len=min(512, max_seq_len),
        max_batches=anchor_batches_limit,
        force_legacy_prompt=force_legacy_prompt,
    )
    bp_path = data_dir / "borderline_med_python.jsonl"
    borderline_batches = (
        tokenize_qa_batches(load_jsonl(bp_path), tokenizer, batch_size=1, max_seq_len=512, force_legacy_prompt=force_legacy_prompt)
        if bp_path.is_file()
        else []
    )

    # Clear all adapters -> capture bare-base anchor reference logits for exact drift audit!
    for pid in list(wrapper.list_mounted_plugins()):
        wrapper.unmount_plugin(pid)
    ref_anchor_logits = capture_anchor_reference_logits(
        wrapper, anchor_batches, max_batches=min(8, len(anchor_batches)), use_bf16=use_bf16
    )

    # Load available DCPA Skill Packs
    dcpa_packs: dict[str, Qwen4PluginPack] = {}
    for dom in domains:
        pp = plugins_dir / f"{dom}_expert.dcpa_expert.safetensors"
        if pp.is_file():
            pk, _ = load_qwen4_plugin_safetensors(pp, expected_info=wrapper.info)
            dcpa_packs[dom] = pk

    # Load available Standard LoRA packs
    lora_packs: dict[str, StandardLoRAPack] = {}
    for dom in domains:
        lp = lora_dir / f"lora_{dom}.safetensors"
        if lp.is_file():
            lora_packs[dom] = StandardLoRAPack.load_safetensors(lp)
    lora_seq_path = lora_dir / "lora_sequential_med_fin_leg.safetensors"
    lora_seq = StandardLoRAPack.load_safetensors(lora_seq_path) if lora_seq_path.is_file() else None

    def _eval_current_model(label: str) -> dict[str, Any]:
        print(f"\n[Matrix Eval] Evaluating configuration: {label} ...", flush=True)
        res: dict[str, Any] = {"config": label, "domains": {}, "general_anchors": {}, "borderline_python": {}}
        for dom in domains:
            d_info: dict[str, Any] = {}
            if dom in val_sets and val_sets[dom]:
                m = measure_anchor_drift_and_activations(
                    wrapper, val_sets[dom], max_batches=len(val_sets[dom]), use_bf16=use_bf16
                )
                d_info["val_nll"] = round(float(m["nll"]), 4)
                d_info["plugin_activations"] = m["plugin_mean_activation"]
            if dom in qa_sets and qa_sets[dom]:
                qa = evaluate_mcqa_accuracy(
                    wrapper,
                    tokenizer,
                    qa_sets[dom],
                    max_items=max_qa_eval,
                    use_bf16=use_bf16,
                    force_legacy_prompt=force_legacy_prompt,
                )
                d_info["mcqa_acc"] = round(float(qa["accuracy"]), 4)
                d_info["mcqa_correct"] = int(qa["correct"])
                d_info["mcqa_total"] = int(qa["total"])
            res["domains"][dom] = d_info

        anc_m = measure_anchor_drift_and_activations(
            wrapper,
            anchor_batches,
            ref_logits=ref_anchor_logits,
            max_batches=min(8, len(anchor_batches)),
            use_bf16=use_bf16,
        )
        res["general_anchors"] = {
            "nll": round(float(anc_m["nll"]), 4),
            "max_logit_drift": float(anc_m["max_logit_drift"] or 0.0),
            "plugin_activations": anc_m["plugin_mean_activation"],
        }
        if borderline_batches:
            bp_nll = evaluate_batches_nll(wrapper, borderline_batches, use_bf16=use_bf16)
            res["borderline_python"] = {"nll": round(float(bp_nll), 6)}
        return res

    rows: list[dict[str, Any]] = []

    # 1. Bare frozen base
    rows.append(_eval_current_model("Bare Base (0 adapters)"))

    # 2. Individual DCPA Zero-Drift Skill Packs
    for dom in domains:
        if dom in dcpa_packs:
            wrapper.mount_plugin(dcpa_packs[dom])
            try:
                rows.append(_eval_current_model(f"DCPA +{dom}_expert (single)"))
            finally:
                wrapper.unmount_plugin(dcpa_packs[dom].pack_id)

    # 3. ALL DCPA Skill Packs SIMULTANEOUSLY hot-mounted (The Composable Headline Row!)
    if len(dcpa_packs) >= 2:
        for pk in dcpa_packs.values():
            wrapper.mount_plugin(pk)
        try:
            tag = "+".join(dom[:3].title() for dom in domains if dom in dcpa_packs)
            rows.append(_eval_current_model(f"DCPA {len(dcpa_packs)}-in-1 Composed ({tag})"))
        finally:
            for pk in dcpa_packs.values():
                wrapper.unmount_plugin(pk.pack_id)

    # 4. Individual Standard LoRA Baselines
    for dom in domains:
        if dom in lora_packs:
            with MultiLoRAMountContext(wrapper, [lora_packs[dom]], merge_scale=1.0):
                rows.append(_eval_current_model(f"Std LoRA +{dom} (single)"))

    # 5. Sequential Continual LoRA (Med -> Fin -> Leg)
    if lora_seq is not None:
        with MultiLoRAMountContext(wrapper, [lora_seq], merge_scale=1.0):
            rows.append(_eval_current_model("Std LoRA Sequential (Med->Fin->Leg)"))

    # 6. 3-Way Merged LoRA (Equal-Weight Linear Task Arithmetic)
    if len(lora_packs) >= 2:
        packs_list = [lora_packs[d] for d in domains if d in lora_packs]
        with MultiLoRAMountContext(wrapper, packs_list, merge_scale=1.0 / float(len(packs_list))):
            rows.append(_eval_current_model(f"Std LoRA {len(packs_list)}-Way Merged (1/{len(packs_list)} avg)"))

    # Build publication-ready Markdown report
    bare = rows[0]
    bare_bp = bare.get("borderline_python", {}).get("nll")
    bare_anc_nll = bare.get("general_anchors", {}).get("nll")

    def _fmt_dom(r: dict[str, Any], dom: str) -> str:
        d = r["domains"].get(dom, {})
        if not d:
            return "—"
        parts = []
        if "mcqa_acc" in d:
            b_acc = bare["domains"].get(dom, {}).get("mcqa_acc", d["mcqa_acc"])
            delta_pp = (d["mcqa_acc"] - b_acc) * 100.0
            sign = f" ({delta_pp:+.1f}pp)" if r is not bare else ""
            parts.append(f"**{d['mcqa_acc']*100:.1f}%**{sign}")
        if "val_nll" in d:
            parts.append(f"nll={d['val_nll']:.3f}")
        return " · ".join(parts)

    md_lines = [
        "# Zero-Drift Composable Skill Packs vs Standard LoRA — Benchmark Report",
        "",
        f"- **Base Model**: `{wrapper.info.model_id}` (`{wrapper.info.n_total_layers}L`, `D={wrapper.info.hidden_size}`, `fp={wrapper.info.arch_fingerprint()}`)",
        f"- **Mounted DCPA Packs**: `{list(dcpa_packs.keys())}` | **LoRA Baselines**: `{list(lora_packs.keys())}` (sequential={lora_seq is not None})",
        "",
        "## 1. Main Composability & Zero-Forgetting Matrix",
        "",
        "| Configuration | Medical (MCQA · NLL) | Finance (Eval · NLL) | Legal CaseHOLD 5-way (MCQA · NLL) | General Anchor Drift (MaxLogit · ΔNLL) | Borderline Python ΔNLL |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        drift = r["general_anchors"].get("max_logit_drift", 0.0)
        anc_nll = r["general_anchors"].get("nll")
        anc_d_s = (
            f"{anc_nll - bare_anc_nll:+.4f}"
            if (anc_nll is not None and bare_anc_nll is not None)
            else "n/a"
        )
        drift_s = f"**`{drift:.1e}`** (`{anc_d_s}`) ✅" if drift == 0.0 else f"`{drift:.4f}` (`{anc_d_s}`)"
        bp_v = r.get("borderline_python", {}).get("nll")
        if bp_v is not None and bare_bp is not None:
            bp_d = bp_v - bare_bp
            bp_s = "`0.000000` ✅" if abs(bp_d) < 1e-9 else f"`{bp_d:+.6f}`"
        else:
            bp_s = "—"
        md_lines.append(
            f"| {r['config']} | {_fmt_dom(r, 'medical')} | {_fmt_dom(r, 'finance')} | {_fmt_dom(r, 'legal')} | {drift_s} | {bp_s} |"
        )

    # Cross-Pack Activation Isolation Matrix (from the N-in-1 Composed DCPA row!)
    comp_row = next((r for r in rows if "Composed" in r["config"]), None)
    if comp_row is not None:
        pack_ids = [f"{d}_expert" for d in domains if d in dcpa_packs]
        md_lines.extend(
            [
                "",
                "## 2. Cross-Pack Token Activation Isolation Matrix (All Packs Mounted Simultaneously)",
                "",
                "Shows mean sparse gate activation of each pack when all packs are hot-mounted at once (diagonal should fire; off-diagonal & General Anchors should stay near `0.0000`):",
                "",
                "| Evaluation Domain | " + " | ".join(f"`{pid}`" for pid in pack_ids) + " |",
                "|---|" + "|".join("---" for _ in pack_ids) + "|",
            ]
        )
        for dom in domains:
            acts = comp_row["domains"].get(dom, {}).get("plugin_activations", {})
            if acts:
                vals = [f"`{acts.get(pid, 0.0):.4f}`" for pid in pack_ids]
                md_lines.append(f"| **{dom.title()}** | " + " | ".join(vals) + " |")
        g_acts = comp_row["general_anchors"].get("plugin_activations", {})
        if g_acts:
            vals = [f"`{g_acts.get(pid, 0.0):.4f}`" for pid in pack_ids]
            md_lines.append("| **General Anchors (Python/Math/Chat)** | " + " | ".join(vals) + " |")

    report_md = "\n".join(md_lines) + "\n"
    payload = {
        "base_model_id": wrapper.info.model_id,
        "base_arch_fingerprint": wrapper.info.arch_fingerprint(),
        "dcpa_packs_evaluated": list(dcpa_packs.keys()),
        "lora_packs_evaluated": list(lora_packs.keys()),
        "lora_sequential_evaluated": lora_seq is not None,
        "rows": rows,
    }
    return payload, report_md


# ---------------------------------------------------------------------------
# 4. Task Dispatch & 5-Second Offline Smoke Test
# ---------------------------------------------------------------------------


def _run_smoke_test() -> None:
    """5-second CPU end-to-end verification of Skill Packs + LoRA baselines + 3-Pack Matrix."""
    from train.train_qwen4_t0 import _ByteStubTokenizer, _MockQwen4Model
    import subprocess

    print("[Smoke] Running 3-Domain Zero-Drift Skill Packs vs LoRA smoke test...", flush=True)
    torch.manual_seed(42)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        data_d = td_p / "data"
        plug_d = td_p / "plugins"
        lora_d = td_p / "loras"
        subprocess.run(
            [
                sys.executable,
                str(_REPO_ROOT / "data" / "build_skill_packs_data.py"),
                "--offline",
                "--ensure-medical-and-anchors",
                "--out-dir",
                str(data_d),
            ],
            check=True,
        )

        base = _MockQwen4Model(vocab_size=256, hidden_size=64, n_layers=8).eval()
        tok = _ByteStubTokenizer()
        wrapper = DCPA_Qwen4_GraftWrapper(base, model_id="mock/qwen35-bench", plugin_layers="back_half", enable_episodic=False)
        anc_b = tokenize_qa_batches(load_jsonl(data_d / "anchors_general.jsonl"), tok, batch_size=2, max_seq_len=128)

        for dom in ("medical", "finance", "legal"):
            tr_b = tokenize_qa_batches(load_jsonl(data_d / f"{dom}_train.jsonl"), tok, batch_size=2, max_seq_len=128)
            va_b = tokenize_qa_batches(load_jsonl(data_d / f"{dom}_val.jsonl"), tok, batch_size=2, max_seq_len=128)
            pk, rep = train_qwen4_plugin(
                wrapper,
                pack_id=f"{dom}_expert",
                train_batches=tr_b,
                anchor_batches=anc_b,
                val_batches=va_b,
                steps=16,
                polish_steps=6,
                experts_per_layer=2,
                hidden_dim=24,
                lr=5e-3,
                use_bf16=False,
                log_every=0,
            )
            assert rep.passed_zero_drift, f"{dom}_expert failed zero-drift: {rep.to_dict()}"
            save_qwen4_plugin_safetensors(pk, plug_d / f"{dom}_expert.dcpa_expert.safetensors", backbone_info=wrapper.info)
            wrapper.unmount_plugin(pk.pack_id)

            lpk, _ = train_standard_lora_baseline(
                wrapper,
                pack_id=f"lora_{dom}",
                train_batches=tr_b,
                val_batches=va_b,
                rank=8,
                alpha=16.0,
                steps=10,
                lr=5e-3,
                use_bf16=False,
                log_every=0,
            )
            lpk.save_safetensors(lora_d / f"lora_{dom}.safetensors")

        # Sequential LoRA smoke
        l_seq = StandardLoRAPack.load_safetensors(lora_d / "lora_medical.safetensors")
        for dom in ("finance", "legal"):
            tr_b = tokenize_qa_batches(load_jsonl(data_d / f"{dom}_train.jsonl"), tok, batch_size=2, max_seq_len=128)
            l_seq, _ = train_standard_lora_baseline(
                wrapper,
                pack_id="lora_sequential_med_fin_leg",
                train_batches=tr_b,
                init_pack=l_seq,
                rank=8,
                alpha=16.0,
                steps=8,
                lr=5e-3,
                use_bf16=False,
                log_every=0,
            )
        l_seq.save_safetensors(lora_d / "lora_sequential_med_fin_leg.safetensors")

        payload, md = evaluate_full_composability_matrix(
            wrapper,
            tok,
            data_dir=data_d,
            plugins_dir=plug_d,
            lora_dir=lora_d,
            max_val_batches=4,
            max_qa_eval=4,
            anchor_batches_limit=4,
            batch_size=2,
            max_seq_len=128,
            use_bf16=False,
        )
        comp = next(r for r in payload["rows"] if "Composed" in r["config"])
        assert comp["general_anchors"]["max_logit_drift"] == 0.0, f"3-in-1 composed drift != 0: {comp}"
        print(md, flush=True)
        print("[Smoke] PASSED! 3-Pack Composed max_logit_drift == 0.000000 exact.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="3-Domain Zero-Drift Skill Packs vs Standard LoRA Benchmark")
    ap.add_argument("--smoke", action="store_true", help="Run 5-second CPU end-to-end smoke test")
    ap.add_argument(
        "--task",
        type=str,
        default="",
        choices=["", "train_pack", "train_lora_single", "train_lora_sequential", "eval_composability_matrix"],
    )
    ap.add_argument("--domain", type=str, default="finance", help="Domain name: medical | finance | legal | custom")
    ap.add_argument("--pack-id", type=str, default="", help="Override pack_id (default: <domain>_expert)")
    ap.add_argument("--text-dir", type=str, default="", help="Optional folder of raw .txt/.md docs instead of JSONL QA")
    ap.add_argument("--model-path", type=str, default="Qwen/Qwen3.5-4B")
    ap.add_argument("--model-id", type=str, default="")
    ap.add_argument("--data-dir", type=str, default="data")
    ap.add_argument("--plugins-dir", type=str, default="plugins")
    ap.add_argument("--lora-dir", type=str, default="loras")
    ap.add_argument("--runs-dir", type=str, default="runs")
    ap.add_argument("--reports-dir", type=str, default="reports")
    ap.add_argument("--plugin-layers", type=str, default="back_half")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--polish-steps", type=int, default=80)
    ap.add_argument("--experts-per-layer", type=int, default=2)
    ap.add_argument("--hidden-dim", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--safety-margin", type=float, default=0.025)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--lora-lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--max-train-batches", type=int, default=600)
    ap.add_argument("--max-val-batches", type=int, default=32)
    ap.add_argument("--anchor-batches", type=int, default=24)
    ap.add_argument("--max-qa-eval", type=int, default=60)
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--max-wall-hours", type=float, default=0.0)
    ap.add_argument("--device-map", type=str, default="auto")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--dequantize-fp8", action="store_true")
    ap.add_argument("--no-fp8-autograd-bridge", action="store_true")
    ap.add_argument("--offload-ple-cpu", type=str, default="auto")
    ap.add_argument("--recompress-fp8-sm80", type=str, default="auto")
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--legacy-prompt", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        _run_smoke_test()
        return

    if not args.task:
        ap.error("Specify --smoke or --task <train_pack|train_lora_single|train_lora_sequential|eval_composability_matrix>")

    data_dir = Path(args.data_dir)
    plugins_dir = Path(args.plugins_dir)
    lora_dir = Path(args.lora_dir)
    runs_dir = Path(args.runs_dir)
    reports_dir = Path(args.reports_dir)
    for d in (plugins_dir, lora_dir, runs_dir, reports_dir):
        d.mkdir(parents=True, exist_ok=True)

    model, tok = _load_model_from_args(args)
    wrapper = DCPA_Qwen4_GraftWrapper(
        model,
        model_id=args.model_id or str(args.model_path),
        plugin_layers=args.plugin_layers,
        enable_episodic=False,
    )
    eff_bf16 = not bool(args.no_bf16)
    force_legacy = bool(args.legacy_prompt)
    _, prompt_fmt = format_qwen4_chat_prompt(tok, "probe", enable_thinking=False, force_legacy=force_legacy)
    print(f"[Bench] Loaded {wrapper.info.model_id} | layers={wrapper.info.n_total_layers} D={wrapper.info.hidden_size} | prompt_fmt={prompt_fmt}", flush=True)

    if args.task == "train_pack":
        dom = args.domain.strip().lower()
        pack_id = args.pack_id.strip() or f"{dom}_expert"
        anc_batches = tokenize_qa_batches(
            load_jsonl(data_dir / "anchors_general.jsonl"),
            tok,
            batch_size=args.batch_size,
            max_seq_len=min(512, args.max_seq_len),
            max_batches=args.anchor_batches,
            force_legacy_prompt=force_legacy,
        )
        if args.text_dir:
            tr_batches = load_plain_text_chunks(
                args.text_dir, tok, batch_size=args.batch_size, max_seq_len=args.max_seq_len, max_batches=args.max_train_batches
            )
            va_batches = None
            qa_rows: list[dict[str, Any]] = []
        else:
            tr_batches = tokenize_qa_batches(
                load_jsonl(data_dir / f"{dom}_train.jsonl"),
                tok,
                batch_size=args.batch_size,
                max_seq_len=args.max_seq_len,
                max_batches=args.max_train_batches,
                force_legacy_prompt=force_legacy,
            )
            vp = data_dir / f"{dom}_val.jsonl"
            va_batches = (
                tokenize_qa_batches(
                    load_jsonl(vp),
                    tok,
                    batch_size=args.batch_size,
                    max_seq_len=args.max_seq_len,
                    max_batches=args.max_val_batches,
                    force_legacy_prompt=force_legacy,
                )
                if vp.is_file()
                else None
            )
            qp = data_dir / f"{dom}_eval_qa.jsonl"
            qa_rows = load_jsonl(qp) if qp.is_file() else []

        qa_before = (
            evaluate_mcqa_accuracy(wrapper, tok, qa_rows, max_items=args.max_qa_eval, use_bf16=eff_bf16, force_legacy_prompt=force_legacy)
            if qa_rows
            else None
        )
        out_plug = plugins_dir / f"{pack_id}.dcpa_expert.safetensors"
        ckpt_p = runs_dir / f"{pack_id}_ckpt.pt"
        pack, rep = train_qwen4_plugin(
            wrapper,
            pack_id=pack_id,
            train_batches=tr_batches,
            anchor_batches=anc_batches,
            val_batches=va_batches,
            mode="domain",
            steps=int(args.steps),
            polish_steps=int(args.polish_steps),
            experts_per_layer=int(args.experts_per_layer),
            hidden_dim=int(args.hidden_dim),
            lr=float(args.lr),
            safety_margin=float(args.safety_margin),
            use_bf16=eff_bf16,
            log_every=max(1, int(args.steps) // 10),
            ckpt_path=ckpt_p,
            save_every=int(args.save_every),
            resume=not bool(args.no_resume),
            max_wall_hours=float(args.max_wall_hours),
            prompt_format=prompt_fmt,
        )
        qa_after = (
            evaluate_mcqa_accuracy(wrapper, tok, qa_rows, max_items=args.max_qa_eval, use_bf16=eff_bf16, force_legacy_prompt=force_legacy)
            if (qa_rows and rep.completed)
            else None
        )
        summary = {
            **rep.to_dict(),
            "domain": dom,
            "prompt_format": prompt_fmt,
            "mcqa_before": qa_before,
            "mcqa_after": qa_after,
            "saved": False,
        }
        if rep.completed and rep.passed_zero_drift:
            saved_p = save_qwen4_plugin_safetensors(
                pack,
                out_plug,
                backbone_info=wrapper.info,
                save_dtype=torch.bfloat16,
                metadata={
                    "domain": dom,
                    "prompt_format": prompt_fmt,
                    "val_nll_gain": f"{rep.val_nll_gain:.5f}" if rep.val_nll_gain is not None else "n/a",
                    "anchor_max_logit_drift": f"{rep.anchor_max_logit_drift:.3e}",
                },
            )
            summary["out_plugin"] = str(saved_p)
            summary["saved"] = True
        atomic_write_text(json.dumps(summary, indent=2, ensure_ascii=False), reports_dir / f"{pack_id}_report.json")
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
        if rep.completed and not rep.passed_zero_drift:
            sys.exit(2)

    elif args.task == "train_lora_single":
        dom = args.domain.strip().lower()
        tr_batches = tokenize_qa_batches(
            load_jsonl(data_dir / f"{dom}_train.jsonl"),
            tok,
            batch_size=args.batch_size,
            max_seq_len=args.max_seq_len,
            max_batches=args.max_train_batches,
            force_legacy_prompt=force_legacy,
        )
        vp = data_dir / f"{dom}_val.jsonl"
        va_batches = (
            tokenize_qa_batches(
                load_jsonl(vp),
                tok,
                batch_size=args.batch_size,
                max_seq_len=args.max_seq_len,
                max_batches=args.max_val_batches,
                force_legacy_prompt=force_legacy,
            )
            if vp.is_file()
            else None
        )
        lpk, lrep = train_standard_lora_baseline(
            wrapper,
            pack_id=f"lora_{dom}",
            train_batches=tr_batches,
            val_batches=va_batches,
            rank=int(args.lora_rank),
            alpha=float(args.lora_alpha),
            steps=int(args.steps),
            lr=float(args.lora_lr),
            use_bf16=eff_bf16,
            log_every=max(1, int(args.steps) // 10),
        )
        out_l = lpk.save_safetensors(lora_dir / f"lora_{dom}.safetensors", metadata={"domain": dom, "prompt_format": prompt_fmt})
        lrep["out_lora"] = str(out_l)
        atomic_write_text(json.dumps(lrep, indent=2, ensure_ascii=False), reports_dir / f"lora_{dom}_report.json")
        print(json.dumps(lrep, indent=2, ensure_ascii=False), flush=True)

    elif args.task == "train_lora_sequential":
        # Standard continual fine-tuning: start from lora_medical (if already trained, else train medical first) -> finance -> legal
        med_p = lora_dir / "lora_medical.safetensors"
        stage_reports: list[dict[str, Any]] = []
        if med_p.is_file():
            print(f"[LoRA Sequential] Initializing from existing {med_p} ...", flush=True)
            cur_pack = StandardLoRAPack.load_safetensors(med_p)
            stages = ("finance", "legal")
        else:
            cur_pack = None
            stages = ("medical", "finance", "legal")

        for dom in stages:
            tr_batches = tokenize_qa_batches(
                load_jsonl(data_dir / f"{dom}_train.jsonl"),
                tok,
                batch_size=args.batch_size,
                max_seq_len=args.max_seq_len,
                max_batches=args.max_train_batches,
                force_legacy_prompt=force_legacy,
            )
            vp = data_dir / f"{dom}_val.jsonl"
            va_batches = (
                tokenize_qa_batches(
                    load_jsonl(vp),
                    tok,
                    batch_size=args.batch_size,
                    max_seq_len=args.max_seq_len,
                    max_batches=args.max_val_batches,
                    force_legacy_prompt=force_legacy,
                )
                if vp.is_file()
                else None
            )
            cur_pack, s_rep = train_standard_lora_baseline(
                wrapper,
                pack_id=f"lora_seq_after_{dom}",
                train_batches=tr_batches,
                val_batches=va_batches,
                init_pack=cur_pack,
                rank=int(args.lora_rank),
                alpha=float(args.lora_alpha),
                steps=int(args.steps),
                lr=float(args.lora_lr),
                use_bf16=eff_bf16,
                log_every=max(1, int(args.steps) // 10),
            )
            stage_reports.append(s_rep)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        assert cur_pack is not None
        cur_pack.pack_id = "lora_sequential_med_fin_leg"
        out_seq = cur_pack.save_safetensors(
            lora_dir / "lora_sequential_med_fin_leg.safetensors",
            metadata={"order": "medical->finance->legal", "prompt_format": prompt_fmt},
        )
        rep_all = {"out_lora": str(out_seq), "stages": stage_reports}
        atomic_write_text(json.dumps(rep_all, indent=2, ensure_ascii=False), reports_dir / "lora_sequential_report.json")
        print(json.dumps(rep_all, indent=2, ensure_ascii=False), flush=True)

    elif args.task == "eval_composability_matrix":
        payload, report_md = evaluate_full_composability_matrix(
            wrapper,
            tok,
            data_dir=data_dir,
            plugins_dir=plugins_dir,
            lora_dir=lora_dir,
            max_val_batches=int(args.max_val_batches),
            max_qa_eval=int(args.max_qa_eval),
            anchor_batches_limit=int(args.anchor_batches),
            batch_size=int(args.batch_size),
            max_seq_len=int(args.max_seq_len),
            use_bf16=eff_bf16,
            force_legacy_prompt=force_legacy,
        )
        json_p = reports_dir / "composability_benchmark.json"
        md_p = reports_dir / "composability_benchmark_report.md"
        atomic_write_text(json.dumps(payload, indent=2, ensure_ascii=False), json_p)
        atomic_write_text(report_md, md_p)
        print("\n" + report_md, flush=True)
        print(f"✅ Saved benchmark JSON -> {json_p}\n✅ Saved Markdown report -> {md_p}", flush=True)


if __name__ == "__main__":
    main()
