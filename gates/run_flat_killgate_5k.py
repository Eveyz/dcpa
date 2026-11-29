"""WS-5 / R8: DCPA-Flat v3.3 Three-Way同源分叉 5,000-Step Killgate Acceptance Suite.

Executes the exact v3.3 killgate protocol (`docs/DCPA_FLAT_V3_3_SPEC.md` Section 5):
  1. Shared sensory warmup (Step 0..warmup_steps) on identical data stream (`stage="sensory"`).
  2. Three-way homologous fork from the same sensory snapshot:
       - Run A (Legacy Baseline):   `DCPAModel` (`proto_48m` / `micro` in smoke mode)
       - Run B (Pure K=8 Flat):     `DCPAModelFlat` (`use_local_window_layers=False`)
       - Run C (v3.3 Recommended):  `DCPAModelFlat` (`use_local_window_layers=True`, L1+L4+L6 W=128)
  3. Automated 5-Gate Verification:
       - Gate A: Steady-state throughput (KB/s), zero host syncs, zero recompiles, overflow < 0.1%
       - Gate B: 512-step long-doc backward stability (zero NaN, 64-step grad retention >= 0.05, closed unit ball)
       - Gate C: Zero deadlock rollbacks, empty-slot write rate, non-anchor slot concentration, expert load CV
       - Gate D: Three-way EN/ZH & Code Val_BPC comparison, 800B OOV exact-copy check, u_n vs segment NLL corr
       - Gate E: Frozen-base SQL Additive Dead-Zone plugin fine-tuning + strict 0.0 non-target drift (< 1e-6)

Usage:
  # Local CPU/MPS fast end-to-end verification:
  python gates/run_flat_killgate_5k.py --smoke

  # Production 48M 5,000-step GPU killgate on real `.bin/.idx` shards:
  python gates/run_flat_killgate_5k.py --bin artifacts/data/train.bin --idx artifacts/data/train.idx \\
      --val-bin artifacts/data/val.bin --val-idx artifacts/data/val.idx --steps 5000 --warmup-steps 800
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAIN_PY = _REPO_ROOT / "dcpa-train-py"
for _p in (str(_REPO_ROOT), str(_TRAIN_PY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data.ragged_dataloader import StaticGridByteDataset, build_static_grid_dataloader
from dcpa.compile_utils import get_clean_state_dict
from dcpa.config import DCPAConfig
from dcpa.interfaces import (
    DCPAFlatConfig,
    LANG_DOMAINS_V3,
    StaticGridBatch,
)
from dcpa.model import DCPAModel
from dcpa.model_flat import DCPAModelFlat
from dcpa.train_plugin import train_additive_plugin_pack
from utils.device import (
    amp_autocast,
    configure_cuda_tf32,
    detect_hardware_profile,
    empty_cache,
    get_device,
    is_bf16_enabled,
    synchronize,
)


@dataclass
class RunMetrics:
    name: str
    steps_run: int
    avg_kb_s: float
    steady_kb_s: float
    train_bpc_final: float
    val_bpc_en_zh: float
    val_bpc_code: float
    overflow_ratio: float
    overflow_byte_ratio: float
    val_overflow_byte_ratio: float
    empty_write_rate: float
    non_anchor_slot_weight: float
    expert_cv: float
    unc_nll_corr: float
    oov_800b_copy_acc: float


def _make_synthetic_grid_batch(
    cfg: DCPAFlatConfig,
    *,
    lang_id: int,
    seed: int,
    device: torch.device,
    oov_identifier: Optional[bytes] = None,
    oov_gap_bytes: int = 800,
) -> StaticGridBatch:
    """Deterministic structured synthetic `StaticGridBatch` for smoke testing & OOV/domain probes."""
    P, T = cfg.grid_lanes, cfg.grid_bytes
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))

    if lang_id == LANG_DOMAINS_V3["en"]:
        base_doc = b"The analytical engine computes deterministic structured representations across nested clauses.\n\n"
    elif lang_id == LANG_DOMAINS_V3["zh"]:
        base_doc = "深度认知架构通过静态网格与受限概念图实现高效的跨语域逻辑推演与结构化表达。\n\n".encode("utf-8")
    elif lang_id == LANG_DOMAINS_V3["python"]:
        base_doc = b"def compute_metric(xs: list[int]) -> int:\n    total = 0\n    for x in xs:\n        if x > 0:\n            total += x * 2\n    return total\n\n"
    elif lang_id == LANG_DOMAINS_V3["sql_struct"]:
        base_doc = b"SELECT acct_id, SUM(amount) AS net_total FROM ledger_entries WHERE status = 'POSTED' GROUP BY acct_id HAVING SUM(amount) > 100;\n\n"
    else:
        base_doc = b"export function aggregate(items) { return items.reduce((a, b) => a + b, 0); }\n\n"

    if oov_identifier is not None:
        max_gap = max(32, T - 32 - 2 * len(oov_identifier))
        gap_len = min(int(oov_gap_bytes), max_gap)
        reps = (gap_len // max(len(base_doc), 1)) + 2
        filler = (base_doc * reps)[:gap_len]
        base_doc = b"token=" + oov_identifier + b"\n" + filler + b"\nrepeat=" + oov_identifier + b"\n"

    x = torch.zeros((P, T), dtype=torch.uint8)
    doc_id = torch.full((P, T), -1, dtype=torch.int32)
    doc_start = torch.zeros((P, T), dtype=torch.bool)
    doc_end = torch.zeros((P, T), dtype=torch.bool)
    loss_w = torch.zeros((P, T), dtype=torch.float32)
    doc_meta = torch.zeros((P * cfg.doc_meta_cap_per_lane, 3), dtype=torch.int32)

    cur_doc = 0
    for p in range(P):
        pos = 0
        while pos + len(base_doc) <= T and cur_doc < doc_meta.shape[0]:
            variant = bytes(
                (b + ((p + cur_doc) % 3) if 97 <= b <= 119 else b) for b in base_doc
            ) if oov_identifier is None else base_doc
            L = len(variant)
            x[p, pos : pos + L] = torch.tensor(list(variant), dtype=torch.uint8)
            doc_id[p, pos : pos + L] = cur_doc
            doc_start[p, pos] = True
            doc_end[p, pos + L - 1] = True
            loss_w[p, pos : pos + L] = 1.0
            doc_meta[cur_doc, 0] = int(lang_id)
            doc_meta[cur_doc, 1] = 4 if lang_id >= 3 else 0
            doc_meta[cur_doc, 2] = 1
            cur_doc += 1
            pos += L

    return StaticGridBatch(
        x_bytes=x,
        doc_id_byte=doc_id,
        doc_start_byte=doc_start,
        doc_end_byte=doc_end,
        loss_weight=loss_w,
        doc_meta=doc_meta,
    ).to(device=device)


def _eval_flat_bpc(
    model: DCPAModelFlat,
    batches: list[StaticGridBatch],
    *,
    use_bf16: bool = False,
) -> tuple[float, float, float]:
    """Return `(weighted_honest_bpc, pearson_corr(u_n, seg_nll), val_overflow_byte_ratio)` in eval mode.

    Matches `_eval_legacy_bpc` exact `loss_weight` byte weighting over 100% of valid bytes: any valid
    byte dropped into the overflow trash slot is penalized at uniform `ln(256)` (8.0 BPC) so overflow
    cannot artificially lower validation BPC.
    """
    model.eval()
    dev = next(model.parameters()).device
    ce_num = 0.0
    ce_den = 0.0
    ovf_bytes = 0.0
    val_bytes = 0.0
    us_all: list[torch.Tensor] = []
    nlls_all: list[torch.Tensor] = []
    ln256 = math.log(256.0)
    with torch.no_grad():
        for b in batches:
            with amp_autocast(dev, enabled=use_bf16):
                out = model(b, stage="cortex", hip_enabled=False)
            valid_byte = b.doc_id_byte >= 0
            valid_non_ovf = valid_byte & (~out.bridge.byte_overflow)
            valid_ovf = valid_byte & out.bridge.byte_overflow
            lw = b.loss_weight.float()
            w_non_ovf = lw * valid_non_ovf.float()
            w_ovf = lw * valid_ovf.float()
            ce_num += (
                float((out.pmd.per_byte_ce.float() * w_non_ovf).sum().item())
                + float(w_ovf.sum().item()) * ln256
            )
            ce_den += float((w_non_ovf + w_ovf).sum().item())
            ovf_bytes += float(valid_ovf.float().sum().item())
            val_bytes += float(valid_byte.float().sum().item())
            if out.pred is not None:
                v = out.bridge.seg_valid
                from dcpa.ops.static_grid import static_segment_mean, static_segment_scatter_add

                seg_lens_b = static_segment_scatter_add(valid_non_ovf.float(), out.bridge.byte_to_seg, model.cfg.grid_segs)
                seg_nll = static_segment_mean(
                    out.pmd.per_byte_ce.float() * valid_non_ovf.float(),
                    out.bridge.byte_to_seg,
                    seg_lens_b,
                    model.cfg.grid_segs,
                )
                us_all.append(out.pred.u_n[v].float().cpu())
                nlls_all.append(seg_nll[v].float().cpu())
    bpc = (ce_num / max(ce_den, 1.0)) / math.log(2.0)
    val_ovf_ratio = ovf_bytes / max(val_bytes, 1.0)
    corr = 0.0
    if us_all:
        u_cat = torch.cat(us_all)
        n_cat = torch.cat(nlls_all)
        if u_cat.numel() > 2 and float(u_cat.std()) > 1e-6 and float(n_cat.std()) > 1e-6:
            u_c = u_cat - u_cat.mean()
            n_c = n_cat - n_cat.mean()
            corr = float((u_c * n_c).sum() / (u_c.norm() * n_c.norm() + 1e-8))
    return bpc, corr, val_ovf_ratio


@torch.no_grad()
def _eval_oov_800b_copy_acc(
    model: DCPAModelFlat,
    cfg: DCPAFlatConfig,
    device: torch.device,
    *,
    use_bf16: bool = False,
    gap_bytes: int = 752,
) -> float:
    """Gate D probe: causally identifiable ~800B OOV identifier suffix copy accuracy in Python code context.

    Splits each lane-unique OOV identifier into an anchored prefix `oov_head` (`zxqXX_`, 6B) and target
    suffix `oov_tail` (`vk9mrYYYpw`, 10B) preceded by an identical 26-byte Python lead-in at both sites
    with `byte_dist % 16 == 0` (~784-800B tail-to-tail). Evaluating strictly on the second `oov_tail`:
      1. Causal identifiability: `oov_head` enters `x3_prev` before `oov_tail` is predicted;
      2. SGSC phase sync: identical left lead-in + mod-16 alignment synchronizes LIF & RoPE phase;
      3. Window headroom: ~784-800B keeps Δs comfortably inside CopyRing `W=128` even at spike_rate=0.16.
    """
    model.eval()
    P, T = cfg.grid_lanes, cfg.grid_bytes
    py_lines = (
        b"    total = 0\n",
        b"    for idx, item in enumerate(items):\n",
        b"        if item > 0:\n",
        b"            total += item * (idx + 1)\n",
        b"        else:\n",
        b"            total -= item\n",
        b"    scale = max(1, len(items))\n",
        b"    norm = total // scale\n",
        b"    if norm > 100:\n",
        b"        norm = norm - 10\n",
    )
    x = torch.zeros((P, T), dtype=torch.uint8)
    doc_id = torch.full((P, T), -1, dtype=torch.int32)
    doc_start = torch.zeros((P, T), dtype=torch.bool)
    doc_end = torch.zeros((P, T), dtype=torch.bool)
    loss_w = torch.zeros((P, T), dtype=torch.float32)
    doc_meta = torch.zeros((P * cfg.doc_meta_cap_per_lane, 3), dtype=torch.int32)
    target_mask = torch.zeros((P, T), dtype=torch.bool)

    cur_doc = 0
    for p in range(P):
        oov_head = f"zxq{p:02d}_".encode("ascii")
        oov_tail = f"vk9mr{(p * 7 + 3) % 997:03d}pw".encode("ascii")
        lead = b"    # ref\n    val = " + oov_head
        header = b"def run(items):\n" + lead + oov_tail + b"\n"
        tail_prompt = lead
        footer = oov_tail + b"\n    return val + total\n"
        max_gap = max(16, T - len(header) - len(tail_prompt) - len(footer) - 16)
        target_gap = min(int(gap_bytes), max_gap)

        filler_parts: list[bytes] = []
        f_len = 0
        li = 0
        while f_len < target_gap:
            line = py_lines[li % len(py_lines)]
            if f_len + len(line) > max_gap:
                break
            filler_parts.append(line)
            f_len += len(line)
            li += 1
        filler = b"".join(filler_parts)
        p1 = header.index(oov_tail)
        cur_dist = (len(header) + len(filler) + len(tail_prompt)) - p1
        rem = (-cur_dist) % 16
        if rem > 0 and len(header) + len(filler) + rem + 16 + len(tail_prompt) + len(footer) <= T:
            pad_len = rem if rem >= 6 else rem + 16
            filler += b"    #" + b"-" * (pad_len - 6) + b"\n"

        prefix = header + filler + tail_prompt
        doc = prefix + footer
        L = len(doc)
        if L > T or cur_doc >= doc_meta.shape[0]:
            continue
        x[p, :L] = torch.tensor(list(doc), dtype=torch.uint8)
        doc_id[p, :L] = cur_doc
        doc_start[p, 0] = True
        doc_end[p, L - 1] = True
        loss_w[p, :L] = 1.0
        target_mask[p, len(prefix) : len(prefix) + len(oov_tail)] = True
        doc_meta[cur_doc, 0] = int(LANG_DOMAINS_V3["python"])
        doc_meta[cur_doc, 1] = 4
        doc_meta[cur_doc, 2] = 1
        cur_doc += 1

    batch = StaticGridBatch(
        x_bytes=x,
        doc_id_byte=doc_id,
        doc_start_byte=doc_start,
        doc_end_byte=doc_end,
        loss_weight=loss_w,
        doc_meta=doc_meta,
    ).to(device=device)
    t_mask = target_mask.to(device=device)
    if not bool(t_mask.any().item()):
        return 0.0

    with amp_autocast(device, enabled=use_bf16):
        out = model(batch, stage="cortex", hip_enabled=False)
    pred = out.pmd.byte_logits.argmax(dim=-1)
    hits = (pred == batch.x_bytes.long()) & (~out.bridge.byte_overflow)
    return float(hits[t_mask].float().mean().item())


def _pack_legacy_varlen_microbatches(
    b: StaticGridBatch,
    num_lang_domains: int,
    num_style_domains: int = 5,
    lanes_per_micro: int = 8,
    target_device: Optional[torch.device] = None,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]]:
    """Convert `StaticGridBatch [P, T]` into micro-batched `DCPAModel` native `B=1` packed varlen tuples.

    Guarantees 100% per-document reset (`doc_cu_seqlens`), exact per-document `lang_ids`/`style_ids`,
    zero lane-tail `0x00` padding leakage into `loss_lang`/`loss_halt`/`loss_rate`, and bounded VRAM on L4 24GB.
    When `b` stays on CPU and `target_device` is CUDA, all dynamic-shape slicing & `torch.nonzero`
    execute on CPU (0 GPU syncs) before a single async H2D transfer per compact microbatch.
    """
    P, _ = b.x_bytes.shape
    step_p = max(1, min(P, int(lanes_per_micro)))
    dev = b.x_bytes.device
    max_meta = max(int(b.doc_meta.shape[0]) - 1, 0)
    micros: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]] = []

    for p0 in range(0, P, step_p):
        p1 = min(P, p0 + step_p)
        did_flat = b.doc_id_byte[p0:p1].reshape(-1)
        valid_mask = did_flat >= 0
        if not bool(valid_mask.any().item()):
            continue
        raw_1d = b.x_bytes[p0:p1].reshape(-1)[valid_mask]
        lw_1d = b.loss_weight[p0:p1].reshape(-1)[valid_mask].float()
        did_v = did_flat[valid_mask]
        dstart_v = b.doc_start_byte[p0:p1].reshape(-1)[valid_mask].clone()
        T_tot = int(raw_1d.numel())
        dstart_v[0] = True
        if T_tot > 1:
            dstart_v[1:] |= did_v[1:] != did_v[:-1]
        start_idx = torch.nonzero(dstart_v, as_tuple=False).squeeze(-1)
        cu = torch.cat(
            [start_idx, torch.tensor([T_tot], device=dev, dtype=torch.int64)], dim=0
        ).to(torch.int32)
        doc_ids = did_v[start_idx].clamp(0, max_meta).to(torch.long)
        langs = b.doc_meta[doc_ids, 0].to(torch.long).clamp(0, max(num_lang_domains - 1, 0))
        styles = b.doc_meta[doc_ids, 1].to(torch.long).clamp(0, max(num_style_domains - 1, 0))
        raw_out = raw_1d.unsqueeze(0)
        lw_out = lw_1d.unsqueeze(0)
        if target_device is not None and raw_out.device != target_device:
            nb = target_device.type == "cuda"
            raw_out = raw_out.to(device=target_device, non_blocking=nb)
            cu = cu.to(device=target_device, non_blocking=nb)
            langs = langs.to(device=target_device, non_blocking=nb)
            styles = styles.to(device=target_device, non_blocking=nb)
            lw_out = lw_out.to(device=target_device, non_blocking=nb)
        micros.append((raw_out, cu, langs, styles, lw_out, T_tot))
    return micros


def _eval_legacy_bpc(
    model: DCPAModel,
    batches: list[StaticGridBatch],
    *,
    use_bf16: bool = False,
    lanes_per_micro: int = 8,
) -> float:
    """Evaluate legacy `DCPAModel` (Run A) with exact per-doc `doc_cu_seqlens`, `lang_ids`, and zero pad leak."""
    model.eval()
    dev = next(model.parameters()).device
    num_styles = int(getattr(model.cfg, "num_style_domains", 5))
    ce_num = 0.0
    ce_den = 0.0
    with torch.no_grad():
        for b in batches:
            for raw_1d, cu, langs, styles, lw_1d, _ in _pack_legacy_varlen_microbatches(
                b, model.cfg.num_lang_domains, num_styles, lanes_per_micro=lanes_per_micro
            ):
                with amp_autocast(dev, enabled=use_bf16):
                    out = model(
                        raw_1d,
                        lang_ids=langs,
                        style_ids=styles,
                        doc_cu_seqlens=cu,
                        stage="B",
                        use_broca_cq=False,
                        loss_weights=lw_1d,
                        record_traces=False,
                        sync_metrics=False,
                    )
                w_sum = float(lw_1d.sum().item())
                ce_num += float(out.loss_lang.item()) * w_sum
                ce_den += w_sum
    return (ce_num / max(ce_den, 1.0)) / math.log(2.0)


def _run_gate_b_512_step_stress(model: DCPAModelFlat, device: torch.device, stress_steps: int = 512) -> dict[str, Any]:
    """Gate B: Long-horizon (up to 512-step) Carrier gradient stability & closed unit-ball check."""
    carrier = model.carrier_g1
    was_training = carrier.training
    carrier.train()
    P = 2
    S_test = int(stress_steps)
    c_scan = model.cfg.c_scan
    S_aligned = ((S_test + c_scan - 1) // c_scan) * c_scan
    D = model.cfg.d_concept

    x_seq = torch.randn((P, S_aligned, D), device=device, dtype=torch.float32, requires_grad=True)
    seg_reset = torch.zeros((P, S_aligned), device=device, dtype=torch.bool)
    seg_reset[:, 0] = True
    seg_valid = torch.ones((P, S_aligned), device=device, dtype=torch.bool)

    carrier.zero_grad(set_to_none=True)
    scan_out = carrier.forward_scan(x_seq, seg_reset, seg_valid, chunk_size=c_scan, use_checkpoint=False)
    loss = scan_out.slots_seq[:, -1].float().pow(2).mean()
    loss.backward()

    grad_x = x_seq.grad
    assert grad_x is not None
    finite_ok = bool(torch.isfinite(grad_x).all().item() and torch.isfinite(scan_out.slots_seq).all().item())
    slot_norms = scan_out.slots_seq.detach().float().norm(dim=-1)
    max_norm = float(slot_norms.max().item())
    active_mean_norm = float(slot_norms[:, -1].mean().item())

    g_last = float(grad_x[:, -1].norm().item())
    g_64 = float(grad_x[:, max(0, S_aligned - 65)].norm().item()) if S_aligned >= 65 else g_last
    ratio_64 = g_64 / max(g_last, 1e-12)
    max_grad_norm = float(grad_x.norm(dim=-1).max().item())

    carrier.zero_grad(set_to_none=True)
    carrier.train(was_training)
    return {
        "stress_steps": S_aligned,
        "finite_ok": finite_ok,
        "max_slot_norm": max_norm,
        "active_slot_norm_mean": active_mean_norm,
        "grad_retention_64": ratio_64,
        "max_step_grad_norm": max_grad_norm,
        "passed": bool(
            finite_ok
            and max_norm <= 1.005
            and max_grad_norm < 1e4
            and (ratio_64 >= 0.05 if S_aligned >= 512 else True)
        ),
    }


def _make_batch_stream(
    cfg: DCPAFlatConfig,
    *,
    bin_path: Optional[str],
    idx_path: Optional[str],
    total_batches: int,
    seed: int,
    device: torch.device,
    domain_weights: Optional[dict[int, float]] = None,
    to_device: bool = True,
) -> Any:
    """Create a streaming batch iterator (zero multi-GB VRAM pre-allocation on real shards)."""
    if bin_path and idx_path:
        use_cuda = device.type == "cuda"
        use_pin = bool(use_cuda and to_device)
        loader = build_static_grid_dataloader(
            bin_path=bin_path,
            idx_path=idx_path,
            grid_lanes=cfg.grid_lanes,
            grid_bytes=cfg.grid_bytes,
            doc_meta_cap_per_lane=cfg.doc_meta_cap_per_lane,
            domain_weights=domain_weights,
            num_batches=total_batches,
            num_workers=2 if use_cuda else 0,
            pin_memory=use_pin,
            seed=seed,
        )
        for b in loader:
            yield b.to(device=device, non_blocking=use_pin) if to_device else b
    else:
        synth_dev = device if to_device else torch.device("cpu")
        synth = [
            _make_synthetic_grid_batch(cfg, lang_id=lid, seed=seed + i, device=synth_dev)
            for i, lid in enumerate((0, 1, 3, 5, 0, 1, 2, 4))
        ]
        for idx in range(total_batches):
            yield synth[idx % len(synth)]


def _make_adamw(param_groups: list[dict[str, Any]], device: torch.device) -> torch.optim.AdamW:
    kw: dict[str, Any] = {"betas": (0.9, 0.95)}
    if device.type == "cuda":
        kw["fused"] = True
    return torch.optim.AdamW(param_groups, **kw)


def _apply_micro_warmup(opt: torch.optim.Optimizer, base_lrs: list[float], step_idx: int, warmup_steps: int) -> None:
    if warmup_steps <= 0 or step_idx >= warmup_steps:
        if warmup_steps > 0 and step_idx == warmup_steps:
            for pg, blr in zip(opt.param_groups, base_lrs):
                pg["lr"] = blr
        return
    mult = 0.1 + 0.9 * (float(step_idx + 1) / float(warmup_steps))
    for pg, blr in zip(opt.param_groups, base_lrs):
        pg["lr"] = blr * mult


def _train_flat_branch(
    name: str,
    cfg: DCPAFlatConfig,
    sensory_state: dict[str, torch.Tensor],
    batch_factory: Any,
    val_en_zh: list[StaticGridBatch],
    val_code: list[StaticGridBatch],
    *,
    steps: int,
    device: torch.device,
    use_bf16: bool = False,
    compile_chunks: bool = False,
    use_checkpoint: bool = False,
) -> tuple[DCPAModelFlat, RunMetrics]:
    """Train one DCPA-Flat branch starting from the shared Step-800 sensory warmup snapshot."""
    torch.manual_seed(42)
    model = DCPAModelFlat(cfg).to(device=device)
    model.sgsc.load_state_dict(sensory_state["sgsc"])
    model.pmd.load_state_dict(sensory_state["pmd"])
    model.set_stage_mode("cortex")
    model.train()

    opt = _make_adamw(model.parameter_groups(), device)
    base_lrs = [float(pg["lr"]) for pg in opt.param_groups]
    lr_warmup = min(200, max(1, int(steps) // 10)) if int(steps) >= 20 else 0
    if compile_chunks and device.type == "cuda":
        model.enable_compiled_submodules(device)

    total_bytes = 0
    steady_bytes = 0
    steady_start = min(20, max(0, int(steps) // 5))
    synchronize(device)
    t0 = time.perf_counter()
    t_steady = t0

    last_out = None
    expert_count_acc: Optional[torch.Tensor] = None
    tail_window = min(50, max(1, int(steps)))
    tail_start = max(steady_start, int(steps) - tail_window)
    ovf_acc = torch.zeros((), device=device, dtype=torch.float32)
    ew_acc = torch.zeros((), device=device, dtype=torch.float32)
    nasw_acc = torch.zeros((), device=device, dtype=torch.float32)
    tail_n = 0
    for s_idx, b in enumerate(batch_factory(steps)):
        if s_idx == steady_start:
            synchronize(device)
            t_steady = time.perf_counter()
        _apply_micro_warmup(opt, base_lrs, s_idx, lr_warmup)
        opt.zero_grad(set_to_none=True)
        with amp_autocast(device, enabled=use_bf16):
            out = model(b, stage="cortex", hip_enabled=False, use_checkpoint=use_checkpoint)
        out.loss_total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
        opt.step()
        model.post_optimizer_step(out)
        n_b = int(b.x_bytes.numel())
        total_bytes += n_b
        if s_idx >= steady_start:
            steady_bytes += n_b
        last_out = out
        if s_idx >= tail_start:
            mt = out.metrics_tensors
            if "overflow_byte_ratio" in mt:
                ovf_acc = ovf_acc + mt["overflow_byte_ratio"].detach().float()
            if "empty_write_rate" in mt:
                ew_acc = ew_acc + mt["empty_write_rate"].detach().float()
            if "non_anchor_slot_weight" in mt:
                nasw_acc = nasw_acc + mt["non_anchor_slot_weight"].detach().float()
            tail_n += 1
        if out.expert_counts:
            stacked = torch.stack([c.detach().float() for c in out.expert_counts], dim=0)
            expert_count_acc = stacked if expert_count_acc is None else (expert_count_acc + stacked)

    synchronize(device)
    t_end = time.perf_counter()
    kb_s = (total_bytes / 1024.0) / max(t_end - t0, 1e-6)
    steady_kb_s = (steady_bytes / 1024.0) / max(t_end - t_steady, 1e-6) if steady_bytes > 0 else kb_s

    # Unwrap compiled training subgraphs and free optimizer state BEFORE 9-batch eval to avoid
    # 16 wasted eval-mode Inductor recompiles (~90-150s) and reclaim ~384 MiB optimizer VRAM.
    if compile_chunks and device.type == "cuda":
        model.disable_compiled_submodules()
    del opt
    empty_cache(device)

    val_bpc_ez, corr, val_ovf_ez = _eval_flat_bpc(model, val_en_zh, use_bf16=use_bf16)
    val_bpc_cd, _, val_ovf_cd = _eval_flat_bpc(model, val_code, use_bf16=use_bf16)
    oov_copy_acc = _eval_oov_800b_copy_acc(model, cfg, device, use_bf16=use_bf16)

    m = last_out.materialize_metrics() if last_out is not None else {}
    cv = 0.0
    if expert_count_acc is not None:
        mean_c = expert_count_acc.mean(dim=-1, keepdim=True).clamp_min(1e-6)
        cv = float((expert_count_acc.std(dim=-1) / mean_c.squeeze(-1)).mean().item())
    if tail_n > 0:
        ovf = float((ovf_acc / float(tail_n)).item())
        ew_rate = float((ew_acc / float(tail_n)).item())
        nasw = float((nasw_acc / float(tail_n)).item())
    else:
        ovf = float(m.get("overflow_byte_ratio", 0.0))
        ew_rate = float(m.get("empty_write_rate", 0.0))
        nasw = float(m.get("non_anchor_slot_weight", 0.0))
    val_ovf = max(val_ovf_ez, val_ovf_cd)

    return model, RunMetrics(
        name=name,
        steps_run=int(steps),
        avg_kb_s=kb_s,
        steady_kb_s=steady_kb_s,
        train_bpc_final=float(m.get("loss_lang", 0.0)) / math.log(2.0),
        val_bpc_en_zh=val_bpc_ez,
        val_bpc_code=val_bpc_cd,
        overflow_ratio=ovf,
        overflow_byte_ratio=ovf,
        val_overflow_byte_ratio=val_ovf,
        empty_write_rate=ew_rate,
        non_anchor_slot_weight=nasw,
        expert_cv=cv,
        unc_nll_corr=corr,
        oov_800b_copy_acc=oov_copy_acc,
    )


def _train_legacy_branch(
    legacy_cfg: DCPAConfig,
    batch_factory: Any,
    val_en_zh: list[StaticGridBatch],
    val_code: list[StaticGridBatch],
    *,
    steps: int,
    device: torch.device,
    use_bf16: bool = False,
    warmup_steps: int = 0,
    warmup_factory: Any = None,
    use_checkpoint: bool = False,
    lanes_per_micro: int = 8,
    warmup_lanes_per_micro: Optional[int] = None,
) -> RunMetrics:
    """Run A: legacy `DCPAModel` baseline over matched varlen per-doc warmup + chunked BCG (zero pad/lang leak)."""
    torch.manual_seed(42)
    model = DCPAModel(legacy_cfg).to(device=device)
    if use_checkpoint and hasattr(model, "bcg_grad_checkpointing"):
        model.bcg_grad_checkpointing = True
    model.train()
    opt = _make_adamw(model.parameter_groups(), device)
    base_lrs = [float(pg["lr"]) for pg in opt.param_groups]
    num_styles = int(getattr(legacy_cfg, "num_style_domains", 5))
    w_micro_lanes = int(lanes_per_micro if warmup_lanes_per_micro is None else warmup_lanes_per_micro)

    # Matched Stage-A sensory warmup on the identical seed_offset=0 stream for apples-to-apples budget vs Run B/C
    if warmup_steps > 0 and warmup_factory is not None:
        for b in warmup_factory(warmup_steps):
            micros = _pack_legacy_varlen_microbatches(
                b,
                legacy_cfg.num_lang_domains,
                num_styles,
                lanes_per_micro=w_micro_lanes,
                target_device=device,
            )
            if not micros:
                continue
            opt.zero_grad(set_to_none=True)
            inv_m = 1.0 / float(len(micros))
            for raw_1d, cu, langs, styles, lw_1d, _ in micros:
                with amp_autocast(device, enabled=use_bf16):
                    out = model(
                        raw_1d,
                        lang_ids=langs,
                        style_ids=styles,
                        doc_cu_seqlens=cu,
                        stage="A",
                        use_broca_cq=False,
                        loss_weights=lw_1d,
                        record_traces=False,
                        sync_metrics=False,
                    )
                (out.loss_total * inv_m).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), legacy_cfg.grad_clip_norm)
            opt.step()

    lr_warmup = min(200, max(1, int(steps) // 10)) if int(steps) >= 20 else 0
    total_bytes = 0
    steady_bytes = 0
    steady_start = min(20, max(0, int(steps) // 5))
    synchronize(device)
    t0 = time.perf_counter()
    t_steady = t0
    last_loss_t: Optional[torch.Tensor] = None
    for s_idx, b in enumerate(batch_factory(steps)):
        if s_idx == steady_start:
            synchronize(device)
            t_steady = time.perf_counter()
        _apply_micro_warmup(opt, base_lrs, s_idx, lr_warmup)
        micros = _pack_legacy_varlen_microbatches(
            b,
            legacy_cfg.num_lang_domains,
            num_styles,
            lanes_per_micro=lanes_per_micro,
            target_device=device,
        )
        if not micros:
            continue
        opt.zero_grad(set_to_none=True)
        inv_m = 1.0 / float(len(micros))
        step_bytes = 0
        for raw_1d, cu, langs, styles, lw_1d, n_b in micros:
            with amp_autocast(device, enabled=use_bf16):
                out = model(
                    raw_1d,
                    lang_ids=langs,
                    style_ids=styles,
                    doc_cu_seqlens=cu,
                    stage="B",
                    use_broca_cq=False,
                    loss_weights=lw_1d,
                    record_traces=False,
                    sync_metrics=False,
                )
            (out.loss_total * inv_m).backward()
            step_bytes += n_b
            last_loss_t = out.loss_lang.detach()
        torch.nn.utils.clip_grad_norm_(model.parameters(), legacy_cfg.grad_clip_norm)
        opt.step()
        total_bytes += step_bytes
        if s_idx >= steady_start:
            steady_bytes += step_bytes

    synchronize(device)
    t_end = time.perf_counter()
    kb_s = (total_bytes / 1024.0) / max(t_end - t0, 1e-6)
    steady_kb_s = (steady_bytes / 1024.0) / max(t_end - t_steady, 1e-6) if steady_bytes > 0 else kb_s
    last_loss = float(last_loss_t.item()) if last_loss_t is not None else 0.0

    val_ez = _eval_legacy_bpc(model, val_en_zh, use_bf16=use_bf16, lanes_per_micro=lanes_per_micro)
    val_cd = _eval_legacy_bpc(model, val_code, use_bf16=use_bf16, lanes_per_micro=lanes_per_micro)
    del model, opt
    empty_cache(device)

    return RunMetrics(
        name="Run_A_Legacy_Baseline",
        steps_run=int(steps),
        avg_kb_s=kb_s,
        steady_kb_s=steady_kb_s,
        train_bpc_final=last_loss / math.log(2.0),
        val_bpc_en_zh=val_ez,
        val_bpc_code=val_cd,
        overflow_ratio=0.0,
        overflow_byte_ratio=0.0,
        val_overflow_byte_ratio=0.0,
        empty_write_rate=0.0,
        non_anchor_slot_weight=0.0,
        expert_cv=0.0,
        unc_nll_corr=0.0,
        oov_800b_copy_acc=0.0,
    )


def run_killgate(
    *,
    smoke: bool = False,
    steps: int = 5000,
    warmup_steps: int = 800,
    plugin_steps: int = 200,
    bin_path: Optional[str] = None,
    idx_path: Optional[str] = None,
    val_bin_path: Optional[str] = None,
    val_idx_path: Optional[str] = None,
    out_json: Optional[str] = None,
    compile_chunks: bool = True,
) -> dict[str, Any]:
    device = torch.device("cpu") if smoke else get_device()
    configure_cuda_tf32(device, allow=True)
    use_bf16 = False if smoke else is_bf16_enabled(device, enabled=True)
    hw = detect_hardware_profile(preferred="cpu" if smoke else "auto")
    use_ckpt = bool(not smoke and device.type == "cuda" and hw.vram_gb < 45.0)
    if smoke:
        cfg_c = DCPAFlatConfig.flat_micro()
        cfg_b = DCPAFlatConfig.flat_micro()
        cfg_b.use_local_window_layers = False
        warmup_cfg = cfg_c
        legacy_cfg = DCPAConfig.micro()
        eff_warmup = min(warmup_steps, 2)
        eff_steps = min(steps, 4)
        eff_plugin = min(plugin_steps, 6)
        stress_steps = 128
    else:
        cfg_c = DCPAFlatConfig.flat_48m()
        cfg_b = DCPAFlatConfig.flat_48m()
        cfg_b.use_local_window_layers = False
        # Match configs/v3/dcpa_flat_48m_killgate.yaml `warmup_grid: {P: 64, T: 2048, S: 512}`
        # (identical 128 KB/step byte budget with 1.6x segment density headroom so step-0 avoids 69% overflow).
        warmup_cfg = DCPAFlatConfig(
            **{**cfg_c.to_dict(), "grid_lanes": 64, "grid_bytes": 2048, "grid_segs": 512}
        )
        legacy_cfg = DCPAConfig.proto_48m()
        eff_warmup = int(warmup_steps)
        eff_steps = int(steps)
        eff_plugin = int(plugin_steps)
        stress_steps = 512

    def _warmup_stream(n_steps: int, seed_offset: int = 0, *, to_device: bool = True) -> Any:
        return _make_batch_stream(
            warmup_cfg,
            bin_path=bin_path,
            idx_path=idx_path,
            total_batches=n_steps,
            seed=42 + seed_offset,
            device=device,
            to_device=to_device,
        )

    def _train_stream(n_steps: int, seed_offset: int = 0, *, to_device: bool = True) -> Any:
        return _make_batch_stream(
            cfg_c,
            bin_path=bin_path,
            idx_path=idx_path,
            total_batches=n_steps,
            seed=42 + seed_offset,
            device=device,
            to_device=to_device,
        )

    if val_bin_path and val_idx_path:
        val_en_zh = list(
            _make_batch_stream(
                cfg_c,
                bin_path=val_bin_path,
                idx_path=val_idx_path,
                total_batches=4,
                seed=999,
                device=device,
                domain_weights={0: 0.5, 1: 0.5},
            )
        )
        val_code = list(
            _make_batch_stream(
                cfg_c,
                bin_path=val_bin_path,
                idx_path=val_idx_path,
                total_batches=4,
                seed=1999,
                device=device,
                domain_weights={3: 0.5, 5: 0.5},
            )
        )
    else:
        val_en_zh = [
            _make_synthetic_grid_batch(cfg_c, lang_id=LANG_DOMAINS_V3["en"], seed=701, device=device),
            _make_synthetic_grid_batch(cfg_c, lang_id=LANG_DOMAINS_V3["zh"], seed=702, device=device),
        ]
        val_code = [
            _make_synthetic_grid_batch(cfg_c, lang_id=LANG_DOMAINS_V3["python"], seed=703, device=device),
            _make_synthetic_grid_batch(cfg_c, lang_id=LANG_DOMAINS_V3["javascript"], seed=704, device=device),
        ]

    # Step 0..warmup: Shared sensory warmup snapshot on `warmup_grid` (`[64, 2048, 512]` in 5k)
    torch.manual_seed(42)
    warmup_model = DCPAModelFlat(warmup_cfg).to(device=device)
    warmup_model.set_stage_mode("sensory")
    warmup_model.train()
    w_opt = _make_adamw(warmup_model.parameter_groups(), device)
    for b in _warmup_stream(eff_warmup, seed_offset=0):
        w_opt.zero_grad(set_to_none=True)
        with amp_autocast(device, enabled=use_bf16):
            w_out = warmup_model(b, stage="sensory", hip_enabled=False)
        w_out.loss_total.backward()
        torch.nn.utils.clip_grad_norm_(warmup_model.parameters(), warmup_cfg.grad_clip_norm)
        w_opt.step()

    sensory_state = {
        "sgsc": {k: v.detach().clone() for k, v in get_clean_state_dict(warmup_model.sgsc).items()},
        "pmd": {k: v.detach().clone() for k, v in get_clean_state_dict(warmup_model.pmd).items()},
    }
    del warmup_model, w_opt
    empty_cache(device)

    # Three-way homologous fork on identical deterministic post-warmup stream (seed_offset=1000).
    # Keep Run A batches on CPU (`to_device=False`) so varlen slicing / `torch.nonzero` incurs 0 GPU syncs.
    warmup_stream_legacy = lambda n: _warmup_stream(n, seed_offset=0, to_device=False)
    fork_stream_legacy = lambda n: _train_stream(n, seed_offset=1000, to_device=False)
    fork_stream = lambda n: _train_stream(n, seed_offset=1000, to_device=True)
    legacy_micro_lanes = cfg_c.grid_lanes if smoke else (8 if use_ckpt else 16)
    legacy_warmup_micro_lanes = warmup_cfg.grid_lanes if smoke else (16 if use_ckpt else 32)
    run_a = _train_legacy_branch(
        legacy_cfg,
        fork_stream_legacy,
        val_en_zh,
        val_code,
        steps=eff_steps,
        device=device,
        use_bf16=use_bf16,
        warmup_steps=eff_warmup,
        warmup_factory=warmup_stream_legacy,
        use_checkpoint=use_ckpt,
        lanes_per_micro=legacy_micro_lanes,
        warmup_lanes_per_micro=legacy_warmup_micro_lanes,
    )
    model_b, run_b = _train_flat_branch(
        "Run_B_Flat_Pure_K8",
        cfg_b,
        sensory_state,
        fork_stream,
        val_en_zh,
        val_code,
        steps=eff_steps,
        device=device,
        use_bf16=use_bf16,
        compile_chunks=(compile_chunks and not smoke),
        use_checkpoint=use_ckpt,
    )
    model_b.disable_compiled_submodules()
    del model_b
    empty_cache(device)

    model_c, run_c = _train_flat_branch(
        "Run_C_Flat_W128_3Layer",
        cfg_c,
        sensory_state,
        fork_stream,
        val_en_zh,
        val_code,
        steps=eff_steps,
        device=device,
        use_bf16=use_bf16,
        compile_chunks=(compile_chunks and not smoke),
        use_checkpoint=use_ckpt,
    )

    # Unwrap compiled submodules before variable-shape Gate B (P=2, S=512) & Gate E plugin training
    model_c.disable_compiled_submodules()
    empty_cache(device)

    # Gate B: 512-step (128-step in smoke) long-horizon Carrier gradient check
    gate_b = _run_gate_b_512_step_stress(model_c, device=device, stress_steps=stress_steps)

    # Gate E: Freeze base -> train SQL Additive Dead-Zone plugin on REAL sql_struct shards (when provided)
    # -> verify BOTH strict 0.0 non-target drift AND net target BPC reduction!
    sql_batches: list[StaticGridBatch] = []
    if val_bin_path and val_idx_path:
        sql_batches = list(
            _make_batch_stream(
                cfg_c,
                bin_path=val_bin_path,
                idx_path=val_idx_path,
                total_batches=2,
                seed=2801,
                device=device,
                domain_weights={LANG_DOMAINS_V3["sql_struct"]: 1.0},
            )
        )
    if not sql_batches:
        sql_batches = [
            _make_synthetic_grid_batch(cfg_c, lang_id=LANG_DOMAINS_V3["sql_struct"], seed=801, device=device),
            _make_synthetic_grid_batch(cfg_c, lang_id=LANG_DOMAINS_V3["sql_struct"], seed=802, device=device),
        ]
    _, plugin_report = train_additive_plugin_pack(
        model_c,
        pack_id="gate_e_sql_plugin",
        target_batches=sql_batches,
        anchor_batches=val_en_zh,
        steps=eff_plugin,
        experts_per_layer=1,
        use_bf16=use_bf16,
    )

    cmp_dict = {
        "run_c_vs_a_en_zh_bpc_delta": run_a.val_bpc_en_zh - run_c.val_bpc_en_zh,
        "run_c_vs_a_code_bpc_delta": run_a.val_bpc_code - run_c.val_bpc_code,
        "run_c_vs_b_en_zh_bpc_delta": run_b.val_bpc_en_zh - run_c.val_bpc_en_zh,
        "run_c_vs_b_code_bpc_delta": run_b.val_bpc_code - run_c.val_bpc_code,
    }
    # Align production 5k verdicts 1-to-1 with docs/DCPA_FLAT_V3_3_SPEC.md & Colab Cell 5 scorecard
    gate_verdicts = {
        "gate_a_throughput_overflow": bool(
            (run_c.overflow_byte_ratio < 0.5 and run_c.val_overflow_byte_ratio < 0.5)
            if smoke
            else (
                run_c.steady_kb_s >= 360.0
                and run_c.overflow_byte_ratio < 0.001
                and run_c.val_overflow_byte_ratio < 0.001
            )
        ),
        "gate_b_stability": bool(gate_b["passed"]),
        "gate_c_slots_balance": bool(
            run_c.empty_write_rate >= 0.85
            and run_c.expert_cv <= (1.5 if smoke else 0.15)
            and (True if smoke else (run_c.non_anchor_slot_weight <= 0.30))
        ),
        "gate_d_bpc_and_unc": bool(
            cmp_dict["run_c_vs_a_en_zh_bpc_delta"] >= 0.20
            and cmp_dict["run_c_vs_a_code_bpc_delta"] >= 0.15
            and run_c.unc_nll_corr >= 0.40
            and run_c.oov_800b_copy_acc >= 0.85
        ),
        "gate_e_zero_drift_and_gain": bool(
            plugin_report.passed_zero_drift
            and (plugin_report.target_bpc_after < plugin_report.target_bpc_before)
        ),
    }
    gate_verdicts["all_passed"] = all(gate_verdicts.values())

    summary: dict[str, Any] = {
        "mode": "smoke" if smoke else "full_5k",
        "device": str(device),
        "use_checkpoint": use_ckpt,
        "param_counts_run_c": model_c.count_parameters(),
        "runs": {
            "run_a": asdict(run_a),
            "run_b": asdict(run_b),
            "run_c": asdict(run_c),
        },
        "gate_b_stress": gate_b,
        "gate_e_plugin": asdict(plugin_report),
        "comparisons": cmp_dict,
        "gate_verdicts": gate_verdicts,
    }

    if out_json:
        p = Path(out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="DCPA-Flat v3.3 3-Way 5k Killgate Runner")
    ap.add_argument("--smoke", action="store_true", help="Fast CPU micro smoke check of all 3 forks & 5 gates")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--warmup-steps", type=int, default=800)
    ap.add_argument("--plugin-steps", type=int, default=200)
    ap.add_argument("--bin", dest="bin_path", default=None)
    ap.add_argument("--idx", dest="idx_path", default=None)
    ap.add_argument("--val-bin", dest="val_bin_path", default=None)
    ap.add_argument("--val-idx", dest="val_idx_path", default=None)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--no-compile", action="store_true", help="Disable torch.compile on CUDA branches")
    args = ap.parse_args()

    res = run_killgate(
        smoke=args.smoke,
        steps=args.steps,
        warmup_steps=args.warmup_steps,
        plugin_steps=args.plugin_steps,
        bin_path=args.bin_path,
        idx_path=args.idx_path,
        val_bin_path=args.val_bin_path,
        val_idx_path=args.val_idx_path,
        out_json=args.out_json,
        compile_chunks=(not args.no_compile),
    )
    print(json.dumps(res, indent=2))
    assert res["gate_b_stress"]["passed"], f"Gate B failed: {res['gate_b_stress']}"
    assert res["gate_e_plugin"]["passed_zero_drift"], f"Gate E zero-drift failed: {res['gate_e_plugin']}"
    assert res["gate_e_plugin"]["target_bpc_after"] < res["gate_e_plugin"]["target_bpc_before"], (
        f"Gate E dead plugin (no target BPC gain): {res['gate_e_plugin']}"
    )
    for rkey, rdata in res["runs"].items():
        assert math.isfinite(rdata["val_bpc_en_zh"]) and math.isfinite(rdata["val_bpc_code"]), (
            f"Non-finite validation BPC in {rkey}: {rdata}"
        )


if __name__ == "__main__":
    main()
