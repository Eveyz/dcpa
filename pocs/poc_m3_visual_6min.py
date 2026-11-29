"""M3 MacBook Pro Visual Dialogue PoC for DCPA-Flat v3.3 (`DCPAModelFlat`).

Demonstrates end-to-end on Apple Silicon (MPS/CPU):
  1. Building a tiny ~5M-param `DCPAModelFlat` (`d_s=128, d_concept=256, 8 layers, 4E Top-1 MoE`).
  2. Progressive training (`sensory` -> `cortex` -> `full` w/ Hippocampus) on a mini bilingual
     dialogue + scratchpad (`\x1dS...\x1dE`) + OOV fast-mapping + Python code corpus.
  3. Visualizing `SGSCFlat` learned byte segmentation (`|`) and closed-loop O(1) autoregressive
     byte-by-byte generation (Step 0 gibberish vs trained coherent bilingual chat & OOV copy).
"""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path
from typing import Optional

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
import torch.nn.functional as F

REPO_ROOT = Path("/Users/zniverse/Documents/projects/cortex/dcpa")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "dcpa-train-py"))

from dcpa.interfaces import CarrierGraphState, DCPAFlatConfig, StaticGridBatch
from dcpa.model_flat import DCPAModelFlat
from utils.chat_protocol import (
    SCRATCH_END,
    SCRATCH_START,
    TURN_ASST_PREFIX,
    TURN_EOT_BYTE,
    TURN_EOT_SUFFIX,
    TURN_USER_PREFIX,
    encode_dialogue_turns,
)


def make_poc_config() -> DCPAFlatConfig:
    return DCPAFlatConfig(
        grid_lanes=8,
        grid_bytes=512,
        grid_segs=96,
        max_seg_len=16,
        d_s=128,
        d_concept=256,
        n_heads=4,
        k_slots=8,
        d_r=32,
        d_merge=128,
        c_scan=16,
        hip_chunk_size=16,
        n_layers=8,
        n_pre_g1_layers=1,
        n_post_g1_layers=2,
        n_predict_full_layers=3,
        n_refine_layers=2,
        use_local_window_layers=True,
        local_window_layers=(0, 3, 5),
        window_size=32,
        share_stem_ring=False,
        d_sem_ring=64,
        num_experts=4,
        top_k_experts=1,
        shared_hidden=256,
        routed_hidden=256,
        d_h=1024,
        s_active=16,
        dg_whiten_hidden=128,
        lambda_jepa=0.25,
        lambda_var=0.5,
        lambda_halt=0.2,
        lambda_rate=2.0,
        lr_micro=2e-3,
        lr_concept=1.5e-3,
        lr_scalar_gate=2e-3,
        weight_decay=0.01,
    )


def build_mini_dialogues() -> list[tuple[bytes, bytes, int, int]]:
    """Return list of `(raw_bytes, loss_mask_bytes, lang_id, style_id)` mini dialogues <= 512B."""
    samples: list[tuple[list[tuple[str, str]], int, int]] = [
        (
            [
                ("你好，你是谁？", "\x1dS\n身份:DCPA字节对话原型 | 风格:清晰简洁\x1dE\n你好！我是基于字节流和概念图工作的迷你对话助手。"),
                ("你用分词器吗？", "不用，我直接逐字节阅读和输出 UTF-8 文本，没有词表。"),
            ],
            1,
            2,
        ),
        (
            [
                ("记住新词：「鹀晶」是一种在极低温下散发蓝光的矿物。请造句。", "\x1dS\n锚点:鹀晶 | 属性:极低温+蓝光\x1dE\n当实验舱降到极低温时，这块鹀晶立刻散发出清晰的蓝光。"),
                ("我说错了，是紫光不是蓝光，请改一下。", "已修正记忆：当实验舱降到极低温时，这块鹀晶立刻散发出清晰的紫光。"),
            ],
            1,
            0,
        ),
        (
            [
                ("Hi, what makes DCPA different from a Transformer?", "\x1dS\nkey:no_kv_cache + dynamic_segments + K8_graph\x1dE\nDCPA replaces the growing KV cache with a fixed-size concept graph and local ring."),
            ],
            0,
            2,
        ),
        (
            [
                ("Learn a new word: a 'zorblix' is a tiny silver owl. Use it in one sentence.", "At midnight, a tiny silver zorblix landed quietly on the cedar branch."),
                ("Make it plural for two.", "At midnight, two tiny silver zorblixes landed quietly on the cedar branch."),
            ],
            0,
            3,
        ),
        (
            [
                ("Write a clean Python helper to clamp x into [lo, hi].", "\x1dS\nguard:lo<=hi | flow:min(hi,max(lo,x))\x1dE\n```python\ndef clamp(x: int, lo: int, hi: int) -> int:\n    return min(hi, max(lo, x))\n```"),
            ],
            3,
            4,
        ),
        (
            [
                ("用一句话总结睡眠巩固的作用。", "睡眠巩固会把白天高惊奇度的新记忆写进轻量化插件，防止底座遗忘。"),
            ],
            1,
            1,
        ),
    ]

    out: list[tuple[bytes, bytes, int, int]] = []
    for turns, lid, sid in samples:
        enc = encode_dialogue_turns(turns, lang_id=lid, style_id=sid, allow_assistant_controls=True)
        assert len(enc.raw_bytes) <= 500, f"Sample too long: {len(enc.raw_bytes)}"
        out.append((enc.raw_bytes, enc.loss_mask_bytes, lid, sid))
    return out


def pack_batch(
    cfg: DCPAFlatConfig,
    samples: list[tuple[bytes, bytes, int, int]],
    step: int,
    device: torch.device,
) -> StaticGridBatch:
    P, T = cfg.grid_lanes, cfg.grid_bytes
    x = torch.zeros((P, T), dtype=torch.uint8)
    doc_id = torch.full((P, T), -1, dtype=torch.int32)
    doc_start = torch.zeros((P, T), dtype=torch.bool)
    doc_end = torch.zeros((P, T), dtype=torch.bool)
    loss_w = torch.zeros((P, T), dtype=torch.float32)
    doc_meta = torch.zeros((P * cfg.doc_meta_cap_per_lane, 3), dtype=torch.int32)

    cur_doc = 0
    for p in range(P):
        raw_b, mask_b, lid, sid = samples[(p + step) % len(samples)]
        L = len(raw_b)
        x[p, :L] = torch.tensor(list(raw_b), dtype=torch.uint8)
        doc_id[p, :L] = cur_doc
        doc_start[p, 0] = True
        doc_end[p, L - 1] = True
        # Give assistant bytes weight 1.0 (user prompt 0.0; boost control/anchor slightly)
        lw = torch.tensor(list(mask_b), dtype=torch.float32)
        loss_w[p, :L] = lw
        doc_meta[cur_doc, 0] = lid
        doc_meta[cur_doc, 1] = sid
        doc_meta[cur_doc, 2] = 1
        cur_doc += 1

    return StaticGridBatch(
        x_bytes=x,
        doc_id_byte=doc_id,
        doc_start_byte=doc_start,
        doc_end_byte=doc_end,
        loss_weight=loss_w,
        doc_meta=doc_meta,
    ).to(device=device)


@torch.no_grad()
def inspect_sgsc_cuts(model: DCPAModelFlat, text: str, lang_id: int, style_id: int, device: torch.device) -> str:
    model.eval()
    raw = text.encode("utf-8")
    rb = torch.tensor(list(raw), dtype=torch.uint8, device=device)
    res = model.sgsc.encode_streaming_segments(rb, lang_id=lang_id, style_id=style_id)
    spikes = res["spikes"].bool().cpu().tolist()
    pieces: list[str] = []
    cur = bytearray()
    for b, sp in zip(raw, spikes):
        cur.append(b)
        if sp:
            pieces.append(cur.decode("utf-8", errors="replace"))
            cur.clear()
    if cur:
        pieces.append(cur.decode("utf-8", errors="replace"))
    return " | ".join(pieces)


@torch.no_grad()
def generate_flat_chat(
    model: DCPAModelFlat,
    prompt_bytes: bytes,
    *,
    lang_id: int,
    style_id: int,
    hip_enabled: bool = True,
    max_new_bytes: int = 180,
    temperature: float = 0.0,
) -> tuple[bytes, int]:
    """Closed-loop O(1) autoregressive byte generator strictly aligned with `forward_streaming_sequence`."""
    was_training = model.training
    model.eval()
    try:
        cfg = model.cfg
        device = next(model.parameters()).device
        W = cfg.window_size
        D = cfg.d_concept
        d_s = cfg.d_s

        sgsc_state = model.sgsc.init_stream_state(1, device=device, dtype=torch.float32)
        g1_state = model.carrier_g1.init_state(1, device=device, dtype=torch.float32)
        g2_state = model.carrier_g2.init_state(1, device=device, dtype=torch.float32)
        hip_state = model.hippocampus.init_chunk_state(1, device=device, dtype=torch.float32)

        ring_stem, ring_pos, ring_depth, ring_valid = model.copy_ring.init_ring_state(1, device=device, dtype=torch.float32)
        ring_sem: Optional[torch.Tensor] = (
            None if cfg.share_stem_ring else torch.zeros((1, W, cfg.d_sem_ring), device=device, dtype=torch.float32)
        )
        prev_stem = torch.zeros((1, d_s), device=device, dtype=torch.float32)
        x3_prev = torch.zeros((1, D), device=device, dtype=torch.float32)
        pmd_m = model.pmd.m0.detach().to(device=device, dtype=torch.float32).unsqueeze(0).clone()
        pmd_xi = torch.zeros((1, cfg.stack_depth, cfg.stack_tag_dim), device=device, dtype=torch.float32)

        l_reg = model.sgsc.get_lang_vec(
            torch.tensor([lang_id], device=device, dtype=torch.long),
            torch.tensor([style_id], device=device, dtype=torch.long),
        ).float()
        valid_1 = torch.ones((1,), device=device, dtype=torch.bool)
        doc0 = torch.zeros((1,), device=device, dtype=torch.int32)
        bos = model.bos_concept.detach().to(device=device, dtype=torch.float32).view(1, D)

        seg_idx = 0
        tau_step = 1
        hist: list[int] = []

        def _predict_segment(cur_s: int, cur_start_depth: torch.Tensor, cur_unpin: torch.Tensor):
            x_seed_s = bos if cur_s == 0 else x3_prev
            ring_kv_pre = ring_stem if ring_sem is None else ring_sem
            g2_prior = model.carrier_g2.init_state(1, device=device, dtype=torch.float32) if cur_s == 0 else g2_state
            if cur_s > 0 and bool(cur_unpin.item()) and model.carrier_g2.pin_enabled:
                g2_prior = CarrierGraphState(
                    slots=g2_state.slots, edges=g2_state.edges, occ=g2_state.occ,
                    slot0_pinned=torch.zeros_like(g2_state.slot0_pinned),
                )
            pos_s = torch.tensor([cur_s], device=device, dtype=torch.int32)
            pred_step = model.cortical.step_streaming_predict_and_refine(
                x_seed_step=x_seed_s,
                x3_prev_step=x3_prev,
                g2_prior_state=g2_prior,
                ring_kv=ring_kv_pre,
                ring_pos=ring_pos,
                ring_depth=ring_depth,
                ring_valid=ring_valid,
                cur_pos=pos_s,
                cur_start_depth=cur_start_depth,
                l_reg_step=l_reg,
            )
            z_hat_s = pred_step.z_hat.float()
            f_slow_s = model.w_lex_slow(z_hat_s).float()
            f_copy_s = model.copy_ring.step_streaming(
                q_state=z_hat_s,
                ring_stem=ring_stem,
                ring_pos=ring_pos,
                ring_valid=ring_valid,
                cur_pos=pos_s,
                ring_depth=ring_depth,
                cur_depth=cur_start_depth,
            ).float()
            f_cort_s = f_slow_s + f_copy_s
            if hip_enabled:
                q_idx, q_val = model.hippocampus.dg.dg_sem(z_hat_s)
                m_l_pre = torch.zeros_like(hip_state.m_l_base) if cur_s == 0 else hip_state.m_l_base
                u_sem_pre = torch.zeros_like(hip_state.u_sem) if cur_s == 0 else hip_state.u_sem
                cols_l = m_l_pre.gather(1, q_idx.unsqueeze(-1).expand(1, cfg.s_active, d_s))
                f_hip_s = torch.einsum("ps,psd->pd", q_val.float(), cols_l)
                g_sem = (q_val.float().pow(2) * u_sem_pre.gather(1, q_idx)).sum(dim=-1).clamp(0.0, 1.0)
                rho_s = g_sem * torch.sigmoid(model.hippocampus.alpha_out * (g_sem - model.hippocampus.theta_out))
                f_out_s = (1.0 - rho_s.unsqueeze(-1)) * f_cort_s + rho_s.unsqueeze(-1) * f_hip_s
            else:
                f_out_s = f_cort_s
            delta_syn_s = model.w_delta_syn(torch.cat([z_hat_s, l_reg], dim=-1)).float()
            charge_cur = model.pmd.init_segment_charge(f_out_s, l_reg, delta_syn=delta_syn_s)
            return f_out_s, delta_syn_s, charge_cur

        def _absorb_segment(cur_s: int, sgsc_out: dict[str, torch.Tensor]):
            nonlocal ring_stem, ring_pos, ring_depth, ring_valid, ring_sem, g1_state, g2_state, hip_state, prev_stem, x3_prev
            reset_s = torch.tensor([cur_s == 0], device=device, dtype=torch.bool)
            pos_s = torch.tensor([cur_s], device=device, dtype=torch.int32)
            f_s = sgsc_out["f_stem"].float()
            x0_s = sgsc_out["x0"].float()
            sn_s = sgsc_out["sem_norm"].float()
            mi_s = sgsc_out["mean_info"].float()
            en_dep_s = sgsc_out["seg_end_depth"].to(torch.int32)
            pin_s = sgsc_out["seg_pin_trig"].bool()
            unpin_s = sgsc_out["seg_unpin_trig"].bool()

            ring_stem, ring_pos, ring_depth, ring_valid = model.copy_ring.push_ring(
                ring_stem, ring_pos, ring_depth, ring_valid, f_s, pos_s, en_dep_s
            )
            x1_s = model.cortical.step_streaming_pre_g1(
                x0_step=x0_s, ring_stem=ring_stem, ring_pos=ring_pos,
                ring_depth=ring_depth, ring_valid=ring_valid, cur_pos=pos_s, cur_end_depth=en_dep_s,
            ).float()
            g1_state, g1_post, _, _, _, _ = model.carrier_g1.step_single(
                state=g1_state, x_in=x1_s, seg_reset=reset_s, seg_valid=valid_1,
            )
            x3_s, c_kv_sem_s = model.cortical.step_streaming_post_g1(
                x1_step=x1_s, g1_state=g1_post, l_reg_step=l_reg,
            )
            x3_s = x3_s.float()
            if hip_enabled:
                hip_step = model.hippocampus.step_streaming(
                    x3=x3_s, f_stem=f_s, prev_stem=prev_stem, sem_norm=sn_s, mean_info=mi_s,
                    doc_id=doc0, reset=reset_s, valid=valid_1, pin_trig=pin_s, unpin_trig=unpin_s,
                    g2_state=g2_state, hip_state=hip_state, carrier_step_fn=model._g2_carrier_step_adapter,
                    q_concept=None, hip_enabled=True,
                )
                g2_state = hip_step.next_g2_state
                hip_state = hip_step.next_hip_state
                prev_stem = hip_step.next_prev_stem
            else:
                g2_state, _, _, _, _, _ = model.carrier_g2.step_single(
                    state=g2_state, x_in=x3_s, seg_reset=reset_s, seg_valid=valid_1,
                    pin_trig=pin_s, unpin_trig=unpin_s,
                )
            if ring_sem is not None and c_kv_sem_s is not None:
                ring_sem = torch.cat([ring_sem[:, 1:, :], c_kv_sem_s.float().unsqueeze(1)], dim=1)
            x3_prev = x3_s

        # Initialize segment 0 prior
        f_out_s, delta_syn_s, charge_cur = _predict_segment(
            0, sgsc_state.seg_start_depth, torch.zeros((1,), device=device, dtype=torch.bool)
        )

        # Phase A: Teacher-forced prompt ingestion (exact state alignment)
        for t, b_val in enumerate(prompt_bytes):
            pb_val = 0 if t == 0 else hist[-1]
            prev_b = torch.tensor([pb_val], device=device, dtype=torch.uint8)
            scratch_end_reset = len(hist) >= 3 and hist[-3] == 0x1D and hist[-2] == ord("E") and hist[-1] == 0x0A
            extra_rst = torch.tensor([scratch_end_reset or (t == 0)], device=device, dtype=torch.bool)

            _, pmd_m, pmd_xi, charge_cur, _ = model.pmd.step_streaming_byte(
                prev_byte=prev_b, f_out=f_out_s, l_reg=l_reg, tau_step=tau_step,
                m_prev=pmd_m, xi_prev=pmd_xi, charge_prev=charge_cur,
                delta_syn=delta_syn_s, extra_stack_reset=extra_rst,
            )
            cur_b = torch.tensor([b_val], device=device, dtype=torch.uint8)
            sgsc_out, sgsc_state = model.sgsc.step_streaming_byte(cur_b, sgsc_state, force_end=False)
            hist.append(b_val)
            tau_step += 1

            if bool(sgsc_out["spike"].item()):
                _absorb_segment(seg_idx, sgsc_out)
                seg_idx += 1
                tau_step = 1
                f_out_s, delta_syn_s, charge_cur = _predict_segment(
                    seg_idx, sgsc_state.seg_start_depth, sgsc_out["seg_unpin_trig"].bool()
                )

        # Phase B: Closed-loop autoregressive byte-by-byte generation
        generated = bytearray()
        for _ in range(max_new_bytes):
            pb_val = 0 if not hist else hist[-1]
            prev_b = torch.tensor([pb_val], device=device, dtype=torch.uint8)
            scratch_end_reset = len(hist) >= 3 and hist[-3] == 0x1D and hist[-2] == ord("E") and hist[-1] == 0x0A
            extra_rst = torch.tensor([scratch_end_reset], device=device, dtype=torch.bool)

            b_logits, pmd_m, pmd_xi, charge_cur, _ = model.pmd.step_streaming_byte(
                prev_byte=prev_b, f_out=f_out_s, l_reg=l_reg, tau_step=tau_step,
                m_prev=pmd_m, xi_prev=pmd_xi, charge_prev=charge_cur,
                delta_syn=delta_syn_s, extra_stack_reset=extra_rst,
            )
            if temperature <= 0.0:
                next_b = int(torch.argmax(b_logits[0]).item())
            else:
                probs = F.softmax(b_logits[0] / temperature, dim=-1)
                next_b = int(torch.multinomial(probs, num_samples=1).item())

            generated.append(next_b)
            hist.append(next_b)
            if next_b == TURN_EOT_BYTE:
                break

            cur_b = torch.tensor([next_b], device=device, dtype=torch.uint8)
            sgsc_out, sgsc_state = model.sgsc.step_streaming_byte(cur_b, sgsc_state, force_end=False)
            tau_step += 1

            if bool(sgsc_out["spike"].item()):
                _absorb_segment(seg_idx, sgsc_out)
                seg_idx += 1
                tau_step = 1
                f_out_s, delta_syn_s, charge_cur = _predict_segment(
                    seg_idx, sgsc_state.seg_start_depth, sgsc_out["seg_unpin_trig"].bool()
                )

        return bytes(generated), seg_idx
    finally:
        model.train(was_training)


def pretty_bytes(raw: bytes) -> str:
    s = raw.replace(SCRATCH_START, b"[THINK]").replace(SCRATCH_END, b"[/THINK]\n")
    s = s.replace(TURN_EOT_SUFFIX, b"<EOT>").replace(b"\x04", b"<EOT>")
    s = s.replace(TURN_USER_PREFIX, b"[U] ").replace(TURN_ASST_PREFIX, b"[A] ")
    return s.decode("utf-8", errors="replace").strip()


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="DCPA-Flat v3.3 M3 Visual Dialogue PoC")
    ap.add_argument("device", nargs="?", default="auto", choices=("auto", "mps", "cpu"))
    ap.add_argument("--steps", type=int, default=420)
    ap.add_argument("--interactive", action="store_true", help="Enter interactive chat loop after training")
    args = ap.parse_args()

    torch.manual_seed(2026)
    if args.device == "auto":
        dev_str = "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        dev_str = args.device
    device = torch.device(dev_str)

    cfg = make_poc_config()
    model = DCPAModelFlat(cfg).to(device)
    counts = model.count_parameters()
    print(f"=== DCPA-Flat v3.3 M3 Visual Dialogue PoC (device={device}) ===")
    print(
        f"Params: total={counts['trainable_total']/1e6:.2f}M | active/seg={counts['active_avg_per_seg']/1e6:.2f}M "
        f"(sgsc+pmd={(counts['sgsc']+counts['pmd_unique'])/1e6:.2f}M, cortical={counts['cortical']/1e6:.2f}M)"
    )

    samples = build_mini_dialogues()
    optimizer = torch.optim.AdamW(model.parameter_groups(), betas=(0.9, 0.95))

    probe_prompt_zh = TURN_USER_PREFIX + "你好，你是谁？\n".encode("utf-8") + TURN_ASST_PREFIX
    probe_prompt_wug = (
        TURN_USER_PREFIX
        + "记住新词：「鹀晶」是一种在极低温下散发蓝光的矿物。请造句。\n".encode("utf-8")
        + TURN_ASST_PREFIX
    )

    print("\n--- [Step 0 未训练基准] ---")
    print("SGSC 切词:", inspect_sgsc_cuts(model, "你好！我是基于字节流和概念图工作的迷你对话助手。", 1, 2, device))
    g0, _ = generate_flat_chat(model, probe_prompt_zh, lang_id=1, style_id=2, hip_enabled=False, max_new_bytes=60)
    print("生成回复:", pretty_bytes(g0))

    total_steps = max(12, int(args.steps))
    s1_end = max(2, int(round(total_steps * (70.0 / 420.0))))
    s2_end = max(s1_end + 2, int(round(total_steps * (280.0 / 420.0))))
    log_every = max(1, total_steps // 6)
    t0 = time.perf_counter()
    model.train()
    for step in range(1, total_steps + 1):
        if step <= s1_end:
            stage = "sensory"
            hip_on = False
        elif step <= s2_end:
            stage = "cortex"
            hip_on = False
        else:
            stage = "full"
            hip_on = True

        model.set_stage_mode(stage)
        batch = pack_batch(cfg, samples, step, device)
        optimizer.zero_grad(set_to_none=True)
        out = model(batch, stage=stage, hip_enabled=hip_on, tau_s=0.75)
        assert torch.isfinite(out.loss_total), f"NaN/Inf at step {step}"
        out.loss_total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        model.post_optimizer_step(out)

        if step == 1 or (step % log_every == 0) or step in (s1_end, s2_end, total_steps):
            m = out.materialize_metrics()
            bpc = m["loss_lang"] / math.log(2.0)
            avg_seg = 1.0 / max(m["spike_rate"], 1e-4)
            dt = time.perf_counter() - t0
            print(
                f"[Step {step:03d}/{total_steps} | {stage:7s} | {dt:5.1f}s] "
                f"loss_lang={m['loss_lang']:.3f} (BPC={bpc:.2f}) | jepa={m['loss_jepa']:.3f} | "
                f"halt={m['loss_halt']:.3f} | avg_seg={avg_seg:.1f}B"
            )

    elapsed = time.perf_counter() - t0
    print(f"\n=== 训练完成！总耗时: {elapsed:.1f}s ({device}) ===")

    print("\n--- [1. 训练后 SGSC 动态切段可视化 (无 Tokenizer)] ---")
    print("中文:", inspect_sgsc_cuts(model, "你好！我是基于字节流和概念图工作的迷你对话助手。", 1, 2, device))
    print("英文:", inspect_sgsc_cuts(model, "DCPA replaces the growing KV cache with a fixed-size concept graph.", 0, 2, device))
    print("代码:", inspect_sgsc_cuts(model, "def clamp(x: int, lo: int, hi: int) -> int:\n    return min(hi, max(lo, x))", 3, 4, device))

    print("\n--- [2. 闭环自回归对话实测 (贪心解码 temp=0.0)] ---")
    test_cases = [
        ("中文问答+草稿", probe_prompt_zh, 1, 2),
        ("中文生词教学+Slot-0", probe_prompt_wug, 1, 0),
        (
            "英文原理问答",
            TURN_USER_PREFIX + b"Hi, what makes DCPA different from a Transformer?\n" + TURN_ASST_PREFIX,
            0,
            2,
        ),
        (
            "Python 代码生成",
            TURN_USER_PREFIX + b"Write a clean Python helper to clamp x into [lo, hi].\n" + TURN_ASST_PREFIX,
            3,
            4,
        ),
        (
            "多轮纠错 (Turn 1 -> Turn 2)",
            (
                TURN_USER_PREFIX
                + "记住新词：「鹀晶」是一种在极低温下散发蓝光的矿物。请造句。\n".encode("utf-8")
                + TURN_ASST_PREFIX
                + SCRATCH_START
                + "锚点:鹀晶 | 属性:极低温+蓝光\n".encode("utf-8")
                + SCRATCH_END
                + "当实验舱降到极低温时，这块鹀晶立刻散发出清晰的蓝光。".encode("utf-8")
                + TURN_EOT_SUFFIX
                + TURN_USER_PREFIX
                + "我说错了，是紫光不是蓝光，请改一下。\n".encode("utf-8")
                + TURN_ASST_PREFIX
            ),
            1,
            0,
        ),
    ]
    for label, p_bytes, lid, sid in test_cases:
        gen_b, n_segs = generate_flat_chat(model, p_bytes, lang_id=lid, style_id=sid, hip_enabled=True, max_new_bytes=220)
        print(f"\n[{label}] (生成 {len(gen_b)} bytes, 经过 {n_segs} 个概念段)")
        print("  回复:", pretty_bytes(gen_b))

    if args.interactive:
        print("\n=== 进入交互对话模式 (输入 /reset 清空上下文，输入 /quit 退出) ===")
        history = bytearray()
        while True:
            try:
                user_msg = input("\n你: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n退出。")
                break
            if not user_msg:
                continue
            if user_msg in ("/quit", "/exit", "quit", "exit"):
                break
            if user_msg == "/reset":
                history.clear()
                print("[已清空多轮上下文]")
                continue
            lid = 1 if any("\u4e00" <= ch <= "\u9fff" for ch in user_msg) else 0
            sid = 4 if ("python" in user_msg.lower() or "def " in user_msg.lower()) else 2
            if sid == 4:
                lid = 3
            turn_in = TURN_USER_PREFIX + user_msg.encode("utf-8") + b"\n" + TURN_ASST_PREFIX
            prompt_all = bytes(history) + turn_in
            gen_b, n_segs = generate_flat_chat(
                model, prompt_all, lang_id=lid, style_id=sid, hip_enabled=True, max_new_bytes=240
            )
            print(f"AI ({len(gen_b)}B, {n_segs} segs): {pretty_bytes(gen_b)}")
            history.extend(turn_in)
            history.extend(gen_b)
            if not gen_b.endswith(b"\x04") and not gen_b.endswith(TURN_EOT_SUFFIX):
                history.extend(TURN_EOT_SUFFIX)


if __name__ == "__main__":
    main()
