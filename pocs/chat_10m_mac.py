"""Interactive Terminal Chat Client for DCPA-Flat v3.3 (`pocs/runs/flat_10m_mac`).

Loads either:
  - Exported bundle (`pocs/runs/flat_10m_mac/export/{config.json,model.safetensors}`), OR
  - Any checkpoint (`pocs/runs/flat_10m_mac/checkpoints/{best_model.pt,last_healthy.pt}`)
    so you can test chatting even mid-training!

Usage:
  dcpa-train-py/.venv/bin/python pocs/chat_10m_mac.py
  dcpa-train-py/.venv/bin/python pocs/chat_10m_mac.py --ckpt pocs/runs/flat_10m_mac/checkpoints/last_healthy.pt
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "dcpa-train-py"))

from dcpa.interfaces import CarrierGraphState, DCPAFlatConfig
from dcpa.model_flat import DCPAModelFlat
from utils.chat_protocol import (
    SCRATCH_END,
    SCRATCH_START,
    TURN_ASST_PREFIX,
    TURN_EOT_BYTE,
    TURN_EOT_SUFFIX,
    TURN_USER_PREFIX,
)


def load_flat_model(
    export_dir: Path,
    ckpt_path: Optional[Path],
    device: torch.device,
) -> tuple[DCPAModelFlat, str]:
    if ckpt_path is not None and ckpt_path.is_file():
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        cfg = DCPAFlatConfig(**ck["cfg"])
        model = DCPAModelFlat(cfg)
        clean_sd = {k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v for k, v in ck["model"].items()}
        model.load_state_dict(clean_sd, strict=True)
        info = f"checkpoint step={ck.get('step', '?')} ({ckpt_path.name})"
    elif (export_dir / "model.safetensors").is_file() and (export_dir / "config.json").is_file():
        from safetensors.torch import load_file

        cfg = DCPAFlatConfig.load_json(export_dir / "config.json")
        model = DCPAModelFlat(cfg)
        raw_sd = load_file(str(export_dir / "model.safetensors"), device="cpu")
        if "sgsc.embed.weight" in raw_sd:
            raw_sd["pmd.embed.weight"] = raw_sd["sgsc.embed.weight"]
        if "sgsc.w_out.weight" in raw_sd:
            raw_sd["pmd.w_out.weight"] = raw_sd["sgsc.w_out.weight"]
        model.load_state_dict(raw_sd, strict=False)
        info = f"exported safetensors ({export_dir})"
    else:
        default_best = export_dir.parent / "checkpoints" / "best_model.pt"
        default_last = export_dir.parent / "checkpoints" / "last_healthy.pt"
        cand = default_best if default_best.is_file() else default_last
        if cand.is_file():
            return load_flat_model(export_dir, cand, device)
        raise FileNotFoundError(
            f"No trained model found in {export_dir} or {export_dir.parent / 'checkpoints'}. "
            "Run `bash pocs/train_10m_mac_overnight.sh` first."
        )

    model = model.to(device=device).eval()
    return model, info


@torch.no_grad()
def generate_flat_reply(
    model: DCPAModelFlat,
    prompt_bytes: bytes,
    *,
    lang_id: int,
    style_id: int,
    hip_enabled: bool = True,
    max_new_bytes: int = 320,
    temperature: float = 0.25,
    top_p: float = 0.90,
) -> tuple[bytes, int]:
    """Closed-loop O(1) autoregressive byte generator for `DCPAModelFlat`."""
    cfg = model.cfg
    device = next(model.parameters()).device
    W = cfg.window_size
    D = cfg.d_concept
    d_s = cfg.d_s

    sgsc_state = model.sgsc.init_stream_state(1, device=device, dtype=torch.float32)
    g1_state = model.carrier_g1.init_state(1, device=device, dtype=torch.float32)
    g2_state = model.carrier_g2.init_state(1, device=device, dtype=torch.float32)
    g1_clause_state = (
        model.carrier_g1.init_clause_stream_state(1, device=device, dtype=torch.float32)
        if cfg.carrier_stride > 1
        else None
    )
    g2_clause_state = (
        model.carrier_g2.init_clause_stream_state(1, device=device, dtype=torch.float32)
        if cfg.carrier_stride > 1
        else None
    )
    is_v4_hip = bool(getattr(model, "is_v4_hip", False))
    hip_state = None if is_v4_hip else model.hippocampus.init_chunk_state(1, device=device, dtype=torch.float32)
    hip_v4_state = model.hippocampus.init_state(1, device=device, dtype=torch.float32) if is_v4_hip else None
    hip_v4_cands: list[dict[str, torch.Tensor]] = []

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
        reset_cur = torch.tensor([cur_s == 0], device=device, dtype=torch.bool)
        if is_v4_hip and hip_enabled and hip_v4_state is not None:
            c_hip_s = model.hippocampus.step_streaming_read_comprehension(
                x_seed_step=x_seed_s, doc_id=doc0, reset=reset_cur, state=hip_v4_state
            ).float()
            x_seed_pred_s = x_seed_s + c_hip_s
        else:
            x_seed_pred_s = x_seed_s

        ring_kv_pre = ring_stem if ring_sem is None else ring_sem
        if cfg.carrier_stride > 1 and g2_clause_state is not None:
            g2_prior = model.carrier_g2.get_strided_read_state(g2_clause_state, reset_cur)
        else:
            g2_prior = model.carrier_g2.init_state(1, device=device, dtype=torch.float32) if cur_s == 0 else g2_state
            if cur_s > 0 and bool(cur_unpin.item()) and model.carrier_g2.pin_enabled:
                g2_prior = CarrierGraphState(
                    slots=g2_state.slots, edges=g2_state.edges, occ=g2_state.occ,
                    slot0_pinned=torch.zeros_like(g2_state.slot0_pinned),
                )
        pos_s = torch.tensor([cur_s], device=device, dtype=torch.int32)
        pred_step = model.cortical.step_streaming_predict_and_refine(
            x_seed_step=x_seed_pred_s,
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
        if is_v4_hip and hip_enabled and hip_v4_state is not None:
            f_hip_s = model.hippocampus.step_streaming_read_expression(
                z_hat_step=z_hat_s, doc_id=doc0, reset=reset_cur, state=hip_v4_state
            ).float()
            f_out_s = f_cort_s + f_hip_s
        elif hip_enabled and hip_state is not None:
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
        nonlocal ring_stem, ring_pos, ring_depth, ring_valid, ring_sem, g1_state, g2_state
        nonlocal g1_clause_state, g2_clause_state, hip_state, hip_v4_state, prev_stem, x3_prev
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
        if cfg.carrier_stride > 1 and g1_clause_state is not None:
            g1_post = model.carrier_g1.get_strided_read_state(g1_clause_state, reset_s)
            g1_clause_state = model.carrier_g1.step_streaming_strided_absorb(
                g1_clause_state, x_in=x1_s, seg_reset=reset_s, seg_valid=valid_1, stride=cfg.carrier_stride
            )
        else:
            g1_state, g1_post, _, _, _, _ = model.carrier_g1.step_single(
                state=g1_state, x_in=x1_s, seg_reset=reset_s, seg_valid=valid_1,
            )
        x3_s, c_kv_sem_s = model.cortical.step_streaming_post_g1(
            x1_step=x1_s, g1_state=g1_post, l_reg_step=l_reg,
        )
        x3_s = x3_s.float()
        if is_v4_hip:
            if cfg.carrier_stride > 1 and g2_clause_state is not None:
                g2_clause_state = model.carrier_g2.step_streaming_strided_absorb(
                    g2_clause_state, x_in=x3_s, seg_reset=reset_s, seg_valid=valid_1,
                    stride=cfg.carrier_stride, pin_trig=pin_s, unpin_trig=unpin_s,
                )
            else:
                g2_state, _, _, _, _, _ = model.carrier_g2.step_single(
                    state=g2_state, x_in=x3_s, seg_reset=reset_s, seg_valid=valid_1,
                    pin_trig=pin_s, unpin_trig=unpin_s,
                )
            if hip_enabled and hip_v4_state is not None:
                hip_v4_state, cand = model.hippocampus.step_streaming_write_delta(
                    x3_step=x3_s, f_stem_step=f_s, sem_norm_step=sn_s, mean_info_step=mi_s,
                    doc_id=doc0, reset=reset_s, valid=valid_1, state=hip_v4_state,
                )
                hip_v4_cands.append(cand)
                if (cur_s + 1) % cfg.hip_v4_chunk_size == 0 or bool(unpin_s.item()):
                    hip_v4_state = model.hippocampus.flush_streaming_slot_bank_chunk(hip_v4_state, hip_v4_cands)
                    hip_v4_cands.clear()
        elif hip_enabled and hip_state is not None:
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
            if cfg.carrier_stride > 1 and g2_clause_state is not None:
                g2_clause_state = model.carrier_g2.step_streaming_strided_absorb(
                    g2_clause_state, x_in=x3_s, seg_reset=reset_s, seg_valid=valid_1,
                    stride=cfg.carrier_stride, pin_trig=pin_s, unpin_trig=unpin_s,
                )
            else:
                g2_state, _, _, _, _, _ = model.carrier_g2.step_single(
                    state=g2_state, x_in=x3_s, seg_reset=reset_s, seg_valid=valid_1,
                    pin_trig=pin_s, unpin_trig=unpin_s,
                )
        if ring_sem is not None and c_kv_sem_s is not None:
            ring_sem = torch.cat([ring_sem[:, 1:, :], c_kv_sem_s.float().unsqueeze(1)], dim=1)
        x3_prev = x3_s

    f_out_s, delta_syn_s, charge_cur = _predict_segment(
        0, sgsc_state.seg_start_depth, torch.zeros((1,), device=device, dtype=torch.bool)
    )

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
            sorted_p, sorted_idx = torch.sort(probs, descending=True)
            cum_p = torch.cumsum(sorted_p, dim=-1)
            mask = (cum_p - sorted_p) >= top_p
            sorted_p = torch.where(mask, torch.zeros_like(sorted_p), sorted_p)
            sorted_p = sorted_p / sorted_p.sum().clamp_min(1e-8)
            pick = int(torch.multinomial(sorted_p, num_samples=1).item())
            next_b = int(sorted_idx[pick].item())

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


def format_reply(raw: bytes, show_think: bool) -> str:
    clean = raw.replace(TURN_EOT_SUFFIX, b"").replace(b"\x04", b"")
    if not show_think and SCRATCH_END in clean:
        clean = clean.split(SCRATCH_END, 1)[1]
    else:
        clean = clean.replace(SCRATCH_START, b"\033[90m[THINK] ").replace(SCRATCH_END, b" [/THINK]\033[0m\n")
    return clean.decode("utf-8", errors="replace").strip()


def main() -> None:
    ap = argparse.ArgumentParser(description="Interactive Terminal Chat for DCPA-Flat 10M Mac")
    ap.add_argument("--export-dir", default="pocs/runs/flat_10m_mac/export")
    ap.add_argument("--ckpt", default=None, help="Optional .pt checkpoint path (overrides export-dir)")
    ap.add_argument("--device", default="auto", choices=("auto", "mps", "cpu"))
    ap.add_argument("--temp", type=float, default=0.25)
    ap.add_argument("--max-bytes", type=int, default=320)
    args = ap.parse_args()

    dev_str = ("mps" if torch.backends.mps.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(dev_str)
    model, info = load_flat_model(Path(args.export_dir), Path(args.ckpt) if args.ckpt else None, device)
    cp = model.count_parameters()

    print(
        f"=== DCPA-Flat v3.3 Chat ({info}) ===\n"
        f"Device: {device} | Total: {cp['trainable_total']/1e6:.2f}M | Active/seg: {cp['active_avg_per_seg']/1e6:.2f}M\n"
        "Commands: /reset | /temp <val> | /think show|hide | /lang auto|zh|en|py | /quit"
    )

    history = bytearray()
    temp = float(args.temp)
    show_think = True
    lang_override: Optional[int] = None

    while True:
        try:
            user_msg = input("\n你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            break
        if not user_msg:
            continue
        if user_msg in ("/quit", "/exit"):
            break
        if user_msg == "/reset":
            history.clear()
            print("[已清空多轮记忆]")
            continue
        if user_msg.startswith("/temp "):
            temp = max(0.0, float(user_msg.split(maxsplit=1)[1]))
            print(f"[temperature = {temp:.2f}]")
            continue
        if user_msg.startswith("/think "):
            show_think = user_msg.split(maxsplit=1)[1].strip() == "show"
            print(f"[show_think = {show_think}]")
            continue
        if user_msg.startswith("/lang "):
            val = user_msg.split(maxsplit=1)[1].strip().lower()
            lang_override = {"auto": None, "en": 0, "zh": 1, "py": 3, "python": 3}.get(val, None)
            print(f"[lang_override = {lang_override}]")
            continue

        if lang_override is not None:
            lid = lang_override
        elif "def " in user_msg or "python" in user_msg.lower() or "```" in user_msg:
            lid = 3
        elif any("\u4e00" <= ch <= "\u9fff" for ch in user_msg):
            lid = 1
        else:
            lid = 0
        sid = 4 if lid == 3 else 2

        turn_in = TURN_USER_PREFIX + user_msg.encode("utf-8") + b"\n" + TURN_ASST_PREFIX
        prompt_all = bytes(history) + turn_in
        gen_b, n_segs = generate_flat_reply(
            model,
            prompt_all,
            lang_id=lid,
            style_id=sid,
            hip_enabled=True,
            max_new_bytes=args.max_bytes,
            temperature=temp,
        )
        print(f"AI ({len(gen_b)}B, {n_segs} segs): {format_reply(gen_b, show_think)}")
        history.extend(turn_in)
        history.extend(gen_b)
        if not gen_b.endswith(b"\x04") and not gen_b.endswith(TURN_EOT_SUFFIX):
            history.extend(TURN_EOT_SUFFIX)


if __name__ == "__main__":
    main()
