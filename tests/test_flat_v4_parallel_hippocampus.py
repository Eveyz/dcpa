"""Comprehensive tests for DCPA v4.0:
  - Decoupled Dual-Pathway Parallel Hippocampus (Chunk-Parallel Gated DeltaNet + Episodic Slot Bank)
  - Hierarchical Clause-Stride Carrier (`carrier_stride > 1`)
  - Exact parallel <-> O(1) streaming parity, strict causality, doc isolation, one-shot overwrite correction,
    end-to-end gradient flow (with checkpointing), AST red lines, and YAML/export integration.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "dcpa-train-py") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "dcpa-train-py"))

import yaml
from dcpa.export import export_flat_v3_and_golden
from dcpa.interfaces import DCPAFlatConfig, StaticGridBatch
from dcpa.model_flat import DCPAModelFlat
from dcpa.modules.graph_carrier import ContractiveGraphCarrier
from dcpa.modules.hippocampus_v4 import HippocampusV4DualParallel
from train.train_flat import build_flat_config_from_yaml


def _make_single_doc_batch(raw_bytes_1d: torch.Tensor, lang_id: int = 0, style_id: int = 0, pad_to: int = 256) -> StaticGridBatch:
    T_real = int(raw_bytes_1d.shape[0])
    T = max(pad_to, T_real)
    x = torch.zeros((1, T), dtype=torch.uint8)
    x[0, :T_real] = raw_bytes_1d
    doc_id = torch.full((1, T), -1, dtype=torch.int32)
    doc_id[0, :T_real] = 0
    doc_start = torch.zeros((1, T), dtype=torch.bool)
    doc_start[0, 0] = True
    doc_end = torch.zeros((1, T), dtype=torch.bool)
    doc_end[0, T_real - 1] = True
    lw = torch.zeros((1, T), dtype=torch.float32)
    lw[0, :T_real] = 1.0
    meta = torch.tensor([[lang_id, style_id, 0]], dtype=torch.int32)
    return StaticGridBatch(
        x_bytes=x,
        doc_id_byte=doc_id,
        doc_start_byte=doc_start,
        doc_end_byte=doc_end,
        loss_weight=lw,
        doc_meta=meta,
    )


def test_v4_state_footprint_and_config_roundtrip(tmp_path: Path) -> None:
    cfg48 = DCPAFlatConfig.flat_48m_v4()
    hip48 = HippocampusV4DualParallel(cfg48)
    st = hip48.init_state(P=1)
    # 8x64x64 DeltaNet (128 KB) + 3x512 conv (6 KB) + 64x(64+192) Slot Bank (64 KB) + metadata (~1 KB) ≈ 199 KB fp32
    state_kb = st.state_bytes() / 1024.0
    assert 150.0 <= state_kb <= 220.0, f"Expected ~200 KB O(1) fp32 state, got {state_kb:.1f} KB"

    # Config JSON roundtrip
    cfg_path = tmp_path / "config_v4.json"
    cfg48.save_json(cfg_path)
    loaded = DCPAFlatConfig.load_json(cfg_path)
    assert loaded.hippocampus_mode == "v4_dual_parallel"
    assert loaded.carrier_stride == 8
    assert loaded.hip_v4_num_slots == 64

    # Backwards-compat: v3.3 config still defaults cleanly
    cfg_v3 = DCPAFlatConfig.flat_48m()
    assert cfg_v3.hippocampus_mode == "v3_sparse_dg"
    assert cfg_v3.carrier_stride == 1


def test_deltanet_and_slot_bank_chunk_parallel_vs_streaming_exact_parity() -> None:
    torch.manual_seed(123)
    cfg = DCPAFlatConfig.flat_micro_v4()
    hip = HippocampusV4DualParallel(cfg).eval()

    P, S, C = 2, 48, cfg.hip_v4_chunk_size  # 3 chunks of 16
    D, d_s = cfg.d_concept, cfg.d_s
    x3 = torch.randn((P, S, D))
    x_seed = torch.randn((P, S, D))
    z_hat = torch.randn((P, S, D))
    f_stem = torch.randn((P, S, d_s))
    sem_norm = torch.rand((P, S)) * 0.6 + 0.5
    mean_info = torch.rand((P, S)) * 3.0 + 1.0

    # Lane 0: 3 documents with mid-chunk resets (s=0, s=11, s=29) + valid tail ending at s=43
    # Lane 1: 2 documents with chunk-aligned reset (s=0, s=16) + full valid
    seg_valid = torch.ones((P, S), dtype=torch.bool)
    seg_valid[0, 44:] = False
    seg_reset = torch.zeros((P, S), dtype=torch.bool)
    seg_reset[0, 0] = True
    seg_reset[0, 11] = True
    seg_reset[0, 29] = True
    seg_reset[1, 0] = True
    seg_reset[1, 16] = True

    seg_doc_id = torch.zeros((P, S), dtype=torch.int32)
    seg_doc_id[0, 0:11] = 10
    seg_doc_id[0, 11:29] = 11
    seg_doc_id[0, 29:44] = 12
    seg_doc_id[0, 44:] = -1
    seg_doc_id[1, 0:16] = 20
    seg_doc_id[1, 16:48] = 21

    with torch.no_grad():
        par_out = hip.forward_parallel(
            x3=x3,
            x_seed=x_seed,
            f_stem=f_stem,
            sem_norm=sem_norm,
            mean_info=mean_info,
            seg_doc_id=seg_doc_id,
            seg_reset=seg_reset,
            seg_valid=seg_valid,
        )
        par_f_hip = hip.read_expression_parallel(z_hat, seg_valid, par_out.cache)

        # Exact O(1) single-step streaming loop
        st = hip.init_state(P)
        c_list = []
        f_list = []
        cands = []
        for s in range(S):
            c_s = hip.step_streaming_read_comprehension(x_seed[:, s], seg_doc_id[:, s], seg_reset[:, s], st)
            f_s = hip.step_streaming_read_expression(z_hat[:, s], seg_doc_id[:, s], seg_reset[:, s], st)
            c_list.append(torch.where(seg_valid[:, s : s + 1], c_s, torch.zeros_like(c_s)))
            f_list.append(torch.where(seg_valid[:, s : s + 1], f_s, torch.zeros_like(f_s)))
            st, cand = hip.step_streaming_write_delta(
                x3_step=x3[:, s],
                f_stem_step=f_stem[:, s],
                sem_norm_step=sem_norm[:, s],
                mean_info_step=mean_info[:, s],
                doc_id=seg_doc_id[:, s],
                reset=seg_reset[:, s],
                valid=seg_valid[:, s],
                state=st,
            )
            cands.append(cand)
            if (s + 1) % C == 0:
                st = hip.flush_streaming_slot_bank_chunk(st, cands)
                cands.clear()

        str_c_hip = torch.stack(c_list, dim=1)
        str_f_hip = torch.stack(f_list, dim=1)

    assert (par_out.c_hip_prior - str_c_hip).abs().max().item() < 1e-4
    assert (par_f_hip - str_f_hip).abs().max().item() < 1e-4
    assert (par_out.final_state.delta_m - st.delta_m).abs().max().item() < 1e-4
    assert (par_out.final_state.conv_buf - st.conv_buf).abs().max().item() < 1e-5
    assert (par_out.final_state.slot_keys - st.slot_keys).abs().max().item() < 1e-5
    assert (par_out.final_state.slot_vals - st.slot_vals).abs().max().item() < 1e-5
    assert torch.equal(par_out.final_state.slot_valid, st.slot_valid)
    assert torch.equal(par_out.final_state.slot_doc_id, st.slot_doc_id)


def test_episodic_slot_bank_one_shot_overwrite_correction() -> None:
    """Verify Pathway B stores an exact fact, recalls it, then overwrites it in-place on user correction."""
    torch.manual_seed(7)
    cfg = DCPAFlatConfig.flat_micro_v4()
    hip = HippocampusV4DualParallel(cfg).eval()
    P, C = 1, cfg.hip_v4_chunk_size
    d_k, d_v = cfg.hip_v4_slot_dk, cfg.hip_v4_slot_dv

    st = hip.init_state(P)
    k_tungsten = F.normalize(torch.randn((P, d_k)), dim=-1)
    v_blue = F.normalize(torch.randn((P, d_v)), dim=-1) * 3.0
    v_violet = F.normalize(torch.randn((P, d_v)), dim=-1) * 3.0
    # Make v_violet orthogonal to v_blue so we can cleanly detect zero old-value bleed
    v_violet = v_violet - (v_violet * v_blue).sum(dim=-1, keepdim=True) / (v_blue.pow(2).sum(dim=-1, keepdim=True)) * v_blue
    v_violet = F.normalize(v_violet, dim=-1) * 3.0

    doc0 = torch.zeros((P, C), dtype=torch.int32)
    val_all = torch.ones((P, C), dtype=torch.bool)
    next_doc = torch.zeros((P,), dtype=torch.int32)

    # Chunk 0: store (k_tungsten -> v_blue) with high salience
    ck0 = F.normalize(torch.randn((P, C, d_k)), dim=-1)
    cv0 = torch.zeros((P, C, d_v))
    sal0 = torch.full((P, C), 0.05)
    ck0[:, 3] = k_tungsten
    cv0[:, 3] = v_blue
    sal0[:, 3] = 0.99

    s_k, s_v, s_i, s_val, s_doc, ow0 = hip._slot_bank_chunk_write(
        ck0, cv0, sal0, val_all, doc0, st.slot_keys, st.slot_vals, st.slot_imp, st.slot_valid, st.slot_doc_id, next_doc
    )
    assert ow0.item() == 0.0
    slots_after_ch0 = int(s_val.sum().item())

    # Query after Chunk 0 -> should sharply retrieve v_blue
    with torch.no_grad():
        hip.b_sink_ep_sem.fill_(2.0)
        hip.log_temp_ep.fill_(2.8)
    r1 = hip._slot_bank_read(k_tungsten.unsqueeze(1), doc0[:, :1], s_k, s_v, s_val, s_doc, hip.b_sink_ep_sem).squeeze(1)
    assert F.cosine_similarity(r1, v_blue).item() > 0.98

    # Chunk 1: user corrects ("Not blue, it is violet!") -> same key k_tungsten, new value v_violet
    ck1 = F.normalize(torch.randn((P, C, d_k)), dim=-1)
    cv1 = torch.zeros((P, C, d_v))
    sal1 = torch.full((P, C), 0.05)
    ck1[:, 2] = k_tungsten
    cv1[:, 2] = v_violet
    sal1[:, 2] = 0.99

    s_k2, s_v2, s_i2, s_val2, s_doc2, ow1 = hip._slot_bank_chunk_write(
        ck1, cv1, sal1, val_all, doc0, s_k, s_v, s_i, s_val, s_doc, next_doc
    )
    assert ow1.item() > 0.0, "Correction with matching key must trigger in-place overwrite"
    # Slot count increased by at most writes_per_chunk - 1 (the corrected slot was reused in-place!)
    assert int(s_val2.sum().item()) <= slots_after_ch0 + (cfg.hip_v4_writes_per_chunk - 1)

    r2 = hip._slot_bank_read(k_tungsten.unsqueeze(1), doc0[:, :1], s_k2, s_v2, s_val2, s_doc2, hip.b_sink_ep_sem).squeeze(1)
    assert F.cosine_similarity(r2, v_violet).item() > 0.98
    assert abs(F.cosine_similarity(r2, v_blue).item()) < 0.05, "Old value must be cleanly erased on overwrite"


def test_deltanet_one_shot_delta_rule_overwrite_correction() -> None:
    """Verify Pathway A Gated Delta Rule cleanly overwrites old value on same key without blurring."""
    torch.manual_seed(11)
    cfg = DCPAFlatConfig.flat_micro_v4()
    hip = HippocampusV4DualParallel(cfg).eval()
    P, H, C, d_k, d_v = 1, cfg.hip_v4_heads, 4, cfg.hip_v4_dk, cfg.hip_v4_dv

    k_a = F.normalize(torch.randn((P, H, d_k)), dim=-1)
    v_old = F.normalize(torch.randn((P, H, d_v)), dim=-1)
    v_new = F.normalize(torch.randn((P, H, d_v)), dim=-1)
    v_new = v_new - (v_new * v_old).sum(dim=-1, keepdim=True) * v_old
    v_new = F.normalize(v_new, dim=-1)

    k_c = torch.stack([k_a, k_a, k_a, k_a], dim=2)          # [P, H, 4, d_k]
    q_c = torch.stack([k_a, k_a, k_a, k_a], dim=2)
    v_c = torch.stack([v_old, v_new, v_new, v_new], dim=2)  # step 0 writes v_old; step 1 overwrites with v_new
    beta_c = torch.tensor([[[0.99, 0.99, 0.0, 0.0]]]).expand(P, H, C).clone()
    log_g = torch.zeros((P, H, C))
    rst = torch.tensor([[True, False, False, False]])
    val = torch.ones((P, C), dtype=torch.bool)
    doc = torch.zeros((P, C), dtype=torch.int32)
    m0 = torch.zeros((P, H, d_k, d_v))
    bdoc = torch.full((P,), -1, dtype=torch.int32)

    o_c, _, _, _, _, _, _ = hip._delta_chunk_step(k_c, v_c, q_c, beta_c, log_g, rst, val, doc, m0, bdoc)
    # Step 1 reads after step 0 -> recalls v_old
    assert F.cosine_similarity(o_c[:, :, 1], v_old, dim=-1).mean().item() > 0.99
    # Step 2 reads after step 1 overwrite -> recalls v_new with near-zero old-value bleed!
    assert F.cosine_similarity(o_c[:, :, 2], v_new, dim=-1).mean().item() > 0.99
    assert abs(F.cosine_similarity(o_c[:, :, 2], v_old, dim=-1).mean().item()) < 0.05


def test_clause_stride_carrier_causality_and_streaming_parity() -> None:
    torch.manual_seed(42)
    cfg = DCPAFlatConfig.flat_micro_v4()
    R = cfg.carrier_stride  # 4
    P, S, D = 2, 32, cfg.d_concept

    for pin_en, ret_prior in [(False, False), (True, True)]:
        carrier = ContractiveGraphCarrier(cfg, pin_enabled=pin_en, return_prior=ret_prior).eval()
        x = torch.randn((P, S, D))
        seg_valid = torch.ones((P, S), dtype=torch.bool)
        seg_valid[0, 29:] = False
        seg_reset = torch.zeros((P, S), dtype=torch.bool)
        seg_reset[0, 0] = True
        seg_reset[0, 6] = True   # mid-clause reset inside clause 1 (indices 4..7)!
        seg_reset[1, 0] = True
        seg_reset[1, 16] = True  # clause-aligned reset
        pin_t = torch.zeros((P, S), dtype=torch.bool)
        pin_t[0, 2] = True
        unpin_t = torch.zeros((P, S), dtype=torch.bool)
        unpin_t[0, 14] = True

        with torch.no_grad():
            scan = carrier.forward_scan_strided(
                x_seq=x,
                seg_reset=seg_reset,
                seg_valid=seg_valid,
                stride=R,
                seg_pin_trig=pin_t if pin_en else None,
                seg_unpin_trig=unpin_t if pin_en else None,
            )

            # Exact O(1) streaming parity
            cst = carrier.init_clause_stream_state(P)
            s_list, e_list, o_list = [], [], []
            for s in range(S):
                rd = carrier.get_strided_read_state(cst, seg_reset[:, s])
                s_list.append(rd.slots)
                e_list.append(rd.edges)
                o_list.append(rd.occ)
                cst = carrier.step_streaming_strided_absorb(
                    cst,
                    x_in=x[:, s],
                    seg_reset=seg_reset[:, s],
                    seg_valid=seg_valid[:, s],
                    stride=R,
                    pin_trig=pin_t[:, s] if pin_en else None,
                    unpin_trig=unpin_t[:, s] if pin_en else None,
                )

            assert (scan.slots_seq - torch.stack(s_list, dim=1)).abs().max().item() < 1e-5
            assert (scan.edges_seq - torch.stack(e_list, dim=1)).abs().max().item() < 1e-5
            assert (scan.occ_seq - torch.stack(o_list, dim=1)).abs().max().item() < 1e-5
            assert (scan.final_state.slots - cst.carrier_state.slots).abs().max().item() < 1e-5

            # Strict causality check: perturbing segment 10 must NOT affect segments 0..10 (or even 0..11!)
            x_pert = x.clone()
            x_pert[:, 10:] += 5.0
            scan_p = carrier.forward_scan_strided(
                x_seq=x_pert,
                seg_reset=seg_reset,
                seg_valid=seg_valid,
                stride=R,
                seg_pin_trig=pin_t if pin_en else None,
                seg_unpin_trig=unpin_t if pin_en else None,
            )
            assert (scan.slots_seq[:, :11] - scan_p.slots_seq[:, :11]).abs().max().item() == 0.0
            assert (scan.edges_seq[:, :11] - scan_p.edges_seq[:, :11]).abs().max().item() == 0.0


def test_end_to_end_dcpa_v4_streaming_parity_doc_isolation_and_grad_flow() -> None:
    torch.manual_seed(99)
    cfg = DCPAFlatConfig.flat_micro_v4()
    model = DCPAModelFlat(cfg).eval()

    # 1. Exact parallel <-> streaming parity on real UTF-8 text (multi-chunk, multi-clause, zero overflow!)
    sample = "def fib(n): return n\nCode: ZEBRA-409. Fix: TIGER-882! Done."
    raw = torch.tensor(list(sample.encode("utf-8")), dtype=torch.uint8)
    batch = _make_single_doc_batch(raw, lang_id=0, style_id=2, pad_to=cfg.grid_bytes)

    with torch.no_grad():
        par = model(batch, stage="full", hip_enabled=True, return_logits=True)
        tr = model.forward_streaming_sequence(raw, lang_id=0, style_id=2, hip_enabled=True)

    M = int(tr["x1"].shape[0])
    T_real = int(raw.shape[0])
    assert 20 <= M <= cfg.grid_segs, f"Expected 20..{cfg.grid_segs} segments without overflow, got {M}"
    assert torch.equal(par.bridge.spikes[0, :T_real].to(torch.uint8), tr["spikes"])
    assert (par.g1_scan.slots_seq[0, :M].float() - tr["g1_slots"].float()).abs().max().item() < 1e-4
    assert (par.x3[0, :M].float() - tr["x3"].float()).abs().max().item() < 1e-4
    assert (par.g2_scan.slots_seq[0, :M].float() - tr["g2_prior_slots"].float()).abs().max().item() < 1e-4
    assert (par.pred.z_hat[0, :M].float() - tr["z_hat"].float()).abs().max().item() < 1e-4
    assert (par.f_out_seg[0, :M].float() - tr["f_out"].float()).abs().max().item() < 1e-4
    assert (par.pmd.byte_logits[0, :T_real].float() - tr["byte_logits"].float()).abs().max().item() < 1e-4

    # 2. Strict doc isolation in packed 2-doc lane (mid-clause & mid-chunk boundary, same segment grid)
    P, T = 2, cfg.grid_bytes
    x2 = torch.randint(32, 122, (P, T), dtype=torch.uint8)
    split = 110
    doc_id = torch.zeros((P, T), dtype=torch.int32)
    doc_id[:, split:] = 1
    doc_start = torch.zeros((P, T), dtype=torch.bool)
    doc_start[:, 0] = True
    doc_start[:, split] = True
    doc_end = torch.zeros((P, T), dtype=torch.bool)
    doc_end[:, split - 1] = True
    doc_end[:, T - 1] = True
    lw = torch.ones((P, T), dtype=torch.float32)
    meta = torch.tensor([[0, 0, 0], [0, 2, 0], [1, 0, 0], [1, 2, 0]], dtype=torch.int32)
    b_a = StaticGridBatch(x2, doc_id, doc_start, doc_end, lw, meta)
    x2_mod = x2.clone()
    x2_mod[:, :split] = torch.randint(32, 122, (P, split), dtype=torch.uint8)
    b_b = StaticGridBatch(x2_mod, doc_id, doc_start, doc_end, lw, meta)
    spikes = torch.zeros((P, T), dtype=torch.bool)
    spikes[:, 5::6] = True
    spikes[:, split - 1] = True
    spikes[:, T - 1] = True

    with torch.no_grad():
        out_a = model(b_a, stage="full", hip_enabled=True, forced_spikes=spikes, return_logits=True)
        out_b = model(b_b, stage="full", hip_enabled=True, forced_spikes=spikes, return_logits=True)
    # Doc 0 changed heavily, while EVERY byte in doc 1 (`split:`) must have BIT-IDENTICAL logits (0.0 bleed)!
    assert (out_a.pmd.byte_logits[:, :split] - out_b.pmd.byte_logits[:, :split]).abs().max().item() > 1.0
    assert (out_a.pmd.byte_logits[:, split:] - out_b.pmd.byte_logits[:, split:]).abs().max().item() == 0.0

    # 3. Full gradient flow check (including checkpointing!) across both Stage 4 and Stage 5
    model.train()
    for st_mode, use_ckpt in [("hippocampus", False), ("full", True)]:
        model.set_stage_mode(st_mode)
        model.zero_grad(set_to_none=True)
        out = model(b_a, stage=st_mode, hip_enabled=True, use_checkpoint=use_ckpt, return_logits=True)
        assert torch.isfinite(out.loss_total)
        out.loss_total.backward()
        hip_grads = [p.grad for p in model.hippocampus.parameters() if p.requires_grad]
        assert any(g is not None and g.abs().sum().item() > 0.0 for g in hip_grads), f"Zero hip grad in {st_mode}"
        for n, p in model.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad in {n}"


def test_v4_yaml_config_and_export_roundtrip(tmp_path: Path) -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs/v4/dcpa_flat_48m_v4_en.yaml").read_text(encoding="utf-8"))
    cfg = build_flat_config_from_yaml(raw)
    assert cfg.hippocampus_mode == "v4_dual_parallel"
    assert cfg.carrier_stride == 8
    assert cfg.grid_lanes == 64
    assert cfg.grid_bytes == 2048
    assert cfg.grid_segs == 384

    # Verify micro v4 model exports cleanly via export_flat_v3_and_golden
    m_micro = DCPAModelFlat(DCPAFlatConfig.flat_micro_v4())
    paths = export_flat_v3_and_golden(m_micro, tmp_path / "export_v4", hip_enabled=True)
    assert paths["config"].is_file()
    assert paths["weights"].is_file()
    assert (tmp_path / "export_v4" / "golden.safetensors").is_file()


def test_compiled_sgsc_invalid_segments_zero_nan_grads() -> None:
    """Regression test: compiled SGSC with invalid zero-padded segments (`seg_valid == False`) and
    overflow must NEVER produce `0/0` NaN gradients in `w_sem.weight` (or any param) across stages."""
    torch.manual_seed(123)
    cfg = DCPAFlatConfig.flat_micro_v4()
    cfg.grid_lanes = 4
    cfg.grid_bytes = 256
    cfg.grid_segs = 64
    model = DCPAModelFlat(cfg).train()
    model.sgsc = torch.compile(model.sgsc, backend="aot_eager")  # type: ignore[assignment]

    P, T = 4, 256
    x = torch.randint(32, 122, (P, T), dtype=torch.uint8)
    doc_id = torch.zeros((P, T), dtype=torch.int32)
    doc_id[0, 100:180] = 1
    doc_id[0, 180:] = -1
    doc_id[1, :] = 2
    doc_id[2, :] = 3
    doc_id[3, :] = 4
    ds = torch.zeros((P, T), dtype=torch.bool)
    ds[:, 0] = True
    ds[0, 100] = True
    de = torch.zeros((P, T), dtype=torch.bool)
    de[:, -1] = True
    de[0, 99] = True
    de[0, 179] = True
    de[0, -1] = False
    lw = torch.ones((P, T), dtype=torch.float32)
    lw[0, 180:] = 0.0
    dm = torch.zeros((8, 3), dtype=torch.int32)
    batch = StaticGridBatch(x, doc_id, ds, de, lw, dm)

    spikes = torch.zeros((P, T), dtype=torch.bool)
    spikes[0, 7::8] = True
    spikes[1, 7::8] = True
    spikes[2, 1::2] = True   # triggers overflow (> 64 segs)
    spikes[3, 15::16] = True  # leaves 48 invalid slots

    for st in ("sensory", "full"):
        model.set_stage_mode(st)
        model.zero_grad(set_to_none=True)
        out = model(
            batch,
            stage=st,
            hip_enabled=(st == "full"),
            use_checkpoint=True,
            forced_spikes=spikes,
            return_logits=False,
        )
        assert torch.isfinite(out.loss_total)
        out.loss_total.backward()
        bad = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        assert not bad, f"Non-finite grads under compiled SGSC in stage={st}: {bad}"


def test_v4_hot_path_ast_red_lines() -> None:
    """Enforce zero `nonzero`, `repeat_interleave`, `.item()`, `.cpu()`, `.tolist()` in v4 hot paths."""
    forbidden = {"nonzero", "repeat_interleave", "item", "cpu", "tolist"}
    for rel in (
        "dcpa-train-py/dcpa/modules/hippocampus_v4.py",
        "dcpa-train-py/dcpa/modules/graph_carrier.py",
    ):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        hits: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in forbidden:
                hits.append(f"{rel}:{node.lineno}: .{node.attr}()")
        assert not hits, f"Red-line violation in hot path: {hits}"
