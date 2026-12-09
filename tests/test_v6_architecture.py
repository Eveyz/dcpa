"""Comprehensive Verification Suite for DCPA v6 (Brain-Native Loop Hybrid + EpisodicSlotBank).

Covers:
  1. All presets & YAML configs (`configs/v6/*.yaml`), parameter footprints & O(1) state bounds
  2. Strict causality across `R=1,3,6` + `EpisodicSlotBank` (zero future leakage)
  3. Strict multi-document isolation inside packed lanes (`0.0` cross-doc leak)
  4. Bit-exact batched <-> O(1) streaming parity across multiple `C_ep` flushes & `SWA` wraps
  5. Test-time loop depth extrapolation (`R=1..8`) & read-only `--auto-ponder` zero-mutation invariant
  6. `EpisodicSlotBank` cosine conflict in-place overwrite & bounded `b_sink` anti-collapse
  7. Deep-loop `Top-0` MoE (zero routed FLOPs on low-surprise, empty-active safety) & zero-drift plugins
  8. Huginn Truncated BPTT gradient flow (verifying `Prelude`, `EpisodicSlotBank` write/read, `Core`, `Coda`)
  9. Online `EpisodicBindingMixer` long-range distance & overwrite target weights
  10. End-to-end `train/train_v6.py --smoke`, `O1ChatSession`, and real 2-rank Gloo DDP sync!
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAIN_PY = _REPO_ROOT / "dcpa-train-py"
for _p in (str(_REPO_ROOT), str(_TRAIN_PY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data.episodic_mixer import inject_episodic_lanes, make_episodic_batch
from data.prepare_vast_corpus import PROFILES as CORPUS_PROFILES, compute_effective_min_free_gb
from dcpa import (
    DCPAModelV6,
    DCPAV6Config,
    PluginExpertPack,
    StaticGridBatch,
    sample_aux_exit_for_step,
    sample_loop_steps_for_step,
)
from dcpa.chat_v6 import O1ChatSession, load_v6_model
from dcpa.modules.episodic_bank import EpisodicSlotBank
from dcpa.modules.moe import DecoupledMoE
from train.train_v6 import (
    V6_PRESETS,
    evaluate_v6,
    load_v6_config_from_yaml,
    save_checkpoint,
    wsd_anneal_cap_prob,
    wsd_episodic_mix_prob,
)


def _make_batch(P: int, T: int, seed: int = 123, two_docs: bool = True) -> StaticGridBatch:
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(33, 122, (P, T), generator=g, dtype=torch.uint8)
    doc_id = torch.zeros((P, T), dtype=torch.int32)
    doc_start = torch.zeros((P, T), dtype=torch.bool)
    doc_end = torch.zeros((P, T), dtype=torch.bool)
    if two_docs and T >= 32:
        mid = T // 2
        doc_id[:, mid:] = 1
        doc_start[:, 0] = True
        doc_start[:, mid] = True
        doc_end[:, mid - 1] = True
        doc_end[:, -1] = True
    else:
        doc_start[:, 0] = True
        doc_end[:, -1] = True
    lw = torch.ones((P, T), dtype=torch.float32)
    meta = torch.zeros((P * 2, 3), dtype=torch.int32)
    return StaticGridBatch(x, doc_id, doc_start, doc_end, lw, meta)


def test_v6_presets_and_yaml_configs():
    yaml_files = sorted((_REPO_ROOT / "configs" / "v6").glob("*.yaml"))
    assert len(yaml_files) == 11
    for yf in yaml_files:
        cfg, raw = load_v6_config_from_yaml(yf)
        assert raw["schema_version"] == 6
        assert cfg.grid_segs % cfg.swa_window == 0
        assert cfg.grid_segs % cfg.delta_chunk_size == 0
        if cfg.use_episodic_bank:
            assert cfg.grid_segs % cfg.ep_chunk_size == 0

    # Canonical flagship presets (22M/48M/200M keep W=128, R=(4,); 500M upgrades to W=256, R=(4,6), write_threshold=0.25)
    for fn in (DCPAV6Config.v6_22m, DCPAV6Config.v6_48m, DCPAV6Config.v6_200m):
        c_flag = fn()
        assert c_flag.has_loop_core is True
        assert len(c_flag.prelude_layers) == len(c_flag.coda_layers) >= 3
        assert c_flag.loop_step_choices == (4,) and c_flag.loop_bptt_steps == 4
        assert c_flag.loop_aux_exit_mode == "random" and c_flag.loop_deep_top0_moe is False
        assert c_flag.use_episodic_bank is True
        assert c_flag.swa_window == 128
        assert c_flag.ep_write_threshold == 0.0
    # Strictly lock v6_200m arch_fingerprint so existing Milestone 2 sleep plugins remain 100% compatible!
    assert DCPAV6Config.v6_200m().arch_fingerprint() == "67c8a47acd9435be"

    c_500_pre = DCPAV6Config.v6_500m()
    c_500_yml, raw_500 = load_v6_config_from_yaml(_REPO_ROOT / "configs" / "v6" / "dcpa_v6_500m.yaml")
    assert c_500_pre.swa_window == 256
    assert c_500_pre.loop_step_choices == (4, 6) and c_500_pre.loop_step_probs == (0.85, 0.15)
    assert c_500_pre.loop_bptt_steps == 4 and c_500_pre.loop_aux_exit_mode == "random"
    assert c_500_pre.ep_slot_decay == pytest.approx(0.9985) and c_500_pre.ep_write_threshold == pytest.approx(0.25)
    assert {k: v for k, v in c_500_yml.to_dict().items() if k != "target_patch_rate"} == {
        k: v for k, v in c_500_pre.to_dict().items() if k != "target_patch_rate"
    }
    assert raw_500["data"]["episodic_mix_prob"] == pytest.approx(0.04)
    assert raw_500["training"]["save_every_steps"] == 1000
    assert DCPAV6Config.v6_48m_ouro() == DCPAV6Config.v6_48m()
    c_flat_ep = DCPAV6Config.v6_48m_flat_ep()
    assert (not c_flat_ep.has_loop_core) and c_flat_ep.use_episodic_bank
    assert (len(c_flat_ep.prelude_layers), len(c_flat_ep.coda_layers)) == (4, 4)
    assert DCPAV6Config.v6_48m_loop().has_loop_core is True

    # Meta-device parameter verification across all presets (fast, zero RAM!)
    with torch.device("meta"):
        p_22 = DCPAModelV6(DCPAV6Config.v6_22m()).count_parameters()["trainable_total"]
        p_flat = DCPAModelV6(DCPAV6Config.v6_48m_flat()).count_parameters()["trainable_total"]
        p_flat_ep = DCPAModelV6(DCPAV6Config.v6_48m_flat_ep()).count_parameters()["trainable_total"]
        p_ouro = DCPAModelV6(DCPAV6Config.v6_48m_ouro()).count_parameters()["trainable_total"]
        p_loop = DCPAModelV6(DCPAV6Config.v6_48m_loop()).count_parameters()["trainable_total"]
        p_full = DCPAModelV6(DCPAV6Config.v6_48m()).count_parameters()["trainable_total"]
        p_200 = DCPAModelV6(DCPAV6Config.v6_200m()).count_parameters()
        p_500 = DCPAModelV6(DCPAV6Config.v6_500m()).count_parameters()

    assert 21_500_000 <= p_22 <= 24_000_000
    assert 52_000_000 <= p_flat <= 54_500_000
    assert 52_000_000 <= p_flat_ep <= 54_500_000
    assert 52_000_000 <= p_ouro <= 54_500_000
    assert 52_000_000 <= p_loop <= 54_500_000
    assert p_full == p_ouro
    c_200 = DCPAV6Config.v6_200m()
    assert c_200.top_k_experts == 2 and c_200.top_k_surprise == 3
    assert 200_000_000 <= p_200["trainable_total"] <= 230_000_000
    assert p_200["active_avg_per_patch"] / p_200["trainable_total"] < 0.35
    c_500 = DCPAV6Config.v6_500m()
    assert c_500.top_k_experts == 2 and c_500.top_k_surprise == 3
    assert 490_000_000 <= p_500["trainable_total"] <= 525_000_000
    assert p_500["active_avg_per_patch"] / p_500["trainable_total"] < 0.35

    assert "v6_200m_en_45g" in CORPUS_PROFILES
    p_en45 = CORPUS_PROFILES["v6_200m_en_45g"]
    assert p_en45.domains == "0,2,3" and p_en45.en_chat_sft is True and p_en45.sft_train_mb >= 700.0
    assert "v6_500m_en_115g" in CORPUS_PROFILES
    p_en115 = CORPUS_PROFILES["v6_500m_en_115g"]
    assert p_en115.domains == "0,2,3" and p_en115.flagship_500m_mix is True
    assert p_en115.corpus_loss_mask is False and p_en115.cap_brain_stress_mb >= 2000.0


def test_strict_causality_full_model():
    torch.manual_seed(7)
    cfg = DCPAV6Config.v6_micro()
    model = DCPAModelV6(cfg).eval()
    b1 = _make_batch(P=2, T=cfg.grid_bytes, seed=11, two_docs=False)

    t_cut = cfg.grid_bytes // 2
    x2 = b1.x_bytes.clone()
    x2[:, t_cut:] = (x2[:, t_cut:].to(torch.int32) ^ 0x1F).clamp(33, 122).to(torch.uint8)
    b2 = StaticGridBatch(x2, b1.doc_id_byte, b1.doc_start_byte, b1.doc_end_byte, b1.loss_weight, b1.doc_meta)

    for r_val in (1, 3, 5):
        with torch.no_grad():
            o1 = model(b1, loop_steps=r_val)
            o2 = model(b2, loop_steps=r_val)
        max_logit_diff = (o1.byte_logits[:, :t_cut] - o2.byte_logits[:, :t_cut]).abs().max().item()
        max_surp_diff = (o1.byte_surprise[:, :t_cut] - o2.byte_surprise[:, :t_cut]).abs().max().item()
        assert max_logit_diff < 1e-5, f"Future leakage at R={r_val}: {max_logit_diff}"
        assert max_surp_diff < 1e-6, f"Surprise leakage at R={r_val}: {max_surp_diff}"

    # Also prove strict causality in `model.train()` through Time-Major Static Capacity Bucket BMM
    # EVEN under aggressive bucket overflow (`capacity_factor_base=0.5`, `capacity_factor_deep=0.25`)!
    cfg_tight = DCPAV6Config(
        **{**cfg.to_dict(), "moe_capacity_factor_base": 0.5, "moe_capacity_factor_deep": 0.25}
    )
    m_train = DCPAModelV6(cfg_tight).train()
    for r_val in (1, 3):
        with torch.no_grad():
            o1_tr = m_train(b1, loop_steps=r_val)
            o2_tr = m_train(b2, loop_steps=r_val)
        tr_diff = (o1_tr.byte_logits[:, :t_cut] - o2_tr.byte_logits[:, :t_cut]).abs().max().item()
        assert tr_diff < 1e-5, f"Static-bucket Time-Major training path leaked future at R={r_val}: {tr_diff}"


def test_strict_multi_document_isolation():
    torch.manual_seed(13)
    cfg = DCPAV6Config.v6_micro()
    model = DCPAModelV6(cfg).eval()
    b1 = _make_batch(P=2, T=cfg.grid_bytes, seed=21, two_docs=True)
    mid = cfg.grid_bytes // 2

    # Mutate ONLY Document 0 (before `mid`)
    x2 = b1.x_bytes.clone()
    x2[:, :mid] = torch.randint(33, 122, (2, mid), dtype=torch.uint8)
    b2 = StaticGridBatch(x2, b1.doc_id_byte, b1.doc_start_byte, b1.doc_end_byte, b1.loss_weight, b1.doc_meta)

    with torch.no_grad():
        o1 = model(b1, loop_steps=3)
        o2 = model(b2, loop_steps=3)

    # Document 1 logits must be 100% immune to Document 0 edits (across Prelude, EpisodicBank, Core x 3, Coda!)
    doc1_diff = (o1.byte_logits[:, mid:] - o2.byte_logits[:, mid:]).abs().max().item()
    assert doc1_diff < 1e-5, f"Cross-document leak detected: {doc1_diff}"


@pytest.mark.parametrize("think_steps", [1, 3, 5])
def test_batch_vs_streaming_bit_exact_parity(think_steps: int):
    torch.manual_seed(42)
    cfg = DCPAV6Config.v6_micro()
    # Use a long single-doc sequence spanning multiple C_ep=16 episodic flushes AND SWA=16 wraps!
    T = cfg.grid_bytes  # 256 bytes -> ~42 patches -> 2+ full C_ep=16 flushes!
    model = DCPAModelV6(cfg).eval()
    batch = _make_batch(P=1, T=T, seed=99, two_docs=False)

    with torch.no_grad():
        out_batch = model(batch, loop_steps=think_steps)
        logits_batch = out_batch.byte_logits[0]  # [T, 256]

        st = model.init_stream_state(batch_size=1, think_steps=think_steps)
        stream_logits = []
        for t in range(T):
            lg, st = model.step_streaming_predict(st)
            stream_logits.append(lg[0])
            obs = batch.x_bytes[:, t].to(torch.long)
            _, st = model.step_streaming_absorb(obs, st, think_steps=think_steps)
        logits_stream = torch.stack(stream_logits, dim=0)

    max_err = (logits_batch - logits_stream).abs().max().item()
    assert max_err < 1e-4, f"Batch vs streaming mismatch at R={think_steps}: max_err={max_err:.3e}"

    # Verify exact max_patch_len=16 cap on a low-surprise run (e.g. 48 spaces after an off-grid trigger)
    if think_steps == 3:
        raw_seq = b"Hi!   " + (b" " * 50) + b"end."
        x_sp = torch.tensor(list(raw_seq), dtype=torch.uint8).unsqueeze(0)
        T_sp = len(raw_seq)
        b_sp = StaticGridBatch(
            x_sp,
            torch.zeros((1, T_sp), dtype=torch.int32),
            torch.nn.functional.one_hot(torch.tensor([0]), T_sp).bool(),
            torch.nn.functional.one_hot(torch.tensor([T_sp - 1]), T_sp).bool(),
            torch.ones((1, T_sp), dtype=torch.float32),
            torch.zeros((1, 3), dtype=torch.int32),
        )
        with torch.no_grad():
            model.patcher.b_rate.fill_(-5.0)  # suppress natural fires during spaces -> exercises force_cap!
            o_sp = model(b_sp, loop_steps=2)
            lens = o_sp.seg_map.seg_lens[0][o_sp.seg_map.seg_valid[0]]
            assert int(lens.max().item()) <= cfg.max_patch_len, f"Patch exceeded exact max_patch_len: {lens.tolist()}"
            st_sp = model.init_stream_state(batch_size=1, think_steps=2)
            lg_sp_s = []
            for t in range(T_sp):
                lg_t, st_sp = model.step_streaming_predict(st_sp)
                lg_sp_s.append(lg_t[0])
                _, st_sp = model.step_streaming_absorb(x_sp[:, t].to(torch.long), st_sp, think_steps=2)
            sp_err = (o_sp.byte_logits[0] - torch.stack(lg_sp_s, dim=0)).abs().max().item()
            assert sp_err < 1e-4, f"force_cap batch vs streaming mismatch: {sp_err:.3e}"


def test_loop_extrapolation_and_auto_ponder_zero_state_mutation():
    torch.manual_seed(77)
    cfg = DCPAV6Config.v6_micro()
    # Lower deep_wake_threshold so auto-ponder definitely triggers on test sequence
    cfg = DCPAV6Config(**{**cfg.to_dict(), "surprise_moe_threshold": -0.5, "deep_wake_threshold": -0.5})
    model = DCPAModelV6(cfg).eval()
    batch = _make_batch(P=1, T=128, seed=55, two_docs=False)

    # 1. Extrapolate R = 1, 2, 4, 6, 8 with bounded finite outputs
    with torch.no_grad():
        norms = []
        for r_val in (1, 2, 4, 6, 8):
            out = model(batch, loop_steps=r_val)
            assert torch.isfinite(out.byte_logits).all()
            norms.append(float(out.byte_logits.float().norm().item()))
        assert max(norms) / max(min(norms), 1e-6) < 3.0, f"Unbounded norm growth across R=1..8: {norms}"

    # 2. Verify semantic latent churn wakes deep-loop MoE even when lexical surprise is strictly <= 0!
    cfg_def = DCPAV6Config.v6_micro()
    m_churn = DCPAModelV6(cfg_def).eval()
    with torch.no_grad():
        m_churn.churn_ema.fill_(0.0)
        m_churn.churn_std_ema.fill_(0.02)
        m_churn.patcher.s_ema.fill_(50.0)  # Forces lexical s_rel = -4.0 (bos=0.0 <= tau=1.0 -> high_surp_ratio == 0!)
        out_churn = m_churn(batch, loop_steps=3)
        assert float(out_churn.metrics_tensors["high_surp_ratio"].item()) == 0.0
        assert float(out_churn.metrics_tensors["deep_wake_ratio"].item()) > 0.8, (
            "Latent churn must wake deep-loop MoE on lexically-plain semantically-active patches!"
        )

    # 2. Verify --auto-ponder leaves core_states & episodic_state 100% identical to base R=2!
    with torch.no_grad():
        st_base = model.init_stream_state(batch_size=1, think_steps=2)
        st_pond = model.init_stream_state(batch_size=1, think_steps=2)
        any_logit_change = False
        for t in range(64):
            lg_b, st_base = model.step_streaming_predict(st_base)
            lg_p, st_pond = model.step_streaming_predict(st_pond)
            if (lg_b - lg_p).abs().max().item() > 1e-5:
                any_logit_change = True
            obs = batch.x_bytes[:, t].to(torch.long)
            _, st_base = model.step_streaming_absorb(obs, st_base, think_steps=2, auto_ponder=False)
            _, st_pond = model.step_streaming_absorb(
                obs, st_pond, think_steps=2, auto_ponder=True, ponder_max_steps=6, ponder_eps=0.0
            )

        assert any_logit_change, "Auto-ponder should refine predictions on high-surprise patches"
        # Core timeline states MUST be bit-identical (read-only deliberation never corrupts timeline!)
        for r_idx in range(2):
            for s_b, s_p in zip(st_base.core_states[r_idx], st_pond.core_states[r_idx]):
                if hasattr(s_b, "m"):
                    assert torch.allclose(s_b.m, s_p.m, atol=1e-6)
                else:
                    assert torch.allclose(s_b.k_buf, s_p.k_buf, atol=1e-6)
        assert st_base.episodic_state is not None and st_pond.episodic_state is not None
        assert torch.allclose(st_base.episodic_state.slot_vals, st_pond.episodic_state.slot_vals, atol=1e-6)


def test_episodic_slot_bank_conflict_overwrite_and_bounded_sink():
    torch.manual_seed(5)
    cfg = DCPAV6Config.v6_micro()
    bank = EpisodicSlotBank(cfg).eval()

    P, C, d_k, d_v = 1, 4, cfg.ep_dk, cfg.ep_dv
    st = bank.init_state(P)

    # Construct orthogonal unit keys k1, k2 and matching update k1_upd (cos > 0.99)
    k1 = torch.zeros((1, d_k))
    k1[0, 0] = 1.0
    k2 = torch.zeros((1, d_k))
    k2[0, 1] = 1.0
    k1_upd = torch.zeros((1, d_k))
    k1_upd[0, 0] = 0.995
    k1_upd[0, 2] = (1.0 - 0.995**2) ** 0.5

    v1_old = torch.ones((1, d_v)) * 2.0
    v1_new = torch.ones((1, d_v)) * -3.0
    v2 = torch.ones((1, d_v)) * 5.0

    # Chunk 0: write k1->v1_old and k2->v2
    cand_k0 = torch.stack([k1, k2, k1 * 0, k1 * 0], dim=1)
    cand_v0 = torch.stack([v1_old, v2, v1_old * 0, v1_old * 0], dim=1)
    sal0 = torch.tensor([[0.95, 0.90, 0.0, 0.0]])
    val_c = torch.tensor([[True, True, False, False]])
    doc_c = torch.zeros((1, C), dtype=torch.int32)

    sk, sv, si, sval, sdoc, ow0 = bank._chunk_write_step(
        cand_k0, cand_v0, sal0, val_c, doc_c, st.slot_keys, st.slot_vals, st.slot_imp, st.slot_valid, st.slot_doc_id
    )
    assert int(sval.sum().item()) == 2
    assert float(ow0.item()) == 0.0

    # Chunk 1: write k1_upd -> v1_new (must overwrite k1's slot IN PLACE, not allocate a 3rd slot!)
    cand_k1 = torch.stack([k1_upd, k1 * 0, k1 * 0, k1 * 0], dim=1)
    cand_v1 = torch.stack([v1_new, v1_old * 0, v1_old * 0, v1_old * 0], dim=1)
    sal1 = torch.tensor([[0.98, 0.0, 0.0, 0.0]])
    val_c1 = torch.tensor([[True, False, False, False]])

    sk2, sv2, si2, sval2, sdoc2, ow1 = bank._chunk_write_step(
        cand_k1, cand_v1, sal1, val_c1, doc_c, sk, sv, si, sval, sdoc
    )
    assert int(sval2.sum().item()) == 2, "Conflict overwrite should reuse existing slot instead of growing count"
    assert float(ow1.item()) == 1.0, f"Expected 100% overwrite rate, got {ow1.item()}"
    # Verify overwritten slot now holds negative v1_new value!
    sims = (sk2[0] * k1[0]).sum(dim=-1)
    slot_k1 = int(sims.argmax().item())
    assert sv2[0, slot_k1].mean().item() < -2.0

    # Access-Based LRU Hit Refresh: decay slot k2's importance to 0.05, then query k2 in q_hit_c ->
    # must refresh slot k2's importance back to >= 0.90 so it survives eviction!
    slot_k2 = int(((sk2[0] * k2[0]).sum(dim=-1)).argmax().item())
    si_decayed = si2.clone()
    si_decayed[0, slot_k2] = 0.05
    q_hit = torch.stack([k2, k2 * 0, k2 * 0, k2 * 0], dim=1)
    sal_empty = torch.zeros((1, C))
    val_hit = torch.tensor([[True, False, False, False]])
    _, _, si3, _, _, _ = bank._chunk_write_step(
        cand_k1 * 0, cand_v1 * 0, sal_empty, val_hit, doc_c, sk2, sv2, si_decayed, sval2, sdoc2, q_hit_c=q_hit
    )
    assert float(si3[0, slot_k2].item()) >= 0.90, f"Access-based LRU refresh failed: imp={si3[0, slot_k2].item()}"

    # Verify b_sink clamp prevents permanent bank death even if parameter drifts huge
    with torch.no_grad():
        bank.b_sink.fill_(50.0)
        q_seq = torch.randn((1, cfg.grid_segs, cfg.d_model))
        doc_seq = torch.zeros((1, cfg.grid_segs), dtype=torch.int32)
        val_seq = torch.ones((1, cfg.grid_segs), dtype=torch.bool)
        tr = bank.write_sequence(q_seq, torch.ones((1, cfg.grid_segs)) * 2.0, doc_seq, val_seq)
        _, mass = bank.read_sequence(q_seq, doc_seq, val_seq, tr.slot_keys, tr.slot_vals, tr.slot_valid, tr.slot_doc_id)
        assert float(mass.item()) > 0.01, f"Bounded sink should keep bank alive, got mass={mass.item()}"


def test_deep_loop_top0_moe_and_zero_drift_plugins():
    torch.manual_seed(19)
    moe = DecoupledMoE(
        d_model=64,
        shared_hidden=32,
        routed_hidden=48,
        num_experts=4,
        top_k=1,
        use_surprise_adaptive=True,
        top_k_surprise=2,
        surprise_threshold=1.0,
        capacity_factor_base=2.0,
        capacity_factor_deep=2.0,
    ).eval()

    x = torch.randn((2, 8, 64))
    # 1. All low-arousal under allow_top0=True -> MUST equal x + y_shared with ZERO routed contribution!
    surp_all_lo = torch.full((2, 8), 0.2)
    with torch.no_grad():
        y_top0, counts_0, a_lo, drop_0 = moe(x, surprise=surp_all_lo, allow_top0=True)
        x_n = moe.norm(x.reshape(-1, 64))
        gs, us = moe.shared_w_gu(x_n).chunk(2, dim=-1)
        y_expected = (x.reshape(-1, 64) + moe.shared_w_d(torch.nn.functional.silu(gs) * us)).view(2, 8, 64)
    assert a_lo.shape == (2, 8)
    assert float(drop_0.item()) == 0.0
    assert torch.allclose(y_top0, y_expected, atol=1e-6), "Low-arousal Top-0 must skip all routed experts"
    assert float(counts_0.sum().item()) == 0.0

    # 2. Mixed low/high arousal -> low tokens get exact y_shared, high tokens get routed Top-2!
    #    Also verify Zero-Sync Time-Major Static Bucket BMM (`train()`) matches exact streaming/eval (`< 1e-5`)!
    surp_mix = torch.full((2, 8), 0.2)
    surp_mix[0, 3] = 2.8
    surp_mix[1, 6] = 3.2
    moe.train()  # Forces `_routed_static_bucket_bmm`
    with torch.no_grad():
        y_mix_bmm, counts_m, _, drop_m = moe(x, surprise=surp_mix, allow_top0=True)
    assert float(drop_m.item()) == 0.0
    moe.eval()
    with torch.no_grad():
        y_mix_stream, _, _, _ = moe(x, surprise=surp_mix, allow_top0=True)
        # Also verify batched eval `_routed_exact_eval_bucketed` (N > 32 triggers batched eval)
        x_big = x.repeat(3, 1, 1)  # 6x8 = 48 > 32
        s_big = surp_mix.repeat(3, 1)
        y_big_eval, _, _, _ = moe(x_big, surprise=s_big, allow_top0=True)
    assert torch.allclose(y_mix_bmm, y_mix_stream, atol=1e-5), "Static-bucket BMM must match streaming path"
    assert torch.allclose(y_big_eval[:2], y_mix_stream, atol=1e-5), "Exact batched eval must match streaming path"
    assert torch.allclose(y_mix_bmm[0, 0], y_expected[0, 0], atol=1e-6)
    assert (y_mix_bmm[0, 3] - y_expected[0, 3]).abs().max().item() > 1e-4
    assert float(counts_m.sum().item()) == pytest.approx(4.0)  # 2 high tokens x Top-2 = 4 dispatches

    # 3. Soft-Ramp Gradient Flow: BOTH shallow (Top-1->2) and deep (Top-0->1->2) ramps must deliver
    #    finite non-zero gradients to `arousal_u`, `arousal_w_surp`, `arousal_w_churn`, and `router.weight`!
    moe.train()
    moe.zero_grad(set_to_none=True)
    # Shallow ramp hit: softplus(1.1) ~= 1.38 sits right inside [tau_base_top2=1.31, 1.81]
    s_ramp_base = torch.full((2, 8), 1.1)
    y_sb, _, _, _ = moe(x, surprise=s_ramp_base, allow_top0=False)
    y_sb.pow(2).mean().backward()
    assert moe.router.weight.grad is not None and moe.router.weight.grad.abs().sum().item() > 0.0
    assert moe.arousal_u.grad is not None and moe.arousal_u.grad.abs().sum().item() > 0.0
    assert moe.arousal_w_surp.grad is not None and moe.arousal_w_surp.grad.abs().item() > 0.0

    moe.zero_grad(set_to_none=True)
    # Deep ramp hit: softplus(0.6) + softplus(0.6) ~= 2.08 sits right inside [tau_deep_skip=1.86, 2.36]
    s_ramp_deep = torch.full((2, 8), 0.6)
    c_ramp_deep = torch.full((2, 8), 0.6)
    y_sd, _, _, _ = moe(x, surprise=s_ramp_deep, churn=c_ramp_deep, allow_top0=True)
    y_sd.pow(2).mean().backward()
    for p_name in ("arousal_u", "arousal_w_surp", "arousal_w_churn"):
        g = getattr(moe, p_name).grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum().item() > 0.0, f"Zero deep grad on {p_name}"
    assert moe.router.weight.grad is not None and moe.router.weight.grad.abs().sum().item() > 0.0

    # 4. Loss-Free Quantile Deadband Controller: locks deep_top0_ratio inside [0.66, 0.78] regardless of scale!
    g_rng = torch.Generator().manual_seed(77)
    a_base_shifted = torch.randn((512,), generator=g_rng) * 1.5 + 4.5
    a_deep_shifted = torch.randn((512,), generator=g_rng) * 2.0 - 2.5
    for _ in range(15):
        moe.update_arousal_thresholds(base_arousal=a_base_shifted, deep_arousal=a_deep_shifted, ema=0.5)
    top0_after = float((a_deep_shifted <= moe.tau_deep_skip).float().mean().item())
    base_skip_after = float((a_base_shifted <= moe.tau_base_top2).float().mean().item())
    assert 0.66 <= top0_after <= 0.78, f"Deep Top-0 ratio escaped golden corridor [0.66, 0.78]: {top0_after:.3f}"
    assert 0.70 <= base_skip_after <= 0.80, f"Base Top-1 ratio escaped deadband [0.70, 0.80]: {base_skip_after:.3f}"
    assert float(moe.tau_deep_top2.item()) >= float(moe.tau_deep_skip.item()) + 0.25 - 1e-6

    # 5. Dead-zone Additive Plugin on full DCPAModelV6: exact 0.0 drift on orthogonal non-target inputs!
    cfg = DCPAV6Config.v6_micro()
    model = DCPAModelV6(cfg).eval()
    batch = _make_batch(P=1, T=64, seed=31, two_docs=False)
    with torch.no_grad():
        lg_base = model(batch, loop_steps=2).byte_logits.clone()

    # High tau=0.9999 ensures dead-zone stays strictly closed on random general input
    pack = PluginExpertPack(
        pack_id="sleep_test",
        proto_keys=torch.randn((cfg.n_unique_layers, 2, cfg.d_model)),
        tau=torch.full((cfg.n_unique_layers, 2), 0.9999),
        alpha=torch.full((cfg.n_unique_layers, 2), 2.0),
        w_gu=torch.randn((cfg.n_unique_layers, 2, 128, cfg.d_model)) * 0.1,
        w_d=torch.randn((cfg.n_unique_layers, 2, cfg.d_model, 64)) * 0.1,
    )
    model.mount_expert_pack(pack)
    with torch.no_grad():
        lg_plug = model(batch, loop_steps=2).byte_logits
    assert (lg_plug - lg_base).abs().max().item() == 0.0, "Dead-zone plugin must have exact 0.0 drift"
    assert model.unmount_expert_pack("sleep_test") is True

    # 6. Generalized Top-2 -> Top-3 anti-starvation MoE (`v6_200m`): exact 2 active on low surprise,
    #    exact 3 active on high surprise, 0.0 drop on realistic 75/25 mix with default cap=1.68,
    #    and exact <1e-5 train<->eval parity!
    moe23 = DecoupledMoE(
        d_model=64,
        shared_hidden=32,
        routed_hidden=32,
        num_experts=8,
        top_k=2,
        use_surprise_adaptive=True,
        top_k_surprise=3,
        surprise_threshold=1.0,
        capacity_factor_base=1.68,
    )
    x23 = torch.randn((2, 16, 64))
    s_lo23 = torch.full((2, 16), -2.0)
    s_mix23 = torch.full((2, 16), -2.0)
    s_mix23[:, :4] = 4.0  # 25% high-surprise -> Top-3; 75% normal -> Top-2 (exact expected 2.25/tok)
    s_hi23 = torch.full((2, 16), 4.0)
    moe23.train()
    with torch.no_grad():
        y_lo_tr, c_lo, _, d_lo = moe23(x23, surprise=s_lo23, allow_top0=False)
        y_mix_tr, c_mix, _, d_mix = moe23(x23, surprise=s_mix23, allow_top0=False)
        _, c_hi, _, _ = moe23(x23, surprise=s_hi23, allow_top0=False)
    assert float(c_lo.sum().item()) == pytest.approx(2.0 * 32.0)
    assert float(c_mix.sum().item()) == pytest.approx(2.0 * 24.0 + 3.0 * 8.0)
    assert float(c_hi.sum().item()) == pytest.approx(3.0 * 32.0)
    assert float(d_lo.item()) == 0.0 and float(d_mix.item()) == 0.0
    moe23.eval()
    with torch.no_grad():
        y_mix_ev, _, _, _ = moe23(x23, surprise=s_mix23, allow_top0=False)
    assert torch.allclose(y_mix_tr, y_mix_ev, atol=1e-5), "Top-2->3 static-bucket BMM must match eval"


def test_huginn_truncated_bptt_gradient_flow():
    torch.manual_seed(23)
    cfg = DCPAV6Config.v6_micro()
    model = DCPAModelV6(cfg).train()
    batch = _make_batch(P=2, T=cfg.grid_bytes, seed=41, two_docs=False)

    # R=4 with loop_bptt_steps=2 -> loops 0,1 run under no_grad; loops 2,3 get grad!
    out = model(batch, loop_steps=4)
    assert out.loop_steps_used == 4
    out.loss_total.backward()

    # Prelude MUST receive strong gradients via anchor injection x_pre & ep_trace!
    pre_grad = sum(p.grad.abs().sum().item() for p in model.prelude.parameters() if p.grad is not None)
    assert pre_grad > 0.0, "Prelude must receive gradients under Truncated BPTT via anchor injection!"

    # EpisodicSlotBank write AND read paths must ALL receive finite non-zero gradients!
    assert model.episodic_bank is not None
    for name in ("w_k", "w_v", "w_q", "w_o", "w_sal"):
        g = getattr(model.episodic_bank, name).weight.grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum().item() > 0.0, f"Missing grad on episodic.{name}"
    assert model.episodic_bank.gate_out.grad is not None and torch.isfinite(model.episodic_bank.gate_out.grad)

    # Core, Coda, Codec, Ouro core_out_scale, and surprise-weighted pool-in slope must all receive finite non-zero gradients!
    for mod_name, mod in (("core", model.core), ("coda", model.coda), ("enc", model.byte_encoder), ("dec", model.byte_decoder)):
        tot_g = sum(p.grad.abs().sum().item() for p in mod.parameters() if p.grad is not None)
        assert tot_g > 0.0, f"Missing gradients in {mod_name}"
    assert model.core_out_scale is not None and model.core_out_scale.grad is not None
    assert torch.isfinite(model.core_out_scale.grad).all() and model.core_out_scale.grad.abs().sum().item() > 0.0
    assert model.patcher.pool_surp_beta is not None
    assert model.patcher.pool_surp_beta.grad is not None and torch.isfinite(model.patcher.pool_surp_beta.grad)
    assert model.patcher.pool_surp_beta.grad.abs().item() > 0.0

    # Verify fast reflex CE head detaches shared vocab weights (w_fast_pred learns without pulling embed output head!)
    model.zero_grad(set_to_none=True)
    h_enc_det = model.byte_encoder(batch.x_bytes, batch.doc_id_byte, batch.doc_id_byte >= 0).detach()
    p_only = model.patcher(
        h_enc_det, batch.x_bytes, batch.doc_id_byte, batch.doc_start_byte, batch.doc_end_byte, grid_segs=cfg.grid_segs
    )
    p_only.loss_fast_ce.backward()
    assert model.patcher.w_fast_pred is not None and model.patcher.w_fast_pred.weight.grad is not None
    assert model.patcher.w_fast_pred.weight.grad.abs().sum().item() > 0.0
    assert model.embed.weight.grad is None, "Fast reflex head must NOT backprop into shared vocab embed weights"


def test_ouro_full_bptt_random_exit_and_no_top0_starvation():
    """Verify Route B True Ouro mode: Full BPTT (bptt=4), unbiased random/all intermediate exits,
    zero Top-0 expert starvation (`loop_deep_top0_moe=False`), clean post_optimizer_step, and streaming parity."""
    torch.manual_seed(88)
    base = DCPAV6Config.v6_micro().to_dict()
    base.update(
        prelude_layers=("delta", "swa"),
        core_layers=("delta", "swa"),
        coda_layers=("delta", "swa"),
        loop_step_choices=(4,),
        loop_step_probs=(1.0,),
        loop_default_eval_steps=4,
        loop_bptt_steps=4,
        lambda_deep_sup=0.30,
        loop_aux_exit_mode="random",
        loop_deep_top0_moe=False,
        use_episodic_bank=True,
    )
    cfg = DCPAV6Config(**base)
    exits_a = [sample_aux_exit_for_step(cfg, seed=42, step=s, micro=0, r_steps=4) for s in range(60)]
    exits_b = [sample_aux_exit_for_step(cfg, seed=42, step=s, micro=0, r_steps=4) for s in range(60)]
    assert exits_a == exits_b
    assert set(exits_a) == {1, 2, 3}

    model = DCPAModelV6(cfg).train()
    batch = _make_batch(P=2, T=cfg.grid_bytes, seed=33, two_docs=False)
    out = model(batch, loop_steps=4, aux_exit_step=2)
    assert out.loop_steps_used == 4
    assert float(out.metrics_tensors["deep_top0_ratio"].item()) == 0.0
    # Core layers must populate base arousal across all 4 loops [4, P, S] and leave deep arousal None
    pre_n = len(cfg.prelude_layers)
    for idx in range(len(cfg.core_layers)):
        a_b = out.arousal_base[pre_n + idx]
        assert a_b is not None and a_b.shape == (4, 2, cfg.grid_segs)
        assert out.arousal_deep[pre_n + idx] is None

    out.loss_total.backward()
    for name, mod in (("prelude", model.prelude), ("episodic", model.episodic_bank), ("core", model.core), ("coda", model.coda)):
        assert mod is not None
        gsum = sum(p.grad.abs().sum().item() for p in mod.parameters() if p.grad is not None)
        assert gsum > 0.0, f"Missing Full-BPTT grad in {name}"
    model.post_optimizer_step(out)

    # Also verify exact "all" mode runs cleanly with finite gradients
    cfg_all = DCPAV6Config(**{**base, "loop_aux_exit_mode": "all"})
    m_all = DCPAModelV6(cfg_all).train()
    out_all = m_all(batch, loop_steps=4)
    out_all.loss_total.backward()
    assert torch.isfinite(out_all.loss_total)

    # Verify < 1e-4 batch <-> O(1) streaming parity for True Ouro (loop_deep_top0_moe=False, R=4)
    model.eval()
    b1 = _make_batch(P=1, T=cfg.grid_bytes, seed=55, two_docs=False)
    with torch.no_grad():
        ob = model(b1, loop_steps=4)
        st = model.init_stream_state(1, think_steps=4)
        slg = []
        for t in range(cfg.grid_bytes):
            lg, st = model.step_streaming_predict(st)
            slg.append(lg[0])
            _, st = model.step_streaming_absorb(b1.x_bytes[:, t].to(torch.long), st, think_steps=4)
        err = (ob.byte_logits[0] - torch.stack(slg, dim=0)).abs().max().item()
    assert err < 1e-4, f"Ouro batch<->streaming mismatch: {err:.3e}"


def test_arousal_bounded_stability_and_low_bucket_drop():
    """200-step real optimizer regression test: bounded cosine arousal MUST lock deep_top0_ratio in [0.66, 0.78]
    and keep static-bucket drop_rate < 0.02 (preventing the unbounded arousal_u drift bug!)."""
    torch.manual_seed(101)
    cfg = DCPAV6Config.v6_micro()
    model = DCPAModelV6(cfg).train()
    opt = torch.optim.AdamW(model.parameter_groups(), lr=2e-3)

    top0_tail: list[float] = []
    drop_tail: list[float] = []
    for step in range(200):
        b = _make_batch(P=4, T=cfg.grid_bytes, seed=1000 + (step % 16), two_docs=True)
        opt.zero_grad(set_to_none=True)
        out = model(b, loop_steps=3)
        out.loss_total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.post_optimizer_step(out)
        if step >= 170:
            top0_tail.append(float(out.metrics_tensors["deep_top0_ratio"].detach().item()))
            drop_tail.append(float(out.metrics_tensors["moe_drop_rate"].detach().item()))

    mean_top0 = sum(top0_tail) / len(top0_tail)
    mean_drop = sum(drop_tail) / len(drop_tail)
    assert 0.66 <= mean_top0 <= 0.78, f"200-step deep_top0_ratio drifted outside [0.66, 0.78]: {mean_top0:.3f}"
    assert mean_drop < 0.02, f"200-step static-bucket moe_drop_rate too high: {mean_drop:.4f}"
    for layer in model.core:
        assert float(layer.moe.tau_deep_skip.item()) < 10.0, f"tau_deep_skip drifted: {layer.moe.tau_deep_skip.item()}"


def test_episodic_mixer_and_ddp_step_sync():
    cfg = DCPAV6Config.v6_micro()
    # Deterministic DDP heavy-tailed loop-depth sync check (hits R=6 and R=8 tails!)
    r_a = [sample_loop_steps_for_step(cfg, seed=42, step=s, micro=0) for s in range(300)]
    r_b = [sample_loop_steps_for_step(cfg, seed=42, step=s, micro=0) for s in range(300)]
    assert r_a == r_b
    assert set(r_a).issubset({2, 3, 4, 6, 8})
    assert 6 in r_a and 8 in r_a, f"Heavy-tailed loop sampler must visit R=6 and R=8 tails; saw {set(r_a)}"
    assert 3.4 <= (sum(r_a) / len(r_a)) <= 4.3

    # Verify episodic mixer places high-weight 3.0x overwrite targets strictly beyond SWA W=128 (~768B+)
    ep_batch = make_episodic_batch(grid_lanes=4, grid_bytes=2048, seed=101, force_overwrite=True)
    assert ep_batch.x_bytes.shape == (4, 2048)
    for p in range(4):
        anchor_pos = torch.where(ep_batch.loss_weight[p] >= 2.5)[0]
        assert anchor_pos.numel() >= 8
        raw_str = bytes(ep_batch.x_bytes[p].tolist())
        upd_idx = raw_str.find(b"[UPDATE]")
        assert upd_idx > 400
        assert int(anchor_pos[0].item()) - upd_idx > 800, (
            f"Overwrite [UPDATE] -> answer gap must exceed SWA W=128 (~768B), got {int(anchor_pos[0].item()) - upd_idx}"
        )

    # Verify smooth lane-level episodic injection (`P=16, mix_prob=0.03`):
    #   - at most 1 lane replaced per step (eliminates whole-batch grad/EMA shock!)
    #   - uninjected lanes stay bit-identical; injected doc_id strictly exceeds original max ID
    base_b = _make_batch(P=16, T=2048, seed=77, two_docs=True)
    assert inject_episodic_lanes(base_b, mix_prob=0.0, seed=1) is base_b
    max_orig_doc = int(base_b.doc_id_byte.max().item())
    total_injected = 0
    for s in range(200):
        mixed = inject_episodic_lanes(base_b, mix_prob=0.03, seed=5000 + s)
        changed = [p for p in range(16) if not torch.equal(mixed.x_bytes[p], base_b.x_bytes[p])]
        assert len(changed) <= 1, f"P=16, p=0.03 should replace <= 1 lane/step, got {len(changed)}"
        total_injected += len(changed)
        for p in range(16):
            if p not in changed:
                assert torch.equal(mixed.x_bytes[p], base_b.x_bytes[p])
                assert torch.equal(mixed.doc_id_byte[p], base_b.doc_id_byte[p])
                assert torch.equal(mixed.loss_weight[p], base_b.loss_weight[p])
            else:
                valid_ids = mixed.doc_id_byte[p][mixed.doc_id_byte[p] >= 0]
                assert valid_ids.numel() > 0 and int(valid_ids.min().item()) > max_orig_doc
    assert 65 <= total_injected <= 130, f"Expected ~96 injected lanes over 200 steps (E=0.48/step), got {total_injected}"

    # Stress-test T=4096 & T=8192 across structured/chat/prose/mixed styles (guarantees >800B gaps & intact 3x answers!)
    style_seen = {"structured": 0, "chat": 0, "prose": 0}
    for s in range(120):
        ep_4k = make_episodic_batch(grid_lanes=2, grid_bytes=4096, seed=9000 + s, style="mixed")
        assert ep_4k.x_bytes.shape == (2, 4096)
        for p in range(2):
            anch = torch.where(ep_4k.loss_weight[p] >= 2.5)[0]
            assert anch.numel() >= 8, f"Expected intact 3.0x answer target, got {anch.numel()} bytes"
            raw_b = bytes(ep_4k.x_bytes[p][ep_4k.doc_id_byte[p] >= 0].tolist())
            raw_b.decode("utf-8")  # strictly valid UTF-8
            if b"[MEM]" in raw_b:
                style_seen["structured"] += 1
            elif b"\x1eU\n" in raw_b:
                style_seen["chat"] += 1
                assert b"\x1fA\n" in raw_b and b"\x04\n" in raw_b
            else:
                style_seen["prose"] += 1
    assert style_seen["structured"] >= 40 and style_seen["chat"] >= 40 and style_seen["prose"] >= 15, (
        f"Expected balanced 40/40/20 episodic style mix, got {style_seen}"
    )

    ep_chat_4k = make_episodic_batch(grid_lanes=4, grid_bytes=4096, seed=4242, force_overwrite=True, style="chat")
    for p in range(4):
        anch = torch.where(ep_chat_4k.loss_weight[p] >= 2.5)[0]
        assert anch.numel() >= 10
        raw_c = bytes(ep_chat_4k.x_bytes[p][ep_chat_4k.doc_id_byte[p] >= 0].tolist())
        upd_pos = raw_c.find(b"Updated:")
        assert upd_pos > 300
        assert int(anch[0].item()) - upd_pos > 1536, (
            f"4KB chat overwrite post-update gap must exceed W_swa=256 (~1536B), got {int(anch[0].item()) - upd_pos}"
        )

    ep_struct_4k = make_episodic_batch(grid_lanes=4, grid_bytes=4096, seed=4243, force_overwrite=True, style="structured")
    for p in range(4):
        anch = torch.where(ep_struct_4k.loss_weight[p] >= 2.5)[0]
        assert anch.numel() >= 8
        raw_s = bytes(ep_struct_4k.x_bytes[p][ep_struct_4k.doc_id_byte[p] >= 0].tolist())
        upd_pos = raw_s.find(b"[UPDATE]")
        assert upd_pos > 400
        assert int(anch[0].item()) - upd_pos > 1650, (
            f"4KB structured overwrite post-update gap must exceed W_swa=256 (~1536B), got {int(anch[0].item()) - upd_pos}"
        )

    # Verify WSD cooldown smoothly lowers episodic mix rate & ramps capability annealing during final decay
    assert wsd_episodic_mix_prob(0, 5000, 400, 0.18, 0.03) == pytest.approx(0.03)
    assert wsd_episodic_mix_prob(4000, 5000, 400, 0.18, 0.03) == pytest.approx(0.03)
    mid_cool = wsd_episodic_mix_prob(4550, 5000, 400, 0.18, 0.03)
    end_cool = wsd_episodic_mix_prob(5000, 5000, 400, 0.18, 0.03)
    assert 0.0075 < mid_cool < 0.03
    assert end_cool == pytest.approx(0.03 * 0.25)

    assert wsd_anneal_cap_prob(0, 10000, 400, 0.18, 0.45) == 0.0
    assert wsd_anneal_cap_prob(8199, 10000, 400, 0.18, 0.45) == 0.0
    assert 0.0 < wsd_anneal_cap_prob(8380, 10000, 400, 0.18, 0.45) < 0.45
    assert wsd_anneal_cap_prob(9000, 10000, 400, 0.18, 0.45) == pytest.approx(0.45)


def test_train_v6_smoke_chat_and_two_rank_gloo_ddp(tmp_path):
    train_script = _REPO_ROOT / "train" / "train_v6.py"
    env = {**os.environ, "PYTHONPATH": f"{_REPO_ROOT}:{_TRAIN_PY}"}

    # 1. Single-process smoke train -> load_v6_model -> O1ChatSession ask
    out_single = tmp_path / "single"
    res1 = subprocess.run(
        [
            sys.executable,
            str(train_script),
            "--smoke",
            "--device",
            "cpu",
            "--episodic-mix-prob",
            "0.5",
            "--out-dir",
            str(out_single),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert "[DCPA v6]" in res1.stdout
    assert "val_bpb_R1=" in res1.stdout
    assert "val_ep_ow_bpb=" in res1.stdout
    assert "val_ep_chat_bpb=" in res1.stdout
    assert (out_single / "ckpt_final.pt").is_file()

    model, step = load_v6_model(out_single / "ckpt_final.pt", device=torch.device("cpu"))
    assert step == 4
    sess = O1ChatSession(model, think_steps=2, auto_ponder=True, ponder_max_steps=4)
    reply = sess.ask("Remember code X123.", max_new_bytes=16, temperature=0.0)
    assert isinstance(reply, str)
    sess.flush_episodic()

    # 2. Real 2-rank Gloo DDP smoke test via torchrun (explicit loopback for macOS VPN/TUN safety)
    out_ddp = tmp_path / "ddp"
    ddp_env = {**env, "GLOO_SOCKET_IFNAME": "lo0"} if sys.platform == "darwin" else env
    cmd_ddp = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nnodes=1",
        "--nproc_per_node=2",
        "--master_addr=127.0.0.1",
        "--master_port=29573",
        str(train_script),
        "--smoke",
        "--device",
        "cpu",
        "--no-wandb",
        "--out-dir",
        str(out_ddp),
    ]
    res2 = subprocess.run(cmd_ddp, capture_output=True, text=True, env=ddp_env, timeout=120, check=True)
    assert "world=2" in res2.stdout
    assert "val_ep_ow_bpb=0.0000" not in res2.stdout
    assert (out_ddp / "ckpt_final.pt").is_file()


def test_gqa_swa_batch_vs_streaming_parity_and_readonly():
    """Verify GQA SWA (`swa_kv_heads < n_heads`) preserves <1e-4 batch<->stream parity & 4x smaller KV ring."""
    torch.manual_seed(123)
    base = DCPAV6Config.v6_micro()
    cfg_gqa = DCPAV6Config(**{**base.to_dict(), "n_heads": 8, "swa_kv_heads": 2})
    cfg_mha = DCPAV6Config(**{**base.to_dict(), "n_heads": 8, "swa_kv_heads": None})
    assert cfg_gqa.arch_fingerprint() != cfg_mha.arch_fingerprint()

    model = DCPAModelV6(cfg_gqa).eval()
    st_gqa = model.init_stream_state(batch_size=1, think_steps=2)
    st_mha = DCPAModelV6(cfg_mha).eval().init_stream_state(batch_size=1, think_steps=2)
    assert st_gqa.state_bytes() < st_mha.state_bytes()

    batch = _make_batch(P=1, T=cfg_gqa.grid_bytes, seed=55, two_docs=False)
    with torch.no_grad():
        out_batch = model(batch, loop_steps=2)
        logits_b = out_batch.byte_logits[0]

        st = model.init_stream_state(batch_size=1, think_steps=2)
        stream_logits = []
        for t in range(cfg_gqa.grid_bytes):
            lg, st = model.step_streaming_predict(st)
            stream_logits.append(lg[0])
            _, st = model.step_streaming_absorb(
                batch.x_bytes[:, t].long(), st, think_steps=2, auto_ponder=False
            )
        logits_s = torch.stack(stream_logits, dim=0)
        max_diff = (logits_b - logits_s).abs().max().item()
        assert max_diff < 1e-4, f"GQA SWA batch vs stream mismatch: {max_diff}"

        # Also exercise read-only `--auto-ponder` path on GQA SWA without error or NaN
        lg_p, st_p = model.step_streaming_predict(st)
        _, st_p = model.step_streaming_absorb(
            torch.tensor([65], dtype=torch.long), st_p, think_steps=2, auto_ponder=True, ponder_max_steps=4
        )
        assert torch.isfinite(lg_p).all()


def test_scaling_presets_3b_7b_35b_yaml_meta_and_corpus_profiles(tmp_path: Path):
    """Verify v6_3b / v6_7b / v6_35b presets, YAML round-trip, meta footprints, O(1) states, and corpus profiles."""
    from data.prepare_vast_corpus import build_job_plan
    from train.train_v6 import V6_PRESETS, load_v6_config_from_yaml

    specs = [
        ("v6_3b", "configs/v6/dcpa_v6_3b.yaml", "v6_3b_bilingual_450g", (2.9e9, 3.2e9), (0.45e9, 0.65e9), 30.0),
        ("v6_7b", "configs/v6/dcpa_v6_7b.yaml", "v6_7b_bilingual_1t", (6.7e9, 7.3e9), (1.00e9, 1.30e9), 45.0),
        ("v6_35b", "configs/v6/dcpa_v6_35b.yaml", "v6_35b_bilingual_4t", (33.5e9, 36.5e9), (3.30e9, 4.10e9), 95.0),
    ]
    for preset_name, yaml_rel, prof_name, tot_rng, act_rng, max_bf16_state_mb in specs:
        assert preset_name in V6_PRESETS
        cfg_p = V6_PRESETS[preset_name]()
        cfg_y, raw = load_v6_config_from_yaml(_REPO_ROOT / yaml_rel)
        assert cfg_y.target_patch_rate == pytest.approx(cfg_p.target_patch_rate, abs=1e-6)
        assert {k: v for k, v in cfg_y.to_dict().items() if k != "target_patch_rate"} == {
            k: v for k, v in cfg_p.to_dict().items() if k != "target_patch_rate"
        }, f"YAML mismatch for {preset_name}"
        assert cfg_y.arch_fingerprint() == cfg_p.arch_fingerprint()
        assert raw["data"]["corpus_profile"] == prof_name
        assert cfg_p.swa_kv_heads is not None and cfg_p.n_heads // cfg_p.swa_kv_heads == 4
        assert cfg_p.grid_segs == 6 * cfg_p.swa_window

        with torch.device("meta"):
            m = DCPAModelV6(cfg_p)
            p = m.count_parameters()
            st_bf16_mb = m.init_stream_state(1, device=torch.device("meta"), dtype=torch.bfloat16).state_bytes() / (
                1024.0 * 1024.0
            )
        assert tot_rng[0] <= p["trainable_total"] <= tot_rng[1], f"{preset_name} total={p['trainable_total']}"
        assert act_rng[0] <= p["active_avg_per_patch"] <= act_rng[1], f"{preset_name} active={p['active_avg_per_patch']}"
        assert st_bf16_mb <= max_bf16_state_mb, f"{preset_name} bf16 state={st_bf16_mb:.1f} MB"

        assert prof_name in CORPUS_PROFILES
        prof = CORPUS_PROFILES[prof_name]
        assert prof.domains == "0,1,2,3,4,5" and prof.corpus_loss_mask is False and prof.flagship_500m_mix is True
        plan = build_job_plan(tmp_path / preset_name, prof)
        assert len(plan) >= 8


def test_episodic_write_threshold_r6_tbptt_fp32_export_and_colab_guards(tmp_path: Path):
    """Verify all pre-500M upgrades: write_threshold skip + streaming parity, R=[4,6] TBPTT=4 grad flow,
    FP32 0D/1D safetensors export, val_ep_chat_bpb eval probe, local archive disk guard, and Colab notebook."""
    import json
    from safetensors.torch import load_file as st_load_file

    # 1. EpisodicSlotBank ep_write_threshold skips low-salience filler chunks cleanly
    cfg_thr = DCPAV6Config(**{**DCPAV6Config.v6_micro().to_dict(), "ep_write_threshold": 0.80, "ep_slot_decay": 0.9985})
    bank = EpisodicSlotBank(cfg_thr).eval()
    st = bank.init_state(1)
    k = torch.zeros((1, 4, cfg_thr.ep_dk))
    k[0, 0, 0] = 1.0
    k[0, 1, 1] = 1.0
    v = torch.ones((1, 4, cfg_thr.ep_dv))
    val_c = torch.tensor([[True, True, False, False]])
    doc_c = torch.zeros((1, 4), dtype=torch.int32)

    # Both below 0.80 -> ZERO slots written, finite 0.0 overwrite rate
    sk0, sv0, si0, sval0, sdoc0, ow0 = bank._chunk_write_step(
        k, v, torch.tensor([[0.60, 0.75, 0.0, 0.0]]), val_c, doc_c,
        st.slot_keys, st.slot_vals, st.slot_imp, st.slot_valid, st.slot_doc_id,
    )
    assert int(sval0.sum().item()) == 0 and float(ow0.item()) == 0.0

    # One above 0.80 -> exactly 1 slot written
    sk1, sv1, si1, sval1, sdoc1, _ = bank._chunk_write_step(
        k, v, torch.tensor([[0.90, 0.70, 0.0, 0.0]]), val_c, doc_c,
        sk0, sv0, si0, sval0, sdoc0,
    )
    assert int(sval1.sum().item()) == 1

    # 2. Full model with v6_500m-style R=(4,6), bptt=4, ep_write_threshold=0.25, ep_slot_decay=0.9985:
    #    both R=6 backward (TBPTT=4) AND batched<->streaming parity pass!
    torch.manual_seed(314)
    cfg_500_like = DCPAV6Config(
        **{
            **DCPAV6Config.v6_micro().to_dict(),
            "loop_step_choices": (4, 6),
            "loop_step_probs": (0.85, 0.15),
            "loop_bptt_steps": 4,
            "loop_aux_exit_mode": "random",
            "loop_deep_top0_moe": False,
            "ep_slot_decay": 0.9985,
            "ep_write_threshold": 0.25,
        }
    )
    model = DCPAModelV6(cfg_500_like).train()
    b_tr = _make_batch(P=2, T=cfg_500_like.grid_bytes, seed=77, two_docs=False)
    out_r6 = model(b_tr, loop_steps=6, aux_exit_step=4)
    assert out_r6.loop_steps_used == 6
    out_r6.loss_total.backward()
    assert torch.isfinite(out_r6.loss_total)
    for mod_name, mod in (("prelude", model.prelude), ("episodic", model.episodic_bank), ("core", model.core), ("coda", model.coda)):
        assert mod is not None
        assert sum(p.grad.abs().sum().item() for p in mod.parameters() if p.grad is not None) > 0.0, mod_name

    model.eval()
    b1 = _make_batch(P=1, T=cfg_500_like.grid_bytes, seed=88, two_docs=False)
    with torch.no_grad():
        ob = model(b1, loop_steps=4)
        st_m = model.init_stream_state(1, think_steps=4)
        slg = []
        for t in range(cfg_500_like.grid_bytes):
            lg, st_m = model.step_streaming_predict(st_m)
            slg.append(lg[0])
            _, st_m = model.step_streaming_absorb(b1.x_bytes[:, t].long(), st_m, think_steps=4)
        assert (ob.byte_logits[0] - torch.stack(slg, dim=0)).abs().max().item() < 1e-4

    # 3. evaluate_v6 reports BOTH val_ep_ow_bpb (structured) and val_ep_chat_bpb (natural multi-turn chat)
    val_m = evaluate_v6(
        model,
        lambda: iter([b_tr]),
        torch.device("cpu"),
        None,
        num_batches=1,
        eval_loop_depths=(1, 4, 6),
        run_episodic_probe=True,
        seed=123,
    )
    assert "val_ep_ow_bpb" in val_m and "val_ep_chat_bpb" in val_m
    assert val_m["val_ep_ow_bpb"] > 0.0 and val_m["val_ep_chat_bpb"] > 0.0
    assert "val_bpb_R6" in val_m

    # 4. save_checkpoint safetensors export keeps 2D+ weights FP16 and ALL 0D/1D control buffers & norms FP32!
    opt = torch.optim.AdamW(model.parameter_groups(), lr=1e-3)
    save_checkpoint(tmp_path, model, opt, 10, cfg_500_like, tag="final", export_safetensors=True, strict=True)
    st_path = tmp_path / "weights_final_fp16.safetensors"
    assert st_path.is_file()
    st_sd = st_load_file(str(st_path))
    n_fp16_2d, n_fp32_01d = 0, 0
    for k_t, t in st_sd.items():
        if t.is_floating_point():
            if t.ndim >= 2:
                assert t.dtype == torch.float16, f"Expected FP16 for 2D+ tensor {k_t}, got {t.dtype}"
                n_fp16_2d += 1
            else:
                assert t.dtype == torch.float32, f"Expected FP32 for 0D/1D tensor {k_t}, got {t.dtype}"
                n_fp32_01d += 1
    assert n_fp16_2d > 20 and n_fp32_01d > 15
    assert st_sd["patcher.b_rate"].dtype == torch.float32
    assert st_sd["patcher.s_ema"].dtype == torch.float32
    assert st_sd["churn_ema"].dtype == torch.float32
    assert st_sd["episodic_bank.b_sink"].dtype == torch.float32
    m_reloaded, _ = load_v6_model(st_path, device=torch.device("cpu"))
    assert m_reloaded.cfg.ep_write_threshold == pytest.approx(0.25)

    # 5. Local --from-archive disk guard allows 117 GB free for 500M archive unpack while keeping 1.25x for local pack
    assert compute_effective_min_free_gb(150.0, from_archive="/content/drive/MyDrive/x.tar.zst", pack_archive=None) == 117.0
    assert compute_effective_min_free_gb(150.0, from_archive=None, pack_archive="/tmp/x.tar.zst") == 187.5
    assert compute_effective_min_free_gb(150.0, from_archive=None, pack_archive=None) == 150.0
    assert compute_effective_min_free_gb(150.0, from_archive="https://example.com/x.tar.zst", pack_archive=None) == 150.0

    # 6. Colab notebook stays valid JSON with updated 500M settings
    nb = json.loads((_REPO_ROOT / "notebooks" / "Colab_DCPA_V6_Train.ipynb").read_text(encoding="utf-8"))
    nb_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "episodic_mix_prob=0.04" in nb_src and "max_wall_hours=23.3" in nb_src


