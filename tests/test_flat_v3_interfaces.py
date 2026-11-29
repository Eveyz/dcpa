"""Contract and invariant tests for DCPA-Flat v3.3 frozen interfaces."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAIN_PY = _REPO_ROOT / "dcpa-train-py"
for _p in (str(_REPO_ROOT), str(_TRAIN_PY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dcpa.interfaces import (
    ALLOWED_PROTOCOL_CTRL_BYTES,
    IDX_RECORD_FMT,
    IDX_RECORD_SIZE,
    LANG_DOMAINS_V3,
    LANG_ID_TO_NAME_V3,
    STYLE_DOMAINS_V3,
    STYLE_ID_TO_NAME_V3,
    CarrierGraphState,
    DCPAFlatConfig,
    PluginExpertPack,
    ScatterBridgeOut,
    StaticGridBatch,
    decode_fixed_point_loss_mask,
)


def test_protocol_constants_and_loss_mask_decoding() -> None:
    assert struct.calcsize(IDX_RECORD_FMT) == IDX_RECORD_SIZE == 16
    assert LANG_DOMAINS_V3 == {
        "en": 0,
        "zh": 1,
        "formal": 2,
        "python": 3,
        "sql_struct": 4,
        "javascript": 5,
    }
    assert LANG_ID_TO_NAME_V3 == {0: "en", 1: "zh", 2: "formal", 3: "python", 4: "sql_struct", 5: "javascript"}
    assert STYLE_DOMAINS_V3 == {
        "rigorous": 0,
        "concise_memo": 1,
        "expository": 2,
        "literary": 3,
        "strict_eng": 4,
    }
    assert len(STYLE_ID_TO_NAME_V3) == 5
    assert ALLOWED_PROTOCOL_CTRL_BYTES == frozenset({0x04, 0x11, 0x12, 0x13, 0x14, 0x1D, 0x1E, 0x1F})

    raw = torch.tensor([0, 1, 10, 15, 30], dtype=torch.uint8)
    dec = decode_fixed_point_loss_mask(raw)
    assert dec.dtype == torch.float32
    assert torch.allclose(dec, torch.tensor([0.0, 1.0, 1.0, 1.5, 3.0]))


def test_flat_config_presets_and_json_roundtrip(tmp_path: Path) -> None:
    for cfg in (DCPAFlatConfig.flat_micro(), DCPAFlatConfig.flat_48m(), DCPAFlatConfig.flat_206m()):
        assert cfg.vocab_size == 256
        assert cfg.d_concept % cfg.n_heads == 0
        assert cfg.grid_segs % cfg.window_size == 0
        assert cfg.grid_segs % cfg.c_scan == 0
        assert cfg.num_merge_pairs_full == cfg.k_slots * (cfg.k_slots - 1) == 56
        assert cfg.full_gate_temp == pytest.approx(0.05)
        assert cfg.occ_relax == pytest.approx(0.995)
        assert cfg.local_window_layers == (0, 3, 5)
        p = tmp_path / "flat_cfg.json"
        cfg.save_json(p)
        reloaded = DCPAFlatConfig.load_json(p)
        assert reloaded == cfg


def test_frozen_contract_validators() -> None:
    cfg = DCPAFlatConfig.flat_micro()
    P, T, S, d_s, D, K, d_r = cfg.grid_lanes, cfg.grid_bytes, cfg.grid_segs, cfg.d_s, cfg.d_concept, cfg.k_slots, cfg.d_r

    batch = StaticGridBatch(
        x_bytes=torch.zeros((P, T), dtype=torch.uint8),
        doc_id_byte=torch.zeros((P, T), dtype=torch.int32),
        doc_start_byte=torch.zeros((P, T), dtype=torch.bool),
        doc_end_byte=torch.zeros((P, T), dtype=torch.bool),
        loss_weight=torch.ones((P, T), dtype=torch.float32),
        doc_meta=torch.zeros((P * cfg.doc_meta_cap_per_lane, 3), dtype=torch.int32),
    )
    batch.validate()

    bridge = ScatterBridgeOut(
        f_stem=torch.zeros((P, S, d_s)),
        x0=torch.zeros((P, S, D)),
        seg_valid=torch.ones((P, S), dtype=torch.bool),
        seg_doc_id=torch.zeros((P, S), dtype=torch.int32),
        seg_reset=torch.zeros((P, S), dtype=torch.bool),
        seg_pin_trig=torch.zeros((P, S), dtype=torch.bool),
        seg_unpin_trig=torch.zeros((P, S), dtype=torch.bool),
        seg_start_depth=torch.zeros((P, S), dtype=torch.int32),
        seg_end_depth=torch.zeros((P, S), dtype=torch.int32),
        seg_l_reg=torch.zeros((P, S, 64)),
        byte_to_seg=torch.zeros((P, T), dtype=torch.int32),
        intra_seg_pos=torch.ones((P, T), dtype=torch.int32),
        byte_overflow=torch.zeros((P, T), dtype=torch.bool),
        seg_counts=torch.full((P,), S, dtype=torch.int32),
        prior_logits=torch.zeros((P, T, 256)),
        spikes=torch.zeros((P, T), dtype=torch.bool),
        s_tilde=torch.zeros((P, T)),
        mean_info=torch.zeros((P, S)),
        sem_norm=torch.zeros((P, S)),
    )
    bridge.validate(P, T, S, d_s, D)

    g_state = CarrierGraphState(
        slots=torch.zeros((P, K, D)),
        edges=torch.zeros((P, K, K, d_r)),
        occ=torch.full((P, K), 0.05, dtype=torch.float32),
        slot0_pinned=torch.zeros((P,), dtype=torch.bool),
    )
    g_state.validate(P, K, D, d_r)

    pack = PluginExpertPack(
        pack_id="sql_test",
        proto_keys=torch.nn.functional.normalize(torch.randn((cfg.n_layers, 2, D)), dim=-1),
        tau=torch.full((cfg.n_layers, 2), cfg.plugin_tau_min),
        alpha=torch.ones((cfg.n_layers, 2)),
        w_gu=torch.zeros((cfg.n_layers, 2, 2 * 64, D)),
        w_d=torch.zeros((cfg.n_layers, 2, D, 64)),
    )
    pack.validate(cfg.n_layers, D, tau_min=cfg.plugin_tau_min)
    with pytest.raises(ValueError):
        PluginExpertPack(
            pack_id="bad_tau",
            proto_keys=pack.proto_keys,
            tau=torch.full((cfg.n_layers, 2), 0.10),
            alpha=pack.alpha,
            w_gu=pack.w_gu,
            w_d=pack.w_d,
        ).validate(cfg.n_layers, D, tau_min=cfg.plugin_tau_min)


def test_flat_650m_20l_dense_moe_yaml_and_parameter_contract(tmp_path: Path) -> None:
    import math
    from dcpa.model_flat import DCPAModelFlat
    from dcpa.modules.cortical_moe import (
        GraphCrossAttnCorticalLayer,
        PreG1CorticalLayer,
        UnifiedWindowGraphCorticalLayer,
    )
    from train.train_flat import build_flat_config_from_yaml, load_yaml_config, wsd_lr_multiplier

    yaml_path = _REPO_ROOT / "configs" / "v3" / "dcpa_flat_650m_v3.yaml"
    raw = load_yaml_config(yaml_path)
    cfg_yaml = build_flat_config_from_yaml(raw)
    cfg_preset = DCPAFlatConfig.flat_650m()
    assert cfg_yaml == cfg_preset == DCPAFlatConfig.flat_650m_20l()
    assert cfg_preset.n_layers == 20
    assert (
        cfg_preset.n_pre_g1_layers,
        cfg_preset.n_post_g1_layers,
        cfg_preset.n_predict_full_layers,
        cfg_preset.n_refine_layers,
    ) == (1, 5, 10, 4)
    assert cfg_preset.local_window_layers == (0, 6, 9, 12, 15)
    assert cfg_preset.k_slots == 10
    assert cfg_preset.num_merge_pairs_full == 90
    assert cfg_preset.num_experts == 8 and cfg_preset.top_k_experts == 2

    # JSON roundtrip + invalid window layer guard
    p = tmp_path / "flat_650m_20l.json"
    cfg_preset.save_json(p)
    assert DCPAFlatConfig.load_json(p) == cfg_preset
    with pytest.raises(ValueError):
        DCPAFlatConfig(**{**cfg_preset.to_dict(), "local_window_layers": (0, 3, 6)})

    # WSD schedule sanity check
    assert wsd_lr_multiplier(0, 100, 1000, min_ratio=0.05, decay_fraction=0.15) == pytest.approx(0.01)
    assert wsd_lr_multiplier(500, 100, 1000, min_ratio=0.05, decay_fraction=0.15) == pytest.approx(1.0)
    assert wsd_lr_multiplier(1000, 100, 1000, min_ratio=0.05, decay_fraction=0.15) == pytest.approx(0.05)

    # Exact layer topology, parameter budget (~655M total / ~238M active), and depth-scaled residual std
    torch.manual_seed(0)
    model = DCPAModelFlat(cfg_preset)
    layers = model.cortical.layers
    assert len(layers) == 20
    assert isinstance(layers[0], PreG1CorticalLayer) and layers[0].enable_window
    for idx in range(1, 6):
        assert isinstance(layers[idx], GraphCrossAttnCorticalLayer) and not layers[idx].use_ior
    for idx in range(6, 16):
        if idx in (6, 9, 12, 15):
            assert isinstance(layers[idx], UnifiedWindowGraphCorticalLayer)
        else:
            assert isinstance(layers[idx], GraphCrossAttnCorticalLayer) and layers[idx].use_ior
    for idx in range(16, 20):
        assert isinstance(layers[idx], GraphCrossAttnCorticalLayer) and layers[idx].use_ior

    expected_res_std = 0.02 * math.sqrt(8.0 / 20.0)
    assert float(layers[6].w_o.weight.std().item()) == pytest.approx(expected_res_std, rel=0.03)
    assert float(layers[6].moe.shared_w_d.weight.std().item()) == pytest.approx(expected_res_std, rel=0.03)

    pc = model.count_parameters()
    assert 640_000_000 <= pc["trainable_total"] <= 670_000_000
    assert 230_000_000 <= pc["active_avg_per_seg"] <= 245_000_000
    groups = model.parameter_groups()
    grouped_ids = [id(p) for g in groups for p in g["params"]]
    assert len(grouped_ids) == len(set(grouped_ids)) == sum(1 for p in model.parameters() if p.requires_grad)
    assert model.cortical._deep_chunked_ckpt is True
    assert model.cortical._post_g1_ranges == [(1, 3), (3, 5), (5, 6)]
    assert model.cortical._pred_ranges == [(6, 8), (8, 10), (10, 12), (12, 14), (14, 16)]


def test_flat_300m_16l_dense_moe_and_deep_2layer_checkpointing(tmp_path: Path) -> None:
    import math
    from dcpa.model_flat import DCPAModelFlat
    from dcpa.modules.cortical_moe import (
        GraphCrossAttnCorticalLayer,
        PreG1CorticalLayer,
        UnifiedWindowGraphCorticalLayer,
    )
    from gates.run_flat_killgate_5k import _make_synthetic_grid_batch
    from train.train_flat import build_flat_config_from_yaml, load_yaml_config

    yaml_path = _REPO_ROOT / "configs" / "v3" / "dcpa_flat_300m_v3.yaml"
    raw = load_yaml_config(yaml_path)
    cfg_yaml = build_flat_config_from_yaml(raw)
    cfg_preset = DCPAFlatConfig.flat_300m()
    assert cfg_yaml == cfg_preset == DCPAFlatConfig.flat_300m_16l()
    assert cfg_preset.n_layers == 16
    assert (
        cfg_preset.n_pre_g1_layers,
        cfg_preset.n_post_g1_layers,
        cfg_preset.n_predict_full_layers,
        cfg_preset.n_refine_layers,
    ) == (1, 4, 8, 3)
    assert cfg_preset.local_window_layers == (0, 5, 8, 11)
    assert cfg_preset.k_slots == 8
    assert cfg_preset.num_experts == 8 and cfg_preset.top_k_experts == 2

    # JSON roundtrip
    p = tmp_path / "flat_300m_16l.json"
    cfg_preset.save_json(p)
    assert DCPAFlatConfig.load_json(p) == cfg_preset

    # Shallow 8L preset must keep `_deep_chunked_ckpt == False` (zero drift for 48M 5k Killgate)
    m48 = DCPAModelFlat(DCPAFlatConfig.flat_48m())
    assert m48.cortical._deep_chunked_ckpt is False
    del m48

    # Exact 16L topology, parameter budget (~298.6M total / ~111.4M active), and depth-scaled residual std
    torch.manual_seed(0)
    model_300m = DCPAModelFlat(cfg_preset)
    layers = model_300m.cortical.layers
    assert len(layers) == 16
    assert model_300m.cortical._deep_chunked_ckpt is True
    assert model_300m.cortical._post_g1_ranges == [(1, 3), (3, 5)]
    assert model_300m.cortical._pred_ranges == [(5, 7), (7, 9), (9, 11), (11, 13)]
    assert isinstance(layers[0], PreG1CorticalLayer) and layers[0].enable_window
    for idx in range(1, 5):
        assert isinstance(layers[idx], GraphCrossAttnCorticalLayer) and not layers[idx].use_ior
    for idx in range(5, 13):
        if idx in (5, 8, 11):
            assert isinstance(layers[idx], UnifiedWindowGraphCorticalLayer)
        else:
            assert isinstance(layers[idx], GraphCrossAttnCorticalLayer) and layers[idx].use_ior
    for idx in range(13, 16):
        assert isinstance(layers[idx], GraphCrossAttnCorticalLayer) and layers[idx].use_ior

    expected_res_std = 0.02 * math.sqrt(8.0 / 16.0)
    assert float(layers[5].w_o.weight.std().item()) == pytest.approx(expected_res_std, rel=0.03)
    assert float(layers[5].moe.shared_w_d.weight.std().item()) == pytest.approx(expected_res_std, rel=0.03)

    pc = model_300m.count_parameters()
    assert 290_000_000 <= pc["trainable_total"] <= 310_000_000
    assert 105_000_000 <= pc["active_avg_per_seg"] <= 120_000_000
    groups = model_300m.parameter_groups()
    grouped_ids = [id(p) for g in groups for p in g["params"]]
    assert len(grouped_ids) == len(set(grouped_ids)) == sum(1 for p in model_300m.parameters() if p.requires_grad)
    del model_300m

    # Compact 16L functional test: 2-layer checkpointing exact parity, activation savings, & fullgraph compile
    micro_16l_dict = DCPAFlatConfig.flat_micro().to_dict()
    micro_16l_dict.update(
        {
            "grid_lanes": 2,
            "grid_bytes": 128,
            "grid_segs": 32,
            "window_size": 16,
            "c_scan": 8,
            "hip_chunk_size": 16,
            "n_layers": 16,
            "n_pre_g1_layers": 1,
            "n_post_g1_layers": 4,
            "n_predict_full_layers": 8,
            "n_refine_layers": 3,
            "local_window_layers": (0, 5, 8, 11),
            "top_k_experts": 2,
        }
    )
    cfg_16l = DCPAFlatConfig(**micro_16l_dict)
    dev = torch.device("cpu")
    batch = _make_synthetic_grid_batch(cfg_16l, lang_id=LANG_DOMAINS_V3["python"], seed=19, device=dev)

    def _run_step(m: DCPAModelFlat, use_ckpt: bool) -> tuple[float, float, int, dict[str, torch.Tensor]]:
        m.set_stage_mode("cortex")
        m.train()
        m.zero_grad(set_to_none=True)
        saved_ptrs: dict[int, int] = {}

        def _pack(t: torch.Tensor) -> torch.Tensor:
            if isinstance(t, torch.Tensor) and not isinstance(t, torch.nn.Parameter):
                saved_ptrs[t.data_ptr()] = t.numel() * t.element_size()
            return t

        def _unpack(t: torch.Tensor) -> torch.Tensor:
            return t

        with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
            out = m(batch, stage="cortex", use_checkpoint=use_ckpt)
            loss_val = float(out.loss_total.item())
            tau_val = float(m.cortical.tau_think.item())
            assert len(out.expert_counts) == 16
            out.loss_total.backward()
        grads = {
            k: v.grad.detach().clone()
            for k, v in m.named_parameters()
            if v.requires_grad and v.grad is not None
        }
        return loss_val, tau_val, sum(saved_ptrs.values()), grads

    torch.manual_seed(77)
    m_eager = DCPAModelFlat(cfg_16l)
    init_sd = {k: v.detach().clone() for k, v in m_eager.state_dict().items()}
    m_ckpt = DCPAModelFlat(cfg_16l)
    m_ckpt.load_state_dict(init_sd)

    loss_eager, tau_eager, bytes_eager, grads_eager = _run_step(m_eager, use_ckpt=False)
    loss_ckpt, tau_ckpt, bytes_ckpt, grads_ckpt = _run_step(m_ckpt, use_ckpt=True)

    assert abs(loss_eager - loss_ckpt) < 1e-5, f"Loss mismatch: eager={loss_eager} vs ckpt={loss_ckpt}"
    assert abs(tau_eager - tau_ckpt) < 1e-6, f"tau_think mismatch: eager={tau_eager} vs ckpt={tau_ckpt}"
    assert bytes_ckpt < bytes_eager * 0.50, (
        f"Expected >50% saved-activation cut from 2-layer 16L checkpointing, got "
        f"{bytes_ckpt:,} vs {bytes_eager:,} bytes ({bytes_ckpt / max(bytes_eager, 1):.2%})"
    )
    assert set(grads_eager.keys()) == set(grads_ckpt.keys()) and len(grads_ckpt) > 0
    for name, g_e in grads_eager.items():
        g_c = grads_ckpt[name]
        assert torch.isfinite(g_c).all().item(), f"Non-finite grad in {name}"
        assert torch.allclose(g_e, g_c, atol=1e-4, rtol=1e-3), f"Grad mismatch in {name}"

    # Fullgraph compile verification on 2-layer deep cortical chunks (zero `_orig_mod.` key pollution)
    m_comp = DCPAModelFlat(cfg_16l)
    m_comp.load_state_dict(init_sd)
    m_comp.cortical.enable_compiled_methods(backend="aot_eager", fullgraph=True, dynamic=False)
    assert all("_orig_mod" not in k for k in m_comp.state_dict().keys())
    assert m_comp.cortical._compiled_post_g1_chunks is not None and len(m_comp.cortical._compiled_post_g1_chunks) == 2
    assert m_comp.cortical._compiled_pred_chunks is not None and len(m_comp.cortical._compiled_pred_chunks) == 4
    assert m_comp.cortical._compiled_refine_only is not None
    loss_comp, tau_comp, _, grads_comp = _run_step(m_comp, use_ckpt=True)
    assert abs(loss_comp - loss_eager) < 1e-5, f"Compiled 16L loss mismatch: {loss_comp} vs {loss_eager}"
    assert abs(tau_comp - tau_eager) < 1e-6, f"Compiled 16L tau mismatch: {tau_comp} vs {tau_eager}"
    assert set(grads_comp.keys()) == set(grads_eager.keys())
    m_comp.disable_compiled_submodules()
    assert m_comp.cortical._compiled_post_g1_chunks is None
    assert m_comp.cortical._compiled_pred_chunks is None
    assert m_comp.cortical._compiled_refine_only is None
