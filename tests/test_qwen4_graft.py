"""Comprehensive unit & integration tests for DCPA × Qwen4-35B T0 Full-Suite Grafting."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAIN_PY = _REPO_ROOT / "dcpa-train-py"
for _p in (str(_REPO_ROOT), str(_TRAIN_PY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dcpa.qwen4_graft import (
    QWEN4_EPISODIC_FORMAT,
    QWEN4_PLUGIN_FORMAT,
    DCPA_Qwen4_GraftWrapper,
    EpisodicMetadataSidecar,
    FrozenFP8Linear,
    GlassBoxSession,
    Qwen4EpisodicSlotBank,
    Qwen4PluginPack,
    Qwen4SleepReplayRing,
    TrainableQwen4Plugin,
    collect_stop_token_ids,
    compute_true_sparse_plugin_residual,
    consolidate_qwen4_sleep_ring,
    dequantize_fp8_blockwise,
    format_qwen4_chat_prompt,
    load_qwen4_plugin_safetensors,
    parse_layer_indices,
    patch_fp8_modules_for_frozen_training,
    pin_ple_tables_to_cpu,
    quantize_fp8_blockwise,
    recompress_linear_to_frozen_fp8,
    render_glassbox_html,
    save_qwen4_plugin_safetensors,
    train_qwen4_plugin,
)
from train.train_qwen4_t0 import _ByteStubTokenizer, _MockQwen4Model, run_episodic_graft_loop, tokenize_qa_batches


def _make_distinct_domain_batches(
    d_vocab: int = 256,
) -> tuple[list[dict[str, torch.Tensor]], list[dict[str, torch.Tensor]], list[dict[str, torch.Tensor]]]:
    """Create cleanly separable target vs anchor batches for fast deterministic unit tests."""
    tok = _ByteStubTokenizer()
    train_rows = [
        {"prompt": "eGFR 24 metformin?", "response": "Contraindicated due to lactic acidosis risk; discontinue metformin."},
        {"prompt": "HIT platelet drop heparin?", "response": "Stop all heparin immediately and start argatroban infusion."},
        {"prompt": "Hyperkalemia peaked T waves?", "response": "Give IV calcium gluconate first to stabilize cardiac membrane."},
        {"prompt": "STEMI antiplatelet loading?", "response": "Administer aspirin 325 mg plus P2Y12 inhibitor and urgent PCI."},
    ]
    val_rows = [
        {"prompt": "eGFR 22 metformin check?", "response": "Contraindicated due to lactic acidosis; discontinue metformin."},
        {"prompt": "Heparin induced thrombocytopenia?", "response": "Stop all heparin and initiate argatroban anticoagulation."},
    ]
    anchor_rows = [
        {"prompt": "Python merge intervals", "response": "Sort by start time and merge overlapping bounds in O(N log N)."},
        {"prompt": "SQL top 3 customers", "response": "SELECT customer_id, SUM(amount) FROM orders GROUP BY 1 LIMIT 3;"},
        {"prompt": "Rust Vec capacity", "response": "Use Vec::with_capacity to avoid repeated heap reallocations."},
        {"prompt": "Git rebase interactive", "response": "Run git rebase -i HEAD~3 to squash and clean local commits."},
    ]
    train_b = tokenize_qa_batches(train_rows, tok, batch_size=2, max_seq_len=128)
    val_b = tokenize_qa_batches(val_rows, tok, batch_size=2, max_seq_len=128)
    anchor_b = tokenize_qa_batches(anchor_rows, tok, batch_size=2, max_seq_len=128)
    return train_b, val_b, anchor_b


def test_introspection_and_layer_parsing() -> None:
    """Auto-introspect a 40-layer Qwen4-like 3:1 hybrid multimodal backbone & parse specs."""
    model = _MockQwen4Model(vocab_size=256, hidden_size=32, n_layers=40)
    wrapper = DCPA_Qwen4_GraftWrapper(model, model_id="Qwen/Qwen4-35B-A3B-FP8", plugin_layers="back_half")
    info = wrapper.info

    assert info.model_type == "qwen4_moe"
    assert info.n_total_layers == 40
    assert info.hidden_size == 32
    assert info.vocab_size == 256
    assert len(info.linear_layer_indices) == 30
    assert len(info.qsa_layer_indices) == 10
    assert info.qsa_layer_indices == (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
    assert info.plugin_layer_indices == tuple(range(20, 40))
    assert info.episodic_write_layer == 19
    assert info.episodic_read_layers[-1] == 39
    assert len(info.arch_fingerprint()) == 16

    assert parse_layer_indices("all", 8) == (0, 1, 2, 3, 4, 5, 6, 7)
    assert parse_layer_indices("every_2", 8) == (0, 2, 4, 6)
    assert parse_layer_indices("back_every_2", 8) == (4, 6)
    assert parse_layer_indices("2..5", 8) == (2, 3, 4, 5)
    assert parse_layer_indices("7,1,3", 8) == (1, 3, 7)


def test_step0_exact_zero_parity_plugin_and_episodic() -> None:
    """Zero-init plugin + zero-init Midpoint EpisodicSlotBank must match unmodified base 0.0 exactly."""
    torch.manual_seed(7)
    base = _MockQwen4Model(vocab_size=256, hidden_size=64, n_layers=8).eval()
    ids = torch.randint(1, 200, (2, 24), dtype=torch.long)
    am = torch.ones_like(ids)

    with torch.no_grad():
        raw_logits = base(input_ids=ids, attention_mask=am).logits.clone()

    wrapper = DCPA_Qwen4_GraftWrapper(
        base,
        plugin_layers="back_half",
        enable_episodic=True,
        ep_num_slots=16,
        ep_dk=16,
        ep_dv=32,
        ep_chunk_size=8,
    )
    zero_plug = TrainableQwen4Plugin(
        pack_id="zero_init",
        layer_indices=wrapper.info.plugin_layer_indices,
        d_model=64,
        experts_per_layer=2,
        hidden_dim=32,
    )
    wrapper.mount_plugin(zero_plug.to_pack())

    with torch.no_grad():
        graft_logits = wrapper(ids, attention_mask=am, use_cache=False).logits

    assert float((graft_logits - raw_logits).abs().max().item()) == 0.0


def test_true_sparse_plugin_zero_drift_multi_mount_and_attribution() -> None:
    """True-sparse residual emits exact 0.0 when orthogonal, fires only on aligned tokens, supports multi-mount."""
    D, H = 32, 16
    e1 = torch.zeros((1, D))
    e1[0, 0] = 1.0
    e2 = torch.zeros((1, D))
    e2[0, 1] = 1.0

    w_gu = torch.ones((1, 2 * H, D)) * 0.5
    w_d = torch.ones((1, D, H)) * 0.25

    layer_packs = {
        "med": {"proto_keys": e1, "tau": torch.tensor([0.5]), "alpha": torch.tensor([3.0]), "w_gu": w_gu, "w_d": w_d},
        "priv": {"proto_keys": e2, "tau": torch.tensor([0.5]), "alpha": torch.tensor([3.0]), "w_gu": w_gu, "w_d": w_d},
    }

    # Token orthogonal to both prototypes (dim 5) -> exact 0.0 residual & 0.0 attribution
    x_orth = torch.zeros((1, 4, D))
    x_orth[..., 5] = 1.0
    attr_orth: dict[str, float] = {}
    y_orth = compute_true_sparse_plugin_residual(x_orth, layer_packs, plugin_top_k=2, record_attribution=attr_orth)
    assert float(y_orth.abs().max().item()) == 0.0
    assert attr_orth["med"] == 0.0 and attr_orth["priv"] == 0.0

    # Token aligned strictly with `med` (dim 0) -> `med > 0`, `priv == 0.0` (non-leakage!)
    x_med = torch.zeros((1, 4, D))
    x_med[..., 0] = 1.0
    attr_med: dict[str, float] = {}
    y_med = compute_true_sparse_plugin_residual(x_med, layer_packs, plugin_top_k=2, record_attribution=attr_med)
    assert float(y_med.abs().max().item()) > 0.0
    assert attr_med["med"] > 0.5
    assert attr_med["priv"] == 0.0

    # Wrapper mount & unmount parity check
    torch.manual_seed(11)
    base = _MockQwen4Model(vocab_size=256, hidden_size=D, n_layers=8).eval()
    wrapper = DCPA_Qwen4_GraftWrapper(base, plugin_layers="back_half")
    ids = torch.randint(1, 200, (1, 12))
    with torch.no_grad():
        base_out = wrapper(ids).logits.clone()

    n_p = len(wrapper.info.plugin_layer_indices)
    pack = Qwen4PluginPack(
        pack_id="p1",
        layer_indices=wrapper.info.plugin_layer_indices,
        proto_keys=F.normalize(torch.ones((n_p, 1, D)), dim=-1),
        tau=torch.full((n_p, 1), 0.35),
        alpha=torch.full((n_p, 1), 2.0),
        w_gu=torch.ones((n_p, 1, 2 * H, D)) * 0.2,
        w_d=torch.ones((n_p, 1, D, H)) * 0.2,
    )
    wrapper.mount_plugin(pack)
    assert wrapper.list_mounted_plugins() == ["p1"]
    assert wrapper.unmount_plugin("p1") is True
    assert wrapper.list_mounted_plugins() == []
    with torch.no_grad():
        after_unmount = wrapper(ids).logits
    assert float((after_unmount - base_out).abs().max().item()) == 0.0


def test_train_qwen4_plugin_gate5_and_base_immutability(tmp_path: Path) -> None:
    """End-to-end Gate 5 plugin training: 0.0 anchor drift, positive gain, 100% immutable base, atomic safetensors."""
    torch.manual_seed(42)
    base = _MockQwen4Model(vocab_size=256, hidden_size=128, n_layers=8)
    base_snapshot = {k: v.detach().clone() for k, v in base.state_dict().items()}

    wrapper = DCPA_Qwen4_GraftWrapper(base, model_id="Qwen/Qwen4-35B-A3B-TEST", plugin_layers="back_half")
    train_b, val_b, anchor_b = _make_distinct_domain_batches()

    pack, report = train_qwen4_plugin(
        wrapper,
        pack_id="med_unit",
        train_batches=train_b,
        anchor_batches=anchor_b,
        val_batches=val_b,
        mode="domain",
        steps=25,
        polish_steps=10,
        experts_per_layer=2,
        hidden_dim=32,
        lr=8e-3,
        use_bf16=False,
        log_every=0,
    )

    assert report.passed_zero_drift is True
    assert report.anchor_max_logit_drift == 0.0
    assert report.anchor_active_rate == 0.0
    assert report.active_layers > 0
    assert report.train_nll_after < report.train_nll_before
    assert report.val_nll_before is not None and report.val_nll_after is not None

    # Base weights must be 100% bit-for-bit untouched
    for k, orig in base_snapshot.items():
        assert torch.equal(base.state_dict()[k], orig), f"Base weight {k} mutated!"

    # Atomic safetensors save/load roundtrip + strict fingerprint check
    out_p = save_qwen4_plugin_safetensors(
        pack,
        tmp_path / "med_unit.dcpa_expert.safetensors",
        backbone_info=wrapper.info,
        save_dtype=torch.float32,
    )
    reloaded, meta = load_qwen4_plugin_safetensors(
        out_p, expected_info=wrapper.info, strict_fingerprint=True
    )
    assert meta["format"] == QWEN4_PLUGIN_FORMAT
    assert reloaded.pack_id == "med_unit"
    assert torch.allclose(reloaded.proto_keys, pack.proto_keys, atol=1e-6)
    assert torch.allclose(reloaded.tau, pack.tau, atol=1e-6)
    assert torch.allclose(reloaded.w_d, pack.w_d, atol=1e-6)

    # Mismatched backbone fingerprint must fail loudly under strict_fingerprint=True
    other_wrapper = DCPA_Qwen4_GraftWrapper(_MockQwen4Model(vocab_size=256, hidden_size=128, n_layers=12), plugin_layers="2..5")
    with pytest.raises(ValueError):
        load_qwen4_plugin_safetensors(out_p, expected_info=other_wrapper.info, strict_fingerprint=True)


def test_episodic_conflict_overwrite_sidecar_grad_and_o1_kv_cap(tmp_path: Path) -> None:
    """Verify conflict overwrite + Host Sidecar provenance, Tier-2 grad flow, save/load, and O(1) KV cap."""
    torch.manual_seed(13)
    bank = Qwen4EpisodicSlotBank(d_model=64, n_slots=16, d_k=16, d_v=32, chunk_size=4, writes_per_chunk=1)
    sidecar = EpisodicMetadataSidecar(n_slots=16)
    state = bank.init_state(batch_size=1)

    # Construct two nearly identical hidden vectors -> identical normalized write key -> cosine >= 0.82 overwrite!
    h_fact1 = torch.randn((1, 4, 64))
    h_fact2 = h_fact1 + 1e-3 * torch.randn_like(h_fact1)
    surp = torch.tensor([[0.1, 3.5, 0.2, 0.1]])

    state = bank.streaming_absorb_tokens(
        h_fact1,
        surp,
        state,
        sidecar=sidecar,
        source_label="Policy_v1.pdf",
        token_texts=["old ", "rate ", "= ", "5%"],
        base_offset=0,
        flush_end=True,
    )
    assert int(state.slot_valid.sum().item()) == 1
    first_slot = int(torch.nonzero(state.slot_valid[0], as_tuple=False)[0].item())
    prov1 = sidecar.lookup(first_slot)
    assert prov1 is not None and prov1.source == "Policy_v1.pdf" and prov1.overwritten_prev is None

    # Second write with matching key must overwrite the SAME slot (still 1 valid slot!) and keep overwritten_prev
    state = bank.streaming_absorb_tokens(
        h_fact2,
        surp,
        state,
        sidecar=sidecar,
        source_label="Policy_v2_Update.pdf",
        token_texts=["new ", "rate ", "= ", "8%"],
        base_offset=4,
        flush_end=True,
    )
    assert int(state.slot_valid.sum().item()) == 1
    prov2 = sidecar.lookup(first_slot)
    assert prov2 is not None
    assert prov2.source == "Policy_v2_Update.pdf"
    assert prov2.overwritten_prev is not None
    assert "5%" in prov2.overwritten_prev

    # Verify Tier-2 parallel sequence training propagates non-zero gradients to `gate_out` & bank weights
    base = _MockQwen4Model(vocab_size=256, hidden_size=64, n_layers=8)
    wrapper = DCPA_Qwen4_GraftWrapper(
        base, enable_episodic=True, ep_num_slots=16, ep_dk=16, ep_dv=32, ep_chunk_size=4, swa_window_cap=32
    )
    wrapper.freeze_base()
    assert wrapper.episodic_bank is not None
    ids = torch.randint(1, 200, (1, 16))
    surp_seq = torch.randn((1, 16))
    out = wrapper(ids, token_surprise=surp_seq, use_cache=False)
    loss = F.cross_entropy(out.logits[:, :-1, :].reshape(-1, 256), ids[:, 1:].reshape(-1))
    if wrapper.last_ortho_loss is not None:
        loss = loss + 0.01 * wrapper.last_ortho_loss
    loss.backward()
    assert wrapper.episodic_bank.gate_out.grad is not None
    assert float(wrapper.episodic_bank.gate_out.grad.abs().item()) > 0.0

    # Episodic bank safetensors save/load roundtrip
    ep_file = wrapper.save_episodic_bank(tmp_path / "episodic_bank.safetensors")
    w2 = DCPA_Qwen4_GraftWrapper(_MockQwen4Model(vocab_size=256, hidden_size=64, n_layers=8), enable_episodic=False)
    meta = w2.load_episodic_bank(ep_file)
    assert meta["format"] == QWEN4_EPISODIC_FORMAT
    assert w2.episodic_bank is not None
    assert torch.allclose(w2.episodic_bank.w_k.weight, wrapper.episodic_bank.w_k.weight)

    # Strict O(1) KV cache sliding-window capping (DynamicCache-style AND tuple-style)
    class _FakeDynamicCache:
        def __init__(self) -> None:
            self.key_cache = [torch.randn(1, 4, 128, 16) for _ in range(4)]
            self.value_cache = [torch.randn(1, 4, 128, 16) for _ in range(4)]

    dc = wrapper.enforce_o1_kv_cache_cap(_FakeDynamicCache())
    assert all(k.shape[-2] == 32 for k in dc.key_cache)
    assert all(v.shape[-2] == 32 for v in dc.value_cache)

    legacy = tuple((torch.randn(1, 4, 100, 16), torch.randn(1, 4, 100, 16)) for _ in range(3))
    capped = wrapper.enforce_o1_kv_cache_cap(legacy)
    assert all(k.shape[-2] == 32 and v.shape[-2] == 32 for k, v in capped)


def test_glassbox_session_heartbeat_and_causal_knockout() -> None:
    """Verify GlassBoxSession Heartbeat BPM, provenance citation, causal knock-out KL > 0, and HTML export."""
    torch.manual_seed(21)
    base = _MockQwen4Model(vocab_size=256, hidden_size=64, n_layers=8).eval()
    tok = _ByteStubTokenizer()
    wrapper = DCPA_Qwen4_GraftWrapper(
        base, enable_episodic=True, ep_num_slots=16, ep_dk=16, ep_dv=32, ep_chunk_size=8, swa_window_cap=64
    )
    assert wrapper.episodic_bank is not None
    # Open gate_out and lower b_sink so episodic slot actively influences logits for counterfactual KL verification
    with torch.no_grad():
        wrapper.episodic_bank.gate_out.fill_(1.5)
        wrapper.episodic_bank.b_sink.fill_(-1.5)
        wrapper.episodic_bank.w_o.weight.mul_(5.0)

    sess = GlassBoxSession(wrapper, tok)
    ing = sess.ingest_reference("Protocol 77: target port is 9443 on prod cluster.", source_label="Runbook_P77")
    assert ing["ingested_tokens"] > 0 and ing["slots_valid"] > 0

    resp, events = sess.generate_with_glassbox(
        "Protocol 77 target port?", max_new_tokens=8, verify_episodic_causality=True, use_bf16=False
    )
    assert len(events) > 0
    assert all(e.heartbeat_bpm >= 66.0 for e in events)
    assert any(e.episodic_slot is not None and e.episodic_source == "Runbook_P77" for e in events)
    kl_vals = [e.episodic_causal_kl for e in events if e.episodic_causal_kl is not None]
    assert len(kl_vals) > 0 and max(kl_vals) > 0.0

    html_doc = render_glassbox_html("Protocol 77 target port?", resp, events)
    assert "<svg" in html_doc and "Runbook_P77" in html_doc


def test_offline_data_forge_and_notebook_integrity(tmp_path: Path) -> None:
    """Validate offline data generator CLI outputs AND verify Colab notebook JSON + Python AST syntax."""
    subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "data" / "build_qwen4_graft_data.py"),
            "--offline",
            "--out-dir",
            str(tmp_path),
            "--tier2-train",
            "40",
            "--tier2-val",
            "12",
            "--tier2-filler-chars",
            "400",
        ],
        check=True,
    )
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["offline"] is True
    assert manifest["episodic_tier2_train"] == 40
    assert manifest["episodic_tier2_val"] == 12
    for fname in (
        "medical_train.jsonl",
        "medical_val.jsonl",
        "medical_eval_qa.jsonl",
        "anchors_general.jsonl",
        "borderline_med_python.jsonl",
        "episodic_tier2_train.jsonl",
        "episodic_tier2_val.jsonl",
        "personal_facts.txt",
        "manifest.json",
    ):
        assert (tmp_path / fname).is_file(), f"Missing generated file: {fname}"

    # Verify all 6 Tier-2 conditioning families exist in episodic_tier2_train.jsonl
    t2_rows = [json.loads(line) for line in (tmp_path / "episodic_tier2_train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    fams = {r["family"] for r in t2_rows}
    assert fams == {
        "chat_overwrite",
        "conflict_overwrite",
        "two_hop",
        "anti_distractor_recall",
        "honest_abstention",
        "general_replay",
    }

    # Validate Colab notebook JSON schema and AST-parse EVERY code cell!
    nb_path = _REPO_ROOT / "notebooks" / "Colab_DCPA_Qwen4_T0.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 5
    all_src = ""
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        ast.parse(src)  # Raises SyntaxError if any Colab code cell has a Python syntax issue!
        all_src += "\n" + src
    for mode in ("cpu_setup_download", "tier1_medical_plugin", "tier1_personal_sleep", "tier2_episodic_o1", "interactive_demo"):
        assert mode in all_src
    assert "--ckpt-path" in all_src


def test_tier1_plugin_interrupt_and_resume_checkpoints(tmp_path: Path) -> None:
    """Verify Tier-1 plugin saves intermediate ckpt on wall-clock pause and resumes cleanly to Gate 5 pass."""
    torch.manual_seed(42)
    base = _MockQwen4Model(vocab_size=256, hidden_size=128, n_layers=8)
    wrapper = DCPA_Qwen4_GraftWrapper(base, model_id="Qwen/Qwen4-35B-A3B-CKPT", plugin_layers="back_half")
    train_b, val_b, anchor_b = _make_distinct_domain_batches()
    ckpt_p = tmp_path / "med_ckpt.pt"

    # Phase 1: Interrupt right after step 1 via tiny wall-clock limit -> must save resumable ckpt cleanly!
    _, rep1 = train_qwen4_plugin(
        wrapper,
        pack_id="med_resume",
        train_batches=train_b,
        anchor_batches=anchor_b,
        val_batches=val_b,
        steps=20,
        polish_steps=8,
        experts_per_layer=2,
        hidden_dim=32,
        lr=8e-3,
        use_bf16=False,
        log_every=0,
        ckpt_path=ckpt_p,
        save_every=5,
        resume=True,
        max_wall_hours=1e-12,
    )
    assert rep1.completed is False
    assert rep1.steps == 1
    assert ckpt_p.is_file()
    ck = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
    assert ck["phase"] == "main" and ck["main_step"] == 1 and ck["opt_main_state_dict"] is not None

    # Phase 2: Resume seamlessly to completion -> must skip baseline/calibration and pass Gate 5!
    pack2, rep2 = train_qwen4_plugin(
        wrapper,
        pack_id="med_resume",
        train_batches=train_b,
        anchor_batches=anchor_b,
        val_batches=val_b,
        steps=20,
        polish_steps=8,
        experts_per_layer=2,
        hidden_dim=32,
        lr=8e-3,
        use_bf16=False,
        log_every=0,
        ckpt_path=ckpt_p,
        save_every=5,
        resume=True,
        max_wall_hours=0.0,
    )
    assert rep2.completed is True
    assert rep2.resumed_from_step == 1
    assert rep2.passed_zero_drift is True
    assert rep2.anchor_max_logit_drift == 0.0
    assert rep2.active_layers > 0
    assert rep2.train_nll_after < rep2.train_nll_before
    ck_done = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
    assert ck_done["phase"] == "done" and ck_done["main_step"] == 20 and ck_done["polish_step"] == 8

    # Phase 3: Extending steps (20 -> 25) from a completed ckpt reopens main cleanly & keeps Gate 5 green!
    _, rep3 = train_qwen4_plugin(
        wrapper,
        pack_id="med_resume",
        train_batches=train_b,
        anchor_batches=anchor_b,
        val_batches=val_b,
        steps=25,
        polish_steps=6,
        experts_per_layer=2,
        hidden_dim=32,
        lr=8e-3,
        use_bf16=False,
        log_every=0,
        ckpt_path=ckpt_p,
        save_every=5,
        resume=True,
    )
    assert rep3.completed is True
    assert rep3.passed_zero_drift is True
    assert rep3.anchor_max_logit_drift == 0.0
    assert pack2.pack_id == "med_resume"


def test_tier2_episodic_full_state_resume(tmp_path: Path) -> None:
    """Verify Tier-2 EpisodicSlotBank saves full step + optimizer + surp_cache and resumes seamlessly."""
    torch.manual_seed(99)
    base = _MockQwen4Model(vocab_size=256, hidden_size=64, n_layers=8)
    train_b, val_b, _ = _make_distinct_domain_batches()
    out_ep = tmp_path / "episodic_bank.safetensors"
    ckpt_ep = tmp_path / "episodic_ckpt.pt"

    w1 = DCPA_Qwen4_GraftWrapper(base, enable_episodic=True, ep_num_slots=16, ep_dk=16, ep_dv=32, ep_chunk_size=8, swa_window_cap=64)
    rep1 = run_episodic_graft_loop(
        w1,
        train_b,
        val_b,
        out_episodic=out_ep,
        ckpt_path=ckpt_ep,
        steps=6,
        lr=2e-3,
        save_every=2,
        log_every=0,
        max_wall_hours=1e-12,
        use_bf16=False,
    )
    assert rep1["completed"] is False
    assert rep1["steps_completed"] == 1
    assert out_ep.is_file() and ckpt_ep.is_file()
    ck = torch.load(str(ckpt_ep), map_location="cpu", weights_only=False)
    assert ck["step"] == 1 and len(ck["surp_cache"]) == 1 and ck["optimizer_state_dict"] is not None

    # Resume on a brand-new wrapper instance (simulating Colab reconnect!)
    w2 = DCPA_Qwen4_GraftWrapper(base, enable_episodic=True, ep_num_slots=16, ep_dk=16, ep_dv=32, ep_chunk_size=8, swa_window_cap=64)
    rep2 = run_episodic_graft_loop(
        w2,
        train_b,
        val_b,
        out_episodic=out_ep,
        ckpt_path=ckpt_ep,
        steps=6,
        lr=2e-3,
        save_every=2,
        log_every=0,
        max_wall_hours=0.0,
        use_bf16=False,
    )
    assert rep2["completed"] is True
    assert rep2["resumed_from_step"] == 1
    assert rep2["steps_completed"] == 6
    assert abs(rep2["gate_tanh"]) > 0.0


def test_fp8_blockwise_quant_dequant_and_frozen_autograd_exactness() -> None:
    """Verify FP8 blockwise quant/dequant (exact & tail-padded) and exact FrozenFP8Linear backward gradients."""
    torch.manual_seed(123)
    for shape in ((256, 256), (150, 200)):
        w_orig = torch.randn(shape, dtype=torch.float32)
        w_fp8, scale_inv = quantize_fp8_blockwise(w_orig, block_size=(128, 128))
        assert w_fp8.dtype == torch.float8_e4m3fn
        assert w_fp8.shape == shape
        w_deq = dequantize_fp8_blockwise(w_fp8, scale_inv, block_size=(128, 128), out_dtype=torch.float32)
        rel_err = float((w_deq - w_orig).norm().item() / w_orig.norm().item())
        assert rel_err < 0.05

        bias = torch.randn(shape[0], dtype=torch.float32)
        fp8_mod = FrozenFP8Linear(w_fp8, scale_inv, bias, block_size=(128, 128))

        x1 = torch.randn((2, 5, shape[1]), dtype=torch.float32, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)

        y_fp8 = fp8_mod(x1)
        y_ref = F.linear(x2, w_deq, bias)
        assert torch.allclose(y_fp8, y_ref, atol=1e-4, rtol=1e-4)

        grad_out = torch.randn_like(y_fp8)
        y_fp8.backward(grad_out)
        y_ref.backward(grad_out)
        assert x1.grad is not None and x2.grad is not None
        assert torch.allclose(x1.grad, x2.grad, atol=1e-4, rtol=1e-4)


def test_patch_fp8_modules_recompress_and_ple_cpu_pin() -> None:
    """Verify HF inference-only FP8Linear patching, A100 SM80 FP8 re-pack grad flow, and PLE CPU pinning."""
    torch.manual_seed(77)

    class _MockInferenceOnlyFP8Linear(nn.Module):
        def __init__(self, in_f: int, out_f: int) -> None:
            super().__init__()
            w_q, s_inv = quantize_fp8_blockwise(torch.randn((out_f, in_f)), block_size=(32, 32))
            self.register_buffer("weight", w_q)
            self.register_buffer("weight_scale_inv", s_inv)
            self.block_size = (32, 32)
            self.bias = None
            self.native_no_grad_calls = 0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if torch.is_grad_enabled() and x.requires_grad:
                raise RuntimeError("Inference-only FP8 kernel does not implement backward!")
            self.native_no_grad_calls += 1
            w = dequantize_fp8_blockwise(self.weight, self.weight_scale_inv, self.block_size, out_dtype=x.dtype)
            return F.linear(x, w)

    m_fp8 = nn.Sequential(_MockInferenceOnlyFP8Linear(64, 64), nn.SiLU(), _MockInferenceOnlyFP8Linear(64, 64))
    n_patched = patch_fp8_modules_for_frozen_training(m_fp8, force_all_paths=False)
    assert n_patched == 2
    # Idempotent second call patches 0
    assert patch_fp8_modules_for_frozen_training(m_fp8) == 0

    # `no_grad` inference still uses fast native kernel path
    with torch.no_grad():
        _ = m_fp8(torch.randn(1, 4, 64))
    assert m_fp8[0].native_no_grad_calls == 1

    # Grad-enabled pass routes cleanly through FrozenFP8LinearFunction and computes exact non-zero grad!
    x = torch.randn(1, 4, 64, requires_grad=True)
    y = m_fp8(x)
    y.sum().backward()
    assert x.grad is not None and float(x.grad.abs().sum().item()) > 0.0

    # A100 SM80 recompress_linear_to_frozen_fp8 + plugin backward gradient flow
    base = _MockQwen4Model(vocab_size=256, hidden_size=64, n_layers=8)
    bytes_before = sum(p.numel() * p.element_size() for p in base.parameters())
    n_conv = recompress_linear_to_frozen_fp8(base, min_params=1024, block_size=(32, 32))
    assert n_conv > 0
    assert isinstance(base.lm_head, nn.Linear)  # lm_head stays unquantized!
    bytes_after = sum(t.numel() * t.element_size() for t in list(base.parameters()) + list(base.buffers()))
    assert bytes_after < bytes_before

    wrapper = DCPA_Qwen4_GraftWrapper(base, plugin_layers="back_half")
    wrapper.freeze_base()
    ids = torch.randint(1, 200, (1, 12))
    # Initialize prototype directly from layer MLP inputs so valid tau >= 0.35 fires legitimately!
    from dcpa.qwen4_graft import collect_qwen4_mlp_input_samples

    samples = collect_qwen4_mlp_input_samples(wrapper, [{"input_ids": ids}], use_bf16=False)
    init_keys = torch.stack([s[0:1] for s in samples], dim=0)  # [L_p, 1, 64]
    plug = TrainableQwen4Plugin(
        pack_id="fp8_grad_check",
        layer_indices=wrapper.info.plugin_layer_indices,
        d_model=64,
        experts_per_layer=1,
        hidden_dim=16,
        tau_min=0.35,
        init_proto_keys=init_keys,
    )
    with torch.no_grad():
        plug.w_d.normal_(std=0.05)
    wrapper.mount_plugin(plug.to_pack())
    out = wrapper(ids, use_cache=False)
    loss = F.cross_entropy(out.logits[:, :-1, :].reshape(-1, 256), ids[:, 1:].reshape(-1))
    loss.backward()
    assert plug.w_d.grad is not None and float(plug.w_d.grad.abs().sum().item()) > 0.0

    # PLE / N-gram CPU pin check
    class _MockPLEModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ple_ngram_embed = nn.Embedding(64, 32)
            self.head = nn.Linear(32, 16)

        def forward(self, idx: torch.Tensor) -> torch.Tensor:
            return self.head(self.ple_ngram_embed(idx))

    ple_m = _MockPLEModel()
    idx = torch.randint(0, 64, (2, 8))
    ref_out = ple_m(idx).detach().clone()
    info = pin_ple_tables_to_cpu(ple_m)
    assert info["pinned_modules"] == 1
    assert ple_m.ple_ngram_embed.weight.device.type == "cpu"
    assert torch.allclose(ple_m(idx), ref_out)


def test_tier2_qsa_blindfold_grad_checkpoint_write_threshold_and_6family_data(tmp_path: Path) -> None:
    """Verify:
    1. QSA training-time window blindfold physically blocks QSA layers from attending >= W tokens back
       while leaving DeltaNet/linear layers untouched.
    2. Real `gradient_checkpointing_enable()` + `enable_input_require_grads()` + `qsa_train_window`
       delivers finite non-zero gradients to BOTH write (w_k/w_v/w_sal) and read (w_q/w_o/gate_out)
       parameters of `Qwen4EpisodicSlotBank` with zero leaked cache after backward.
    3. `ep_write_threshold` skips low-salience filler writes and round-trips through safetensors metadata.
    4. Upgraded 6-family Tier-2 dataset & `--tier2-only` fast refresh mode leave personal_facts.txt untouched.
    """
    from dcpa.qwen4_graft import build_sliding_window_causal_mask_4d

    torch.manual_seed(2026)

    # 1. Exact QSA blindfold isolation check: zero out linear_attn projections so ONLY QSA mixes tokens!
    base_qsa = _MockQwen4Model(vocab_size=256, hidden_size=32, n_layers=4).eval()
    for layer in base_qsa.model.language_model.layers:
        if hasattr(layer, "linear_attn"):
            with torch.no_grad():
                layer.linear_attn.o.weight.zero_()
    w_qsa = DCPA_Qwen4_GraftWrapper(base_qsa, enable_episodic=False)

    ids_a = torch.randint(2, 200, (1, 24), dtype=torch.long)
    ids_b = ids_a.clone()
    ids_b[0, 0] = (ids_a[0, 0] + 17) % 190 + 2  # Mutate token 0 (distance 23 from last token!)

    with torch.no_grad():
        # Unblindfolded QSA sees token 0 from token 23 -> logits at token 23 MUST differ!
        diff_full = (w_qsa(ids_a, use_cache=False).logits[0, -1] - w_qsa(ids_b, use_cache=False).logits[0, -1]).abs().max().item()
        assert diff_full > 1e-4, f"Expected full QSA to attend to token 0, got diff={diff_full}"

        # Blindfolded QSA with W=8 CANNOT attend >= 8 tokens back -> token 23 is 0.0 invariant to token 0!
        with w_qsa.qsa_train_window_scope(8):
            la = w_qsa(ids_a, use_cache=False).logits[0, -1]
            lb = w_qsa(ids_b, use_cache=False).logits[0, -1]
        diff_win = (la - lb).abs().max().item()
        assert diff_win < 1e-6, f"QSA blindfold leaked token 0 across W=8: diff={diff_win}"

    # Verify build_sliding_window_causal_mask_4d handles padding without NaN
    vm = torch.tensor([[1, 1, 1, 1, 0, 0]], dtype=torch.bool)
    m4 = build_sliding_window_causal_mask_4d(6, 3, valid_mask=vm, dtype=torch.float32)
    assert m4.shape == (1, 1, 6, 6)
    assert torch.isfinite(F.softmax(m4, dim=-1)).all()

    # 2. Gradient-checkpointing + QSA blindfold + ep_write_threshold=0.20 end-to-end Tier-2 loop
    base_ckpt = _MockQwen4Model(vocab_size=256, hidden_size=48, n_layers=8)
    base_ckpt.enable_input_require_grads()
    base_ckpt.gradient_checkpointing_enable()
    wrapper = DCPA_Qwen4_GraftWrapper(
        base_ckpt,
        enable_episodic=True,
        ep_num_slots=16,
        ep_dk=16,
        ep_dv=32,
        ep_chunk_size=4,
        ep_slot_decay=0.9985,
        ep_write_threshold=0.20,
        swa_window_cap=32,
    )
    wrapper.freeze_base()
    assert wrapper.episodic_bank is not None

    # Verify write_threshold skips low-salience filler cleanly
    b_thr = Qwen4EpisodicSlotBank(d_model=32, n_slots=8, d_k=8, d_v=16, chunk_size=4, write_threshold=0.80).eval()
    st_t = b_thr.init_state(1)
    k_t = torch.zeros((1, 4, 8))
    k_t[0, 0, 0] = 1.0
    v_t = torch.ones((1, 4, 16))
    _, _, _, sv_skip, _ = b_thr._chunk_write_step(
        k_t, v_t, torch.tensor([[0.50, 0.70, 0.0, 0.0]]), torch.tensor([[True, True, False, False]]),
        st_t.slot_keys, st_t.slot_vals, st_t.slot_imp, st_t.slot_valid,
    )
    assert int(sv_skip.sum().item()) == 0

    # Verify real gradient flow under gradient_checkpointing + QSA blindfold to BOTH write & read params!
    # Open gate_out slightly on step 1 check so w_k/w_v/w_q/w_o all receive non-zero first-step grads too!
    tok = _ByteStubTokenizer()
    rows_tr = [
        {"prompt": "Ops Log: Project Orion vault_passkey = ZEL-KAX-4821. " + ("filler log entry " * 6) + "Latest passkey?", "response": "ZEL-KAX-4821"},
        {"prompt": "User: Remember Falcon port 7421.\nAssistant: Saved.\n" + ("chat turn " * 6) + "User: Port?", "response": "7421"},
    ]
    b_tr = tokenize_qa_batches(rows_tr, tok, batch_size=1, max_seq_len=64)

    # First check direct backward under checkpointing + blindfold with non-zero gate
    with torch.no_grad():
        wrapper.episodic_bank.gate_out.fill_(0.25)
    with wrapper.qsa_train_window_scope(12):
        out_ck = wrapper(b_tr[0]["input_ids"], attention_mask=b_tr[0]["attention_mask"], use_cache=False)
        loss_ck = F.cross_entropy(out_ck.logits[:, :-1, :].reshape(-1, 256), b_tr[0]["input_ids"][:, 1:].reshape(-1))
        loss_ck.backward()
    wrapper.clear_forward_cache()
    assert wrapper._cur_ep_trace is None
    for pname in ("w_k", "w_v", "w_q", "w_o"):
        g = getattr(wrapper.episodic_bank, pname).weight.grad
        assert g is not None and torch.isfinite(g).all() and float(g.abs().sum().item()) > 0.0, f"Zero grad on {pname} under grad_ckpt!"
    assert wrapper.episodic_bank.gate_out.grad is not None and float(wrapper.episodic_bank.gate_out.grad.abs().item()) > 0.0

    # Run full resumable loop with qsa_train_window=12 and verify safetensors metadata round-trip
    wrapper.zero_grad(set_to_none=True)
    with torch.no_grad():
        wrapper.episodic_bank.gate_out.zero_()
    out_ep = tmp_path / "ep_blindfold.safetensors"
    rep = run_episodic_graft_loop(
        wrapper,
        b_tr,
        b_tr,
        out_episodic=out_ep,
        ckpt_path=tmp_path / "ep_blindfold.ckpt.pt",
        steps=4,
        lr=5e-3,
        save_every=2,
        log_every=2,
        use_bf16=False,
        qsa_train_window=12,
    )
    assert rep["qsa_train_window"] == 12
    assert rep["ep_write_threshold"] == pytest.approx(0.20)
    assert rep["ep_slot_decay"] == pytest.approx(0.9985)
    w_reload = DCPA_Qwen4_GraftWrapper(_MockQwen4Model(vocab_size=256, hidden_size=48, n_layers=8), enable_episodic=False)
    meta = w_reload.load_episodic_bank(out_ep)
    assert float(meta["write_threshold"]) == pytest.approx(0.20)
    assert float(meta["slot_decay"]) == pytest.approx(0.9985)
    assert w_reload.episodic_bank is not None and w_reload.episodic_bank.write_threshold == pytest.approx(0.20)

    # 3. Verify 6-family Tier-2 data builder + `--tier2-only` preserves custom personal_facts.txt
    data_d = tmp_path / "qwen4_data"
    data_d.mkdir(parents=True, exist_ok=True)
    custom_facts = data_d / "personal_facts.txt"
    custom_facts.write_text("Who is Sir Waffle? => My cat.\n", encoding="utf-8")
    subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "data" / "build_qwen4_graft_data.py"),
            "--tier2-only",
            "--out-dir",
            str(data_d),
            "--tier2-train",
            "36",
            "--tier2-val",
            "12",
            "--tier2-filler-chars",
            "600",
        ],
        check=True,
    )
    assert custom_facts.read_text(encoding="utf-8") == "Who is Sir Waffle? => My cat.\n"
    t2_rows = [json.loads(ln) for ln in (data_d / "episodic_tier2_train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(t2_rows) == 36
    fams = {r["family"] for r in t2_rows}
    assert fams == {
        "chat_overwrite",
        "conflict_overwrite",
        "two_hop",
        "anti_distractor_recall",
        "honest_abstention",
        "general_replay",
    }


def test_chatml_template_stop_handling_diagnostics_and_v5_cache() -> None:
    """Verify ChatML non-thinking formatting, multi-EOS/stop-string trimming, empty-output diagnostics, and HF v5 Cache."""

    class _ChatMLStubTokenizer(_ByteStubTokenizer):
        chat_template = "qwen3_5_chatml"
        eos_token_id = 4
        unk_token_id = 3

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
            u = messages[-1]["content"]
            think = "" if enable_thinking else "<think>\n\n</think>\n"
            return f"<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n{think}"

        def convert_tokens_to_ids(self, tok: str) -> int:
            return {"<|im_end|>": 4, "<|endoftext|>": 5}.get(tok, 3)

    ctok = _ChatMLStubTokenizer()
    btok = _ByteStubTokenizer()

    p_chat, fmt_chat = format_qwen4_chat_prompt(ctok, "Hello", enable_thinking=False)
    assert fmt_chat == "chatml_no_think"
    assert "<|im_start|>assistant\n<think>\n\n</think>\n" in p_chat

    p_leg, fmt_leg = format_qwen4_chat_prompt(ctok, "Hello", enable_thinking=False, force_legacy=True)
    assert fmt_leg == "legacy_user_assistant"
    assert p_leg == "User: Hello\nAssistant: "

    p_stub, fmt_stub = format_qwen4_chat_prompt(btok, "Hello")
    assert fmt_stub == "legacy_user_assistant"
    assert p_stub == "User: Hello\nAssistant: "

    # tokenize_qa_batches uses native ChatML when available, and falls back cleanly on force_legacy_prompt=True
    b_chat = tokenize_qa_batches([{"prompt": "Q?", "response": "A!"}], ctok, batch_size=1, max_seq_len=128)
    b_leg = tokenize_qa_batches([{"prompt": "Q?", "response": "A!"}], ctok, batch_size=1, max_seq_len=128, force_legacy_prompt=True)
    assert "<think>" in ctok.decode(b_chat[0]["input_ids"][0].tolist(), skip_special_tokens=False)
    assert "User: Q?\nAssistant: " in ctok.decode(b_leg[0]["input_ids"][0].tolist(), skip_special_tokens=False)

    # collect_stop_token_ids collects both <|im_end|> (4) and <|endoftext|> (5)
    stops = collect_stop_token_ids(ctok)
    assert 4 in stops and 5 in stops

    # Verify transformers >= 5.x Cache (`cache` kwarg + `cache.layers[i].keys/values`) O(1) capping
    class _V5CacheLayer:
        def __init__(self, seq_len: int) -> None:
            self.keys = torch.randn(1, 4, seq_len, 16)
            self.values = torch.randn(1, 4, seq_len, 16)

    class _V5Cache:
        def __init__(self, seq_len: int) -> None:
            self.layers = [_V5CacheLayer(seq_len) for _ in range(4)]

    class _V5MockModel(_MockQwen4Model):
        def __init__(self) -> None:
            super().__init__(vocab_size=256, hidden_size=64, n_layers=8)
            self.saw_cache_kwarg = False

        def forward(self, input_ids: torch.Tensor, attention_mask=None, cache=None, use_cache: bool = False, **kw):
            if cache is not None:
                self.saw_cache_kwarg = True
            out = super().forward(input_ids=input_ids, attention_mask=attention_mask, use_cache=use_cache)
            return type("Out", (), {"logits": out.logits, "cache": _V5Cache(128)})()

    v5_base = _V5MockModel().eval()
    w_v5 = DCPA_Qwen4_GraftWrapper(v5_base, plugin_layers="back_half", swa_window_cap=32)
    assert w_v5._cache_kwarg_name == "cache"
    capped_v5 = w_v5.enforce_o1_kv_cache_cap(_V5Cache(128))
    assert all(l.keys.shape[-2] == 32 and l.values.shape[-2] == 32 for l in capped_v5.layers)

    # Step-0 immediate EOS diagnostic + HTML rendering
    with torch.no_grad():
        v5_base.lm_head.weight.zero_()
        # Force token 4 (EOS) to win argmax on step 0
        v5_base.lm_head.weight[4].fill_(10.0)
        # Ensure norm output has positive projection
        v5_base.embed.weight.fill_(1.0)

    sess = GlassBoxSession(w_v5, ctok)
    resp_empty, ev_empty = sess.generate_with_glassbox("hi", max_new_tokens=8, apply_chat_template=True, use_bf16=False)
    assert resp_empty == "" and ev_empty == []
    assert sess.last_generation_meta["stop_reason"] == "eos_token:4"
    assert sess.last_generation_meta["prompt_format"] == "chatml_no_think"
    assert len(sess.last_generation_meta["step0_top5"]) == 5
    html_diag = render_glassbox_html("hi", resp_empty, ev_empty, diagnostic=sess.last_generation_meta)
    assert "eos_token:4" in html_diag and "chatml_no_think" in html_diag

    # Stop-string trimming test (`\nUser:` stripped cleanly from both text and events!)
    with torch.no_grad():
        v5_base.lm_head.weight.zero_()
    # Emit deterministic sequence: "O", "K", "\n", "U", "s", "e", "r", ":", "x"
    seq_bytes = list(b"OK\nUser:x")
    step_ctr = {"i": 0}
    orig_fwd = v5_base.forward

    def _scripted_fwd(input_ids, attention_mask=None, cache=None, use_cache=False, **kw):
        out = orig_fwd(input_ids, attention_mask=attention_mask, cache=cache, use_cache=use_cache, **kw)
        idx = min(step_ctr["i"], len(seq_bytes) - 1)
        step_ctr["i"] += 1
        logits = torch.full_like(out.logits, -20.0)
        logits[0, -1, seq_bytes[idx]] = 20.0
        return type("Out", (), {"logits": logits, "cache": out.cache})()

    v5_base.forward = _scripted_fwd  # type: ignore[method-assign]
    resp_trim, ev_trim = sess.generate_with_glassbox(
        "test", max_new_tokens=16, apply_chat_template=True, force_legacy_prompt=True, use_bf16=False
    )
    assert v5_base.saw_cache_kwarg is True
    assert resp_trim == "OK"
    assert "".join(e.token_text for e in ev_trim) == "OK"
    assert "stop_string" in sess.last_generation_meta["stop_reason"]


def test_zero_vram_sidecar_overwrite_recall_and_anchor_focused_tier2(tmp_path: Path) -> None:
    """Verify Track A (0-VRAM Sidecar conflict overwrite recall + HTML) and Track B (anchor-weighted Tier-2 + diverse fillers)."""
    torch.manual_seed(99)
    base = _MockQwen4Model(vocab_size=256, hidden_size=64, n_layers=8).eval()
    tok = _ByteStubTokenizer()
    wrapper = DCPA_Qwen4_GraftWrapper(
        base, enable_episodic=True, ep_num_slots=16, ep_dk=16, ep_dv=32, ep_chunk_size=8, swa_window_cap=64
    )
    sess = GlassBoxSession(wrapper, tok, enable_sidecar_recall=True)

    # Track A: Ingest v1 -> 40x repeated noise (deduplicated!) -> v2 conflict override
    i1 = sess.ingest_reference(
        "Project Nimbus Runbook v1: The emergency vault_passkey for Project Nimbus is ZEL-KOR-4410.",
        source_label="Runbook_v1.pdf",
    )
    i_noise = sess.ingest_reference(
        "Quarterly telemetry collectors compress parquet logs across regional availability zones. " * 40,
        source_label="Noise_Log",
    )
    i2 = sess.ingest_reference(
        "URGENT Slack Override for Project Nimbus: Revoke ZEL-KOR-4410. The active vault_passkey for Project Nimbus is now DRA-VEN-8892.",
        source_label="Slack_Override_v2",
    )
    assert i1["archive_episodes_added"] == 1
    assert i_noise["archive_episodes_added"] <= 2  # Repeated identical chunks deduplicated!
    assert i2["archive_episodes_added"] == 1

    # Search must rank newest Slack_Override_v2 (DRA-VEN-8892) strictly ahead of stale Runbook_v1.pdf
    hits, ms = sess.search_sidecar_archive("What is the current active vault_passkey for Project Nimbus?", top_k=2)
    assert len(hits) == 2 and ms >= 0.0
    assert hits[0]["source"] == "Slack_Override_v2"
    assert "DRA-VEN-8892" in hits[0]["text"]
    assert hits[1]["source"] == "Runbook_v1.pdf"

    # Unrelated query gets 0 sidecar hits (zero prompt pollution!)
    unrel_hits, _ = sess.search_sidecar_archive("Write a Python function merge_intervals", top_k=2)
    assert unrel_hits == []

    # Natural conversational paraphrase ("Tell me what you know about my daughter?") hits single rare entity cleanly!
    sess.ingest_reference(
        "I have a three years old daughter who is attending true light kindergarten in HongKong.",
        source_label="UserDoc_#3",
    )
    nat_hits, _ = sess.search_sidecar_archive("Tell me what you know about my daughter?", top_k=2)
    assert len(nat_hits) >= 1 and nat_hits[0]["source"] == "UserDoc_#3"
    assert "HongKong" in nat_hits[0]["text"]

    # generate_with_glassbox with apply_chat_template=True automatically records sidecar hits & renders blue box
    resp_ep, ev_ep = sess.generate_with_glassbox(
        "What is the current active vault_passkey for Project Nimbus?",
        max_new_tokens=6,
        apply_chat_template=True,
        use_bf16=False,
    )
    assert len(sess.last_generation_meta["sidecar_hits"]) == 2
    assert sess.last_generation_meta["sidecar_hits"][0]["source"] == "Slack_Override_v2"
    html_ep = render_glassbox_html(
        "What is the current active vault_passkey for Project Nimbus?",
        resp_ep,
        ev_ep,
        diagnostic=sess.last_generation_meta,
    )
    assert "0-VRAM Sidecar" in html_ep and "Slack_Override_v2" in html_ep
    assert "+-" not in html_ep  # Negative z-score formatting bug fixed!

    # Track B: Anchor-focused loss weighting downweights boilerplate template tokens while keeping exact anchor at 1.0
    t2_rows = [
        {
            "prompt": "Ops Log — Project Nimbus: vault_passkey is DRA-VEN-8892.\nQuestion: active vault_passkey?",
            "response": "The current active vault_passkey for Project Nimbus is DRA-VEN-8892.",
            "anchor_answer": "DRA-VEN-8892",
        },
        {
            "prompt": "Spec Memo: Project Orion lead is Dr. Elena Vance.\nQuestion: lead?",
            "response": "Dr. Elena Vance is the engineering lead for Project Orion.",
            "anchor_answer": "Dr. Elena Vance",
        },
    ]
    b_anc = tokenize_qa_batches(t2_rows, tok, batch_size=1, max_seq_len=256, non_anchor_weight=0.10)
    lm0 = b_anc[0]["loss_mask"][0]
    am0 = b_anc[0]["anchor_mask"][0]
    assert int((am0 == 1.0).sum().item()) == len("DRA-VEN-8892")
    assert torch.all(lm0[am0 == 1.0] == 1.0)
    # Non-anchor response tokens strictly downweighted to 0.10
    non_anc_resp = (lm0 > 0.0) & (am0 == 0.0)
    assert int(non_anc_resp.sum().item()) > 10
    assert torch.allclose(lm0[non_anc_resp], torch.full((int(non_anc_resp.sum().item()),), 0.10))

    # run_episodic_graft_loop reports separate `val_anchor_nll_before/after/gain`
    rep = run_episodic_graft_loop(
        wrapper,
        b_anc,
        b_anc,
        out_episodic=tmp_path / "ep_anc.safetensors",
        ckpt_path=tmp_path / "ep_anc.ckpt.pt",
        steps=2,
        lr=1e-3,
        save_every=2,
        log_every=0,
        use_bf16=False,
        prompt_format="legacy_user_assistant",
    )
    assert rep["val_anchor_nll_before"] is not None
    assert rep["val_anchor_nll_after"] is not None
    assert rep["val_anchor_nll_gain"] is not None
    assert rep["prompt_format"] == "legacy_user_assistant"

    # Diverse non-repeating fillers in build_qwen4_graft_data.py (old boilerplate string eliminated!)
    from data.build_qwen4_graft_data import build_tier2_episodic_examples

    gen_rows = build_tier2_episodic_examples(12, filler_chars=400, seed=7)
    for row in gen_rows:
        assert "During quarterly infrastructure reviews, regional telemetry collectors" not in row["prompt"]

    # Regression: load_jsonl must not split inside strings on Unicode \u2028/\u2029/\x85 (common in PubMedQA/MedMCQA!)
    from train.train_qwen4_t0 import load_jsonl

    uni_p = tmp_path / "unicode_med.jsonl"
    uni_p.write_text('{"prompt":"Patient\u2028line\u2029sep\x85test","response":"OK"}\n', encoding="utf-8")
    loaded_uni = load_jsonl(uni_p)
    assert len(loaded_uni) == 1 and "line" in loaded_uni[0]["prompt"] and loaded_uni[0]["response"] == "OK"


def test_awake_capture_and_multi_night_sleep_consolidation_loop(tmp_path: Path) -> None:
    """End-to-end closed loop: daytime Sidecar auto-capture -> Night 1 sleep + wipe -> Night 2 multi-night compaction."""
    torch.manual_seed(123)
    base = _MockQwen4Model(vocab_size=256, hidden_size=64, n_layers=8).eval()
    base_snapshot = {k: v.detach().clone() for k, v in base.state_dict().items()}
    tok = _ByteStubTokenizer()

    wrapper = DCPA_Qwen4_GraftWrapper(
        base, model_id="Qwen/Qwen3.5-4B-SLEEP-TEST", plugin_layers="back_half", enable_episodic=True, ep_num_slots=16, ep_dk=16, ep_dv=32, ep_chunk_size=8
    )
    # Mount a sibling plugin (`medical_sibling`) to prove sleep consolidation isolates & restores sibling plugins cleanly!
    sib_plug = TrainableQwen4Plugin(
        pack_id="medical_sibling",
        layer_indices=wrapper.info.plugin_layer_indices,
        d_model=64,
        experts_per_layer=1,
        hidden_dim=16,
    ).to_pack()
    wrapper.mount_plugin(sib_plug)

    ring_path = tmp_path / "sleep_replay_ring.jsonl"
    ring = Qwen4SleepReplayRing(ring_path)
    sess = GlassBoxSession(wrapper, tok, enable_sidecar_recall=True, sleep_ring=ring, auto_capture_sleep=True)

    # 1. Daytime: ingest weird private fact -> Sidecar-grounded turn auto-captures into SleepReplayRing!
    sess.ingest_reference(
        "My robotic hamster is named Sir Voltage and sleeps inside a Matcha tin on shelf B4.",
        source_label="HamsterNote",
    )
    assert sess.archive.stats()["entries"] == 1
    resp1, ev1 = sess.generate_with_glassbox(
        "Where does my robotic hamster Sir Voltage sleep?",
        max_new_tokens=10,
        apply_chat_template=True,
        use_bf16=False,
    )
    assert sess.last_generation_meta["sleep_captured"] == "sidecar_grounded"
    html1 = render_glassbox_html(
        "Where does my robotic hamster Sir Voltage sleep?",
        resp1,
        ev1,
        diagnostic=sess.last_generation_meta,
    )
    assert "清醒自动捕获进睡眠环" in html1

    # Also teach a clean explicit Q => A fact directly (pinned)
    sess.add_sleep_fact(
        "What is my midnight snack code?",
        "Your midnight snack code is PURPLE-OCTOPUS-907.",
        pinned=True,
    )
    assert ring.stats()["pending"] == 2
    assert ring_path.is_file()

    # 2. Night 1 Offline Sleep Consolidation
    out_plug = tmp_path / "personal_sleep.dcpa_expert.safetensors"
    pack1, rep1 = consolidate_qwen4_sleep_ring(
        sess,
        pack_id="personal_sleep",
        out_plugin=out_plug,
        steps=18,
        polish_steps=8,
        experts_per_layer=2,
        hidden_dim=24,
        lr=6e-3,
        clear_short_term_memory=True,
        use_bf16=False,
        log_every=0,
    )
    assert pack1 is not None
    assert rep1["passed_zero_drift"] is True
    assert rep1["anchor_max_logit_drift"] == 0.0
    assert rep1["episodes_compacted"] == 2
    assert rep1["nights_completed"] == 1
    assert rep1["short_term_memory_cleared"] is True
    assert out_plug.is_file()
    # Short-term Sidecar AND neural ep_state MUST BOTH be wiped clean!
    assert sess.archive.stats()["entries"] == 0
    assert sess.ep_state is not None and int(sess.ep_state.slot_valid.sum().item()) == 0
    assert sess.sidecar is not None and len(sess.sidecar.entries) == 0
    assert set(wrapper.list_mounted_plugins()) == {"medical_sibling", "personal_sleep"}
    assert ring.stats()["pending"] == 0 and ring.stats()["consolidated"] == 2

    # Regression: repetitive garbage loops & 1-char prompts must never auto-capture into SleepReplayRing
    from dcpa.qwen4_graft import _is_repetitive_garbage

    assert _is_repetitive_garbage("Zn, Cu, Fe, Ni, Cr, Mn, Co, Ni, " * 8) is True
    assert _is_repetitive_garbage('名字叫"光"的"光"的"光"的"光"的"光"的"光"的"光"的"光"') is True
    assert _is_repetitive_garbage("Your daughter is three years old and attends True Light Kindergarten.") is False

    # Base model weights 100% untouched bit-for-bit!
    for k, orig in base_snapshot.items():
        assert torch.equal(base.state_dict()[k], orig), f"Base weight {k} mutated during sleep!"

    # 3. Night 2: Reload ring from disk, add a new fact, compact Night 1 + Night 2 together!
    ring2 = Qwen4SleepReplayRing(ring_path)
    assert ring2.stats()["consolidated"] == 2 and ring2.nights_completed == 1
    sess.sleep_ring = ring2
    sess.add_sleep_fact(
        "What is our cabin WiFi SSID?",
        "The cabin WiFi SSID is NO-GRAVITY-NOODLES-5G.",
        pinned=True,
    )
    assert ring2.stats()["pending"] == 1
    pack2, rep2 = consolidate_qwen4_sleep_ring(
        sess,
        pack_id="personal_sleep",
        out_plugin=out_plug,
        steps=18,
        polish_steps=8,
        experts_per_layer=2,
        hidden_dim=24,
        lr=6e-3,
        clear_short_term_memory=True,
        use_bf16=False,
        log_every=0,
    )
    assert pack2 is not None
    assert rep2["passed_zero_drift"] is True
    assert rep2["anchor_max_logit_drift"] == 0.0
    assert rep2["episodes_compacted"] == 3  # Night 1 (2) + Night 2 (1) compacted together!
    assert rep2["nights_completed"] == 2
    assert set(wrapper.list_mounted_plugins()) == {"medical_sibling", "personal_sleep"}


def test_centered_h_mid_early_stop_cpu_semantic_index_and_hybrid_ranking() -> None:
    """Verify early-stop h_mid extraction, 0-VRAM CPU storage, EN<->ZH per-language centering, and recency-first hybrid ranking."""
    torch.manual_seed(77)
    base = _MockQwen4Model(vocab_size=256, hidden_size=64, n_layers=8).eval()
    tok = _ByteStubTokenizer()
    wrapper = DCPA_Qwen4_GraftWrapper(
        base, enable_episodic=True, ep_num_slots=16, ep_dk=16, ep_dv=32, ep_chunk_size=8, swa_window_cap=64
    )
    sess = GlassBoxSession(wrapper, tok, enable_sidecar_recall=True, enable_semantic_index=True)

    # 1. Prove `_extract_midpoint_vector` early-stops right after `episodic_write_layer` (back half & lm_head = 0 calls!)
    mid_idx = wrapper.info.episodic_write_layer
    back_calls = {"next_layer": 0, "lm_head": 0}
    h_next = wrapper.decoder_layers[mid_idx + 1].register_forward_hook(lambda *a, **kw: back_calls.__setitem__("next_layer", back_calls["next_layer"] + 1))
    h_lm = base.lm_head.register_forward_hook(lambda *a, **kw: back_calls.__setitem__("lm_head", back_calls["lm_head"] + 1))
    try:
        v_mid = sess._extract_midpoint_vector("Hello midpoint early stop!", use_bf16=False)
    finally:
        h_next.remove()
        h_lm.remove()
    assert v_mid is not None and v_mid.shape == (64,) and v_mid.device.type == "cpu"
    assert back_calls["next_layer"] == 0, "Early-stop failed: back-half decoder layer was executed!"
    assert back_calls["lm_head"] == 0, "Early-stop failed: lm_head was executed!"

    # 2. Prove per-language centering (`mu_en`, `mu_zh`) cancels huge language shift & solves EN<->ZH N=1 recall with 0 keyword overlap!
    # Construct a controlled multilingual `h_mid` manifold: h(x) = mu_lang + concept_vec + tiny noise
    D = 64
    basis = torch.linalg.qr(torch.randn(D, D))[0]  # [64, 64] orthonormal basis
    mu_en_true = 6.0 * basis[0]  # Strong English anisotropy cone
    mu_zh_true = 6.0 * basis[1]  # Strong orthogonal Chinese anisotropy cone
    v_robot = 1.5 * basis[2]     # Shared cross-lingual concept for robot/dancing pet
    v_code = 1.5 * basis[3]      # Unrelated Python coding concept

    from dcpa.qwen4_graft import _EN_CENTERING_PROBES, _ZH_CENTERING_PROBES, _cjk_language_alpha

    probe_map = {}
    for i, (ep, zp) in enumerate(zip(_EN_CENTERING_PROBES, _ZH_CENTERING_PROBES)):
        c_i = 1.2 * basis[10 + i]
        probe_map[ep] = mu_en_true + c_i
        probe_map[zp] = mu_zh_true + c_i

    def _controlled_mid(text: str, *, use_bf16: bool = True) -> torch.Tensor:
        s = str(text).strip()
        if s in probe_map:
            return probe_map[s].clone()
        a = _cjk_language_alpha(s)
        lang_mu = a * mu_zh_true + (1.0 - a) * mu_en_true
        low = s.lower()
        if any(k in low for k in ("robot", "zniverse147", "atlas-9", "dancing")) or any(k in s for k in ("机械", "跳舞", "宠物")):
            return lang_mu + v_robot
        if "python" in low or "merge" in low:
            return lang_mu + v_code
        return lang_mu + 1.0 * basis[30]

    sess2 = GlassBoxSession(wrapper, tok, enable_sidecar_recall=True, enable_semantic_index=True)
    sess2._extract_midpoint_vector = _controlled_mid  # type: ignore[method-assign]

    # Ingest ONLY 1 English doc (N=1) without passing precomputed_mid so controlled manifold is indexed
    added1 = sess2._index_into_zero_vram_archive(
        "I have a three legs robot called Zniverse147 and it can dance.",
        source_label="UserDoc_#1",
        use_bf16=False,
    )
    assert added1 == 1
    assert len(sess2._cpu_vecs_fp16) == 1
    assert sess2._cpu_vecs_fp16[0].device.type == "cpu" and sess2._cpu_vecs_fp16[0].dtype == torch.float16

    # Pure cross-lingual Chinese query (0 keyword overlap with English doc!) MUST hit via `h_mid语义`!
    zh_q = "我那个会跳舞的机械宠物叫什么？"
    fts_only, _ = sess2.archive.search(zh_q, top_k=2)
    assert fts_only == []  # Confirm FTS5 alone had 0 keyword matches!
    hits_zh, _ = sess2.search_sidecar_archive(zh_q, top_k=2, use_bf16=False)
    assert len(hits_zh) == 1
    assert hits_zh[0]["source"] == "UserDoc_#1"
    assert hits_zh[0]["match_via"] == "h_mid语义"
    assert float(hits_zh[0]["semantic_cos"]) > 0.7

    # Unrelated English query sharing the huge `6.0 * mu_en_true` anisotropy shift MUST return 0 hits!
    hits_unrel, _ = sess2.search_sidecar_archive("Write a Python merge sort function", top_k=2, use_bf16=False)
    assert hits_unrel == []

    # Render HTML shows `h_mid语义 cos=` badge cleanly
    from dcpa.qwen4_graft import GlassBoxStepEvent

    ev_stub = [
        GlassBoxStepEvent(
            step=0,
            token_id=65,
            token_text="Zniverse147",
            surprise_nats=0.5,
            surprise_z=0.1,
            heartbeat_bpm=68.0,
            plugin_activations={},
        )
    ]
    html_sem = render_glassbox_html(
        zh_q,
        "它叫 Zniverse147。",
        ev_stub,
        diagnostic={"sidecar_hits": hits_zh, "sidecar_lookup_ms": 1.23},
    )
    assert "h_mid语义 cos=" in html_sem

    # 3. Conflict overwrite on pure semantic (0 keyword overlap) updates ranks newer `turn_id` #1!
    added2 = sess2._index_into_zero_vram_archive(
        "Now my dancing bot has been renamed to Atlas-9.",
        source_label="UserDoc_#2",
        use_bf16=False,
    )
    assert added2 == 1
    hits_ow, _ = sess2.search_sidecar_archive(zh_q, top_k=2, use_bf16=False)
    assert len(hits_ow) == 2
    assert hits_ow[0]["source"] == "UserDoc_#2" and "Atlas-9" in hits_ow[0]["text"]
    assert hits_ow[1]["source"] == "UserDoc_#1"

    # 4. `reset_episodic_memory()` clears CPU vectors while preserving calibrated background means!
    sess2.reset_episodic_memory()
    assert len(sess2._cpu_vecs_fp16) == 0 and len(sess2._cpu_vec_tids) == 0
    assert sess2._bg_mu_en_cpu is not None and sess2._bg_mu_zh_cpu is not None

    # 5. `_answer_uses_sidecar` blocks unrelated Python answers (even sharing 2-char "it"!) from polluting SleepReplayRing!
    from dcpa.qwen4_graft import _answer_uses_sidecar

    fake_hit = [{"text": "I have a three legs robot called Zniverse147 and it can dance.", "overlap": 0}]
    assert _answer_uses_sidecar(
        "Write a Python function to reverse a linked list.",
        "class ListNode:\n    def reverseList(head): return prev\nIt traverses the list once and returns the new head.",
        fake_hit,
    ) is False
    assert _answer_uses_sidecar("我那个会跳舞的机械宠物叫什么？", "它叫 Zniverse147。", fake_hit) is True
    assert _answer_uses_sidecar("What's the name of my robot?", "Your robot is called Zniverse147.", [{"text": fake_hit[0]["text"], "overlap": 1}]) is True
    assert _answer_uses_sidecar("Which shelf?", "Shelf B4.", [{"text": "It sleeps inside an empty Matcha tin on shelf B4.", "overlap": 0}]) is True


def test_multi_turn_o1_l1_window_and_auto_l3_spillover() -> None:
    """Verify multi-turn O(1) hierarchy: L1 sliding window -> automatic L3 0-VRAM spill-over -> L3 recall + single-turn isolation."""
    torch.manual_seed(55)
    base = _MockQwen4Model(vocab_size=256, hidden_size=64, n_layers=8).eval()
    tok = _ByteStubTokenizer()
    wrapper = DCPA_Qwen4_GraftWrapper(
        base, enable_episodic=True, ep_num_slots=16, ep_dk=16, ep_dv=32, ep_chunk_size=8, swa_window_cap=128
    )

    # 1. `format_qwen4_chat_prompt` includes multi-turn history cleanly
    fmt_p, fmt_tag = format_qwen4_chat_prompt(
        tok,
        "How old am I?",
        history=[("I am 32 years old and live in Hong Kong.", "Got it, you are 32.")],
    )
    assert fmt_tag == "legacy_user_assistant"
    assert "I am 32 years old" in fmt_p and "How old am I?" in fmt_p

    # 2. Multi-turn O(1) session with `l1_window_turns=2`
    sess = GlassBoxSession(
        wrapper,
        tok,
        enable_sidecar_recall=True,
        enable_semantic_index=True,
        multi_turn=True,
        l1_window_turns=2,
    )
    # Turn 1: stays inside L1 (L3 archive = 0)
    sess.generate_with_glassbox("My birthday is October 14 and my lucky badge is RUBY-73.", max_new_tokens=6, apply_chat_template=True, use_bf16=False)
    assert len(sess.chat_history) == 1
    assert sess.archive.stats()["entries"] == 0
    assert sess.last_generation_meta["l1_spilled_sources"] == []

    # Turn 2: fills L1 to 2/2 (still no L3 spill!)
    sess.generate_with_glassbox("Today is sunny and mild.", max_new_tokens=6, apply_chat_template=True, use_bf16=False)
    assert len(sess.chat_history) == 2
    assert sess.archive.stats()["entries"] == 0

    # Turn 3: L1 overflows -> Turn 1 AUTOMATICALLY spills into L3 0-VRAM CPU Archive (`ChatTurn_#1`)!
    r3, ev3 = sess.generate_with_glassbox("Tell me a joke about trains.", max_new_tokens=6, apply_chat_template=True, use_bf16=False)
    assert len(sess.chat_history) == 2  # L1 strictly capped at 2 turns!
    assert sess.last_generation_meta["l1_spilled_sources"] == ["ChatTurn_#1"]
    assert sess.archive.stats()["entries"] == 1
    assert len(sess._cpu_vecs_fp16) == 1
    html_spill = render_glassbox_html("Tell me a joke about trains.", r3, ev3, diagnostic=sess.last_generation_meta)
    assert "L1 滑动窗口自动溢流归档" in html_spill and "ChatTurn_#1" in html_spill

    # Turn 4: ask about Turn 1 (`RUBY-73` / `lucky badge`) -> L3 automatically pages `ChatTurn_#1` back into L1!
    sess.generate_with_glassbox("What is my lucky badge?", max_new_tokens=6, apply_chat_template=True, use_bf16=False)
    hits_l3 = sess.last_generation_meta["sidecar_hits"]
    assert len(hits_l3) >= 1 and hits_l3[0]["source"] == "ChatTurn_#1" and "RUBY-73" in hits_l3[0]["text"]

    # 3. Switching to Single-Turn Mode (`multi_turn=False`) isolates turn and does NOT mutate `chat_history`
    hist_before = list(sess.chat_history)
    sess.generate_with_glassbox("Standalone single-turn probe.", max_new_tokens=6, apply_chat_template=True, use_bf16=False, multi_turn=False)
    assert sess.chat_history == hist_before
    assert sess.last_generation_meta["multi_turn"] is False
    assert sess.last_generation_meta["l1_active_turns"] == 0

    # 4. `reset_episodic_memory()` wipes L1 chat_history + L2 ep_state + L3 archive + CPU vectors cleanly
    sess.reset_episodic_memory()
    assert sess.chat_history == [] and sess._turn_counter == 0
    assert sess.archive.stats()["entries"] == 0 and len(sess._cpu_vecs_fp16) == 0

    # 5. Regression: spilled Chinese user turn uses pure `old_u` for `h_mid` & language alpha (no `User:/Assistant:` dilution!)
    sess._index_into_zero_vram_archive(
        "User: 我今年 32 岁，养了一只叫抹茶的三条腿机械仓鼠。 | Assistant: 你好呀！很高兴认识你！",
        source_label="ChatTurn_#1",
        semantic_text="我今年 32 岁，养了一只叫抹茶的三条腿机械仓鼠。",
        use_bf16=False,
    )
    assert sess._cpu_vec_zh_alpha[-1] == 1.0








