"""Comprehensive unit & integration tests for Direction 1: Platonic Concept Router (`tests/test_platonic_jepa_router.py`)."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "dcpa-train-py")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dcpa.platonic_jepa import (
    PlatonicConceptRouter,
    PlatonicTextEncoder,
    SIGRegLoss,
    SpectralWhiteningProjector,
    TextSpanViewGenerator,
    compute_effective_rank,
    compute_lejepa_loss,
    compute_scene_explained_fraction,
    extract_causal_user_prompt,
    fit_orthogonal_procrustes,
    matched_alignment_noise_sigma,
)
from dcpa.qwen4_graft import DCPA_Qwen4_GraftWrapper, GlassBoxSession, train_qwen4_plugin
from tests.test_qwen4_graft import _ByteStubTokenizer, _MockQwen4Model
from train.train_platonic_router import (
    calibrate_platonic_router_for_3domains,
    evaluate_episodic_out_of_template,
    evaluate_representation_geometry,
    evaluate_routing_stress_tests,
    train_platonic_jepa_encoder,
)
from train.train_qwen4_t0 import load_jsonl, tokenize_qa_batches


def test_sigreg_distinguishes_isotropic_gaussian_from_collapse_and_is_batch_scale_invariant() -> None:
    """SIGReg must be near 0 on N(0, I), large on collapsed/rank-1 tensors, and invariant to batch size."""
    torch.manual_seed(7)
    sigreg = SIGRegLoss(num_slices=256, num_points=17, t_max=3.0)

    g_small = torch.randn(128, 32)
    g_large = torch.randn(512, 32)
    collapsed = torch.zeros(128, 32, requires_grad=True)
    rank1 = torch.randn(128, 1) @ torch.randn(1, 32)

    l_small = float(sigreg(g_small).item())
    l_large = float(sigreg(g_large).item())
    l_col = sigreg(collapsed)
    l_r1 = float(sigreg(rank1).item())

    # Isotropic Gaussian loss should be tiny; collapse & rank-1 should be dramatically larger
    assert l_small < 0.50
    assert l_large < 0.25
    assert float(l_col.item()) > 4.0
    assert l_r1 > 2.0

    # Gradient must flow smoothly even near collapse
    z_pert = (torch.randn(64, 32) * 0.05).requires_grad_(True)
    l_pert = sigreg(z_pert)
    l_pert.backward()
    assert z_pert.grad is not None
    assert bool(torch.isfinite(z_pert.grad).all())
    assert float(z_pert.grad.abs().max().item()) > 1e-4


def test_scene_explained_fraction_analytic_world_state_vs_pure_nuisance() -> None:
    """Paper Table 6 metric `rho(f)` must be ~1.0 when embeddings depend only on world state, ~0.0 on pure nuisance."""
    torch.manual_seed(123)
    n_groups, m_views, d = 24, 5, 16

    # Case 1: Pure world state z (identical across views + tiny numerical jitter) -> rho ~ 1.0
    world_states = torch.randn(n_groups, d)
    pure_state_groups = [world_states[i].unsqueeze(0).repeat(m_views, 1) + 0.01 * torch.randn(m_views, d) for i in range(n_groups)]
    res_state = compute_scene_explained_fraction(pure_state_groups, k=8)
    assert res_state["rho"] > 0.95, f"Expected rho > 0.95 for pure state, got {res_state}"

    # Case 2: Pure nuisance (independent noise per observation, zero shared state) -> rho ~ 0.0
    pure_nuisance_groups = [torch.randn(m_views, d) for _ in range(n_groups)]
    res_nuis = compute_scene_explained_fraction(pure_nuisance_groups, k=8)
    assert res_nuis["rho"] < 0.20, f"Expected rho < 0.20 for pure nuisance, got {res_nuis}"
    assert res_state["rho"] > res_nuis["rho"] + 0.75


def test_orthogonal_procrustes_recovers_exact_rotation_and_matched_noise_formula() -> None:
    """Proposition 2 & Section 5.1: Procrustes recovers exact orthogonal rotation Q and noise sigma."""
    torch.manual_seed(99)
    d = 24
    q_true, _ = torch.linalg.qr(torch.randn(d, d))
    x = torch.randn(120, d)
    y = x @ q_true.t()

    fit = fit_orthogonal_procrustes(x, y, center=True)
    q_hat = fit["Q"]
    # Orthonormality check: Q^T Q == I
    ortho_err = float((q_hat.t() @ q_hat - torch.eye(d)).abs().max().item())
    assert ortho_err < 1e-4
    assert fit["mean_cos"] > 0.999
    assert abs(matched_alignment_noise_sigma(0.5) - (3.0 ** 0.5)) < 1e-5
    assert abs(matched_alignment_noise_sigma(0.316227766) - 3.0) < 1e-3


def test_text_span_view_generator_good_vs_bad_and_causal_prompt_extractor() -> None:
    """Verify Good views draw distinct observations while Bad views corrupt a single one, and prompt extraction is causal."""
    import random

    obs = [
        "ALPHA_1 ALPHA_2 ALPHA_3 ALPHA_4 ALPHA_5 ALPHA_6 ALPHA_7 ALPHA_8 ALPHA_9 ALPHA_10",
        "BRAVO_1 BRAVO_2 BRAVO_3 BRAVO_4 BRAVO_5 BRAVO_6 BRAVO_7 BRAVO_8 BRAVO_9 BRAVO_10",
    ]
    g_gen = TextSpanViewGenerator(mode="good", n_global=2, n_local=2, mask_prob=0.0, global_span=(0.8, 1.0))
    b_gen = TextSpanViewGenerator(mode="bad", n_global=2, n_local=2, mask_prob=0.0, global_span=(0.8, 1.0))

    gv, lv = g_gen.sample_views(obs, rng=random.Random(1))
    assert len(gv) == 2 and len(lv) == 2
    assert ("ALPHA_" in gv[0]) != ("ALPHA_" in gv[1]), f"Good global views must come from distinct observations: {gv}"

    bgv, blv = b_gen.sample_views(obs, rng=random.Random(1))
    assert ("ALPHA_" in bgv[0]) == ("ALPHA_" in bgv[1]), f"Bad global views must come from the same observation: {bgv}"

    # Causal user prompt extraction must strip assistant answers cleanly!
    chat_full = "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nWhat is eGFR?<|im_end|>\n<|im_start|>assistant\nThe correct answer is (A) kidney function."
    extracted = extract_causal_user_prompt(chat_full)
    assert extracted == "What is eGFR?"
    assert "The correct answer is" not in extracted


def test_platonic_router_end_to_end_pass1_skip_zero_drift_and_l3_episodic(tmp_path: Path) -> None:
    """Full CPU integration: offline forge -> Good-View LeJEPA -> PlatonicConceptRouter -> 0.0 drift & Pass-1 skip."""
    torch.manual_seed(2026)
    data_d = tmp_path / "data"
    router_d = tmp_path / "router"

    subprocess.run(
        [sys.executable, str(_REPO_ROOT / "data" / "build_skill_packs_data.py"), "--offline", "--ensure-medical-and-anchors", "--out-dir", str(data_d)],
        check=True,
    )
    subprocess.run(
        [sys.executable, str(_REPO_ROOT / "data" / "build_platonic_router_data.py"), "--offline", "--out-dir", str(data_d)],
        check=True,
    )

    tr_g = load_jsonl(data_d / "platonic_multiview_train.jsonl")
    va_g = load_jsonl(data_d / "platonic_multiview_val.jsonl")
    ev_x = load_jsonl(data_d / "paraphrase_crossformat_eval.jsonl")
    ep_e = load_jsonl(data_d / "episodic_out_of_template_eval.jsonl")

    enc, rep = train_platonic_jepa_encoder(
        tr_g,
        va_g,
        ev_x,
        backbone_name="tiny_stub",
        view_mode="good",
        steps=20,
        batch_size=8,
        n_global=2,
        n_local=2,
        num_slices=64,
        lr_projector=2e-3,
        use_bf16=False,
        eval_every=20,
        log_every=0,
        out_dir=router_d / "enc",
        device="cpu",
    )
    assert rep["geometry_after"]["effective_rank"] > 3.0

    # SpectralWhiteningProjector fit/transform round-trip
    raw_vecs = enc.encode_texts([g["views"][0] for g in tr_g[:20]], normalize=False, device="cpu")
    wh = SpectralWhiteningProjector.fit(raw_vecs, top_k=16)
    wh_out = wh.transform(raw_vecs)
    assert tuple(wh_out.shape) == (raw_vecs.shape[0], 16)

    router = PlatonicConceptRouter(enc, device="cpu")
    cstats = calibrate_platonic_router_for_3domains(router, data_d, include_format_trap_calib=True, num_prototypes=2)
    for pid, st in cstats.items():
        assert st["anchor_hit_rate"] == 0.0, f"{pid} fired on negative anchors!"

    router.save_router(router_d / "saved_router")
    router2 = PlatonicConceptRouter.load_router(router_d / "saved_router", device="cpu")
    stress = evaluate_routing_stress_tests(router2, data_d)
    assert stress["anchor_fpr"] == 0.0
    assert stress["borderline_py_fpr"] == 0.0

    # Integrate with Mock Qwen + 2 packs -> verify Pass-1 skipped AND bit-exact 0.0 drift on anchors + MCQA traps!
    base = _MockQwen4Model(vocab_size=256, hidden_size=64, n_layers=8).eval()
    tok = _ByteStubTokenizer()
    wrapper = DCPA_Qwen4_GraftWrapper(base, model_id="mock/qwen35-platonic-test", plugin_layers="back_half", enable_episodic=False)
    anc_b = tokenize_qa_batches(load_jsonl(data_d / "anchors_general.jsonl")[:4], tok, batch_size=2, max_seq_len=128)
    trap_b = tokenize_qa_batches(load_jsonl(data_d / "format_trap_mcqa_calib.jsonl")[:4], tok, batch_size=2, max_seq_len=128)

    with torch.no_grad():
        bare_anc = [wrapper(b["input_ids"], attention_mask=b.get("attention_mask"), use_cache=False).logits.detach().clone() for b in anc_b]
        bare_trap = [wrapper(b["input_ids"], attention_mask=b.get("attention_mask"), use_cache=False).logits.detach().clone() for b in trap_b]

    packs = []
    for dom in ("medical", "legal"):
        tr_b = tokenize_qa_batches(load_jsonl(data_d / f"{dom}_train.jsonl"), tok, batch_size=2, max_seq_len=128)
        pk, prep = train_qwen4_plugin(
            wrapper, pack_id=f"{dom}_expert", train_batches=tr_b, anchor_batches=anc_b,
            steps=8, polish_steps=4, experts_per_layer=2, hidden_dim=16, lr=5e-3, use_bf16=False, log_every=0,
        )
        assert prep.passed_zero_drift
        packs.append(pk)
        wrapper.unmount_plugin(pk.pack_id)

    for pk in packs:
        wrapper.mount_plugin(pk)
    wrapper.attach_platonic_router(router2, base_tokenizer=tok)

    with torch.no_grad():
        for b, ref_l in zip(anc_b, bare_anc):
            cur_l = wrapper(b["input_ids"], attention_mask=b.get("attention_mask"), use_cache=False).logits
            assert float((cur_l - ref_l).abs().max().item()) == 0.0
        for b, ref_l in zip(trap_b, bare_trap):
            cur_l = wrapper(b["input_ids"], attention_mask=b.get("attention_mask"), use_cache=False).logits
            assert float((cur_l - ref_l).abs().max().item()) == 0.0
    assert wrapper.platonic_pass1_skipped_count == len(anc_b) + len(trap_b)

    # GlassBoxSession L3 semantic retrieval with Platonic encoder
    sess = GlassBoxSession(wrapper, tok, semantic_encoder=enc, enable_sidecar_recall=True, enable_semantic_index=True)
    sess._index_into_zero_vram_archive(ep_e[0]["old_fact"], "ops", use_bf16=False)
    sess._index_into_zero_vram_archive(ep_e[0]["new_fact"], "ops", use_bf16=False)
    hits, _ = sess._search_cpu_semantic(ep_e[0]["queries"][0]["text"], top_k=2, min_sim=0.0, min_z=0.0, use_bf16=False)
    assert len(hits) >= 1 and hits[0]["match_via"] == "Platonic语义"
    ep_metrics = evaluate_episodic_out_of_template(lambda ts: enc.encode_texts(ts, device="cpu"), ep_e)
    assert 0.0 <= ep_metrics["overall_newest_r1"] <= 1.0


def test_platonic_colab_notebook_integrity() -> None:
    """Validate `notebooks/Colab_Platonic_JEPA_Router.ipynb` JSON schema and Python AST for every code cell."""
    nb_path = _REPO_ROOT / "notebooks" / "Colab_Platonic_JEPA_Router.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 5
    all_src = ""
    for cell in code_cells:
        src = "".join(cell["source"])
        ast.parse(src)
        all_src += "\n" + src
    for token in (
        "feat/platonic-jepa-router",
        "build_platonic_router_data.py",
        "train_platonic_router.py",
        "diagnose_stage0",
        "train_jepa",
        "benchmark_all",
    ):
        assert token in all_src, f"Missing {token!r} in Colab notebook"
