"""Unit tests for the 3-Domain Zero-Drift Composable Skill Packs vs Standard LoRA Benchmark."""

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

from dcpa.qwen4_graft import DCPA_Qwen4_GraftWrapper, save_qwen4_plugin_safetensors, train_qwen4_plugin
from tests.test_qwen4_graft import _ByteStubTokenizer, _MockQwen4Model
from train.train_qwen4_t0 import load_jsonl, tokenize_qa_batches
from train.train_skill_packs_bench import (
    MultiLoRAMountContext,
    StandardLoRAPack,
    evaluate_full_composability_matrix,
    load_plain_text_chunks,
    train_standard_lora_baseline,
)


def test_skill_packs_offline_forge_and_plain_text_loader(tmp_path: Path) -> None:
    """Verify Finance + Legal + Medical offline data forge AND raw .md/.txt plain-text chunk loader."""
    data_dir = tmp_path / "data"
    subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "data" / "build_skill_packs_data.py"),
            "--offline",
            "--ensure-medical-and-anchors",
            "--out-dir",
            str(data_dir),
        ],
        check=True,
    )
    manifest = json.loads((data_dir / "skill_packs_manifest.json").read_text(encoding="utf-8"))
    assert manifest["offline"] is True
    assert manifest["finance_train"] >= 5 and manifest["finance_eval_qa"] >= 5
    assert manifest["legal_train"] >= 5 and manifest["legal_eval_qa"] >= 5
    for fname in (
        "medical_train.jsonl",
        "medical_val.jsonl",
        "medical_eval_qa.jsonl",
        "finance_train.jsonl",
        "finance_val.jsonl",
        "finance_eval_qa.jsonl",
        "legal_train.jsonl",
        "legal_val.jsonl",
        "legal_eval_qa.jsonl",
        "anchors_general.jsonl",
        "borderline_med_python.jsonl",
    ):
        assert (data_dir / fname).is_file(), f"Missing {fname}"

    # Verify plain-text document loader (no QA pairs needed!)
    docs_dir = tmp_path / "raw_docs"
    docs_dir.mkdir()
    (docs_dir / "handbook.md").write_text(
        "# Internal Corporate Compliance Policy\n"
        "All treasury derivatives exceeding USD 5 million require dual sign-off from Risk and Legal counsel.\n" * 6,
        encoding="utf-8",
    )
    tok = _ByteStubTokenizer()
    batches = load_plain_text_chunks(docs_dir, tok, batch_size=2, max_seq_len=128, stride=96)
    assert len(batches) >= 1
    assert batches[0]["input_ids"].ndim == 2 and batches[0]["loss_mask"].sum().item() > 0


def test_3pack_composability_vs_standard_lora_matrix_and_bit_exact_restore(tmp_path: Path) -> None:
    """Verify 3-Pack DCPA achieves exact 0.0 general drift while Standard LoRA drifts, and base stays bit-exact."""
    torch.manual_seed(2026)
    data_d = tmp_path / "data"
    plug_d = tmp_path / "plugins"
    lora_d = tmp_path / "loras"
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
    base_snapshot = {k: v.detach().clone() for k, v in base.state_dict().items()}
    tok = _ByteStubTokenizer()
    wrapper = DCPA_Qwen4_GraftWrapper(base, model_id="mock/qwen35-3pack", plugin_layers="back_half", enable_episodic=False)
    anc_b = tokenize_qa_batches(load_jsonl(data_d / "anchors_general.jsonl"), tok, batch_size=2, max_seq_len=128)

    probe_ids = torch.randint(1, 120, (1, 24))
    with torch.no_grad():
        bare_probe_logits = wrapper(probe_ids, use_cache=False).logits.detach().clone()

    for dom in ("medical", "finance", "legal"):
        tr_b = tokenize_qa_batches(load_jsonl(data_d / f"{dom}_train.jsonl"), tok, batch_size=2, max_seq_len=128)
        va_b = tokenize_qa_batches(load_jsonl(data_d / f"{dom}_val.jsonl"), tok, batch_size=2, max_seq_len=128)
        pk, rep = train_qwen4_plugin(
            wrapper,
            pack_id=f"{dom}_expert",
            train_batches=tr_b,
            anchor_batches=anc_b,
            val_batches=va_b,
            steps=14,
            polish_steps=6,
            experts_per_layer=2,
            hidden_dim=20,
            lr=5e-3,
            use_bf16=False,
            log_every=0,
        )
        assert rep.passed_zero_drift is True
        save_qwen4_plugin_safetensors(pk, plug_d / f"{dom}_expert.dcpa_expert.safetensors", backbone_info=wrapper.info)
        wrapper.unmount_plugin(pk.pack_id)

        lpk, lrep = train_standard_lora_baseline(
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
        assert lrep["lora_params"] > 0
        saved_l = lpk.save_safetensors(lora_d / f"lora_{dom}.safetensors")
        reloaded = StandardLoRAPack.load_safetensors(saved_l)
        assert reloaded.rank == 8 and set(reloaded.weights.keys()) == set(lpk.weights.keys())

    # Verify MultiLoRAMountContext cleanly restores bit-exact bare logits on exit
    l_med = StandardLoRAPack.load_safetensors(lora_d / "lora_medical.safetensors")
    with MultiLoRAMountContext(wrapper, [l_med], merge_scale=1.0):
        with torch.no_grad():
            lora_logits = wrapper(probe_ids, use_cache=False).logits.detach().clone()
    assert float((lora_logits - bare_probe_logits).abs().max().item()) > 0.0
    with torch.no_grad():
        after_logits = wrapper(probe_ids, use_cache=False).logits.detach().clone()
    assert torch.equal(after_logits, bare_probe_logits)

    # Sequential continual LoRA (Med -> Fin -> Leg)
    l_seq = l_med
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
    rows_by_name = {r["config"]: r for r in payload["rows"]}
    comp = next(r for k, r in rows_by_name.items() if "Composed" in k)
    seq_r = rows_by_name["Std LoRA Sequential (Med->Fin->Leg)"]
    merged_r = next(r for k, r in rows_by_name.items() if "Merged" in k)

    # Headline assertion: 3-in-1 DCPA Composed has exact 0.0 general anchor drift while BOTH LoRA baselines drift!
    assert comp["general_anchors"]["max_logit_drift"] == 0.0
    assert seq_r["general_anchors"]["max_logit_drift"] > 0.0
    assert merged_r["general_anchors"]["max_logit_drift"] > 0.0
    assert "## 1. Main Composability & Zero-Forgetting Matrix" in md
    assert "## 2. Cross-Pack Token Activation Isolation Matrix" in md

    # Frozen base weights strictly untouched bit-for-bit!
    for k, orig in base_snapshot.items():
        assert torch.equal(base.state_dict()[k], orig), f"Base weight {k} mutated!"


def test_skill_packs_colab_notebook_integrity() -> None:
    """Validate `notebooks/Colab_ZeroDrift_SkillPacks_Benchmark.ipynb` JSON schema & Python AST for every code cell."""
    nb_path = _REPO_ROOT / "notebooks" / "Colab_ZeroDrift_SkillPacks_Benchmark.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 5
    all_src = ""
    for cell in code_cells:
        src = "".join(cell["source"])
        ast.parse(src)
        all_src += "\n" + src
    for token in ("train_skill_packs_bench.py", "build_skill_packs_data.py", "train_finance_pack", "train_legal_pack", "train_lora_baselines", "eval_full_matrix", "run_all_end_to_end"):
        assert token in all_src


def test_sequence_anchored_multi_pack_competition_prevents_hijacking_and_pad_free_telemetry() -> None:
    """Verify Sequence-Anchored Competitive Multi-Pack Routing prunes weak high-alpha hijackers & reports pad-free mean activation."""
    from dcpa.qwen4_graft import compute_true_sparse_plugin_residual

    torch.manual_seed(11)
    D, H = 32, 16
    basis = torch.linalg.qr(torch.randn(D, D))[0]
    k_legal = basis[0:1]   # Dominant legal prototype
    k_med = basis[1:2]     # Off-domain medical hijacker prototype

    # Construct a 40-token sequence: 35 legal tokens + 1 accidental medical leak at pos 35 (2.8% < 4%) + 4 <pad> tokens!
    x = torch.zeros(1, 40, D)
    x[0, :35] = k_legal.expand(35, D)
    x[0, 35] = k_med[0]  # 1 leaked token out of 36 valid tokens (2.8% < 4% AND low mean_d << 10% of legal!)
    valid_mask = torch.zeros(1, 40, dtype=torch.bool)
    valid_mask[0, :36] = True  # Last 4 tokens are <pad>!

    # Give hijacker `medical_expert` a HUGE alpha=30.0 (cheating scale!) vs legal alpha=5.0
    layer_packs = {
        "legal_expert": {
            "proto_keys": k_legal,
            "tau": torch.tensor([0.5]),
            "alpha": torch.tensor([5.0]),
            "w_gu": torch.ones(1, 2 * H, D) * 0.1,
            "w_d": torch.ones(1, D, H) * 0.1,
        },
        "medical_expert": {
            "proto_keys": k_med,
            "tau": torch.tensor([0.5]),
            "alpha": torch.tensor([30.0]),
            "w_gu": torch.ones(1, 2 * H, D) * 0.1,
            "w_d": torch.ones(1, D, H) * 0.1,
        },
    }

    rec_last: dict[str, float] = {}
    rec_mean: dict[str, float] = {}
    rec_ev: dict[str, tuple[float, float, int]] = {}
    with torch.no_grad():
        out_comp = compute_true_sparse_plugin_residual(
            x,
            layer_packs,
            plugin_top_k=2,
            valid_mask=valid_mask,
            competition_ratio=0.10,
            competition_min_act_rate=0.04,
            record_attribution=rec_last,
            record_span_mean=rec_mean,
            record_evidence=rec_ev,
        )
        # Single-pack legal reference (must be bit-for-bit identical when medical hijacker is pruned!)
        out_legal_only = compute_true_sparse_plugin_residual(
            x,
            {"legal_expert": layer_packs["legal_expert"]},
            plugin_top_k=2,
            valid_mask=valid_mask,
        )

    # 1. Weak off-domain hijacker `medical_expert` is pruned to EXACT 0.0 -> output matches single legal_expert bit-for-bit!
    assert torch.equal(out_comp, out_legal_only)
    assert rec_mean["medical_expert"] == 0.0
    # 2. Pad-free span mean detects legal_expert activation (> 0.5) even though last 4 tokens were <pad> (rec_last == 0.0)!
    assert rec_last["legal_expert"] == 0.0
    assert rec_mean["legal_expert"] > 0.5

    # 3. Sticky decode step (`T == 1`) with `eligible_pack_ids={"legal_expert"}` keeps hijacker silent even on leaked token!
    x_dec = k_med.view(1, 1, D)
    rec_dec: dict[str, float] = {}
    with torch.no_grad():
        out_dec = compute_true_sparse_plugin_residual(
            x_dec,
            layer_packs,
            plugin_top_k=2,
            eligible_pack_ids={"legal_expert"},
            record_attribution=rec_dec,
        )
    assert float(out_dec.abs().max().item()) == 0.0
    assert rec_dec["medical_expert"] == 0.0

    # 4. Global All-Layer Probe prevents an early-layer tiny hijacker from corrupting a deeper-layer dominant pack!
    from dcpa.qwen4_graft import Qwen4PluginPack, _safe_l2_normalize

    torch.manual_seed(99)
    base = _MockQwen4Model(vocab_size=256, hidden_size=32, n_layers=8).eval()
    wrapper = DCPA_Qwen4_GraftWrapper(base, model_id="mock/global-probe", plugin_layers="back_half", enable_episodic=False)
    ids = torch.randint(1, 120, (1, 16))
    # Capture actual unperturbed layer MLP inputs on layers 4..7
    layer_xs: dict[int, torch.Tensor] = {}
    hks = []
    from dcpa.qwen4_graft import find_layer_mlp

    for li in wrapper.info.plugin_layer_indices:
        hks.append(find_layer_mlp(wrapper.decoder_layers[li]).register_forward_hook(lambda m, inp, out, idx=li: layer_xs.__setitem__(idx, inp[0].detach().clone())))
    with torch.no_grad():
        wrapper(ids, use_cache=False)
    for hk in hks:
        hk.remove()

    # Construct `legal_deep`: quiet on layer 4 (tau=2.0), strongly active on layers 5..7 (matches all tokens!)
    # Construct `med_early_leak`: tiny leak ONLY on layer 4 token 0 (1/16 = 6.25% on L4 alone -> 1.56% across all 4 layers!), quiet on L5..7!
    p_idxs = wrapper.info.plugin_layer_indices
    leg_k, leg_tau, leg_a, leg_gu, leg_d = [], [], [], [], []
    med_k, med_tau, med_a, med_gu, med_d = [], [], [], [], []
    for rel_i, li in enumerate(p_idxs):
        hn = _safe_l2_normalize(layer_xs[li][0])  # [16, 32]
        mean_dir = _safe_l2_normalize(hn.mean(dim=0, keepdim=True))
        tok0_dir = hn[0:1]
        if rel_i == 0:
            # Layer 4: legal is quiet, medical has a tiny leak on token 0 only (mean_d tiny across all 4 layers)
            leg_k.append(mean_dir)
            leg_tau.append(torch.tensor([1.05]))
            med_k.append(tok0_dir)
            med_tau.append(torch.tensor([0.99]))
        else:
            # Layers 5..7: legal fires strongly across all tokens, medical is completely quiet
            leg_k.append(mean_dir)
            leg_tau.append(torch.tensor([0.35]))
            med_k.append(tok0_dir)
            med_tau.append(torch.tensor([1.05]))
        leg_a.append(torch.tensor([4.0]))
        med_a.append(torch.tensor([20.0]))
        leg_gu.append(torch.randn(1, 32, 32) * 0.2)
        leg_d.append(torch.randn(1, 32, 16) * 0.2)
        med_gu.append(torch.randn(1, 32, 32) * 1.5)  # Huge perturbation if medical hijacks layer 4!
        med_d.append(torch.randn(1, 32, 16) * 1.5)

    pk_leg = Qwen4PluginPack("legal_deep", p_idxs, torch.stack(leg_k), torch.stack(leg_tau), torch.stack(leg_a), torch.stack(leg_gu), torch.stack(leg_d))
    pk_med = Qwen4PluginPack("med_early_leak", p_idxs, torch.stack(med_k), torch.stack(med_tau), torch.stack(med_a), torch.stack(med_gu), torch.stack(med_d))

    wrapper.mount_plugin(pk_leg)
    with torch.no_grad():
        logits_leg_only = wrapper(ids, use_cache=False).logits.detach().clone()
    wrapper.mount_plugin(pk_med)
    with torch.no_grad():
        logits_both = wrapper(ids, use_cache=False, record_telemetry=True).logits.detach().clone()

    # Global All-Layer Probe saw legal_deep dominates across L4..L7 -> pruned med_early_leak on L4 -> matches single legal_deep!
    assert float((logits_both - logits_leg_only).abs().max().item()) < 1e-5
    assert wrapper.last_plugin_mean_activation["med_early_leak"] == 0.0
    assert wrapper.last_plugin_mean_activation["legal_deep"] > 0.0
    # Contrast: disabling competition lets med_early_leak hijack Layer 4 and visibly corrupt logits!
    wrapper.multi_pack_competition_ratio = 0.0
    with torch.no_grad():
        logits_unprotected = wrapper(ids, use_cache=False).logits.detach().clone()
    assert float((logits_unprotected - logits_leg_only).abs().max().item()) > 1e-2


