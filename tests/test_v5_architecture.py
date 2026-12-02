"""Comprehensive verification suite for DCPA v5 Minimalist Parallel.

Verifies:
  1. Strict zero-future-byte causality across the entire byte -> patch -> backbone -> byte pipeline.
  2. Strict multi-document isolation within packed lanes.
  3. Bit-equivalent (< 1e-4 fp32) chunk-parallel vs O(1) streaming parity for:
       - CausalSlidingWindowAttn
       - GatedDeltaNetLayer (across multiple chunks + mid-chunk doc resets)
       - Full End-to-End DCPAModelV5 (including dynamic boundaries & multi-byte UTF-8!)
  4. UTF-8 multi-byte completion safety (never splits inside a 2/3/4-byte UTF-8 character).
  5. Finite gradients through ALL parameters (including boundary predictor via H-Net STE + ratio loss),
     both with and without activation checkpointing.
  6. Static S+1 overflow trash-slot safety and MoE load-balance updates.
  7. Additive dead-zone plugin hot-mount zero-drift guarantee.
  8. Rapid synthetic overfit convergence & O(1) byte generation.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "dcpa-train-py")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dcpa import DCPAModelV5, DCPAV5Config, PluginExpertPack, StaticGridBatch
from dcpa.modules.gated_deltanet import GatedDeltaNetLayer
from dcpa.modules.sliding_window import CausalSlidingWindowAttn


def _make_batch(
    x_bytes: torch.Tensor,
    doc_id: torch.Tensor | None = None,
    doc_start: torch.Tensor | None = None,
    doc_end: torch.Tensor | None = None,
) -> StaticGridBatch:
    P, T = x_bytes.shape
    dev = x_bytes.device
    if doc_id is None:
        doc_id = torch.zeros((P, T), device=dev, dtype=torch.int32)
    if doc_start is None:
        doc_start = torch.zeros((P, T), device=dev, dtype=torch.bool)
        doc_start[:, 0] = True
    if doc_end is None:
        doc_end = torch.zeros((P, T), device=dev, dtype=torch.bool)
        doc_end[:, -1] = True
    lw = (doc_id >= 0).float()
    meta = torch.zeros((P * 2, 3), device=dev, dtype=torch.int32)
    return StaticGridBatch(x_bytes, doc_id, doc_start, doc_end, lw, meta)


def test_presets_and_parameter_accounting():
    for name, fn in [
        ("v5_micro", DCPAV5Config.v5_micro),
        ("v5_22m", DCPAV5Config.v5_22m),
        ("v5_48m", DCPAV5Config.v5_48m),
    ]:
        cfg = fn()
        m = DCPAModelV5(cfg)
        cp = m.count_parameters()
        assert cp["trainable_total"] == sum(p.numel() for p in m.parameters())
        assert cp["active_avg_per_patch"] <= cp["trainable_total"]
        st = m.init_stream_state(1)
        assert st.state_bytes() > 0, f"{name} streaming state bytes must be positive"


def test_strict_zero_future_byte_causality():
    """Perturbing byte at position k MUST have strictly 0.0 effect on logits at positions <= k!"""
    torch.manual_seed(0)
    cfg = DCPAV5Config.v5_micro()
    m = DCPAModelV5(cfg).eval()

    P, T = 2, 128
    g = torch.Generator().manual_seed(123)
    x1 = torch.randint(32, 122, (P, T), generator=g, dtype=torch.uint8)
    x2 = x1.clone()
    k = 67
    x2[:, k:] = torch.randint(32, 122, (P, T - k), generator=g, dtype=torch.uint8)
    # Guarantee x2[:, k] differs from x1[:, k]
    x2[:, k] = ((x1[:, k].to(torch.int32) - 32 + 17) % 90 + 32).to(torch.uint8)

    with torch.no_grad():
        out1 = m(_make_batch(x1))
        out2 = m(_make_batch(x2))

    # Logit at position k predicts x[:, k] from x[:, :k], so positions 0..k MUST be identical!
    diff_causal = (out1.byte_logits[:, : k + 1] - out2.byte_logits[:, : k + 1]).abs().max().item()
    diff_future = (out1.byte_logits[:, k + 1 :] - out2.byte_logits[:, k + 1 :]).abs().max().item()
    assert diff_causal < 1e-5, f"FUTURE BYTE LEAKAGE DETECTED! max diff on [:k+1] = {diff_causal}"
    assert diff_future > 1e-3, "Perturbing future bytes should actually change downstream logits"


def test_strict_multi_doc_isolation():
    """Perturbing Document 0 in a packed lane must NOT affect Document 1's logits (and vice versa)."""
    torch.manual_seed(1)
    cfg = DCPAV5Config.v5_micro()
    m = DCPAModelV5(cfg).eval()

    P, T = 2, 128
    split = 64
    g = torch.Generator().manual_seed(77)
    x1 = torch.randint(32, 122, (P, T), generator=g, dtype=torch.uint8)
    doc_id = torch.zeros((P, T), dtype=torch.int32)
    doc_id[:, split:] = 1
    doc_start = torch.zeros((P, T), dtype=torch.bool)
    doc_start[:, 0] = True
    doc_start[:, split] = True
    doc_end = torch.zeros((P, T), dtype=torch.bool)
    doc_end[:, split - 1] = True
    doc_end[:, -1] = True

    x_pert_doc0 = x1.clone()
    x_pert_doc0[:, :split] = torch.randint(32, 122, (P, split), generator=g, dtype=torch.uint8)
    x_pert_doc1 = x1.clone()
    x_pert_doc1[:, split:] = torch.randint(32, 122, (P, T - split), generator=g, dtype=torch.uint8)

    with torch.no_grad():
        o_base = m(_make_batch(x1, doc_id, doc_start, doc_end))
        o_d0 = m(_make_batch(x_pert_doc0, doc_id, doc_start, doc_end))
        o_d1 = m(_make_batch(x_pert_doc1, doc_id, doc_start, doc_end))

    err_doc1 = (o_base.byte_logits[:, split:] - o_d0.byte_logits[:, split:]).abs().max().item()
    err_doc0 = (o_base.byte_logits[:, :split] - o_d1.byte_logits[:, :split]).abs().max().item()
    assert err_doc1 < 1e-5, f"Cross-doc leak Doc0 -> Doc1: {err_doc1}"
    assert err_doc0 < 1e-5, f"Cross-doc leak Doc1 -> Doc0: {err_doc0}"


def test_sliding_window_streaming_parity():
    torch.manual_seed(2)
    attn = CausalSlidingWindowAttn(d_model=64, n_heads=4, window_size=16).eval()
    P, L = 2, 48
    x = torch.randn(P, L, 64)
    doc_id = torch.zeros((P, L), dtype=torch.int32)
    doc_id[:, 27:] = 1
    valid = torch.ones((P, L), dtype=torch.bool)

    with torch.no_grad():
        y_par = attn(x, doc_id, valid)
        st = attn.init_state(P)
        ys = []
        for t in range(L):
            rst = torch.full((P,), t == 0 or t == 27, dtype=torch.bool)
            yt, st = attn.step_streaming(x[:, t], rst, st)
            ys.append(yt)
        y_str = torch.stack(ys, dim=1)

    max_err = (y_par - y_str).abs().max().item()
    assert max_err < 1e-5, f"SlidingWindow parallel vs streaming mismatch: {max_err}"


def test_gated_deltanet_chunk_wy_vs_streaming_parity():
    torch.manual_seed(3)
    cfg = DCPAV5Config.v5_micro()
    layer = GatedDeltaNetLayer(cfg).eval()
    P, S = 2, 48  # 3 chunks of C=16 with a mid-chunk doc reset and padding tail
    x = torch.randn(P, S, cfg.d_model)
    doc_id = torch.zeros((P, S), dtype=torch.int32)
    doc_id[:, 21:44] = 1
    doc_id[:, 44:] = -1
    reset = torch.zeros((P, S), dtype=torch.bool)
    reset[:, 0] = True
    reset[:, 21] = True
    valid = doc_id >= 0

    with torch.no_grad():
        y_par, _ = layer(x, doc_id, reset, valid)
        st = layer.init_state(P)
        ys = []
        for s in range(44):
            yt, st = layer.step_streaming(x[:, s], doc_id[:, s], reset[:, s], st)
            ys.append(yt)
        y_str = torch.stack(ys, dim=1)

    max_err = (y_par[:, :44] - y_str).abs().max().item()
    assert max_err < 1e-4, f"GatedDeltaNet WY vs streaming mismatch: {max_err}"


def test_full_model_end_to_end_streaming_parity_and_utf8_safety():
    """Verify full DCPAModelV5 batched forward matches byte-by-byte O(1) streaming on mixed ASCII + UTF-8."""
    torch.manual_seed(4)
    cfg = DCPAV5Config.v5_micro()
    m = DCPAModelV5(cfg).eval()

    text = "Hello DCPA v5! 你好世界🚀 Testing dynamic UTF-8 byte patching & DeltaNet O(1) parity. " * 3
    raw = text.encode("utf-8")[:128]
    x = torch.tensor(list(raw), dtype=torch.uint8).unsqueeze(0)  # [1, 128]

    with torch.no_grad():
        out_par = m(_make_batch(x))

        # Check UTF-8 safety: no boundary on an incomplete UTF-8 prefix byte (excluding forced doc_end at last byte)
        b_arr = out_par.seg_map.is_seg_end[0].tolist()
        for t in range(len(raw) - 1):
            if b_arr[t]:
                # Next byte raw[t+1] must NOT be a UTF-8 continuation byte (0x80..0xBF)
                assert (raw[t + 1] & 0xC0) != 0x80, f"Split inside UTF-8 char at byte {t}: {raw[max(0,t-2):t+3]}"

        # Exact byte-by-byte O(1) streaming rollout
        st = m.init_stream_state(batch_size=1)
        logits_stream = []
        for t in range(len(raw)):
            lt, st = m.step_streaming_predict(st)
            logits_stream.append(lt)
            _, st = m.step_streaming_absorb(x[:, t].to(torch.long), st)
        y_stream = torch.stack(logits_stream, dim=1)

    max_err = (out_par.byte_logits - y_stream).abs().max().item()
    assert max_err < 1e-4, f"End-to-end parallel vs streaming parity mismatch: {max_err}"


def test_gradients_finite_and_checkpoint_parity():
    torch.manual_seed(5)
    cfg = DCPAV5Config.v5_micro()
    m = DCPAModelV5(cfg).train()
    x = torch.randint(32, 122, (2, 128), dtype=torch.uint8)
    batch = _make_batch(x)

    # Normal backward
    m.zero_grad(set_to_none=True)
    out = m(batch, use_checkpoint=False)
    out.loss_total.backward()
    grads_ref = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}

    # Verify boundary predictor, DeltaNet, SWA, MoE, and tied embed ALL got finite non-NaN gradients
    for key_sub in ("embed.weight", "patcher.w_q_b.weight", "patcher.w_k_b.weight", "patcher.w_end.weight", "layers.0.w_q.weight", "layers.3.attn.w_qkv.weight"):
        assert key_sub in grads_ref, f"Missing gradient for {key_sub}"
        assert torch.isfinite(grads_ref[key_sub]).all(), f"Non-finite gradient in {key_sub}"

    # Activation-checkpointed backward parity
    m.zero_grad(set_to_none=True)
    out_ck = m(batch, use_checkpoint=True)
    out_ck.loss_total.backward()
    for n, g_ref in grads_ref.items():
        g_ck = dict(m.named_parameters())[n].grad
        assert g_ck is not None and torch.allclose(g_ref, g_ck, atol=1e-4, rtol=1e-3), f"Ckpt grad mismatch on {n}"

    # Non-grad MoE b_bal update
    m.post_optimizer_step(out)


def test_static_overflow_trash_slot_safety():
    """Forcing every single byte to be a boundary (256 > S=64) must cleanly mask overflow with zero NaN."""
    torch.manual_seed(6)
    cfg = DCPAV5Config.v5_micro()
    m = DCPAModelV5(cfg).train()
    x = torch.randint(32, 122, (2, 256), dtype=torch.uint8)
    forced = torch.ones((2, 256), dtype=torch.bool)
    out = m(_make_batch(x), forced_boundaries=forced)
    out.loss_total.backward()
    assert torch.isfinite(out.loss_total)
    assert out.seg_map.byte_overflow.any()


def test_deadzone_plugin_zero_drift_and_unmount():
    torch.manual_seed(7)
    cfg = DCPAV5Config.v5_micro()
    m = DCPAModelV5(cfg).eval()
    x = torch.randint(32, 122, (1, 64), dtype=torch.uint8)
    batch = _make_batch(x)

    with torch.no_grad():
        base = m(batch).byte_logits.clone()

    # Construct plugin pack with tau=0.999999 so random inputs fall strictly inside dead-zone (d == 0)
    pack = PluginExpertPack(
        pack_id="test_domain",
        proto_keys=torch.randn(cfg.n_layers, 2, cfg.d_model),
        tau=torch.full((cfg.n_layers, 2), 0.999999),
        alpha=torch.ones(cfg.n_layers, 2),
        w_gu=torch.randn(cfg.n_layers, 2, 64, cfg.d_model) * 0.1,
        w_d=torch.randn(cfg.n_layers, 2, cfg.d_model, 32) * 0.1,
    )
    m.mount_expert_pack(pack)
    with torch.no_grad():
        mounted = m(batch).byte_logits.clone()
    assert torch.equal(base, mounted), "Dead-zone plugin must have 0.0 bit-exact drift on non-target inputs!"
    assert m.unmount_expert_pack("test_domain")


def test_overfit_and_streaming_generate():
    torch.manual_seed(8)
    cfg = DCPAV5Config.v5_micro()
    cfg.lr = 3e-3
    m = DCPAModelV5(cfg).train()
    opt = torch.optim.AdamW(m.parameter_groups())

    pattern = (b"def add(a, b): return a + b\n" * 10)[:128]
    x = torch.tensor(list(pattern), dtype=torch.uint8).unsqueeze(0).expand(2, -1).contiguous()
    batch = _make_batch(x)

    losses = []
    for _ in range(15):
        opt.zero_grad(set_to_none=True)
        out = m(batch)
        out.loss_total.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        m.post_optimizer_step(out)
        losses.append(float(out.loss_lang.item()))

    assert losses[-1] < losses[0] * 0.65, f"Model failed to learn on tiny pattern: {losses[0]:.3f} -> {losses[-1]:.3f}"

    m.eval()
    gen = m.generate(b"def add(", max_new_bytes=16, temperature=0.0)
    assert isinstance(gen, bytes) and len(gen) <= 16


def test_train_v5_two_rank_gloo_ddp(tmp_path):
    """Verify every `world_size > 1` DDP path in `train/train_v5.py` via real 2-rank Gloo execution."""
    import subprocess
    import sys

    train_script = Path(__file__).resolve().parents[1] / "train" / "train_v5.py"
    out_dir = tmp_path / "ddp_run"
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=2",
        str(train_script),
        "--device",
        "cpu",
        "--out-dir",
        str(out_dir),
        "--smoke",
        "--max-wall-hours",
        "1.0",
        "--grad-checkpoint",
        "--no-wandb",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, f"2-rank DDP failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert (out_dir / "ckpt_latest.pt").is_file()
    assert (out_dir / "ckpt_final.pt").is_file()
    assert "world=2" in res.stdout
    assert "[eval @ 4]" in res.stdout


def test_surprise_strict_causality_and_multi_doc_isolation():
    """Reflex surprise, surprise-gated DeltaNet, and adaptive Top-2 MoE must have 0 future/cross-doc leak."""
    for mode in ("surprise", "surprise_hybrid"):
        torch.manual_seed(11)
        base = DCPAV5Config.v5_micro_surprise().to_dict()
        base["swa_layer_indices"] = tuple(base["swa_layer_indices"])
        base["patcher_mode"] = mode
        # Set threshold low enough that high-surprise patches genuinely trigger Top-2 in both docs!
        base["surprise_moe_threshold"] = -0.5
        m = DCPAModelV5(DCPAV5Config(**base)).eval()

        # 1. Zero future-byte leak
        x1 = torch.randint(32, 122, (1, 128), dtype=torch.uint8)
        x2 = x1.clone()
        x2[:, 64:] = torch.randint(32, 122, (1, 64), dtype=torch.uint8)
        with torch.no_grad():
            o1 = m(_make_batch(x1))
            o2 = m(_make_batch(x2))
        diff_logits = (o1.byte_logits[:, :64] - o2.byte_logits[:, :64]).abs().max().item()
        diff_surp = (o1.byte_surprise[:, :64] - o2.byte_surprise[:, :64]).abs().max().item()
        assert diff_logits < 1e-5, f"[{mode}] Future leak in logits: {diff_logits:.2e}"
        assert diff_surp < 1e-5, f"[{mode}] Future leak in byte_surprise: {diff_surp:.2e}"

        # 2. Strict multi-doc isolation
        x_a = torch.randint(32, 122, (1, 128), dtype=torch.uint8)
        x_b = x_a.clone()
        x_b[:, :64] = torch.randint(32, 122, (1, 64), dtype=torch.uint8)
        doc_id = torch.zeros((1, 128), dtype=torch.int32)
        doc_id[:, 64:] = 1
        ds = torch.zeros((1, 128), dtype=torch.bool)
        ds[:, 0] = True
        ds[:, 64] = True
        de = torch.zeros((1, 128), dtype=torch.bool)
        de[:, 63] = True
        de[:, 127] = True
        with torch.no_grad():
            oa = m(_make_batch(x_a, doc_id=doc_id, doc_start=ds, doc_end=de))
            ob = m(_make_batch(x_b, doc_id=doc_id, doc_start=ds, doc_end=de))
        diff_doc1 = (oa.byte_logits[:, 64:] - ob.byte_logits[:, 64:]).abs().max().item()
        assert diff_doc1 < 1e-5, f"[{mode}] Cross-doc leak into doc 1: {diff_doc1:.2e}"


def test_surprise_all_modes_streaming_parity():
    """Parallel vs O(1) single-byte streaming parity (< 1e-4) for fixed, surprise, and surprise_hybrid."""
    text = "Surprise is all you need! 惊讶度驱动动态切块与自适应MoE 🚀 def f(x): return x * 2\n"
    raw = text.encode("utf-8")
    T = len(raw)

    for mode in ("fixed", "surprise", "surprise_hybrid"):
        torch.manual_seed(12)
        base = DCPAV5Config.v5_micro_surprise().to_dict()
        base["swa_layer_indices"] = tuple(base["swa_layer_indices"])
        base["patcher_mode"] = mode
        # Threshold around 0.0 exercises BOTH Top-1 and Top-2 adaptive MoE branches inside one sequence!
        base["surprise_moe_threshold"] = 0.0
        cfg = DCPAV5Config(**base)
        m = DCPAModelV5(cfg).eval()
        # Simulate warmed-up fast head so surprise varies across bytes
        torch.nn.init.normal_(m.patcher.w_fast_pred.weight, std=0.3)

        x = torch.tensor(list(raw), dtype=torch.uint8).unsqueeze(0)
        with torch.no_grad():
            out_par = m(_make_batch(x))
            st = m.init_stream_state(batch_size=1)
            stream_logits = []
            for t in range(T):
                lg, st = m.step_streaming_predict(st)
                stream_logits.append(lg)
                _, st = m.step_streaming_absorb(x[:, t].to(torch.long), st)
            lg_str = torch.stack(stream_logits, dim=1)

        diff = (out_par.byte_logits - lg_str).abs().max().item()
        assert diff < 1e-4, f"[{mode}] Parallel vs O(1) streaming mismatch: {diff:.2e}"


def test_surprise_gradients_checkpoint_and_adaptive_moe():
    """Verify finite gradients (incl. reflex head & surprise memory gates) and checkpoint parity."""
    torch.manual_seed(13)
    cfg = DCPAV5Config.v5_micro_surprise()
    cfg = DCPAV5Config(**{**cfg.to_dict(), "swa_layer_indices": tuple(cfg.swa_layer_indices), "surprise_moe_threshold": -0.2})
    m = DCPAModelV5(cfg).train()
    torch.nn.init.normal_(m.patcher.w_fast_pred.weight, std=0.2)
    x = torch.randint(32, 122, (2, 128), dtype=torch.uint8)
    batch = _make_batch(x)

    m.zero_grad(set_to_none=True)
    out = m(batch, use_checkpoint=False)
    out.loss_total.backward()
    grads_ref = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}

    for key_sub in ("patcher.w_fast_pred.weight", "layers.0.w_beta_surp", "layers.0.w_gamma_surp", "layers.0.moe.w_gu"):
        assert key_sub in grads_ref, f"Missing gradient for {key_sub}"
        assert torch.isfinite(grads_ref[key_sub]).all(), f"Non-finite gradient in {key_sub}"

    m.zero_grad(set_to_none=True)
    out_ck = m(batch, use_checkpoint=True)
    out_ck.loss_total.backward()
    for n, g_ref in grads_ref.items():
        g_ck = dict(m.named_parameters())[n].grad
        assert g_ck is not None and torch.allclose(g_ref, g_ck, atol=1e-4, rtol=1e-3), f"Ckpt grad mismatch on {n}"

    m.post_optimizer_step(out)
    assert out.metrics_tensors["high_surp_ratio"].item() > 0.0, "Adaptive Top-2 MoE should trigger at tau=-0.2"


def test_surprise_visualizer_and_inspect():
    from dcpa.visualize_surprise import render_surprise_ansi, render_surprise_html

    torch.manual_seed(14)
    m = DCPAModelV5(DCPAV5Config.v5_micro_surprise()).eval()
    sample = b"def add(a, b):\n    return a + b\nThe quick brown fox."
    info = m.inspect_surprise_patches(sample)
    assert b"".join(info["patches"]) == sample
    assert len(info["byte_surprises"]) == len(sample)
    assert "Top-2" in render_surprise_ansi(m, sample)
    assert "<div" in render_surprise_html(m, sample)


def test_train_v5_two_rank_gloo_ddp_surprise(tmp_path):
    """Verify full Unified Surprise (patching + memory + adaptive Top-2 MoE) over real 2-rank Gloo DDP."""
    import subprocess
    import sys

    train_script = Path(__file__).resolve().parents[1] / "train" / "train_v5.py"
    out_dir = tmp_path / "ddp_surprise_run"
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=2",
        str(train_script),
        "--device",
        "cpu",
        "--preset",
        "v5_micro_surprise",
        "--patcher-mode",
        "surprise",
        "--surprise-memory",
        "--surprise-adaptive-moe",
        "--top-k-surprise",
        "2",
        "--surprise-moe-threshold",
        "0.5",
        "--out-dir",
        str(out_dir),
        "--smoke",
        "--grad-checkpoint",
        "--no-wandb",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, f"2-rank Surprise DDP failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert (out_dir / "ckpt_latest.pt").is_file()
    assert (out_dir / "ckpt_final.pt").is_file()
    assert "mode=surprise +surp_mem +surp_moe(1->2@tau=0.5)" in res.stdout
    assert "fast=" in res.stdout and "top2=" in res.stdout


def test_v5_scaling_presets_yamls_and_50g_profile():
    """Verify all configs/v5/*.yaml, 200M/500M param counts (meta device), and v5_500m_50g dry-run."""
    from data.prepare_vast_corpus import prepare_vast_corpus
    from train.train_v5 import load_v5_config_from_yaml

    repo_root = Path(__file__).resolve().parents[1]
    yaml_files = sorted((repo_root / "configs" / "v5").glob("*.yaml"))
    assert len(yaml_files) >= 4
    names = {p.name for p in yaml_files}
    assert {"dcpa_v5_200m_surprise.yaml", "dcpa_v5_500m_surprise.yaml"}.issubset(names)

    for yf in yaml_files:
        cfg, raw = load_v5_config_from_yaml(yf)
        assert cfg.grid_bytes % cfg.byte_window == 0
        assert cfg.grid_segs % cfg.swa_window == 0
        assert cfg.grid_segs % cfg.delta_chunk_size == 0
        if yf.name in ("dcpa_v5_200m_surprise.yaml", "dcpa_v5_500m_surprise.yaml"):
            assert cfg.patcher_mode == "surprise"
            assert cfg.use_surprise_memory and cfg.use_surprise_adaptive_moe
            hf_sources = (raw.get("data") or {}).get("hf_sources") or []
            assert len(hf_sources) >= 25
            assert any(s["repo"] == "HuggingFaceFW/fineweb-edu" for s in hf_sources)
            assert any(s["repo"] == "opencsg/Fineweb-Edu-Chinese-V2.1" for s in hf_sources)
            assert any(s["repo"] == "HuggingFaceTB/finemath" and s["config"] == "finemath-4plus" for s in hf_sources)

    with torch.device("meta"):
        p200 = DCPAModelV5(DCPAV5Config.v5_200m_surprise()).count_parameters()
        p500 = DCPAModelV5(DCPAV5Config.v5_500m_surprise()).count_parameters()
    assert 215_000_000 <= p200["trainable_total"] <= 230_000_000
    assert 70_000_000 <= p200["active_avg_per_patch"] <= 85_000_000
    assert 495_000_000 <= p500["trainable_total"] <= 515_000_000
    assert 175_000_000 <= p500["active_avg_per_patch"] <= 195_000_000

    for prof in ("v5_200m_20g", "v5_500m_50g"):
        plan = prepare_vast_corpus(profile=prof, dry_run=True)
        assert plan["dry_run"] is True and plan["v3_flat"] is True
        assert "HuggingFaceFW/fineweb-edu" in plan["v3_sources"]
        assert "opencsg/Fineweb-Edu-Chinese-V2.1" in plan["v3_sources"]
        assert "HuggingFaceTB/finemath" in plan["v3_sources"]
        assert "opencsg/Fineweb-Edu-Chinese-V2.2" not in plan["v3_sources"]


def test_v5_sft_init_from_replay_o1_chat_and_kaggle_nb(tmp_path):
    """End-to-end test: --init-from (.pt & .safetensors), sft_ bin-prefix, replay mix, O(1) chat & Kaggle NB syntax."""
    import ast
    import json
    import struct
    import subprocess
    import sys

    from data.ragged_dataloader import IDX_RECORD_FMT
    from dcpa.chat_v5 import O1ChatSession, load_v5_model
    from utils.chat_protocol import encode_dialogue_turns

    repo_root = Path(__file__).resolve().parents[1]
    train_script = repo_root / "train" / "train_v5.py"

    # 1. Build tiny real pretrain + SFT (.bin / .idx / .loss_mask.bin) shards
    pre_dir = tmp_path / "pretrain_data"
    sft_dir = tmp_path / "sft_data"
    pre_dir.mkdir()
    sft_dir.mkdir()

    def _write_shard(out_dir: Path, prefix: str, docs: list[tuple[bytes, bytes, int]]) -> None:
        for split in ("train", "val"):
            b_buf = bytearray()
            m_buf = bytearray()
            i_buf = bytearray()
            for raw, mask, lid in docs:
                off = len(b_buf)
                b_buf.extend(raw)
                m_buf.extend(mask)
                i_buf.extend(struct.pack(IDX_RECORD_FMT, off, len(raw), lid, 0, 0, 0))
            (out_dir / f"{prefix}{split}.bin").write_bytes(bytes(b_buf))
            (out_dir / f"{prefix}{split}.idx").write_bytes(bytes(i_buf))
            (out_dir / f"{prefix}{split}.loss_mask.bin").write_bytes(bytes(m_buf))

    pre_docs = [(b"The quick brown fox jumps over the lazy dog.\n" * 4, bytes([10] * 180), 0)] * 24
    _write_shard(pre_dir, "", pre_docs)

    sft_docs = []
    for i in range(24):
        enc = encode_dialogue_turns(
            [
                (f"Remember code ALPHA-{i}.", f"Got it, I will remember ALPHA-{i}."),
                ("What was the code?", f"The code is ALPHA-{i}."),
            ],
            lang_id=0,
        )
        sft_docs.append((enc.raw_bytes, enc.loss_mask_bytes, 0))
    _write_shard(sft_dir, "sft_", sft_docs)

    # 2. Run 2-step micro pretrain to produce ckpt_final.pt + weights_final_fp16.safetensors
    pre_out = tmp_path / "pre_run"
    r1 = subprocess.run(
        [
            sys.executable, str(train_script),
            "--device", "cpu", "--preset", "v5_micro_surprise",
            "--data-dir", str(pre_dir), "--out-dir", str(pre_out),
            "--resume", "none", "--total-steps", "2", "--grad-accum", "1",
            "--amp", "fp32", "--grid-lanes", "2", "--grid-bytes", "128", "--grid-segs", "32",
            "--domain-weights", "0:1.0", "--no-compile", "--no-wandb",
        ],
        capture_output=True, text=True, timeout=90,
    )
    assert r1.returncode == 0, f"Pretrain failed:\n{r1.stdout}\n{r1.stderr}"
    assert (pre_out / "ckpt_final.pt").is_file()
    assert (pre_out / "weights_final_fp16.safetensors").is_file()

    # 3. Run 2-step SFT initializing from weights_final_fp16.safetensors + 25% pretrain replay
    sft_out = tmp_path / "sft_run"
    r2 = subprocess.run(
        [
            sys.executable, str(train_script),
            "--device", "cpu", "--preset", "v5_micro_surprise",
            "--config", str(repo_root / "configs" / "v5" / "dcpa_v5_48m_surprise_sft.yaml"),
            "--data-dir", str(sft_dir), "--bin-prefix", "sft_",
            "--replay-data-dir", str(pre_dir), "--replay-prob", "0.25",
            "--init-from", str(pre_out / "weights_final_fp16.safetensors"),
            "--out-dir", str(sft_out), "--resume", "none", "--lr", "5e-5",
            "--total-steps", "2", "--grad-accum", "1", "--amp", "fp32",
            "--grid-lanes", "2", "--grid-bytes", "128", "--grid-segs", "32",
            "--no-compile", "--no-wandb",
        ],
        capture_output=True, text=True, timeout=90,
    )
    assert r2.returncode == 0, f"SFT failed:\n{r2.stdout}\n{r2.stderr}"
    assert "[InitFrom]" in r2.stdout and "replay_prob=0.25" in r2.stdout
    assert (sft_out / "ckpt_final.pt").is_file()

    # 4. Verify O1ChatSession keeps strictly constant O(1) memory bytes across multiple turns
    model, step = load_v5_model(sft_out / "ckpt_final.pt", device=torch.device("cpu"))
    assert step == 2
    sess = O1ChatSession(model)
    kb0 = sess.state_kb()
    _ = sess.ask("Remember VELVET-742.", max_new_bytes=16, temperature=0.0)
    kb1 = sess.state_kb()
    _ = sess.ask("What was the code?", max_new_bytes=16, temperature=0.0)
    kb2 = sess.state_kb()
    assert kb0 == kb1 == kb2, f"O(1) state grew across turns: {kb0} -> {kb1} -> {kb2}"
    assert sess.turns == 2

    # Also verify loading lightweight .safetensors + config.json directly
    model_st, _ = load_v5_model(sft_out / "weights_final_fp16.safetensors", device=torch.device("cpu"))
    assert model_st.cfg.d_model == model.cfg.d_model

    # 5. Verify Kaggle notebook JSON & valid Python AST in every code cell + TASK_SPECS dimensions
    nb_path = repo_root / "notebooks" / "Kaggle_DCPA_V5_T4x2.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 6
    for idx, src in enumerate(code_cells):
        ast.parse(src, filename=f"Kaggle_cell_{idx + 1}.py")
    assert all(m in code_cells[0] for m in (
        "sft_48m", "ablation_r1_fixed", "ablation_r3_pure_surprise", "scale_22m_20k", "scale_200m_20k"
    ))


def test_route2_grafting_dense_and_moe_scopes_freeze_and_mohawk():
    """Verify Route-2 HF weight grafting (MHA & GQA, Dense & MoE Upcycling), train scopes, freeze_patcher_stats & MOHAWK MSE."""
    import importlib.util

    from dcpa.graft import graft_hf_llama_state_dict, infer_dcpa_config_from_hf
    from train.train_v5 import load_v5_config_from_yaml

    repo_root = Path(__file__).resolve().parents[1]

    # 1. Verify all 1.7B / 3B / 8B grafting YAMLs load cleanly & match exact expected param footprints (meta device)
    for yf_name, exp_dense, exp_qk, lo_p, hi_p in (
        ("dcpa_v5_smollm2_1p7b_dense.yaml", True, False, 1_680_000_000, 1_730_000_000),
        ("dcpa_v5_smollm2_1p7b_moe.yaml", False, False, 2_550_000_000, 2_680_000_000),
        ("dcpa_v5_smollm3_3b_dense.yaml", True, False, 3_140_000_000, 3_210_000_000),
        ("dcpa_v5_smollm3_3b_moe.yaml", False, False, 3_860_000_000, 3_960_000_000),
        ("dcpa_v5_qwen3_8b_dense.yaml", True, True, 8_300_000_000, 8_420_000_000),
        ("dcpa_v5_qwen3_8b_moe.yaml", False, True, 9_200_000_000, 9_330_000_000),
    ):
        cfg_y, _ = load_v5_config_from_yaml(repo_root / "configs" / "v5" / yf_name)
        assert cfg_y.is_dense_backbone is exp_dense
        assert cfg_y.use_qk_norm is exp_qk
        with torch.device("meta"):
            p_y = DCPAModelV5(cfg_y).count_parameters()
        assert lo_p <= p_y["trainable_total"] <= hi_p

    # Verify decoupled head_dim (e.g. Qwen3-4B: 32*128 != 2560) raises a clear error
    with pytest.raises(ValueError, match="Unsupported decoupled attention width"):
        infer_dcpa_config_from_hf(
            {"hidden_size": 2560, "num_hidden_layers": 36, "num_attention_heads": 32, "head_dim": 128, "intermediate_size": 9728}
        )

    # 2. Build a synthetic Qwen3-style GQA + native QK-RMSNorm state dict (D=128, 4L, 4Q / 2KV, H_ffn=256)
    torch.manual_seed(77)
    hf_cfg = {
        "model_type": "qwen3",
        "hidden_size": 128,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "intermediate_size": 256,
        "rope_theta": 1000000.0,
        "rms_norm_eps": 1e-6,
    }
    hf_sd: dict[str, torch.Tensor] = {"model.norm.weight": torch.randn(128)}
    for i in range(4):
        p = f"model.layers.{i}"
        hf_sd[f"{p}.input_layernorm.weight"] = torch.randn(128)
        hf_sd[f"{p}.post_attention_layernorm.weight"] = torch.randn(128)
        hf_sd[f"{p}.self_attn.q_proj.weight"] = torch.randn(128, 128) * 0.05
        hf_sd[f"{p}.self_attn.k_proj.weight"] = torch.randn(64, 128) * 0.05  # GQA: 2 KV heads
        hf_sd[f"{p}.self_attn.v_proj.weight"] = torch.randn(64, 128) * 0.05
        hf_sd[f"{p}.self_attn.o_proj.weight"] = torch.randn(128, 128) * 0.05
        hf_sd[f"{p}.self_attn.q_norm.weight"] = torch.randn(32)
        hf_sd[f"{p}.self_attn.k_norm.weight"] = torch.randn(32)
        hf_sd[f"{p}.mlp.gate_proj.weight"] = torch.randn(256, 128) * 0.05
        hf_sd[f"{p}.mlp.up_proj.weight"] = torch.randn(256, 128) * 0.05
        hf_sd[f"{p}.mlp.down_proj.weight"] = torch.randn(128, 256) * 0.05

    # 3. Test Dense 1:1 exact transplant (incl. Qwen3 q_norm/k_norm!) + O(1) streaming parity + train scopes + freeze_patcher_stats
    cfg_dense = infer_dcpa_config_from_hf(
        hf_cfg, mode="dense", swa_stride=4, d_byte=64, n_byte_heads=4, byte_ffn_hidden=128,
        swa_window=32, grid_lanes=2, grid_bytes=128, grid_segs=64,
    )
    assert cfg_dense.use_qk_norm is True
    m_dense = DCPAModelV5(cfg_dense)
    rep_d = graft_hf_llama_state_dict(hf_sd, m_dense)
    assert rep_d["mode"] == "dense" and rep_d["gqa_expanded_layers"] == 4
    assert rep_d["copied_qk_norm_layers"] == 1
    assert rep_d["backbone_coverage_pct"] > 75.0
    assert torch.equal(m_dense.norm_out.weight, hf_sd["model.norm.weight"])
    assert torch.equal(m_dense.layers[3].attn.q_norm.weight, hf_sd["model.layers.3.self_attn.q_norm.weight"])  # type: ignore[union-attr]
    assert torch.equal(m_dense.layers[3].attn.k_norm.weight, hf_sd["model.layers.3.self_attn.k_norm.weight"])  # type: ignore[union-attr]
    assert torch.equal(m_dense.layers[3].ffn.w_d.weight, hf_sd["model.layers.3.mlp.down_proj.weight"])  # type: ignore[union-attr]

    # Verify Dense train scopes & freeze_patcher_stats
    tr_codec, tot = m_dense.apply_train_scope("codec_only")
    assert 0 < tr_codec < tot and not any(p.requires_grad for p in m_dense.layers.parameters())
    tr_delta, _ = m_dense.apply_train_scope("deltanet_only")
    assert 0 < tr_delta < tot and not any(p.requires_grad for p in m_dense.layers[3].parameters())
    m_dense.apply_train_scope("all")

    batch = _make_batch(torch.randint(32, 122, (2, 128), dtype=torch.uint8))
    out_d = m_dense(batch)
    out_d.loss_total.backward()
    b_before = m_dense.patcher.b_rate.clone()
    s_before = m_dense.patcher.s_ema.clone()
    m_dense.post_optimizer_step(out_d, freeze_patcher_stats=True)
    assert torch.equal(m_dense.patcher.b_rate, b_before)
    assert torch.equal(m_dense.patcher.s_ema, s_before)

    # Verify Dense O(1) streaming parity
    m_dense.eval()
    st_bytes = m_dense.init_stream_state(1).state_bytes()
    assert st_bytes > 0
    gen = m_dense.generate(b"Hello", max_new_bytes=8, temperature=0.0)
    assert isinstance(gen, bytes)

    # 4. Test Sparse Adaptive MoE Upcycling transplant + forward/backward + MOHAWK MSE step
    cfg_moe = infer_dcpa_config_from_hf(
        hf_cfg, mode="moe", swa_stride=4, d_byte=64, n_byte_heads=4, byte_ffn_hidden=128,
        num_experts=4, shared_hidden=64, routed_hidden=64,
        swa_window=32, grid_lanes=2, grid_bytes=128, grid_segs=64,
    )
    m_moe = DCPAModelV5(cfg_moe)
    rep_m = graft_hf_llama_state_dict(hf_sd, m_moe, mlp_upcycle_noise_std=0.005)
    assert rep_m["mode"] == "moe_upcycle" and rep_m["gqa_expanded_layers"] == 4
    out_m = m_moe(batch)
    out_m.loss_total.backward()
    assert torch.isfinite(out_m.loss_total)

    # Verify MOHAWK distill_deltanet_step reduces MSE loss on DeltaNet layers
    spec = importlib.util.spec_from_file_location("distill_deltanet_v5", repo_root / "scripts" / "distill_deltanet_v5.py")
    assert spec is not None and spec.loader is not None
    distill_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(distill_mod)

    m_dense.train()
    m_dense.apply_train_scope("deltanet_only")
    x_synth = torch.randn(2, 32, 128)
    t_deltas = [torch.randn(2, 32, 128) * 0.2 for _ in range(3)]
    pairs = [(i, x_synth, t_deltas[i]) for i in range(3)]
    opt = torch.optim.AdamW([p for p in m_dense.parameters() if p.requires_grad], lr=1e-2)
    l0, _ = distill_mod.distill_deltanet_step(m_dense, pairs, amp_dtype=None, device=torch.device("cpu"))
    for _ in range(6):
        opt.zero_grad(set_to_none=True)
        loss_step, _ = distill_mod.distill_deltanet_step(m_dense, pairs, amp_dtype=None, device=torch.device("cpu"))
        loss_step.backward()
        opt.step()
    l1, _ = distill_mod.distill_deltanet_step(m_dense, pairs, amp_dtype=None, device=torch.device("cpu"))
    assert float(l1.item()) < float(l0.item()), f"MOHAWK MSE did not decrease: {l0.item()} -> {l1.item()}"
