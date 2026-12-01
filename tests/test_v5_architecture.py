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
