"""Regression tests for 22M post-mortem bugfixes & 48M English Chat + Hippocampus pipeline.

Verifies:
  1. `sem_norm` is a dimension-invariant RMS norm (~0.5..1.2 across D=128/384/512, NOT sqrt(D) L2),
     keeping Hippocampus `gamma_slow` / `ach` / `beta` / `rho_out` unsaturated and `hip=ON != hip=OFF`.
  2. SGSC causal UTF-8 soft ceiling (`can_spike & (seg_len >= L_max - 3)`) NEVER splits 2/3/4-byte
     UTF-8 codepoints (CJK, smart punctuation, emojis) even when `theta` forces ceiling segmentation,
     with exact batched <-> streaming parity.
  3. `configs/v3/dcpa_flat_48m_en_chat.yaml`, `--domains 0,2,3`, `--en-chat` SFT recall bucket, and
     `_BatchStreamPool` zero cross-language leakage (`zh=0, sql=0, js=0`) across train/val/cap/sft.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAIN_PY = _REPO_ROOT / "dcpa-train-py"
for _p in (str(_REPO_ROOT), str(_TRAIN_PY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data.build_cap_writing import build_cap_writing_corpus
from data.build_corpus import build_corpus
from data.build_sft_stage5 import build_stage5_sft_corpus
from data.prepare_vast_corpus import PROFILES, build_job_plan
from dcpa.interfaces import DCPAFlatConfig, StaticGridBatch
from dcpa.model_flat import DCPAModelFlat
from dcpa.modules.sgsc import SGSCFlat
from train.train_flat import (
    StageWindow,
    _BatchStreamPool,
    build_flat_config_from_yaml,
    build_stage_schedule,
    load_yaml_config,
)


def _make_single_doc_batch(raw_bytes: bytes, T: int, lang_id: int = 0, style_id: int = 2) -> StaticGridBatch:
    n = len(raw_bytes)
    assert 0 < n <= T
    x = torch.zeros((1, T), dtype=torch.uint8)
    x[0, :n] = torch.tensor(list(raw_bytes), dtype=torch.uint8)
    doc_id = torch.full((1, T), -1, dtype=torch.int32)
    doc_id[0, :n] = 0
    doc_st = torch.zeros((1, T), dtype=torch.bool)
    doc_st[0, 0] = True
    doc_en = torch.zeros((1, T), dtype=torch.bool)
    doc_en[0, n - 1] = True
    lw = torch.zeros((1, T), dtype=torch.float32)
    lw[0, :n] = 1.0
    meta = torch.zeros((64, 3), dtype=torch.int32)
    meta[0] = torch.tensor([lang_id, style_id, 0], dtype=torch.int32)
    return StaticGridBatch(x, doc_id, doc_st, doc_en, lw, meta)


def test_sgsc_sem_norm_rms_scale_invariance_and_live_hippocampus() -> None:
    """Verify `sem_norm` stays O(1) across D=128..512 and wakes Hippocampus (`hip=ON != hip=OFF`)."""
    sample = (
        b"Remember this new word: a glorbix is a violet beetle living in basalt tidepools. "
        b"After rainfall, several violet glorbixes gathered near the tidepools. "
        b"Project Aurora uses staging token ZEBRA-409 on port 8443; recall token ZEBRA-409 for Aurora!"
    )
    T = 256
    assert len(sample) <= T
    batch = _make_single_doc_batch(sample, T=T, lang_id=0, style_id=2)

    # 1. Dimension-invariance check across real presets: micro (64,128), 22M (128,384), 48M (192,512)
    rms_means: list[float] = []
    for d_s, d_c, n_h in ((64, 128, 4), (128, 384, 6), (192, 512, 8)):
        torch.manual_seed(2026)
        cfg_d = DCPAFlatConfig(
            **{
                **DCPAFlatConfig.flat_micro().to_dict(),
                "grid_lanes": 1,
                "grid_bytes": T,
                "grid_segs": 256,
                "d_s": d_s,
                "d_concept": d_c,
                "n_heads": n_h,
            }
        )
        sgsc = SGSCFlat(cfg_d).eval()
        with torch.no_grad():
            br = sgsc(batch)
            valid_sn = br.sem_norm[br.seg_valid]
            assert valid_sn.numel() > 8
            mean_sn = float(valid_sn.mean().item())
            max_sn = float(valid_sn.max().item())
            # Must be RMS O(1) (~0.4..1.4), NEVER L2 (~11..22)!
            assert 0.30 <= mean_sn <= 1.50, f"Expected O(1) RMS sem_norm at D={d_c}, got {mean_sn:.3f}"
            assert max_sn < 2.50, f"sem_norm spiked to L2 scale at D={d_c}: max={max_sn:.3f}"
            rms_means.append(mean_sn)

            st = sgsc.encode_streaming_segments(torch.tensor(list(sample), dtype=torch.uint8))
            M = int(st["sem_norm"].numel())
            assert torch.allclose(br.sem_norm[0, :M], st["sem_norm"], atol=1e-6)

    # D=128 vs D=512 RMS means stay within tight O(1) band (no 2x sqrt(512/128) drift)
    assert max(rms_means) / min(rms_means) < 1.5

    # 2. End-to-end DCPAModelFlat check: Hippocampus ACh, beta writes, gradients & hip=ON != hip=OFF
    torch.manual_seed(77)
    cfg = DCPAFlatConfig(
        **{
            **DCPAFlatConfig.flat_micro().to_dict(),
            "grid_lanes": 1,
            "grid_bytes": T,
            "grid_segs": 256,
        }
    )
    model = DCPAModelFlat(cfg)
    model.train()
    out_on = model(batch, stage="full", hip_enabled=True)
    mean_ach = float(out_on.metrics_tensors["mean_ach"].item())
    mean_beta = float(out_on.metrics_tensors["mean_beta"].item())

    # Previously mean_ach was ~0.00004 (saturated dead) and mean_beta was ~0.0!
    assert 0.10 < mean_ach < 0.95, f"Hippocampus ACh gate still saturated: mean_ach={mean_ach:.6f}"
    assert mean_beta > 1e-3, f"Hippocampus failed to trigger fast-weight writes: mean_beta={mean_beta:.6f}"

    out_on.loss_total.backward()
    for g_name, p in [
        ("alpha_1", model.hippocampus.alpha_1),
        ("alpha_2", model.hippocampus.alpha_2),
        ("theta_i", model.hippocampus.theta_i),
        ("theta_n", model.hippocampus.theta_n),
        ("alpha_q", model.hippocampus.alpha_q),
        ("theta_q", model.hippocampus.theta_q),
    ]:
        assert p.grad is not None and torch.isfinite(p.grad).all().item()
        assert float(p.grad.abs().item()) > 1e-6, f"Vanishing gradient on Hippocampus gate {g_name}"

    model.eval()
    with torch.no_grad():
        # Lower theta_out slightly so single-pass expression readout is exercised alongside comprehension
        model.hippocampus.theta_out.fill_(0.05)
        eval_on = model(batch, stage="full", hip_enabled=True)
        eval_off = model(batch, stage="full", hip_enabled=False)
        logit_diff = float((eval_on.pmd.byte_logits[0, : len(sample)] - eval_off.pmd.byte_logits[0, : len(sample)]).abs().max().item())
        assert logit_diff > 1e-3, f"Expected hip=ON vs hip=OFF to differ once sem_norm is RMS, got {logit_diff:.3e}"


def test_sgsc_utf8_ceiling_never_splits_multibyte_chars_batch_and_stream() -> None:
    """Verify high-theta ceiling segmentation NEVER splits CJK, smart punctuation, or 4-byte emojis."""
    torch.manual_seed(101)
    cfg = DCPAFlatConfig(
        **{
            **DCPAFlatConfig.flat_micro().to_dict(),
            "grid_lanes": 1,
            "grid_bytes": 256,
            "grid_segs": 64,
            "max_seg_len": 16,
            # Force huge LIF threshold so almost EVERY segment hits the ceiling!
            "lif_theta_init": 50.0,
        }
    )
    sgsc = SGSCFlat(cfg).eval()

    # Exact 22M failure case ("人工智能技术近年来取得了飞速的发展...") + smart quotes/em-dashes + 4B emojis at every alignment
    tricky_text = (
        "人工智能技术近年来取得了飞速的发展，深度学习改变世界！"
        "Here’s an em—dash & café résumé: abcd😀efgh🦀ijkl🚀mnop✨qrst!"
    )
    raw_b = tricky_text.encode("utf-8")
    assert len(raw_b) <= 256
    batch = _make_single_doc_batch(raw_b, T=256, lang_id=0, style_id=2)

    with torch.no_grad():
        br = sgsc(batch)
        st = sgsc.encode_streaming_segments(torch.tensor(list(raw_b), dtype=torch.uint8))

    n = len(raw_b)
    sp_batch = br.spikes[0, :n]
    sp_stream = st["spikes"]
    assert torch.equal(sp_batch, sp_stream), "Batched vs streaming SGSC spikes diverged on UTF-8 ceiling!"

    # Slice raw_b at every spike and strictly decode UTF-8 (would raise UnicodeDecodeError if split!)
    end_indices = [i for i, flag in enumerate(sp_batch.tolist()) if flag]
    assert end_indices[-1] == n - 1
    reconstructed: list[str] = []
    start = 0
    for end_i in end_indices:
        seg_bytes = raw_b[start : end_i + 1]
        assert 1 <= len(seg_bytes) <= cfg.max_seg_len, f"Invalid segment byte length: {len(seg_bytes)}"
        decoded = seg_bytes.decode("utf-8", errors="strict")
        reconstructed.append(decoded)
        start = end_i + 1
    assert "".join(reconstructed) == tricky_text


def test_48m_en_chat_config_builders_and_zero_leakage_stream_pool(tmp_path: Path) -> None:
    """Verify `dcpa_flat_48m_en_chat.yaml`, `--en-chat` SFT recall data, & 0% ZH/SQL/JS leakage in _BatchStreamPool."""
    yaml_path = _REPO_ROOT / "configs" / "v3" / "dcpa_flat_48m_en_chat.yaml"
    raw_yaml = load_yaml_config(yaml_path)
    cfg = build_flat_config_from_yaml(raw_yaml)
    assert cfg.grid_lanes == 32
    assert cfg.grid_bytes == 4096
    assert cfg.grid_segs == 768
    assert cfg.target_spike_rate == pytest.approx(1.0 / 6.0, rel=1e-4)
    assert cfg.carrier_grad_guard == "router_sg"

    sched = build_stage_schedule(raw_yaml, total_steps=90000, cfg=cfg)
    assert len(sched) == 5
    assert [w.mode for w in sched] == ["sensory", "cortex", "cortex", "hippocampus", "full"]

    # Verify Vast profile plan wires `--domains 0,2,3` and `--en-chat`
    en_spec = PROFILES["v3_flat_en_12g"]
    plan = build_job_plan(tmp_path / "vast_plan", en_spec, offline_synthetic=True)
    assert "--domains" in plan["corpus_5domain"] and "0,2,3" in plan["corpus_5domain"]
    assert "--en-chat" in plan["stage5_sft"]

    # Build offline EN+Formal+Python base corpus, mixed EN+ZH cap shard, and `--en-chat` SFT shard
    data_dir = tmp_path / "data"
    cap_dir = tmp_path / "cap_data"
    sft_dir = tmp_path / "sft_data"

    c_meta = build_corpus(
        out_dir=data_dir,
        smoke_quota=True,
        v3_flat=True,
        offline=True,
        allowed_domains=(0, 2, 3),
        seed=2026,
    )
    assert set(c_meta["domains"].keys()) == {"en", "formal", "python"}

    # Deliberately build a bilingual EN+ZH capability shard to prove _BatchStreamPool filters out ZH!
    build_cap_writing_corpus(out_dir=cap_dir, smoke_quota=True, offline=True, seed=2026)

    sft_meta = build_stage5_sft_corpus(
        out_dir=sft_dir,
        smoke_quota=True,
        offline=True,
        cognitive_v2=True,
        en_chat=True,
        seed=2026,
    )
    train_lang_bytes = {int(k): int(v) for k, v in sft_meta["train"]["bytes_by_lang"].items()}
    assert train_lang_bytes[1] == 0 and train_lang_bytes[4] == 0 and train_lang_bytes[5] == 0
    assert train_lang_bytes[0] > 0 and train_lang_bytes[3] > 0
    # Bucket 3 (Hippocampus multi-turn recall/correction) must be populated!
    bkt_bytes = {int(k): int(v) for k, v in sft_meta["train"]["bytes_by_bucket"].items()}
    assert bkt_bytes[3] > 0

    dw = {int(k): float(v) for k, v in raw_yaml["data"]["domain_weights"].items()}
    micro_cfg = DCPAFlatConfig.flat_micro()
    pool = _BatchStreamPool(
        data_dir=data_dir,
        cap_data_dir=cap_dir,
        sft_data_dir=sft_dir,
        cfg=micro_cfg,
        domain_weights=dw,
        seed=42,
        smoke=False,
    )
    try:
        dev = torch.device("cpu")
        for mode_name in ("cortex", "hippocampus", "full"):
            st_win = StageWindow(f"st_{mode_name}", mode_name, 0, 10, 4, 256, 64, mode_name != "cortex", 0.85)
            for step in range(8):
                b = pool.next_batch(st_win, step=step, device=dev)
                valid_docs = torch.unique(b.doc_id_byte[b.doc_id_byte >= 0]).tolist()
                for did in valid_docs:
                    lid = int(b.doc_meta[did, 0].item())
                    assert lid in (0, 2, 3), f"Forbidden lang_id={lid} leaked in stage {mode_name}!"

        for vb in pool.eval_batches(4, 256, 64, device=dev, n_batches=3):
            valid_docs = torch.unique(vb.doc_id_byte[vb.doc_id_byte >= 0]).tolist()
            for did in valid_docs:
                lid = int(vb.doc_meta[did, 0].item())
                assert lid in (0, 2, 3), f"Forbidden lang_id={lid} leaked in eval_batches!"
    finally:
        pool.close()
