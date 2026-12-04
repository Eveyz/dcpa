"""DCPA v6 Milestone 2 Gate 5 Verification Suite (Offline Sleep Consolidation & Zero-Drift Plugins).

Verifies all 6 Milestone 2 invariants:
  1. `SleepReplayRing` persistence, bounded FIFO eviction protecting pinned memories, zero-truncation packing & shard export.
  2. Frozen-base immutability (weights + non-grad buffers) + exact `0.0` anchor drift across ALL Ouro loop depths `R=1,2,3`
     + significant cleared-EpisodicBank target BPB drop (`bpb_gain > 0`).
  3. Atomic `.dcpa_expert.safetensors` roundtrip (FP32 & FP16), `arch_fingerprint` guard, and `< 1e-4` batch <-> O(1)
     streaming parity WITH an actively firing sleep plugin mounted!
  4. Multi-night single-plugin compaction (Night 1 -> Night 2 -> ONE `personal_sleep.dcpa_expert.safetensors`) retaining
     recall on BOTH nights with `mounted_plugin_count() == 1` and exact `0.0` anchor drift.
  5. `O1ChatSession` awake surprise capture -> `remember_fact` -> `consolidate_sleep(reset_stream_after=True)` -> live chat.
  6. Standalone `train/train_sleep_plugin_v6.py --smoke` CLI end-to-end verification.
"""

from __future__ import annotations

import json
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

from dcpa import DCPAModelV6, DCPAV6Config, StaticGridBatch
from dcpa.chat_v6 import O1ChatSession
from dcpa.sleep_v6 import (
    DEFAULT_SLEEP_PACK_ID,
    SleepReplayRing,
    build_default_anchor_batches,
    load_batches_from_shards,
    load_plugin_pack_safetensors,
    pack_episodes_to_batches,
    save_plugin_pack_safetensors,
    train_v6_sleep_plugin,
)


def _micro_model(seed: int = 123) -> tuple[DCPAV6Config, DCPAModelV6]:
    torch.manual_seed(seed)
    cfg = DCPAV6Config.v6_micro()
    model = DCPAModelV6(cfg).eval()
    return cfg, model


def test_sleep_replay_ring_persistence_eviction_and_shards(tmp_path: Path) -> None:
    ring_dir = tmp_path / "sleep_ring"
    ring = SleepReplayRing(ring_dir, max_bytes=4096)

    # Pin 1 core memory + add many low-surprise filler episodes exceeding max_bytes
    ep_pin = ring.add_fact(
        "My secret workspace token is KESTREL-9921.",
        cue_question="What is my secret workspace token?",
        pinned=True,
        peak_surprise=4.5,
    )
    for i in range(40):
        ring.add_document(
            (f"Low-surprise routine log line number {i:03d}: " + ("abcdefghij " * 12) + "\n").encode("utf-8"),
            pinned=False,
            peak_surprise=0.2 + 0.01 * i,
            persist=False,
        )
    ring.save()

    # Ring size stays bounded <= max_bytes AND pinned episode survives eviction!
    assert ring.total_bytes() <= ring.max_bytes
    ids = {ep.episode_id for ep in ring.episodes}
    assert ep_pin.episode_id in ids, "Pinned memory must survive FIFO eviction!"

    # Crash-safe JSONL reload roundtrip
    reloaded = SleepReplayRing(ring_dir, max_bytes=4096)
    assert len(reloaded.episodes) == len(ring.episodes)
    assert reloaded.episodes[0].raw_bytes() == ring.episodes[0].raw_bytes()
    assert reloaded.episodes[0].loss_mask() == ring.episodes[0].loss_mask()

    # Pack into StaticGridBatch (strictly isolated unique doc_ids, zero mid-doc truncation)
    cfg = DCPAV6Config.v6_micro()
    batches = pack_episodes_to_batches(reloaded.select_compaction_episodes(max_episodes=6), cfg, grid_lanes=2, grid_bytes=256)
    assert len(batches) >= 1
    for b in batches:
        assert b.x_bytes.shape == (2, 256)
        assert bool((b.loss_weight > 0).any())

    # Export <QIBBBB shards & load via standard StaticGridByteDataset
    shard_paths = reloaded.export_shards(tmp_path / "shards")
    assert shard_paths["bin"].is_file() and shard_paths["idx"].is_file() and shard_paths["loss_mask"].is_file()
    shard_batches = load_batches_from_shards(
        shard_paths["bin"], shard_paths["idx"], cfg, num_batches=1, grid_lanes=2, grid_bytes=256
    )
    assert len(shard_batches) == 1
    assert shard_batches[0].x_bytes.shape == (2, 256)


def test_gate5_zero_drift_multi_depth_and_base_immutability() -> None:
    cfg, model = _micro_model(seed=77)
    base_sd_before = {k: v.detach().clone() for k, v in model.state_dict().items()}

    ring = SleepReplayRing(None)
    ring.add_fact(
        "My personal cluster codename is PROJECT-FALCON-5183 on HTTPS port 9443.",
        cue_question="What is my personal cluster codename and HTTPS port?",
        pinned=True,
    )
    ring.add_fact(
        "Always execute pytest -q tests/test_v6_sleep_plugin.py before merging.",
        cue_question="Which test command must run before merging?",
        pinned=True,
    )

    target_batches = pack_episodes_to_batches(ring.episodes, cfg, grid_lanes=2, grid_bytes=256)
    anchor_batches = build_default_anchor_batches(cfg, grid_lanes=2, grid_bytes=256, num_batches=2)

    pack, report = train_v6_sleep_plugin(
        model,
        pack_id=DEFAULT_SLEEP_PACK_ID,
        target_batches=target_batches,
        anchor_batches=anchor_batches,
        mode="sleep",
        steps=40,
        polish_steps=12,
        experts_per_layer=2,
        hidden_dim=64,
        lr=6e-3,
        safety_margin=0.02,
        loop_steps=2,
        verify_loop_depths=[1, 2, 3],
        use_bf16=False,
    )

    # 1. Exact 100% base weight AND non-grad buffer immutability
    for k, v0 in base_sd_before.items():
        v1 = model.state_dict()[k]
        assert torch.equal(v0, v1), f"Base tensor/buffer {k!r} was mutated during offline sleep!"

    # 2. Gate 5 Zero-Drift across ALL verified Ouro loop depths (R=1, 2, 3)
    assert report.passed_zero_drift is True, f"Expected exact zero drift, got {report}"
    assert report.anchor_max_logit_drift == 0.0, f"Non-zero anchor drift: {report.anchor_max_logit_drift}"
    assert report.anchor_plugin_active_rate == 0.0
    assert report.verified_loop_depths == [1, 2, 3]

    # 3. Cleared-EpisodicBank recall gain (substantial BPB drop on target episodes)
    assert report.passed_recall_gain is True
    assert report.bpb_gain > 0.15, f"Expected substantial target BPB gain, got {report.bpb_gain:.4f}"
    assert report.active_layers >= 1
    assert model.mounted_plugin_count() == 1

    # 4. Unmounting restores exact baseline target logits bit-for-bit
    with torch.no_grad():
        lg_with = model(target_batches[0], loop_steps=2).byte_logits.clone()
    assert model.unmount_expert_pack(DEFAULT_SLEEP_PACK_ID) is True
    assert model.mounted_plugin_count() == 0
    with torch.no_grad():
        lg_without = model(target_batches[0], loop_steps=2).byte_logits.clone()
    assert (lg_with - lg_without).abs().max().item() > 1e-3, "Mounted plugin must actively shift target logits!"

    # Remount and verify summary helper
    model.mount_expert_pack(pack)
    summary = model.get_mounted_plugin_summary()
    assert len(summary) == 1 and summary[0]["pack_id"] == DEFAULT_SLEEP_PACK_ID
    assert summary[0]["params"] == pack.num_parameters()


def test_plugin_safetensors_atomic_roundtrip_and_streaming_parity(tmp_path: Path) -> None:
    cfg, model = _micro_model(seed=101)
    ring = SleepReplayRing(None)
    ep = ring.add_fact(
        "The launch sequence code is ORION-DELTA-4096.",
        cue_question="What is the launch sequence code?",
        pinned=True,
    )
    target_batches = pack_episodes_to_batches([ep], cfg, grid_lanes=1, grid_bytes=192)
    anchor_batches = build_default_anchor_batches(cfg, grid_lanes=2, grid_bytes=192, num_batches=2)

    pack, report = train_v6_sleep_plugin(
        model,
        pack_id=DEFAULT_SLEEP_PACK_ID,
        target_batches=target_batches,
        anchor_batches=anchor_batches,
        steps=35,
        polish_steps=10,
        experts_per_layer=2,
        hidden_dim=64,
        lr=6e-3,
        loop_steps=2,
        use_bf16=False,
    )
    assert report.passed_zero_drift and report.passed_recall_gain

    # 1. Atomic FP32 save & strict fingerprint reload roundtrip
    out_fp32 = tmp_path / "personal_sleep.dcpa_expert.safetensors"
    save_plugin_pack_safetensors(pack, out_fp32, cfg=cfg, metadata={"night": "1"})
    reloaded, meta = load_plugin_pack_safetensors(out_fp32, expected_cfg=cfg, strict_fingerprint=True)
    assert meta["format"] == "dcpa_v6_plugin"
    assert meta["base_arch_fingerprint"] == cfg.arch_fingerprint()
    assert torch.equal(reloaded.proto_keys, pack.proto_keys.cpu())
    assert torch.equal(reloaded.tau, pack.tau.cpu())
    assert torch.equal(reloaded.w_d, pack.w_d.cpu())

    # Fingerprint mismatch must be caught when strict_fingerprint=True
    wrong_cfg = DCPAV6Config.v6_micro()
    wrong_cfg.swa_window = 64
    with pytest.raises(ValueError, match="arch_fingerprint"):
        load_plugin_pack_safetensors(out_fp32, expected_cfg=wrong_cfg, strict_fingerprint=True)

    # 2. FP16 weight storage keeps routing geometry FP32 & zero anchor drift!
    out_fp16 = tmp_path / "personal_sleep_fp16.dcpa_expert.safetensors"
    save_plugin_pack_safetensors(pack, out_fp16, cfg=cfg, save_dtype=torch.float16)
    reloaded_16, _ = load_plugin_pack_safetensors(out_fp16, expected_cfg=cfg, strict_fingerprint=True)
    assert reloaded_16.proto_keys.dtype == torch.float32
    assert reloaded_16.tau.dtype == torch.float32
    assert reloaded_16.w_d.dtype == torch.float16
    model.unmount_expert_pack(DEFAULT_SLEEP_PACK_ID)
    with torch.no_grad():
        base_a = model(anchor_batches[0], loop_steps=2).byte_logits.clone()
    model.mount_expert_pack(reloaded_16)
    with torch.no_grad():
        plug16_a = model(anchor_batches[0], loop_steps=2).byte_logits.clone()
    assert (plug16_a - base_a).abs().max().item() == 0.0

    # 3. Exact Batch <-> O(1) Streaming Parity WITH actively firing sleep plugin mounted!
    model.mount_expert_pack(reloaded)
    model.eval()
    raw = ep.raw_bytes()
    T = len(raw)
    x = torch.tensor(list(raw), dtype=torch.uint8).unsqueeze(0)
    batch_1 = StaticGridBatch(
        x_bytes=x,
        doc_id_byte=torch.zeros((1, T), dtype=torch.int32),
        doc_start_byte=torch.tensor([[True] + [False] * (T - 1)], dtype=torch.bool),
        doc_end_byte=torch.tensor([[False] * (T - 1) + [True]], dtype=torch.bool),
        loss_weight=torch.ones((1, T), dtype=torch.float32),
        doc_meta=torch.tensor([[0, 0, 1]], dtype=torch.int32),
    )
    with torch.no_grad():
        batch_logits = model(batch_1, loop_steps=2).byte_logits[0]  # [T, 256]

        st = model.init_stream_state(batch_size=1, think_steps=2)
        stream_rows = []
        for t in range(T):
            lg_t, st = model.step_streaming_predict(st)
            stream_rows.append(lg_t[0])
            _, st = model.step_streaming_absorb(torch.tensor([raw[t]], dtype=torch.long), st, think_steps=2)
        stream_logits = torch.stack(stream_rows, dim=0)

    max_diff = float((stream_logits - batch_logits).abs().max().item())
    assert max_diff < 1e-4, f"Active mounted sleep plugin broke batch<->streaming parity: {max_diff:.3e}"


def test_multi_night_single_plugin_compaction(tmp_path: Path) -> None:
    cfg, model = _micro_model(seed=202)
    ring = SleepReplayRing(tmp_path / "ring")
    anchor_batches = build_default_anchor_batches(cfg, grid_lanes=2, grid_bytes=256, num_batches=2)
    plugin_path = tmp_path / "personal_sleep.dcpa_expert.safetensors"

    # Night 1: teach Fact A
    ep_n1 = ring.add_fact(
        "Night-one memory: primary encryption salt is COBALT-8834.",
        cue_question="What is the primary encryption salt?",
        pinned=True,
    )
    b_n1 = pack_episodes_to_batches([ep_n1], cfg, grid_lanes=1, grid_bytes=256)

    with torch.no_grad():
        base_bpb_n1 = float(model(b_n1[0], loop_steps=2).metrics_tensors["bpb"].item())

    pack_n1, rep_n1 = train_v6_sleep_plugin(
        model,
        pack_id=DEFAULT_SLEEP_PACK_ID,
        target_batches=b_n1,
        anchor_batches=anchor_batches,
        steps=35,
        polish_steps=10,
        experts_per_layer=2,
        hidden_dim=64,
        lr=6e-3,
        loop_steps=2,
        use_bf16=False,
    )
    assert rep_n1.passed_zero_drift and rep_n1.passed_recall_gain
    save_plugin_pack_safetensors(pack_n1, plugin_path, cfg=cfg)
    ring.mark_consolidated([ep_n1.episode_id])

    # Night 2: teach Fact B -> compact Night 1 archive + Night 2 new into ONE single plugin!
    ep_n2 = ring.add_fact(
        "Night-two memory: backup storage bucket is s3://glacier-zircon-7741.",
        cue_question="What is the backup storage bucket?",
        pinned=True,
    )
    b_n2 = pack_episodes_to_batches([ep_n2], cfg, grid_lanes=1, grid_bytes=256)

    model.unmount_expert_pack(DEFAULT_SLEEP_PACK_ID)
    with torch.no_grad():
        base_bpb_n2 = float(model(b_n2[0], loop_steps=2).metrics_tensors["bpb"].item())

    compacted_eps = ring.select_compaction_episodes()
    assert len(compacted_eps) == 2
    b_both = pack_episodes_to_batches(compacted_eps, cfg, grid_lanes=2, grid_bytes=256)

    pack_n2, rep_n2 = train_v6_sleep_plugin(
        model,
        pack_id=DEFAULT_SLEEP_PACK_ID,
        target_batches=b_both,
        anchor_batches=anchor_batches,
        steps=45,
        polish_steps=12,
        experts_per_layer=2,
        hidden_dim=64,
        lr=6e-3,
        loop_steps=2,
        use_bf16=False,
    )
    assert rep_n2.passed_zero_drift and rep_n2.passed_recall_gain
    save_plugin_pack_safetensors(pack_n2, plugin_path, cfg=cfg)
    model.mount_expert_pack(pack_n2)

    # Single plugin invariant: still strictly 1 mounted plugin, BOTH Night 1 AND Night 2 improved!
    assert model.mounted_plugin_count() == 1
    with torch.no_grad():
        after_bpb_n1 = float(model(b_n1[0], loop_steps=2).metrics_tensors["bpb"].item())
        after_bpb_n2 = float(model(b_n2[0], loop_steps=2).metrics_tensors["bpb"].item())
    assert after_bpb_n1 < base_bpb_n1 - 0.1, f"Night 1 memory regressed: {base_bpb_n1:.3f} -> {after_bpb_n1:.3f}"
    assert after_bpb_n2 < base_bpb_n2 - 0.1, f"Night 2 memory did not consolidate: {base_bpb_n2:.3f} -> {after_bpb_n2:.3f}"


def test_chat_session_awake_capture_sleep_and_cleared_bank_recall(tmp_path: Path) -> None:
    cfg, model = _micro_model(seed=303)
    ring_dir = tmp_path / "chat_sleep_ring"
    session = O1ChatSession(
        model,
        think_steps=2,
        sleep_ring_dir=ring_dir,
        surprise_capture_threshold=-10.0,  # guarantee capture on micro model
    )

    # 1. High-surprise awake chat auto-captures into SleepReplayRing
    reply = session.ask("Hello! Remember our project codename ZEPHYR-3141.", max_new_bytes=12, temperature=0.0)
    assert isinstance(reply, str)
    assert session.last_turn_captured is True
    assert session.sleep_ring is not None and len(session.sleep_ring.episodes) >= 1

    # 2. Explicit /remember teaching
    session.remember_fact(
        "The release branch is feat/dcpa-v6-brain.",
        cue_question="What is the release branch?",
    )
    assert session.sleep_ring.stats()["pinned"] == 1

    # 3. Run offline sleep consolidation with reset_stream_after=True (cleared O(1) EpisodicSlotBank!)
    pack, rep = session.consolidate_sleep(steps=30, polish_steps=8, experts_per_layer=2, hidden_dim=64, reset_stream_after=True)
    assert rep.passed_zero_drift is True
    assert rep.passed_recall_gain is True
    assert session.total_bytes == 0, "Stream state & EpisodicSlotBank must be cleared after morning wake-up!"
    assert model.list_mounted_plugins() == [DEFAULT_SLEEP_PACK_ID]
    assert session.sleep_plugin_out is not None and session.sleep_plugin_out.is_file()
    assert session.sleep_ring.stats()["unconsolidated"] == 0
    assert pack.num_parameters() > 0

    # 4. Morning chat runs cleanly with mounted sleep plugin on cleared O(1) state
    morning_reply = session.ask("What is the release branch?", max_new_bytes=12, temperature=0.0)
    assert isinstance(morning_reply, str)


def test_train_sleep_plugin_cli_smoke(tmp_path: Path) -> None:
    out_plugin = tmp_path / "cli_smoke.dcpa_expert.safetensors"
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{_REPO_ROOT}:{_TRAIN_PY}:{env.get('PYTHONPATH', '')}".rstrip(":")
    proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "train" / "train_sleep_plugin_v6.py"),
            "--smoke",
            "--device",
            "cpu",
            "--steps",
            "25",
            "--out-plugin",
            str(out_plugin),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI smoke failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    payload = json.loads(proc.stdout)
    assert payload["passed_zero_drift"] is True
    assert payload["passed_recall_gain"] is True
    assert payload["anchor_max_logit_drift"] == 0.0
    assert out_plugin.is_file()
