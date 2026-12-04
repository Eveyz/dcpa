#!/usr/bin/env python3
"""DCPA v6 Milestone 2 — Offline Sleep Consolidation & Domain Additive Dead-Zone Plugin CLI.

Shared unified trainer for:
  1. Personal Sleep Consolidation (`--mode sleep`):
     Compacts awake high-surprise episodes + pinned user facts from a bounded `SleepReplayRing`
     (and/or `--facts-file`) into a single atomically-replaced `personal_sleep.dcpa_expert.safetensors`
     with verified Gate 5 exact `0.0` drift on general anchor inputs across all Ouro loop depths.
  2. Vertical Domain Expert Packs (`--mode domain`):
     Trains a hot-mountable domain plugin from standard DCPA `.bin`/`.idx` shards onto a 100% frozen base.

Examples:
  # Fast end-to-end Gate 5 smoke check on v6_micro (CPU/GPU, ~5 seconds)
  python train/train_sleep_plugin_v6.py --smoke --out-plugin /tmp/dcpa_sleep_smoke/personal_sleep.dcpa_expert.safetensors

  # Personal sleep consolidation from awake chat ring + optional real val.bin anchors
  python train/train_sleep_plugin_v6.py --mode sleep \\
      --ckpt /content/drive/MyDrive/dcpa_v6/runs/sft_200m_en/ckpt_latest.pt \\
      --ring-dir /content/drive/MyDrive/dcpa_v6/plugins/sleep_ring \\
      --anchor-dir /content/nvme_cache/dcpa_v6_data/data \\
      --out-plugin /content/drive/MyDrive/dcpa_v6/plugins/personal_sleep.dcpa_expert.safetensors

  # Vertical domain plugin pack from .bin/.idx shards
  python train/train_sleep_plugin_v6.py --mode domain \\
      --ckpt /content/drive/MyDrive/dcpa_v6/runs/pretrain_200m_en/ckpt_latest.pt \\
      --replay-bin /path/to/domain.bin --replay-idx /path/to/domain.idx \\
      --pack-id rust_expert --out-plugin /content/drive/MyDrive/dcpa_v6/plugins/rust_expert.dcpa_expert.safetensors
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Optional

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAIN_PY = _REPO_ROOT / "dcpa-train-py"
for _p in (str(_REPO_ROOT), str(_TRAIN_PY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dcpa import DCPAModelV6, DCPAV6Config
from dcpa.chat_v6 import load_v6_model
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
from utils.device import get_device


def _parse_int_csv(raw: Optional[str]) -> Optional[list[int]]:
    if not raw or not raw.strip():
        return None
    out = [max(1, int(tok.strip())) for tok in raw.split(",") if tok.strip()]
    return out or None


def _ingest_facts_file(ring: SleepReplayRing, facts_file: str | Path) -> int:
    """Ingest UTF-8 lines (`Question => Answer` or plain declarative facts) into `SleepReplayRing`."""
    p = Path(facts_file)
    if not p.is_file():
        raise FileNotFoundError(f"Facts file not found: {p}")
    added = 0
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=>" in line:
            q, a = line.split("=>", 1)
            if q.strip() and a.strip():
                ring.add_fact(a.strip(), cue_question=q.strip(), pinned=True, source="explicit_remember", persist=False)
                added += 1
        else:
            ring.add_fact(line, pinned=True, source="explicit_remember", persist=False)
            added += 1
    ring.save()
    return added


def _run_smoke(args: argparse.Namespace) -> None:
    dev = get_device(args.device)
    torch.manual_seed(42)
    cfg = DCPAV6Config.v6_micro()
    model = DCPAModelV6(cfg).to(dev).eval()

    with tempfile.TemporaryDirectory(prefix="dcpa_v6_sleep_smoke_") as tmpdir:
        ring = SleepReplayRing(Path(tmpdir) / "sleep_ring")
        ring.add_fact(
            "My private deployment codename is PROJECT-FALCON-5183 on gateway port 9443.",
            cue_question="What is my private deployment codename and gateway port?",
            pinned=True,
        )
        ring.add_fact(
            "Always run pytest -q before pushing any patch to feat/dcpa-v6-brain.",
            cue_question="What workflow rule must I always follow before pushing patches?",
            pinned=True,
        )
        target_batches = pack_episodes_to_batches(
            ring.select_compaction_episodes(),
            cfg,
            device=dev,
            grid_lanes=2,
            grid_bytes=256,
        )
        anchor_batches = build_default_anchor_batches(cfg, device=dev, grid_lanes=2, grid_bytes=256, num_batches=2)
        pack, report = train_v6_sleep_plugin(
            model,
            pack_id=DEFAULT_SLEEP_PACK_ID,
            target_batches=target_batches,
            anchor_batches=anchor_batches,
            mode="sleep",
            steps=max(20, int(args.steps)),
            experts_per_layer=int(args.experts_per_layer),
            hidden_dim=args.hidden_dim,
            lr=float(args.lr),
            verify_loop_depths=[1, 2],
            use_bf16=False,
        )
        out_p = Path(args.out_plugin or (Path(tmpdir) / "personal_sleep.dcpa_expert.safetensors"))
        save_plugin_pack_safetensors(
            pack,
            out_p,
            cfg=cfg,
            metadata={
                "mode": "sleep_smoke",
                "target_bpb_before": f"{report.target_bpb_before:.6f}",
                "target_bpb_after": f"{report.target_bpb_after:.6f}",
                "anchor_max_logit_drift": f"{report.anchor_max_logit_drift:.3e}",
            },
        )
        reloaded, meta = load_plugin_pack_safetensors(out_p, device=dev, expected_cfg=cfg, strict_fingerprint=True)
        model.mount_expert_pack(reloaded)
        summary = {
            **report.to_dict(),
            "out_plugin": str(out_p),
            "reloaded_format": meta.get("format"),
            "mounted_plugins": model.list_mounted_plugins(),
        }
        print(json.dumps(summary, indent=2), flush=True)
        if not report.passed_zero_drift or not report.passed_recall_gain:
            raise SystemExit(2)


def main() -> None:
    ap = argparse.ArgumentParser(description="DCPA v6 Milestone 2 Offline Sleep & Domain Plugin Trainer")
    ap.add_argument("--smoke", action="store_true", help="Run fast self-contained Gate 5 smoke verification on v6_micro")
    ap.add_argument("--mode", choices=("sleep", "domain"), default="sleep")
    ap.add_argument("--ckpt", type=str, default=None, help="Frozen base checkpoint (.pt or .safetensors + config.json)")
    ap.add_argument("--config-json", type=str, default=None, help="Optional config.json path when loading .safetensors")
    ap.add_argument("--ring-dir", type=str, default=None, help="Awake SleepReplayRing directory (contains episodes.jsonl)")
    ap.add_argument("--facts-file", type=str, default=None, help="Optional UTF-8 file of facts / `Q => A` lines to add")
    ap.add_argument("--replay-bin", type=str, default=None, help="Target .bin shard (for --mode domain or exported ring)")
    ap.add_argument("--replay-idx", type=str, default=None, help="Target <QIBBBB .idx shard")
    ap.add_argument("--anchor-dir", type=str, default=None, help="Optional data dir containing val.bin + val.idx anchors")
    ap.add_argument("--anchor-batches", type=int, default=2, help="Number of general anchor batches for zero-drift lock")
    ap.add_argument("--out-plugin", type=str, default=None, help="Output .dcpa_expert.safetensors path")
    ap.add_argument("--pack-id", type=str, default=None, help="Plugin pack ID (default: personal_sleep or domain_plugin)")
    ap.add_argument("--steps", type=int, default=60, help="Main plugin optimization steps")
    ap.add_argument("--polish-steps", type=int, default=None, help="Locked-tau polish steps (default: ~25% of steps)")
    ap.add_argument("--experts-per-layer", type=int, default=2, help="Number of plugin experts per unique MoE layer")
    ap.add_argument("--hidden-dim", type=int, default=None, help="Plugin SwiGLU hidden dim (default: min(routed_hidden, D/2))")
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--safety-margin", type=float, default=0.02, help="Cosine dead-zone margin strictly above anchor max")
    ap.add_argument("--grid-lanes", type=int, default=None, help="Optional compact grid lanes P for replay packing")
    ap.add_argument("--grid-bytes", type=int, default=None, help="Optional compact grid bytes T for replay packing")
    ap.add_argument("--loop-steps", type=int, default=None, help="Ouro core loop depth R during sleep consolidation")
    ap.add_argument(
        "--verify-loop-depths",
        type=str,
        default=None,
        help="Comma-separated Ouro depths to verify exact 0.0 anchor drift (e.g. 1,2,4)",
    )
    ap.add_argument("--save-fp16", action="store_true", help="Store w_gu/w_d in FP16 (proto_keys/tau/alpha stay FP32)")
    ap.add_argument("--device", type=str, default="auto", help="auto | cuda | mps | cpu")
    ap.add_argument("--no-bf16", action="store_true", help="Force FP32 execution")
    ap.add_argument("--report-json", type=str, default=None, help="Optional JSON report output path")
    args = ap.parse_args()

    if args.smoke:
        _run_smoke(args)
        return

    if not args.ckpt:
        ap.error("--ckpt is required unless --smoke is set.")
    if not args.out_plugin:
        ap.error("--out-plugin is required unless --smoke is set.")

    dev = get_device(args.device)
    model, step = load_v6_model(args.ckpt, config_json=args.config_json, device=dev)
    cfg = model.cfg
    print(
        f"[Sleep v6] Loaded frozen base ckpt={args.ckpt} (step={step}) | device={dev} | "
        f"layers={cfg.n_unique_layers} D={cfg.d_model} fp={cfg.arch_fingerprint()}",
        flush=True,
    )

    ring: Optional[SleepReplayRing] = None
    selected_ids: list[str] = []

    if args.replay_bin and args.replay_idx:
        target_batches = load_batches_from_shards(
            args.replay_bin,
            args.replay_idx,
            cfg,
            num_batches=max(2, min(8, int(args.steps))),
            grid_lanes=args.grid_lanes,
            grid_bytes=args.grid_bytes,
            device=dev,
        )
    else:
        ring = SleepReplayRing(args.ring_dir)
        if args.facts_file:
            n_added = _ingest_facts_file(ring, args.facts_file)
            print(f"[Sleep v6] Ingested {n_added} pinned facts from {args.facts_file}", flush=True)
        selected = ring.select_compaction_episodes()
        if not selected:
            raise RuntimeError(
                "SleepReplayRing has 0 episodes. Pass --ring-dir with captured episodes, "
                "--facts-file with `Question => Answer` lines, or --replay-bin/--replay-idx."
            )
        selected_ids = [ep.episode_id for ep in selected]
        print(
            f"[Sleep v6] Selected {len(selected)} compaction episodes "
            f"(ring stats: {ring.stats()})",
            flush=True,
        )
        target_batches = pack_episodes_to_batches(
            selected,
            cfg,
            device=dev,
            grid_lanes=args.grid_lanes,
            grid_bytes=args.grid_bytes,
        )

    if args.anchor_dir:
        ad = Path(args.anchor_dir)
        val_bin, val_idx = ad / "val.bin", ad / "val.idx"
        if val_bin.is_file() and val_idx.is_file():
            anchor_batches = load_batches_from_shards(
                val_bin,
                val_idx,
                cfg,
                num_batches=max(1, int(args.anchor_batches)),
                grid_lanes=min(cfg.grid_lanes, args.grid_lanes or 4),
                grid_bytes=min(cfg.grid_bytes, args.grid_bytes or 1024),
                device=dev,
            )
            print(f"[Sleep v6] Loaded {len(anchor_batches)} real anchor batches from {ad}", flush=True)
        else:
            print(f"[Sleep v6] Warning: val.bin/val.idx not found in {ad}; using built-in anchor suite.", flush=True)
            anchor_batches = build_default_anchor_batches(
                cfg, device=dev, grid_lanes=args.grid_lanes, grid_bytes=args.grid_bytes, num_batches=args.anchor_batches
            )
    else:
        anchor_batches = build_default_anchor_batches(
            cfg, device=dev, grid_lanes=args.grid_lanes, grid_bytes=args.grid_bytes, num_batches=args.anchor_batches
        )

    pack_id = args.pack_id or (DEFAULT_SLEEP_PACK_ID if args.mode == "sleep" else "domain_plugin")
    v_depths = _parse_int_csv(args.verify_loop_depths)
    pack, report = train_v6_sleep_plugin(
        model,
        pack_id=pack_id,
        target_batches=target_batches,
        anchor_batches=anchor_batches,
        mode=args.mode,
        steps=int(args.steps),
        polish_steps=args.polish_steps,
        experts_per_layer=int(args.experts_per_layer),
        hidden_dim=args.hidden_dim,
        lr=float(args.lr),
        safety_margin=float(args.safety_margin),
        loop_steps=args.loop_steps,
        verify_loop_depths=v_depths,
        use_bf16=False if args.no_bf16 else None,
    )

    summary = {**report.to_dict(), "out_plugin": str(args.out_plugin)}
    if report.passed_zero_drift:
        save_plugin_pack_safetensors(
            pack,
            args.out_plugin,
            cfg=cfg,
            save_dtype=torch.float16 if args.save_fp16 else torch.float32,
            metadata={
                "mode": args.mode,
                "target_bpb_before": f"{report.target_bpb_before:.6f}",
                "target_bpb_after": f"{report.target_bpb_after:.6f}",
                "bpb_gain": f"{report.bpb_gain:.6f}",
                "anchor_max_logit_drift": f"{report.anchor_max_logit_drift:.3e}",
                "verified_loop_depths": ",".join(str(r) for r in report.verified_loop_depths),
            },
        )
        if ring is not None and selected_ids:
            ring.mark_consolidated(selected_ids)
        summary["saved"] = True
    else:
        summary["saved"] = False

    if args.report_json:
        rp = Path(args.report_json)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2), flush=True)
    if not report.passed_zero_drift:
        print("[Sleep v6] FAILED Gate 5 zero-drift check; existing plugin untouched!", file=sys.stderr, flush=True)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
