#!/usr/bin/env python3
"""True O(1)-state multi-turn streaming chat CLI for DCPA v6 (Loop Hybrid + EpisodicSlotBank).

Usage:
    python scripts/chat_v6.py --ckpt artifacts/v6_48m/ckpt_latest.pt --think-steps 3
    python scripts/chat_v6.py --ckpt artifacts/v6_48m/ckpt_latest.pt --think-steps 3 --auto-ponder --demo
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAIN_PY = _REPO_ROOT / "dcpa-train-py"
for _p in (str(_REPO_ROOT), str(_TRAIN_PY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dcpa.chat_v6 import O1ChatSession, load_v6_model, run_demo
from dcpa.visualize_surprise import render_surprise_ansi
from utils.device import get_device


def main() -> None:
    ap = argparse.ArgumentParser(description="O(1)-state multi-turn streaming chat for DCPA v6")
    ap.add_argument("--ckpt", type=str, required=True, help="Path to ckpt_*.pt or weights_*_fp16.safetensors")
    ap.add_argument("--config-json", type=str, default=None)
    ap.add_argument("--device", type=str, default="auto", help="auto | cuda | mps | cpu")
    ap.add_argument("--think-steps", type=int, default=None, help="Base loop depth R (e.g. 1=Fast, 3=Normal, 6=Deep)")
    ap.add_argument("--auto-ponder", action="store_true", help="Enable convergence-gated read-only extra thinking loops")
    ap.add_argument("--ponder-max-steps", type=int, default=8)
    ap.add_argument("--max-new-bytes", type=int, default=320)
    ap.add_argument("--temperature", type=float, default=0.65)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--show-surprise", action="store_true")
    args = ap.parse_args()

    dev = get_device(args.device)
    model, step = load_v6_model(args.ckpt, config_json=args.config_json, device=dev)
    session = O1ChatSession(
        model,
        think_steps=args.think_steps,
        auto_ponder=args.auto_ponder,
        ponder_max_steps=args.ponder_max_steps,
    )
    p = model.count_parameters()
    print(
        f"[DCPA v6 Chat] ckpt={args.ckpt} (step={step}) | device={dev} | params={p['trainable_total']:,} | "
        f"R={session.think_steps} | auto_ponder={session.auto_ponder} | O(1) state={session.state_kb():.1f} KB",
        flush=True,
    )

    if args.demo:
        run_demo(session, max_new_bytes=args.max_new_bytes, temperature=args.temperature, top_p=args.top_p)
        return

    show_surp = bool(args.show_surprise)
    print("Commands: /think <R> | /ponder | /flush | /reset | /state | /surprise | /quit\n")
    while True:
        try:
            u = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not u:
            continue
        if u in ("/quit", "/exit"):
            break
        if u.startswith("/think "):
            try:
                new_r = max(1, int(u.split()[1]))
                session.think_steps = new_r
                print(f"[Think] Base loop depth set to R={new_r}")
            except Exception:
                print("Usage: /think <positive_int>")
            continue
        if u == "/ponder":
            session.auto_ponder = not session.auto_ponder
            print(f"[Ponder] Read-only auto-ponder={'ON' if session.auto_ponder else 'OFF'} (max={session.ponder_max_steps})")
            continue
        if u == "/flush":
            session.flush_episodic()
            print("[Episodic] Committed staging buffer to episodic slots.")
            continue
        if u == "/reset":
            session.reset()
            print(f"[Reset] O(1) state cleared ({session.state_kb():.1f} KB).")
            continue
        if u == "/state":
            print(
                f"[State] turns={session.turns} | bytes_seen={session.total_bytes} | "
                f"R={session.think_steps} | auto_ponder={session.auto_ponder} | O(1) state={session.state_kb():.1f} KB"
            )
            continue
        if u == "/surprise":
            show_surp = not show_surp
            print(f"[Surprise] ANSI heatmap={'ON' if show_surp else 'OFF'}")
            continue

        if show_surp:
            print(render_surprise_ansi(model, u.encode("utf-8", errors="ignore")))
        sys.stdout.write("DCPA> ")
        sys.stdout.flush()
        session.ask(
            u,
            max_new_bytes=args.max_new_bytes,
            temperature=args.temperature,
            top_p=args.top_p,
            stream_stdout=True,
        )


if __name__ == "__main__":
    main()
