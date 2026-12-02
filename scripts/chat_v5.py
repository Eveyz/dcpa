#!/usr/bin/env python3
"""True O(1)-state multi-turn streaming chat CLI for DCPA v5 Unified Surprise.

Usage:
    # Interactive chat on Mac (CPU/MPS) or CUDA:
    python scripts/chat_v5.py --ckpt artifacts/sft_48m/ckpt_latest.pt
    python scripts/chat_v5.py --ckpt weights_final_fp16.safetensors --config-json config.json

    # Non-interactive multi-turn demo (incl. Live O(1) Memory Passkey & Novel-Word recall):
    python scripts/chat_v5.py --ckpt artifacts/sft_48m/ckpt_latest.pt --demo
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

from dcpa.chat_v5 import O1ChatSession, load_v5_model, run_demo
from dcpa.visualize_surprise import render_surprise_ansi
from utils.device import get_device


def main() -> None:
    ap = argparse.ArgumentParser(description="O(1)-state multi-turn streaming chat for DCPA v5")
    ap.add_argument("--ckpt", type=str, required=True, help="Path to ckpt_*.pt or weights_*_fp16.safetensors")
    ap.add_argument("--config-json", type=str, default=None, help="Optional config.json path when loading .safetensors")
    ap.add_argument("--device", type=str, default="auto", help="auto | cuda | mps | cpu")
    ap.add_argument("--max-new-bytes", type=int, default=320)
    ap.add_argument("--temperature", type=float, default=0.65)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--demo", action="store_true", help="Run non-interactive multi-turn memory & coding demo")
    ap.add_argument("--show-surprise", action="store_true", help="Print ANSI surprise heatmap on each user turn")
    args = ap.parse_args()

    dev = get_device(args.device)
    model, step = load_v5_model(args.ckpt, config_json=args.config_json, device=dev)
    session = O1ChatSession(model)
    p = model.count_parameters()
    print(
        f"[DCPA v5 Chat] ckpt={args.ckpt} (step={step}) | device={dev} | "
        f"params={p['trainable_total']:,} | mode={model.cfg.patcher_mode} | "
        f"O(1) state={session.state_kb():.1f} KB",
        flush=True,
    )

    if args.demo:
        run_demo(session, max_new_bytes=args.max_new_bytes, temperature=args.temperature, top_p=args.top_p)
        return

    show_surp = bool(args.show_surprise)
    print("Commands: /reset (clear O(1) memory) | /state | /surprise (toggle heatmap) | /quit\n")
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
        if u == "/reset":
            session.reset()
            print(f"[Reset] O(1) state cleared ({session.state_kb():.1f} KB).")
            continue
        if u == "/state":
            print(f"[State] turns={session.turns} | bytes_seen={session.total_bytes} | O(1) state={session.state_kb():.1f} KB")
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
