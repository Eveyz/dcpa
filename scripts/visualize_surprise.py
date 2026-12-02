"""CLI entrypoint to visualize Causal Reflex Shannon Surprise, Dynamic Patch Cuts, and Top-2 MoE Triggers.

Usage:
  PYTHONPATH=.:dcpa-train-py python scripts/visualize_surprise.py --preset v6_micro
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "dcpa-train-py")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dcpa.interfaces import DCPAV6Config
from dcpa.model_v6 import DCPAModelV6
from dcpa.visualize_surprise import render_surprise_ansi, render_surprise_html
from train.train_v6 import V6_PRESETS


def main() -> None:
    ap = argparse.ArgumentParser(description="Visualize DCPA v6 Surprise patching and adaptive MoE triggers")
    ap.add_argument("--ckpt", type=str, default=None, help="Path to ckpt_latest.pt / ckpt_final.pt")
    ap.add_argument("--preset", type=str, default="v6_micro", choices=tuple(V6_PRESETS))
    ap.add_argument(
        "--text",
        type=str,
        default="def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\nThe quick brown fox jumps over the lazy dog.",
    )
    args = ap.parse_args()

    if args.ckpt is not None:
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        model = DCPAModelV6(DCPAV6Config(**dict(ck["config"]))).eval()
        model.load_state_dict(ck["model"])
    else:
        model = DCPAModelV6(V6_PRESETS[args.preset]()).eval()

    print(render_surprise_ansi(model, args.text.encode("utf-8")))


__all__ = ["render_surprise_ansi", "render_surprise_html"]

if __name__ == "__main__":
    main()
