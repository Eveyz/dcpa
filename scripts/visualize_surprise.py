"""CLI entrypoint to visualize Causal Reflex Shannon Surprise, Dynamic Patch Cuts, and Top-2 MoE Triggers.

Usage:
  PYTHONPATH=.:dcpa-train-py python scripts/visualize_surprise.py \
      --ckpt /kaggle/working/dcpa_v5_surprise/ckpt_latest.pt \
      --text "def fibonacci(n):\n    return n if n <= 1 else fibonacci(n-1) + fibonacci(n-2)\n"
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

from dcpa.interfaces import DCPAV5Config
from dcpa.model_v5 import DCPAModelV5
from dcpa.visualize_surprise import render_surprise_ansi, render_surprise_html


def main() -> None:
    ap = argparse.ArgumentParser(description="Visualize DCPA v5 Surprise patching and adaptive MoE triggers")
    ap.add_argument("--ckpt", type=str, default=None, help="Path to ckpt_latest.pt / ckpt_final.pt")
    ap.add_argument("--preset", type=str, default="v5_micro_surprise")
    ap.add_argument(
        "--text",
        type=str,
        default="def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\nThe quick brown fox jumps over the lazy dog.",
    )
    args = ap.parse_args()

    if args.ckpt is not None:
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        cfg_d = dict(ck["config"])
        if isinstance(cfg_d.get("swa_layer_indices"), list):
            cfg_d["swa_layer_indices"] = tuple(int(x) for x in cfg_d["swa_layer_indices"])
        model = DCPAModelV5(DCPAV5Config(**cfg_d)).eval()
        model.load_state_dict(ck["model"])
    else:
        presets = {
            "v5_micro": DCPAV5Config.v5_micro,
            "v5_micro_surprise": DCPAV5Config.v5_micro_surprise,
            "v5_22m_surprise": DCPAV5Config.v5_22m_surprise,
            "v5_48m_surprise": DCPAV5Config.v5_48m_surprise,
        }
        model = DCPAModelV5(presets[args.preset]()).eval()

    print(render_surprise_ansi(model, args.text.encode("utf-8")))


__all__ = ["render_surprise_ansi", "render_surprise_html"]

if __name__ == "__main__":
    main()
