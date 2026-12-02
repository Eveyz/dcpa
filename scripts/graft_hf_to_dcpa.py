#!/usr/bin/env python3
"""Route-2 Surgery CLI: Graft a pretrained HF Transformer (SmolLM2-1.7B / Llama-3.2-1B / Qwen2.5) into DCPA v5.

Downloads ONLY `config.json` and `.safetensors` weights (no optimizer bloat), transplants all backbone
norms, attention projections (into 25% SWA + 75% O(1) Surprise-DeltaNet), and SwiGLU MLPs (1:1 Dense OR
Sparse-Upcycled Adaptive MoE), and writes a ready-to-adapt `ckpt_grafted.pt` + `config.json` + `graft_report.json`.

Usage:
    python scripts/graft_hf_to_dcpa.py \
        --hf-repo HuggingFaceTB/SmolLM2-1.7B \
        --mode dense \
        --out-dir artifacts/graft_smollm2_1p7b_dense

    python scripts/graft_hf_to_dcpa.py \
        --hf-repo HuggingFaceTB/SmolLM2-1.7B \
        --mode moe \
        --out-dir artifacts/graft_smollm2_1p7b_moe
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAIN_PY = _REPO_ROOT / "dcpa-train-py"
for _p in (str(_REPO_ROOT), str(_TRAIN_PY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dcpa.graft import graft_hf_llama_state_dict, infer_dcpa_config_from_hf
from dcpa.model_v5 import DCPAModelV5


def _load_hf_dir(hf_repo_or_dir: str, hf_token: str | None = None) -> Path:
    p = Path(hf_repo_or_dir)
    if p.is_dir() and (p / "config.json").is_file():
        return p
    from huggingface_hub import snapshot_download

    local_dir = snapshot_download(
        repo_id=hf_repo_or_dir,
        allow_patterns=["config.json", "*.safetensors", "model.safetensors.index.json"],
        token=hf_token or os.environ.get("HF_TOKEN") or None,
    )
    return Path(local_dir)


def _load_safetensors_dir(model_dir: Path) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    st_files = sorted(model_dir.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
    sd: dict[str, torch.Tensor] = {}
    for sf in st_files:
        sd.update(load_file(str(sf), device="cpu"))
    return sd


def main() -> None:
    ap = argparse.ArgumentParser(description="Graft HuggingFace Transformer weights into DCPA v5 Unified Surprise")
    ap.add_argument("--hf-repo", type=str, default="HuggingFaceTB/SmolLM2-1.7B", help="HF repo ID or local model dir")
    ap.add_argument("--mode", type=str, default="dense", choices=("dense", "moe"), help="Backbone FFN mode")
    ap.add_argument("--out-dir", type=str, required=True, help="Output directory for ckpt_grafted.pt + config.json")
    ap.add_argument("--swa-stride", type=int, default=4, help="Place 1 SWA layer every N layers (default 4 => 3:1)")
    ap.add_argument("--d-byte", type=int, default=0, help="Local byte encoder/decoder hidden dim (0 = auto 512/768)")
    ap.add_argument("--num-experts", type=int, default=8, help="Routed experts when --mode moe")
    ap.add_argument("--shared-hidden", type=int, default=0, help="Override shared expert hidden (0 = auto H/4)")
    ap.add_argument("--routed-hidden", type=int, default=0, help="Override routed expert hidden (0 = auto 3H/16)")
    ap.add_argument("--upcycle-noise", type=float, default=0.005, help="Symmetry-breaking noise std for MoE upcycling")
    ap.add_argument("--save-dtype", type=str, default="bf16", choices=("bf16", "fp16", "fp32"))
    ap.add_argument("--hf-token", type=str, default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    print(f"[Graft] Resolving HF weights from {args.hf_repo} ...", flush=True)
    model_dir = _load_hf_dir(args.hf_repo, hf_token=args.hf_token)
    hf_cfg: dict[str, Any] = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))

    cfg = infer_dcpa_config_from_hf(
        hf_cfg,
        mode=args.mode,
        swa_stride=args.swa_stride,
        d_byte=args.d_byte,
        num_experts=args.num_experts,
        shared_hidden=args.shared_hidden,
        routed_hidden=args.routed_hidden,
    )
    print(
        f"[Graft] Instantiating DCPAModelV5 (mode={args.mode}, D={cfg.d_model}, L={cfg.n_layers}, "
        f"SWA={list(cfg.swa_layer_indices)}, d_byte={cfg.d_byte}, rope_theta={cfg.rope_theta:g}, "
        f"use_qk_norm={cfg.use_qk_norm}) ...",
        flush=True,
    )
    model = DCPAModelV5(cfg)
    hf_sd = _load_safetensors_dir(model_dir)
    report = graft_hf_llama_state_dict(hf_sd, model, mlp_upcycle_noise_std=args.upcycle_noise, seed=args.seed)
    del hf_sd

    # Measure exact BF16 O(1) stream state size
    st_bytes = model.to(dtype=torch.bfloat16).init_stream_state(1, dtype=torch.bfloat16).state_bytes()
    report["o1_state_mb_bf16"] = round(st_bytes / (1024 * 1024), 2)
    report["hf_source"] = args.hf_repo

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.save_dtype]
    sd_out = {
        k: (v.detach().to("cpu", dtype=save_dt).contiguous() if v.is_floating_point() else v.detach().cpu().contiguous())
        for k, v in model.state_dict().items()
    }
    ckpt_path = out_dir / "ckpt_grafted.pt"
    torch.save({"step": 0, "config": cfg.to_dict(), "model": sd_out, "graft_report": report}, ckpt_path)
    cfg.save_json(out_dir / "config.json")
    (out_dir / "graft_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    try:
        from safetensors.torch import save_file

        save_file(sd_out, str(out_dir / f"weights_grafted_{args.save_dtype}.safetensors"))
    except Exception:
        pass

    print("[Graft] Done! Summary:", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    print(f"[Graft] Saved -> {ckpt_path} ({ckpt_path.stat().st_size / (1024**3):.2f} GB)", flush=True)


if __name__ == "__main__":
    main()
