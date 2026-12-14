"""DCPA-Qwen4 T0 Full-Suite Grafting Engine (`dcpa/qwen4_graft.py`).

Transplants all four commercial T0 superpowers of DCPA v6 onto any frozen HuggingFace
hybrid/MoE causal or multimodal LM (specifically targeting `Qwen/Qwen4-35B-A3B-FP8` /
`Qwen/Qwen4-35B-A3B`, Apache 2.0, `hidden_size=2048`, `40L = 10x(3xDeltaNet + 1xQSA)`):

  1. **True-Sparse Additive Dead-Zone Pluggable MoE (`Qwen4PluginPack`, `SparseDeadZonePluginLayer`)**:
     - Non-invasively hooks target decoder layers' `mlp` / MoE outputs (`y = y_base + y_plug`).
     - Evaluates cosine dead-zone gate `g = tanh(alpha * ReLU(cos(h_hat, k_hat) - tau))` and ONLY
       executes SwiGLU on active tokens (`g > 0`), yielding exact `0.0` FLOPs & `0.000000` logit
       drift on orthogonal non-target inputs across unlimited hot-mounted packs.
  2. **Strict O(1) Memory Upgrade (`Qwen4EpisodicSlotBank` + Optional QSA Sliding-Window Cap)**:
     - Zero-initialized (`gate_out = 0.0` -> bit-exact Step-0 parity with stock Qwen4-35B!)
       midpoint hippocampal slot bank written ONCE per `C_ep=64` chunk (Top-2 salient tokens
       modulated by detached causal token surprise `s_t`, cosine conflict overwrite `>= 0.82`,
       hit-LRU refresh `>= 0.65`, bounded silence sink `b_sink`) and queried read-only across
       multiple deep layers for native multi-hop depth retrieval.
     - Optional QSA attention sliding-window mask cap (`W_swa = 1024/2048`) to guarantee strict
       O(1) GPU memory at arbitrary conversation lengths.
  3. **Milestone 2 Offline Sleep & Vertical Domain Plugin Trainer (`train_qwen4_plugin`)**:
     - 100% frozen base weights, Whitened-LDA prototype calibration across all hooked layers,
       streaming multi-batch domain training (supports held-out `val` BPB & QA eval!),
       dual-precision hard dead-zone lock (`tau >= max_anchor_cos + safety_margin`), locked-tau
       polish, atomic `.dcpa_expert.safetensors` persistence, and Gate 5 `0.0` drift audit.
  4. **Built-in Glass-Box Interpretability & Surprise Heartbeat (`GlassBoxSession`)**:
     - Emits 1:1 mechanistically faithful `GlassBoxStepEvent` telemetry per token: causal token
       surprise `s_t` -> physiological Heartbeat BPM & amplitude, Host Metadata Sidecar exact
       source/page provenance for episodic hits (plus optional causal knock-out KL verification),
       per-plugin activation attribution (`0.00` privacy non-leakage proof), and `b_sink`
       hallucination abstention warnings — with an inline HTML renderer for Colab notebooks!
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import html as _html
import inspect
import json
import math
import os
import re
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from utils.device import amp_autocast, is_bf16_enabled
except Exception:  # pragma: no cover
    def is_bf16_enabled(device: torch.device, enabled: bool = True) -> bool:  # type: ignore[misc]
        return bool(enabled and device.type == "cuda" and torch.cuda.is_bf16_supported())

    def amp_autocast(device: torch.device, *, dtype: torch.dtype = torch.bfloat16, enabled: bool = True):  # type: ignore[misc]
        if enabled and device.type == "cuda":
            return torch.amp.autocast(device_type="cuda", dtype=dtype)
        return contextlib.nullcontext()


QWEN4_PLUGIN_FORMAT: str = "dcpa_qwen4_plugin_v1"
QWEN4_PLUGIN_CKPT_FORMAT: str = "dcpa_qwen4_plugin_ckpt_v1"
QWEN4_EPISODIC_FORMAT: str = "dcpa_qwen4_episodic_v1"
QWEN4_EPISODIC_CKPT_FORMAT: str = "dcpa_qwen4_episodic_ckpt_v1"
EMPTY_DOC_SENTINEL: int = -999999


def _atomic_stage_and_commit(
    target_path: str | Path,
    write_local_fn: Callable[[Path], None],
    *,
    retries: int = 3,
) -> Path:
    """Serialize to local NVMe temp file first, then copy-and-replace onto target (Google Drive FUSE safe)."""
    out_p = Path(target_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="dcpa_ckpt_stage_") as stage_dir:
        local_src = Path(stage_dir) / out_p.name
        write_local_fn(local_src)
        last_err: Optional[Exception] = None
        for attempt in range(max(1, int(retries))):
            dst_tmp = out_p.with_name(f".{out_p.name}.tmp.{os.getpid()}.{attempt}")
            try:
                shutil.copyfile(local_src, dst_tmp)
                os.replace(dst_tmp, out_p)
                return out_p
            except Exception as e:
                last_err = e
                try:
                    dst_tmp.unlink(missing_ok=True)
                except Exception:
                    pass
                time.sleep(min(2.0 * (attempt + 1), 6.0))
        raise RuntimeError(f"Failed to atomically commit {out_p} after {retries} attempts: {last_err}") from last_err


def atomic_save_torch_checkpoint(payload: dict[str, Any], out_path: str | Path, *, retries: int = 3) -> Path:
    """FUSE-safe atomic `torch.save` for intermediate Colab / Google Drive checkpoints."""
    return _atomic_stage_and_commit(out_path, lambda p: torch.save(payload, str(p)), retries=retries)


def atomic_write_text(text: str, out_path: str | Path, *, retries: int = 3) -> Path:
    """FUSE-safe atomic UTF-8 text/JSON write."""
    return _atomic_stage_and_commit(out_path, lambda p: p.write_text(text, encoding="utf-8"), retries=retries)


def _safe_l2_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).sum(dim=-1, keepdim=True) + float(eps))


# ---------------------------------------------------------------------------
# 1. Auto-Introspection for Qwen4 / Qwen3.5 / Standard HF Causal & Multimodal LMs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GraftBackboneInfo:
    """Introspected structural metadata of any HuggingFace causal/multimodal backbone."""

    model_id: str
    model_type: str
    n_total_layers: int
    hidden_size: int
    vocab_size: int
    qsa_layer_indices: tuple[int, ...]
    linear_layer_indices: tuple[int, ...]
    plugin_layer_indices: tuple[int, ...]
    episodic_write_layer: int
    episodic_read_layers: tuple[int, ...]

    def arch_fingerprint(self) -> str:
        sig = {
            "format": QWEN4_PLUGIN_FORMAT,
            "model_type": self.model_type,
            "n_total_layers": self.n_total_layers,
            "hidden_size": self.hidden_size,
            "plugin_layer_indices": list(self.plugin_layer_indices),
        }
        payload = json.dumps(sig, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["arch_fingerprint"] = self.arch_fingerprint()
        return d


def find_decoder_layers(hf_model: nn.Module) -> nn.ModuleList:
    """Robustly locate the text decoder `ModuleList` across Qwen4/Qwen3.5/Qwen3/Llama HF wrappers."""
    candidate_paths = (
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("model", "layers"),
        ("transformer", "h"),
        ("layers",),
    )
    for path in candidate_paths:
        cur: Any = hf_model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, (nn.ModuleList, list)) and len(cur) > 0:
            return cur  # type: ignore[return-value]
    raise RuntimeError(
        f"Could not locate decoder layer list on {type(hf_model).__name__}. "
        f"Top-level children: {[n for n, _ in hf_model.named_children()]}"
    )


def find_text_config(hf_model: nn.Module) -> Any:
    cfg = getattr(hf_model, "config", None)
    if cfg is None:
        return None
    if hasattr(cfg, "text_config") and getattr(cfg, "text_config") is not None:
        return getattr(cfg, "text_config")
    return cfg


def find_layer_mlp(layer: nn.Module) -> nn.Module:
    for attr in ("mlp", "moe", "feed_forward", "block_sparse_moe", "ffn"):
        if hasattr(layer, attr) and getattr(layer, attr) is not None:
            return getattr(layer, attr)
    raise RuntimeError(f"Could not locate MLP/MoE submodule on decoder layer {type(layer).__name__}")


def find_layer_post_attn_norm(layer: nn.Module) -> Optional[nn.Module]:
    for attr in ("post_attention_layernorm", "post_attn_norm", "ffn_norm", "ln_2"):
        mod = getattr(layer, attr, None)
        if isinstance(mod, nn.Module):
            return mod
    return None


def is_linear_attn_layer(layer: nn.Module) -> bool:
    if hasattr(layer, "linear_attn") and getattr(layer, "linear_attn") is not None:
        return True
    layer_type = getattr(layer, "layer_type", "")
    if isinstance(layer_type, str) and "linear" in layer_type.lower():
        return True
    return False


def infer_hidden_size(hf_model: nn.Module, layers: nn.ModuleList) -> int:
    tcfg = find_text_config(hf_model)
    if tcfg is not None:
        for attr in ("hidden_size", "d_model", "n_embd"):
            v = getattr(tcfg, attr, None)
            if isinstance(v, int) and v > 0:
                return v
    # Fallback: inspect first layer norm or linear weight
    norm = find_layer_post_attn_norm(layers[0])
    if norm is not None and hasattr(norm, "weight") and norm.weight is not None:
        return int(norm.weight.shape[0])
    for p in layers[0].parameters():
        if p.ndim >= 1:
            return int(p.shape[-1])
    raise RuntimeError("Unable to infer hidden_size from model.")


def infer_vocab_size(hf_model: nn.Module) -> int:
    tcfg = find_text_config(hf_model)
    if tcfg is not None:
        v = getattr(tcfg, "vocab_size", None)
        if isinstance(v, int) and v > 0:
            return v
    out_emb = hf_model.get_output_embeddings() if hasattr(hf_model, "get_output_embeddings") else None
    if out_emb is not None and hasattr(out_emb, "weight") and out_emb.weight is not None:
        return int(out_emb.weight.shape[0])
    return 0


def parse_layer_indices(spec: str, n_layers: int) -> tuple[int, ...]:
    """Parse layer selection specs: 'all' | 'back_half' | 'every_2' | '20..39' | '10,15,20'."""
    s = str(spec).strip().lower()
    if s == "all":
        return tuple(range(n_layers))
    if s in ("back_half", "back", "upper"):
        return tuple(range(n_layers // 2, n_layers))
    if s == "every_2":
        return tuple(range(0, n_layers, 2))
    if s == "back_every_2":
        return tuple(range(n_layers // 2, n_layers, 2))
    if ".." in s:
        a, b = s.split("..", 1)
        lo = max(0, int(a.strip()))
        hi = min(n_layers - 1, int(b.strip()))
        return tuple(range(lo, hi + 1))
    idxs = sorted({int(tok.strip()) for tok in s.split(",") if tok.strip()})
    valid = tuple(i for i in idxs if 0 <= i < n_layers)
    if not valid:
        raise ValueError(f"Layer spec {spec!r} produced no valid indices in [0, {n_layers - 1}]")
    return valid


# ---------------------------------------------------------------------------
# 1b. FP8 On-the-Fly BF16 Autograd Bridge & PLE CPU Offload (RTX PRO 6000 & A100 80G)
# ---------------------------------------------------------------------------

_FP8_DTYPES: tuple[torch.dtype, ...] = tuple(
    dt for dt in (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e5m2", None)) if dt is not None
)


def _is_fp8_dtype(dtype: torch.dtype) -> bool:
    return dtype in _FP8_DTYPES


def quantize_fp8_blockwise(
    weight: torch.Tensor,
    *,
    block_size: tuple[int, int] = (128, 128),
    fp8_dtype: Optional[torch.dtype] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D+ weight tensor `[..., M, K]` into block-wise FP8 + FP32 `weight_scale_inv`."""
    if fp8_dtype is None:
        fp8_dtype = getattr(torch, "float8_e4m3fn", None)
    if fp8_dtype is None:
        raise RuntimeError("This PyTorch build does not support `torch.float8_e4m3fn`.")
    bm, bk = int(block_size[0]), int(block_size[1])
    M, K = int(weight.shape[-2]), int(weight.shape[-1])
    lead = weight.shape[:-2]
    pad_m = (bm - (M % bm)) % bm
    pad_k = (bk - (K % bk)) % bk

    wf = weight.detach().float()
    if pad_m or pad_k:
        wf = F.pad(wf, (0, pad_k, 0, pad_m))
    sm = (M + pad_m) // bm
    sk = (K + pad_k) // bk
    blocks = wf.view(*lead, sm, bm, sk, bk)
    fp8_max = float(torch.finfo(fp8_dtype).max)
    amax = blocks.abs().amax(dim=(-3, -1)).clamp_min(1e-12)
    scale_inv = (amax / fp8_max).to(torch.float32)  # [..., sm, sk]
    q_blocks = (blocks / scale_inv.unsqueeze(-1).unsqueeze(-3)).clamp(-fp8_max, fp8_max)
    w_q = q_blocks.reshape(*lead, sm * bm, sk * bk)[..., :M, :K].to(fp8_dtype).contiguous()
    return w_q, scale_inv.contiguous()


def dequantize_fp8_blockwise(
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    block_size: Optional[Sequence[int]] = None,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize a block-scaled (or per-tensor/channel) FP8 weight tensor on the fly."""
    s = weight_scale_inv.to(device=weight.device, dtype=out_dtype)
    if s.ndim == 0 or (s.ndim == weight.ndim and all(a in (1, b) for a, b in zip(s.shape, weight.shape))):
        return weight.to(out_dtype) * s

    M, K = int(weight.shape[-2]), int(weight.shape[-1])
    sm, sk = int(s.shape[-2]), int(s.shape[-1])
    bm = int(block_size[0]) if (block_size is not None and len(block_size) >= 2) else max(1, math.ceil(M / max(sm, 1)))
    bk = int(block_size[1]) if (block_size is not None and len(block_size) >= 2) else max(1, math.ceil(K / max(sk, 1)))
    lead = weight.shape[:-2]

    if M == sm * bm and K == sk * bk:
        w_blk = weight.to(out_dtype).view(*lead, sm, bm, sk, bk)
        s_blk = s.view(*lead, sm, 1, sk, 1)
        return (w_blk * s_blk).reshape(*lead, M, K)

    s_exp = s.repeat_interleave(bm, dim=-2)[..., :M, :].repeat_interleave(bk, dim=-1)[..., :, :K]
    return weight.to(out_dtype) * s_exp


class FrozenFP8LinearFunction(torch.autograd.Function):
    """Frozen FP8-stored linear op with on-the-fly BF16 compute for BOTH forward and backward.

    Keeps weights permanently compressed in 1-byte FP8 in VRAM (~50% VRAM vs BF16), while
    materializing `W_bf16` strictly for ONE layer at a time during forward and backward so
    frozen-base plugin/episodic training backpropagates cleanly on RTX PRO 6000, H100, and A100!
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight_fp8: torch.Tensor,
        weight_scale_inv: torch.Tensor,
        bias: Optional[torch.Tensor],
        block_size: Optional[tuple[int, int]],
    ) -> torch.Tensor:
        ctx.save_for_backward(weight_fp8, weight_scale_inv)
        ctx.block_size = block_size
        ctx.in_dtype = x.dtype
        compute_dtype = x.dtype if x.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
        w = dequantize_fp8_blockwise(weight_fp8, weight_scale_inv, block_size, out_dtype=compute_dtype)
        b = bias.to(device=x.device, dtype=compute_dtype) if bias is not None else None
        out = F.linear(x.to(dtype=compute_dtype), w, b)
        return out.to(dtype=x.dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):  # type: ignore[override]
        weight_fp8, weight_scale_inv = ctx.saved_tensors
        compute_dtype = grad_out.dtype if grad_out.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
        w = dequantize_fp8_blockwise(weight_fp8, weight_scale_inv, ctx.block_size, out_dtype=compute_dtype)
        grad_x = torch.matmul(grad_out.to(dtype=compute_dtype), w).to(dtype=ctx.in_dtype)
        return grad_x, None, None, None, None


class FrozenFP8Linear(nn.Module):
    """Drop-in frozen linear layer storing 1-byte FP8 weights + blockwise FP32 scales."""

    def __init__(
        self,
        weight_fp8: torch.Tensor,
        weight_scale_inv: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        *,
        block_size: tuple[int, int] = (128, 128),
    ) -> None:
        super().__init__()
        self.out_features = int(weight_fp8.shape[0])
        self.in_features = int(weight_fp8.shape[1])
        self.block_size = (int(block_size[0]), int(block_size[1]))
        self.register_buffer("weight", weight_fp8.detach())
        self.register_buffer("weight_scale_inv", weight_scale_inv.detach())
        if bias is not None:
            self.register_buffer("bias", bias.detach())
        else:
            self.bias = None

    @classmethod
    def from_linear(cls, linear: nn.Linear, *, block_size: tuple[int, int] = (128, 128)) -> "FrozenFP8Linear":
        w_q, s_inv = quantize_fp8_blockwise(linear.weight.data, block_size=block_size)
        b = linear.bias.data.clone() if linear.bias is not None else None
        return cls(w_q, s_inv, b, block_size=block_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return FrozenFP8LinearFunction.apply(x, self.weight, self.weight_scale_inv, self.bias, self.block_size)


def patch_fp8_modules_for_frozen_training(hf_model: nn.Module, *, force_all_paths: bool = False) -> int:
    """Wrap HF `FP8Linear` modules with `FrozenFP8LinearFunction` so `loss.backward()` always works.

    On SM89+ (RTX PRO 6000 / H100), `no_grad` inference still uses the fast native FP8 kernel,
    while any grad-enabled pass routes cleanly through on-the-fly BF16 dequant without VRAM bloat.
    """
    patched = 0
    for mod in hf_model.modules():
        if isinstance(mod, FrozenFP8Linear) or getattr(mod, "_dcpa_fp8_patched", False):
            continue
        w = getattr(mod, "weight", None)
        if not isinstance(w, torch.Tensor) or w.ndim != 2 or not _is_fp8_dtype(w.dtype):
            continue
        scale = getattr(mod, "weight_scale_inv", None)
        if scale is None:
            scale = getattr(mod, "scale_inv", None)
        if scale is None:
            scale = getattr(mod, "weight_scale", None)
        if not isinstance(scale, torch.Tensor):
            continue

        orig_forward = mod.forward
        bs_attr = getattr(mod, "block_size", None)
        block_size = (int(bs_attr[0]), int(bs_attr[1])) if (isinstance(bs_attr, (tuple, list)) and len(bs_attr) >= 2) else None

        def _make_fwd(m: nn.Module, orig_fn: Callable[..., Any], bs: Optional[tuple[int, int]]):
            def _wrapped_forward(x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
                if (not force_all_paths) and (not torch.is_grad_enabled() or not x.requires_grad) and not args and not kwargs:
                    return orig_fn(x)
                sc = getattr(m, "weight_scale_inv", None)
                if sc is None:
                    sc = getattr(m, "scale_inv", getattr(m, "weight_scale", None))
                return FrozenFP8LinearFunction.apply(x, m.weight, sc, getattr(m, "bias", None), bs)

            return _wrapped_forward

        mod.forward = _make_fwd(mod, orig_forward, block_size)  # type: ignore[method-assign]
        setattr(mod, "_dcpa_fp8_patched", True)
        patched += 1
    return patched


def recompress_linear_to_frozen_fp8(
    hf_model: nn.Module,
    *,
    min_params: int = 1_000_000,
    block_size: tuple[int, int] = (128, 128),
) -> int:
    """Re-pack large frozen BF16/FP32 `nn.Linear` layers into 1-byte `FrozenFP8Linear` (for A100 80G SM80)."""
    skip_substrings = ("lm_head", "embed", "router", "visual", "vision", "ple", "ngram", "engram")
    targets: list[tuple[nn.Module, str, nn.Linear]] = []
    for full_name, mod in hf_model.named_modules():
        if not isinstance(mod, nn.Linear) or isinstance(mod, FrozenFP8Linear):
            continue
        lname = full_name.lower()
        if any(s in lname for s in skip_substrings) or lname.endswith(".gate") or lname == "gate":
            continue
        if mod.weight.numel() < int(min_params):
            continue
        if "." in full_name:
            parent_name, child_name = full_name.rsplit(".", 1)
            parent = hf_model.get_submodule(parent_name)
        else:
            parent, child_name = hf_model, full_name
        targets.append((parent, child_name, mod))

    converted = 0
    for parent, child_name, lin in targets:
        fp8_mod = FrozenFP8Linear.from_linear(lin, block_size=block_size)
        setattr(parent, child_name, fp8_mod)
        converted += 1
    return converted


def _move_tensors_to_device(obj: Any, device: torch.device) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.to(device=device)
    if isinstance(obj, tuple):
        return tuple(_move_tensors_to_device(x, device) for x in obj)
    if isinstance(obj, list):
        return [_move_tensors_to_device(x, device) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_tensors_to_device(v, device) for k, v in obj.items()}
    return obj


def _first_tensor_device(obj: Any) -> Optional[torch.device]:
    if isinstance(obj, torch.Tensor):
        return obj.device
    if isinstance(obj, (tuple, list)):
        for x in obj:
            d = _first_tensor_device(x)
            if d is not None:
                return d
    if isinstance(obj, dict):
        for v in obj.values():
            d = _first_tensor_device(v)
            if d is not None:
                return d
    return None


def pin_ple_tables_to_cpu(hf_model: nn.Module) -> dict[str, Any]:
    """Pin huge Qwen4 PLE / N-gram / Engram lookup tables to Host CPU RAM (saves 21–41 GB GPU VRAM)."""
    ple_tokens = ("ple", "engram", "ngram", "per_layer_embed")
    pinned_names: list[str] = []
    pinned_bytes = 0
    pinned_mods: set[int] = set()

    for name, mod in hf_model.named_modules():
        if not name:
            continue
        lname = name.lower()
        if not any(tok in lname for tok in ple_tokens):
            continue
        # Only pin leaf/embedding modules (or modules with direct parameters) to avoid double-wrapping parents
        direct_params = list(mod.parameters(recurse=False)) + list(mod.buffers(recurse=False))
        if not direct_params or id(mod) in pinned_mods or getattr(mod, "_dcpa_cpu_pinned", False):
            continue
        mod_bytes = sum(t.numel() * t.element_size() for t in direct_params)
        mod.to(device="cpu")
        pinned_bytes += mod_bytes
        pinned_names.append(name)
        pinned_mods.add(id(mod))

        orig_fwd = mod.forward

        def _make_cpu_bridge(fn: Callable[..., Any]):
            def _cpu_fwd(*args: Any, **kwargs: Any) -> Any:
                src_dev = _first_tensor_device(args) or _first_tensor_device(kwargs)
                cpu_dev = torch.device("cpu")
                c_args = _move_tensors_to_device(args, cpu_dev)
                c_kwargs = _move_tensors_to_device(kwargs, cpu_dev)
                out = fn(*c_args, **c_kwargs)
                if src_dev is not None and src_dev.type != "cpu":
                    out = _move_tensors_to_device(out, src_dev)
                return out

            return _cpu_fwd

        mod.forward = _make_cpu_bridge(orig_fwd)  # type: ignore[method-assign]
        setattr(mod, "_dcpa_cpu_pinned", True)

    if pinned_names and torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()
    return {
        "pinned_modules": len(pinned_names),
        "freed_gb": float(pinned_bytes) / float(1024**3),
        "names_sample": pinned_names[:6],
    }


def _move_non_pinned_to_device(hf_model: nn.Module, target_device: torch.device) -> None:
    """Move all parameters/buffers to `target_device` EXCEPT modules pinned to CPU (`_dcpa_cpu_pinned`)."""
    pinned_ids: set[int] = set()
    for mod in hf_model.modules():
        if getattr(mod, "_dcpa_cpu_pinned", False):
            for p in mod.parameters(recurse=True):
                pinned_ids.add(id(p))
            for b in mod.buffers(recurse=True):
                pinned_ids.add(id(b))

    for mod in hf_model.modules():
        if getattr(mod, "_dcpa_cpu_pinned", False):
            continue
        for p_name, p in list(mod._parameters.items()):
            if p is not None and id(p) not in pinned_ids and p.device != target_device:
                mod._parameters[p_name] = nn.Parameter(p.data.to(target_device), requires_grad=p.requires_grad)
        for b_name, b in list(mod._buffers.items()):
            if b is not None and id(b) not in pinned_ids and b.device != target_device:
                mod._buffers[b_name] = b.to(target_device)


def load_hf_qwen4_model(
    model_path_or_id: str,
    *,
    device_map: str = "auto",
    torch_dtype: torch.dtype = torch.bfloat16,
    load_in_4bit: bool = False,
    dequantize_fp8: bool = False,
    fp8_autograd_bridge: bool = True,
    offload_ple_to_cpu: str | bool = "auto",
    recompress_fp8_on_sm80: str | bool = "auto",
    attn_implementation: Optional[str] = None,
    trust_remote_code: bool = True,
) -> tuple[nn.Module, Any]:
    """Load `Qwen/Qwen4-35B-A3B-FP8` (or Qwen3.5 / standard HF causal LM) + tokenizer.

    Hardware-aware optimizations:
      - **RTX PRO 6000 (96GB SM120) / H100 (80GB SM90)**: Loads native FP8 directly onto GPU and
        wraps every `FP8Linear` with `FrozenFP8LinearFunction` so `loss.backward()` works cleanly
        without expanding FP8 weights to 114 GB BF16.
      - **A100 (80GB SM80)**: Detects SM < 8.9 on FP8 checkpoints (`recompress_fp8_on_sm80="auto"`),
        stages unpack cleanly on High-RAM CPU, re-packs large frozen linears into 1-byte
        `FrozenFP8Linear`, pins PLE/N-gram tables to CPU RAM, and moves all 40 layers to `cuda:0`
        (~48 GB VRAM total using native A100 BF16 Tensor Cores!).
    """
    import transformers

    has_cuda = torch.cuda.is_available()
    cc = torch.cuda.get_device_capability(0) if has_cuda else (0, 0)
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / float(1024**3)) if has_cuda else 0.0
    is_sm89_plus = bool(has_cuda and (cc[0] > 8 or (cc[0] == 8 and cc[1] >= 9)))

    # Inspect config cleanly to detect pre-quantized FineGrainedFP8 checkpoints
    is_fp8_repo = False
    try:
        cfg_probe = transformers.AutoConfig.from_pretrained(model_path_or_id, trust_remote_code=trust_remote_code)
        qcfg = getattr(cfg_probe, "quantization_config", None)
        q_meth = qcfg.get("quant_method", "") if isinstance(qcfg, dict) else getattr(qcfg, "quant_method", "")
        is_fp8_repo = "fp8" in str(q_meth).lower()
    except Exception:
        is_fp8_repo = "fp8" in str(model_path_or_id).lower()

    use_a100_recompress = bool(
        has_cuda
        and (not is_sm89_plus)
        and is_fp8_repo
        and (not load_in_4bit)
        and (not dequantize_fp8)
        and (recompress_fp8_on_sm80 is True or recompress_fp8_on_sm80 == "auto")
    )
    want_ple_cpu = bool(
        offload_ple_to_cpu is True
        or (offload_ple_to_cpu == "auto" and has_cuda and vram_gb < 88.0)
        or use_a100_recompress
    )

    kwargs: dict[str, Any] = {
        "device_map": "cpu" if use_a100_recompress else device_map,
        "low_cpu_mem_usage": True,
        "trust_remote_code": trust_remote_code,
    }
    if attn_implementation:
        kwargs["attn_implementation"] = str(attn_implementation)
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch_dtype,
            bnb_4bit_use_double_quant=True,
        )
    elif (dequantize_fp8 or use_a100_recompress) and hasattr(transformers, "FineGrainedFP8Config"):
        kwargs["quantization_config"] = transformers.FineGrainedFP8Config(dequantize=True)
        kwargs["dtype"] = torch_dtype
    else:
        kwargs["dtype"] = torch_dtype

    if use_a100_recompress:
        print(
            f"[Loader: A100 SM{cc[0]}{cc[1]} ({vram_gb:.0f}GB)] FP8 checkpoint detected on SM<8.9 GPU -> "
            f"staging via High-RAM CPU -> FrozenFP8Linear (1B/param) + PLE CPU pin -> cuda:0!",
            flush=True,
        )
    elif has_cuda:
        print(
            f"[Loader: SM{cc[0]}{cc[1]} ({vram_gb:.0f}GB)] native_fp8={is_sm89_plus and is_fp8_repo} "
            f"| fp8_autograd_bridge={fp8_autograd_bridge} | offload_ple_to_cpu={want_ple_cpu}",
            flush=True,
        )

    loaders = [
        getattr(transformers, name, None)
        for name in ("AutoModelForMultimodalLM", "AutoModelForImageTextToText", "AutoModelForCausalLM")
    ]
    loaders = [cls for cls in loaders if cls is not None]

    last_err: Optional[Exception] = None
    model = None
    for loader in loaders:
        try:
            try:
                model = loader.from_pretrained(model_path_or_id, **kwargs)
            except TypeError:
                if "dtype" in kwargs:
                    k2 = dict(kwargs)
                    k2["torch_dtype"] = k2.pop("dtype")
                    model = loader.from_pretrained(model_path_or_id, **k2)
                else:
                    raise
            break
        except Exception as e:
            last_err = e
            continue

    if model is None:
        raise RuntimeError(f"Failed to load {model_path_or_id!r} with {loaders}: {last_err}")

    if use_a100_recompress:
        n_recomp = recompress_linear_to_frozen_fp8(model)
        ple_info = pin_ple_tables_to_cpu(model)
        _move_non_pinned_to_device(model, torch.device("cuda:0"))
        gc.collect()
        torch.cuda.empty_cache()
        alloc_gb = torch.cuda.memory_allocated(0) / float(1024**3)
        print(
            f"[Loader: A100 SM80 Ready] recompressed_fp8_linears={n_recomp} "
            f"| ple_cpu_pinned={ple_info['pinned_modules']} ({ple_info['freed_gb']:.1f}GB) "
            f"| gpu_allocated={alloc_gb:.1f}GB",
            flush=True,
        )
    else:
        if want_ple_cpu:
            ple_info = pin_ple_tables_to_cpu(model)
            if ple_info["pinned_modules"] > 0:
                print(
                    f"[Loader] Pinned {ple_info['pinned_modules']} PLE/N-gram tables to CPU RAM "
                    f"(freed {ple_info['freed_gb']:.1f} GB GPU VRAM)",
                    flush=True,
                )
        if fp8_autograd_bridge:
            n_patched = patch_fp8_modules_for_frozen_training(model, force_all_paths=not is_sm89_plus)
            if n_patched > 0:
                print(
                    f"[Loader] Installed FrozenFP8LinearFunction autograd bridge on {n_patched} FP8Linear modules "
                    f"(exact BF16 backward with 1B/param FP8 VRAM storage!)",
                    flush=True,
                )

    tok = None
    try:
        tok = transformers.AutoTokenizer.from_pretrained(model_path_or_id, trust_remote_code=trust_remote_code)
    except Exception:
        proc = transformers.AutoProcessor.from_pretrained(model_path_or_id, trust_remote_code=trust_remote_code)
        tok = getattr(proc, "tokenizer", proc)

    if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token_id", None) is not None:
        tok.pad_token_id = tok.eos_token_id
    return model, tok


# ---------------------------------------------------------------------------
# 2. T0 Pillar 1: True-Sparse Additive Dead-Zone Pluggable MoE
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Qwen4PluginPack:
    """Hot-mountable zero-drift Additive Dead-Zone expert pack for grafted Qwen4 layers."""

    pack_id: str
    layer_indices: tuple[int, ...]  # absolute HF layer indices this pack hooks onto
    proto_keys: torch.Tensor        # [L_p, E_p, D] unit-norm FP32
    tau: torch.Tensor               # [L_p, E_p] FP32 hard dead-zone floor
    alpha: torch.Tensor             # [L_p, E_p] FP32 positive slope
    w_gu: torch.Tensor              # [L_p, E_p, 2*H_p, D]
    w_d: torch.Tensor               # [L_p, E_p, D, H_p]

    def validate(self, expected_layers: Sequence[int], d_model: int, tau_min: float = 0.30) -> None:
        if not str(self.pack_id).strip():
            raise ValueError("pack_id must be non-empty")
        l_p = len(self.layer_indices)
        if l_p == 0 or tuple(self.layer_indices) != tuple(expected_layers):
            raise ValueError(
                f"Plugin layer_indices={self.layer_indices} does not match expected={tuple(expected_layers)}"
            )
        if self.proto_keys.ndim != 3 or self.proto_keys.shape[0] != l_p or self.proto_keys.shape[2] != d_model:
            raise ValueError(f"Invalid proto_keys shape {tuple(self.proto_keys.shape)}")
        e_p = int(self.proto_keys.shape[1])
        if tuple(self.tau.shape) != (l_p, e_p) or tuple(self.alpha.shape) != (l_p, e_p):
            raise ValueError("Invalid tau/alpha shapes")
        if self.w_d.ndim != 4 or tuple(self.w_d.shape[:3]) != (l_p, e_p, d_model):
            raise ValueError(f"Invalid w_d shape {tuple(self.w_d.shape)}")
        h_p = int(self.w_d.shape[3])
        if tuple(self.w_gu.shape) != (l_p, e_p, 2 * h_p, d_model):
            raise ValueError(f"Invalid w_gu shape {tuple(self.w_gu.shape)}")
        for nm, t in (("proto_keys", self.proto_keys), ("tau", self.tau), ("alpha", self.alpha), ("w_gu", self.w_gu), ("w_d", self.w_d)):
            if not bool(torch.isfinite(t).all()):
                raise ValueError(f"Non-finite values in plugin tensor {nm!r}")
        if bool((self.tau < tau_min - 1e-6).any()):
            raise ValueError(f"Plugin tau below tau_min={tau_min}")

    def num_parameters(self) -> int:
        return int(
            self.proto_keys.numel() + self.tau.numel() + self.alpha.numel() + self.w_gu.numel() + self.w_d.numel()
        )


class TrainableQwen4Plugin(nn.Module):
    """Differentiable plugin wrapper with zero-init `w_d` (guaranteed 0.0 residual at step 0)."""

    def __init__(
        self,
        pack_id: str,
        layer_indices: Sequence[int],
        d_model: int,
        experts_per_layer: int,
        hidden_dim: int,
        *,
        tau_min: float = 0.35,
        init_proto_keys: Optional[torch.Tensor] = None,
        init_tau: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.pack_id = str(pack_id)
        self.layer_indices = tuple(int(i) for i in layer_indices)
        self.n_layers = len(self.layer_indices)
        self.d_model = int(d_model)
        self.experts_per_layer = int(experts_per_layer)
        self.hidden_dim = int(hidden_dim)
        self.tau_min = float(tau_min)

        if init_proto_keys is not None:
            k0 = F.normalize(init_proto_keys.detach().float(), dim=-1, eps=1e-6)
        else:
            k0 = F.normalize(torch.randn((self.n_layers, self.experts_per_layer, self.d_model)), dim=-1, eps=1e-6)
        self.proto_keys_raw = nn.Parameter(k0.clone())

        tau0 = (
            torch.clamp(init_tau.detach().float(), min=self.tau_min, max=0.995)
            if init_tau is not None
            else torch.full((self.n_layers, self.experts_per_layer), self.tau_min, dtype=torch.float32)
        )
        self.register_buffer("tau_floor", tau0)
        self.alpha_raw = nn.Parameter(torch.full((self.n_layers, self.experts_per_layer), 2.0, dtype=torch.float32))

        self.w_gu = nn.Parameter(torch.empty((self.n_layers, self.experts_per_layer, 2 * self.hidden_dim, self.d_model)))
        self.w_d = nn.Parameter(torch.zeros((self.n_layers, self.experts_per_layer, self.d_model, self.hidden_dim)))
        for l_i in range(self.n_layers):
            for e_i in range(self.experts_per_layer):
                nn.init.kaiming_uniform_(self.w_gu.data[l_i, e_i, : self.hidden_dim], a=math.sqrt(5))
                nn.init.kaiming_uniform_(self.w_gu.data[l_i, e_i, self.hidden_dim :], a=math.sqrt(5))

    def to_pack(self) -> Qwen4PluginPack:
        return Qwen4PluginPack(
            pack_id=self.pack_id,
            layer_indices=self.layer_indices,
            proto_keys=F.normalize(self.proto_keys_raw, dim=-1, eps=1e-6),
            tau=self.tau_floor,
            alpha=F.softplus(self.alpha_raw) + 0.1,
            w_gu=self.w_gu,
            w_d=self.w_d,
        )


def compute_true_sparse_plugin_residual(
    x_normed: torch.Tensor,  # [B, T, D] or [N, D]
    layer_packs: dict[str, dict[str, torch.Tensor]],
    *,
    plugin_top_k: int = 2,
    eps: float = 1e-6,
    valid_mask: Optional[torch.Tensor] = None,
    eligible_pack_ids: Optional[set[str]] = None,
    per_sample_eligible_mask: Optional[torch.Tensor] = None,
    probe_only: bool = False,
    probe_out_sr: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
    competition_ratio: float = 0.10,
    competition_min_act_rate: float = 0.04,
    record_attribution: Optional[dict[str, float]] = None,
    record_span_mean: Optional[dict[str, float]] = None,
    record_evidence: Optional[dict[str, tuple[float, float, int]]] = None,
) -> torch.Tensor:
    """True-sparse Additive Dead-Zone plugin forward (0 FLOPs & exact 0.0 drift when dead-zone closed).

    Supports Global All-Layer Sequence-Anchored Competitive Multi-Pack Routing (zero retraining!):
    when >=2 packs are mounted simultaneously at inference time, global across-all-layers excess
    cosine margin `S_p` and active token fraction `R_p` prune weak off-domain hijackers across ALL
    layers (preventing early-layer residual hijacking of deeper-layer domain packs!), and unbiased
    excess cosine margin `d = ReLU(cos - tau)` ranks Top-K.
    """
    orig_shape = x_normed.shape
    D = orig_shape[-1]
    x_flat = x_normed.reshape(-1, D)
    N = x_flat.shape[0]
    dev = x_flat.device
    out_dtype = x_flat.dtype

    if not layer_packs or N == 0:
        return torch.zeros(orig_shape, device=dev, dtype=out_dtype)

    pack_ids = list(layer_packs.keys())
    packs = [layer_packs[pid] for pid in pack_ids]
    pack_sizes = [int(p["proto_keys"].shape[0]) for p in packs]

    h_hat = _safe_l2_normalize(x_flat, eps=eps)
    all_keys = torch.cat([p["proto_keys"].to(device=dev, dtype=torch.float32) for p in packs], dim=0)
    all_tau = torch.cat([p["tau"].to(device=dev, dtype=torch.float32) for p in packs], dim=0)
    all_alpha = torch.cat([p["alpha"].to(device=dev, dtype=torch.float32) for p in packs], dim=0)

    cos_sim = F.linear(h_hat, all_keys)  # [N, E_total]
    d = F.relu(cos_sim - all_tau.unsqueeze(0))

    # Build normalized valid token mask `vm_2d` ([B, T]) for sequence competition & pad-free mean telemetry
    has_3d = x_normed.ndim == 3
    vm_2d: Optional[torch.Tensor] = None
    if has_3d:
        B_sz, T_sz, _ = orig_shape
        if valid_mask is not None and valid_mask.ndim == 2 and tuple(valid_mask.shape) == (B_sz, T_sz):
            vm_2d = valid_mask.to(device=dev, dtype=torch.float32)
        else:
            vm_2d = torch.ones((B_sz, T_sz), device=dev, dtype=torch.float32)

    # Global unperturbed probe mode: collect per-sample `[B, P]` excess margin & active rate with ZERO residual mutation!
    if probe_only:
        if has_3d and vm_2d is not None and probe_out_sr is not None:
            B_sz, T_sz, _ = orig_shape
            d_3d = d.view(B_sz, T_sz, -1)
            denom = vm_2d.sum(dim=1).clamp_min(1.0)
            s_list: list[torch.Tensor] = []
            r_list: list[torch.Tensor] = []
            off_e = 0
            for e_p in pack_sizes:
                d_p = d_3d[:, :, off_e : off_e + e_p].max(dim=-1).values * vm_2d
                s_list.append(d_p.sum(dim=1) / denom)
                r_list.append((d_p > 0.0).float().sum(dim=1) / denom)
                off_e += e_p
            probe_out_sr.append((torch.stack(s_list, dim=-1).detach().cpu(), torch.stack(r_list, dim=-1).detach().cpu()))
        return torch.zeros(orig_shape, device=dev, dtype=out_dtype)

    g_all = torch.tanh(all_alpha.unsqueeze(0) * d)  # [N, E_total]

    # Sequence-Anchored Competitive Multi-Pack Routing (inference-only when >=2 packs mounted or Platonic Router active!)
    if not torch.is_grad_enabled() and (len(packs) >= 2 or per_sample_eligible_mask is not None or eligible_pack_ids is not None):
        if per_sample_eligible_mask is not None and has_3d:
            B_sz, T_sz, _ = orig_shape
            elig_bp = per_sample_eligible_mask.to(device=dev, dtype=torch.bool)
            elig_cols: list[torch.Tensor] = []
            for p_i, e_p in enumerate(pack_sizes):
                elig_cols.append(elig_bp[:, p_i : p_i + 1].expand(B_sz, e_p))
            elig_be = torch.cat(elig_cols, dim=-1).to(dtype=d.dtype)
            elig_ne = elig_be.unsqueeze(1).expand(B_sz, T_sz, -1).reshape(N, -1)
            d = d * elig_ne
            g_all = g_all * elig_ne
        elif len(packs) >= 2 and has_3d and orig_shape[1] >= 4 and float(competition_ratio) > 0.0:
            B_sz, T_sz, _ = orig_shape
            assert vm_2d is not None
            d_3d = d.view(B_sz, T_sz, -1)
            denom = vm_2d.sum(dim=1).clamp_min(1.0)  # [B]
            s_list = []
            r_list = []
            off_e = 0
            for pid, e_p in zip(pack_ids, pack_sizes):
                d_p = d_3d[:, :, off_e : off_e + e_p].max(dim=-1).values * vm_2d  # [B, T]
                s_p = d_p.sum(dim=1) / denom  # [B] mean excess cosine margin
                r_p = (d_p > 0.0).float().sum(dim=1) / denom  # [B] active token fraction
                s_list.append(s_p)
                r_list.append(r_p)
                if record_evidence is not None and B_sz == 1:
                    ps, pr, pn = record_evidence.get(pid, (0.0, 0.0, 0))
                    record_evidence[pid] = (ps + float(s_p[0].item()), pr + float(r_p[0].item()), pn + 1)
                off_e += e_p
            s_mat = torch.stack(s_list, dim=-1)  # [B, P]
            r_mat = torch.stack(r_list, dim=-1)  # [B, P]
            s_max = s_mat.max(dim=-1, keepdim=True).values  # [B, 1]
            elig_bp = (
                (s_max <= 0.0)
                | (s_mat >= float(competition_ratio) * s_max)
                | (r_mat >= float(competition_min_act_rate))
            )  # [B, P]
            elig_cols = []
            for p_i, e_p in enumerate(pack_sizes):
                elig_cols.append(elig_bp[:, p_i : p_i + 1].expand(B_sz, e_p))
            elig_be = torch.cat(elig_cols, dim=-1).to(dtype=d.dtype)  # [B, E_total]
            elig_ne = elig_be.unsqueeze(1).expand(B_sz, T_sz, -1).reshape(N, -1)
            d = d * elig_ne
            g_all = g_all * elig_ne
        elif eligible_pack_ids is not None:
            # Cached streaming decode (`T < 4`): enforce prompt-winning pack eligibility so hijackers stay silent!
            col_mask = torch.ones((1, all_keys.shape[0]), device=dev, dtype=d.dtype)
            off_e = 0
            for pid, e_p in zip(pack_ids, pack_sizes):
                if pid not in eligible_pack_ids:
                    col_mask[:, off_e : off_e + e_p] = 0.0
                off_e += e_p
            d = d * col_mask
            g_all = g_all * col_mask

    # Unbiased Top-K ranked by excess cosine margin `d` (immune to cross-pack `alpha` scale differences!)
    k_plug = min(int(plugin_top_k), all_keys.shape[0])
    _, top_p = torch.topk(d, k=k_plug, dim=-1)
    top_g = g_all.gather(1, top_p)
    g_sel = torch.zeros_like(g_all).scatter(1, top_p, top_g)

    # Record per-pack streaming last-token max activation (Glass-Box UI) AND valid-token mean activation (Matrix Table 2)
    if record_attribution is not None:
        off = 0
        for pid, e_p in zip(pack_ids, pack_sizes):
            act_val = float(g_sel[-1, off : off + e_p].max().detach().item())
            prev = record_attribution.get(pid, 0.0)
            if act_val > prev:
                record_attribution[pid] = act_val
            else:
                record_attribution.setdefault(pid, 0.0)
            off += e_p

    if record_span_mean is not None:
        off = 0
        if has_3d and vm_2d is not None:
            vm_flat = vm_2d.reshape(-1)
            vm_denom = float(vm_flat.sum().clamp_min(1.0).item())
            for pid, e_p in zip(pack_ids, pack_sizes):
                tok_g = g_sel[:, off : off + e_p].max(dim=-1).values.detach() * vm_flat
                record_span_mean[pid] = record_span_mean.get(pid, 0.0) + float(tok_g.sum().item()) / vm_denom
                off += e_p
        else:
            for pid, e_p in zip(pack_ids, pack_sizes):
                tok_g = g_sel[:, off : off + e_p].max(dim=-1).values.detach()
                record_span_mean[pid] = record_span_mean.get(pid, 0.0) + float(tok_g.mean().item())
                off += e_p

    # Fast zero-FLOP exit when ALL tokens fall inside dead-zone (exact 0.0 drift!)
    if not bool((top_g > 0.0).any()):
        # Preserve graph connectivity only during training if gradients are needed on proto_keys/alpha
        if torch.is_grad_enabled() and g_sel.requires_grad:
            return (g_sel.sum() * 0.0).to(out_dtype).expand(orig_shape)
        return torch.zeros(orig_shape, device=dev, dtype=out_dtype)

    # True sparse expert dispatch: execute SwiGLU ONLY for active tokens per expert!
    y_plug = torch.zeros((N, D), device=dev, dtype=torch.float32)
    off = 0
    for p in packs:
        e_p = int(p["proto_keys"].shape[0])
        g_pack = g_sel[:, off : off + e_p]
        off += e_p
        if not bool((g_pack > 0.0).any()):
            continue
        w_gu_p = p["w_gu"].to(device=dev, dtype=out_dtype)
        w_d_p = p["w_d"].to(device=dev, dtype=out_dtype)
        for e_i in range(e_p):
            g_col = g_pack[:, e_i]
            act_idx = torch.nonzero(g_col > 0.0, as_tuple=False).squeeze(-1)
            if act_idx.numel() == 0:
                continue
            x_act = x_flat.index_select(0, act_idx)
            gu_act = F.linear(x_act, w_gu_p[e_i])
            g_act, u_act = gu_act.chunk(2, dim=-1)
            y_act = F.linear(F.silu(g_act) * u_act, w_d_p[e_i]).float()
            y_plug.index_add_(0, act_idx, y_act * g_col.index_select(0, act_idx).unsqueeze(-1))

    return y_plug.to(out_dtype).view(orig_shape)


def save_qwen4_plugin_safetensors(
    pack: Qwen4PluginPack,
    out_path: str | Path,
    *,
    backbone_info: Optional[GraftBackboneInfo] = None,
    metadata: Optional[dict[str, str]] = None,
    save_dtype: torch.dtype = torch.bfloat16,
) -> Path:
    """Atomically write `.dcpa_expert.safetensors` (routing geometry stays strictly FP32!)."""
    from safetensors.torch import save_file

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tensors = {
        "proto_keys": pack.proto_keys.detach().to(device="cpu", dtype=torch.float32).contiguous(),
        "tau": pack.tau.detach().to(device="cpu", dtype=torch.float32).contiguous(),
        "alpha": pack.alpha.detach().to(device="cpu", dtype=torch.float32).contiguous(),
        "w_gu": pack.w_gu.detach().to(device="cpu", dtype=save_dtype).contiguous(),
        "w_d": pack.w_d.detach().to(device="cpu", dtype=save_dtype).contiguous(),
    }
    meta: dict[str, str] = {
        "format": QWEN4_PLUGIN_FORMAT,
        "pack_id": str(pack.pack_id),
        "layer_indices": ",".join(str(i) for i in pack.layer_indices),
        "experts_per_layer": str(pack.proto_keys.shape[1]),
        "d_model": str(pack.proto_keys.shape[2]),
        "hidden_dim": str(pack.w_d.shape[3]),
        "tau_min": f"{float(pack.tau.min().item()):.6f}",
        "saved_at_unix": f"{time.time():.3f}",
    }
    if backbone_info is not None:
        meta["base_model_id"] = backbone_info.model_id
        meta["base_arch_fingerprint"] = backbone_info.arch_fingerprint()
    if metadata:
        meta.update({str(k): str(v) for k, v in metadata.items()})

    return _atomic_stage_and_commit(out_p, lambda p: save_file(tensors, str(p), metadata=meta))


def load_qwen4_plugin_safetensors(
    path: str | Path,
    *,
    device: Optional[torch.device | str] = None,
    expected_info: Optional[GraftBackboneInfo] = None,
    strict_fingerprint: bool = False,
) -> tuple[Qwen4PluginPack, dict[str, str]]:
    from safetensors import safe_open

    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Qwen4 plugin not found: {p}")
    dev_s = "cpu" if device is None else str(device)
    with safe_open(str(p), framework="pt", device=dev_s) as f:
        meta = dict(f.metadata() or {})
        pack_id = str(meta.get("pack_id") or p.stem.replace(".dcpa_expert", ""))
        layer_indices = tuple(int(x) for x in meta["layer_indices"].split(",") if x.strip())
        pack = Qwen4PluginPack(
            pack_id=pack_id,
            layer_indices=layer_indices,
            proto_keys=f.get_tensor("proto_keys"),
            tau=f.get_tensor("tau"),
            alpha=f.get_tensor("alpha"),
            w_gu=f.get_tensor("w_gu"),
            w_d=f.get_tensor("w_d"),
        )
    if expected_info is not None:
        pack.validate(expected_info.plugin_layer_indices, expected_info.hidden_size)
        saved_fp = meta.get("base_arch_fingerprint")
        if strict_fingerprint and saved_fp and saved_fp != expected_info.arch_fingerprint():
            raise ValueError(
                f"Plugin {p.name!r} fingerprint={saved_fp!r} != base fingerprint={expected_info.arch_fingerprint()!r}"
            )
    return pack, meta


# ---------------------------------------------------------------------------
# 3. T0 Pillar 2: Zero-Init Midpoint EpisodicSlotBank + Host Metadata Sidecar
# ---------------------------------------------------------------------------


@dataclass
class SlotProvenance:
    """Zero-GPU-VRAM host metadata attached to one committed episodic slot."""

    slot_id: int
    source: str
    snippet: str
    token_offset: int
    salience: float
    overwritten_prev: Optional[str] = None
    updated_at: float = 0.0


class EpisodicMetadataSidecar:
    """Host-side provenance table mapping each episodic slot -> exact human-readable source/page."""

    def __init__(self, n_slots: int) -> None:
        self.n_slots = int(n_slots)
        self.entries: dict[int, SlotProvenance] = {}

    def clear(self) -> None:
        self.entries.clear()

    def record_write(
        self,
        slot_id: int,
        *,
        source: str,
        snippet: str,
        token_offset: int,
        salience: float,
        is_overwrite: bool,
    ) -> None:
        prev_snip = None
        if is_overwrite and slot_id in self.entries:
            prev_snip = self.entries[slot_id].snippet
        self.entries[int(slot_id)] = SlotProvenance(
            slot_id=int(slot_id),
            source=str(source),
            snippet=str(snippet).strip()[:180],
            token_offset=int(token_offset),
            salience=float(salience),
            overwritten_prev=prev_snip,
            updated_at=time.time(),
        )

    def lookup(self, slot_id: int) -> Optional[SlotProvenance]:
        return self.entries.get(int(slot_id))


@dataclass
class Qwen4EpisodicState:
    """Strictly O(1) streaming state for `Qwen4EpisodicSlotBank`."""

    slot_keys: torch.Tensor   # [B, N_slots, d_k] fp32
    slot_vals: torch.Tensor   # [B, N_slots, d_v] fp32
    slot_imp: torch.Tensor    # [B, N_slots] fp32
    slot_valid: torch.Tensor  # [B, N_slots] bool
    buf_keys: torch.Tensor    # [B, C_ep, d_k] fp32
    buf_vals: torch.Tensor    # [B, C_ep, d_v] fp32
    buf_q_hit: torch.Tensor   # [B, C_ep, d_k] fp32
    buf_sal: torch.Tensor     # [B, C_ep] fp32
    buf_valid: torch.Tensor   # [B, C_ep] bool
    buf_pos: int = 0
    buf_texts: list[str] = field(default_factory=list)
    buf_sources: list[str] = field(default_factory=list)
    buf_offsets: list[int] = field(default_factory=list)


class Qwen4EpisodicSlotBank(nn.Module):
    """Zero-Init O(1) Midpoint EpisodicSlotBank grafted onto Qwen4-35B (D=2048).

    Initialized with `gate_out = 0.0` so Step-0 forward output is bit-identical to the unmodified
    pretrained base model! Supports:
      - Chunk-aligned Top-m writes (`C_ep=64, m=2`) modulated by detached token surprise `s_t`
      - Cosine conflict overwrite (`sim >= 0.82`) for one-shot rule/fact corrections
      - Access-based hit-LRU refresh (`hit_sim >= 0.65`)
      - Multi-hop read-only queries across deep Qwen4 layers with bounded silence sink `b_sink`
      - Host `EpisodicMetadataSidecar` tracking exact document/page provenance for Glass-Box UI
    """

    def __init__(
        self,
        d_model: int,
        *,
        n_slots: int = 1024,
        d_k: int = 128,
        d_v: int = 512,
        chunk_size: int = 64,
        writes_per_chunk: int = 2,
        overwrite_sim: float = 0.82,
        hit_sim: float = 0.65,
        slot_decay: float = 0.995,
        write_threshold: float = 0.0,
        sink_max: float = 5.5,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.D = int(d_model)
        self.n_slots = int(n_slots)
        self.d_k = int(d_k)
        self.d_v = int(d_v)
        self.chunk_size = int(chunk_size)
        self.writes_per_chunk = int(writes_per_chunk)
        self.overwrite_sim = float(overwrite_sim)
        self.hit_sim = float(hit_sim)
        self.slot_decay = float(slot_decay)
        self.write_threshold = float(write_threshold)
        self.sink_max = float(sink_max)
        self.eps = float(eps)

        self.norm_write = nn.RMSNorm(self.D, eps=self.eps)
        self.w_k = nn.Linear(self.D, self.d_k, bias=False)
        self.w_v = nn.Linear(self.D, self.d_v, bias=False)
        self.w_sal = nn.Linear(self.D, 1, bias=True)
        self.alpha_surp = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

        self.norm_query = nn.RMSNorm(self.D, eps=self.eps)
        self.w_q = nn.Linear(self.D, self.d_k, bias=False)
        self.norm_out = nn.RMSNorm(self.d_v, eps=self.eps)
        self.w_o = nn.Linear(self.d_v, self.D, bias=False)

        self.log_temp = nn.Parameter(torch.tensor(math.log(10.0), dtype=torch.float32))
        self.b_sink = nn.Parameter(torch.tensor(3.0, dtype=torch.float32))
        # Exact 0.0 init -> Step-0 grafted Qwen4 is mathematically identical to untouched base!
        self.gate_out = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        nn.init.normal_(self.w_sal.weight, std=0.02)
        nn.init.zeros_(self.w_sal.bias)
        nn.init.normal_(self.w_o.weight, std=0.02)

    def init_state(self, batch_size: int = 1, device: Optional[torch.device] = None) -> Qwen4EpisodicState:
        dev = self.w_k.weight.device if device is None else device
        B = int(batch_size)
        return Qwen4EpisodicState(
            slot_keys=torch.zeros((B, self.n_slots, self.d_k), device=dev, dtype=torch.float32),
            slot_vals=torch.zeros((B, self.n_slots, self.d_v), device=dev, dtype=torch.float32),
            slot_imp=torch.zeros((B, self.n_slots), device=dev, dtype=torch.float32),
            slot_valid=torch.zeros((B, self.n_slots), device=dev, dtype=torch.bool),
            buf_keys=torch.zeros((B, self.chunk_size, self.d_k), device=dev, dtype=torch.float32),
            buf_vals=torch.zeros((B, self.chunk_size, self.d_v), device=dev, dtype=torch.float32),
            buf_q_hit=torch.zeros((B, self.chunk_size, self.d_k), device=dev, dtype=torch.float32),
            buf_sal=torch.zeros((B, self.chunk_size), device=dev, dtype=torch.float32),
            buf_valid=torch.zeros((B, self.chunk_size), device=dev, dtype=torch.bool),
            buf_pos=0,
        )

    def _chunk_write_step(
        self,
        cand_keys_c: torch.Tensor,  # [B, C, d_k]
        cand_vals_c: torch.Tensor,  # [B, C, d_v]
        sal_c: torch.Tensor,        # [B, C]
        valid_c: torch.Tensor,      # [B, C] bool
        slot_keys: torch.Tensor,    # [B, N_s, d_k]
        slot_vals: torch.Tensor,    # [B, N_s, d_v]
        slot_imp: torch.Tensor,     # [B, N_s]
        slot_valid: torch.Tensor,   # [B, N_s] bool
        q_hit_c: Optional[torch.Tensor] = None,
        sidecar: Optional[EpisodicMetadataSidecar] = None,
        chunk_texts: Optional[Sequence[str]] = None,
        chunk_sources: Optional[Sequence[str]] = None,
        chunk_offsets: Optional[Sequence[int]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, C, _ = cand_keys_c.shape
        N_s = self.n_slots
        m = min(self.writes_per_chunk, C)
        dev = cand_keys_c.device

        cur_imp = slot_imp * self.slot_decay
        cur_keys, cur_vals, cur_valid = slot_keys, slot_vals, slot_valid

        if q_hit_c is not None:
            hit_sims = torch.matmul(q_hit_c.detach(), cur_keys.detach().transpose(-1, -2))
            hit_masked = torch.where(
                valid_c.unsqueeze(-1) & cur_valid.unsqueeze(1), hit_sims, torch.full_like(hit_sims, -2.0)
            )
            max_hit = hit_masked.max(dim=1).values
            hit_refresh = torch.where(max_hit >= self.hit_sim, max_hit.clamp(0.0, 1.0), torch.zeros_like(max_hit))
            cur_imp = torch.maximum(cur_imp, hit_refresh)

        score_topk = torch.where(valid_c, sal_c, torch.full_like(sal_c, -1.0))
        top_sal, top_idx = torch.topk(score_topk, k=m, dim=1)
        order = torch.argsort(top_idx, dim=1)
        top_idx = top_idx.gather(1, order)
        top_sal = top_sal.gather(1, order)

        cand_k = cand_keys_c.gather(1, top_idx.unsqueeze(-1).expand(B, m, self.d_k))
        cand_v = cand_vals_c.gather(1, top_idx.unsqueeze(-1).expand(B, m, self.d_v))
        cand_ok = top_sal > self.write_threshold

        ow_cnt = torch.zeros((), device=dev, dtype=torch.float32)
        wr_cnt = torch.zeros((), device=dev, dtype=torch.float32)

        for j in range(m):
            k_j = cand_k[:, j, :]
            v_j = cand_v[:, j, :]
            s_j = top_sal[:, j].clamp(0.0, 1.0)
            ok_j = cand_ok[:, j]

            sims = (cur_keys * k_j.unsqueeze(1)).sum(dim=-1)
            sims_m = torch.where(cur_valid, sims, torch.full_like(sims, -2.0))
            max_sim, match_idx = sims_m.max(dim=1)
            is_ow = (max_sim >= self.overwrite_sim) & ok_j

            evict_score = torch.where(cur_valid, cur_imp, torch.full_like(cur_imp, -1.0))
            evict_idx = evict_score.argmin(dim=1)
            tgt_idx = torch.where(is_ow, match_idx, evict_idx)

            if sidecar is not None and B == 1 and bool(ok_j[0].item()):
                local_pos = int(top_idx[0, j].item())
                slot_id = int(tgt_idx[0].item())
                snip = chunk_texts[local_pos] if (chunk_texts and local_pos < len(chunk_texts)) else f"chunk_pos_{local_pos}"
                src = chunk_sources[local_pos] if (chunk_sources and local_pos < len(chunk_sources)) else "conversation"
                tok_off = chunk_offsets[local_pos] if (chunk_offsets and local_pos < len(chunk_offsets)) else local_pos
                sidecar.record_write(
                    slot_id,
                    source=src,
                    snippet=snip,
                    token_offset=tok_off,
                    salience=float(s_j[0].item()),
                    is_overwrite=bool(is_ow[0].item()),
                )

            w_oh = F.one_hot(tgt_idx, num_classes=N_s).to(torch.float32) * ok_j.to(torch.float32).unsqueeze(1)
            w_u = w_oh.unsqueeze(-1)
            cur_keys = (1.0 - w_u) * cur_keys + w_u * k_j.unsqueeze(1)
            cur_vals = (1.0 - w_u) * cur_vals + w_u * (s_j.view(B, 1, 1) * v_j.unsqueeze(1))
            cur_imp = (1.0 - w_oh) * cur_imp + w_oh * s_j.unsqueeze(1)
            cur_valid = cur_valid | (w_oh > 0.5)
            ow_cnt = ow_cnt + is_ow.float().sum()
            wr_cnt = wr_cnt + ok_j.float().sum()

        return cur_keys, cur_vals, cur_imp, cur_valid, ow_cnt / wr_cnt.clamp_min(1.0)

    def write_sequence(
        self,
        h_mid: torch.Tensor,                  # [B, T, D]
        token_surp: Optional[torch.Tensor],   # [B, T] fp32 detached surprise
        valid_mask: Optional[torch.Tensor],   # [B, T] bool
    ) -> dict[str, torch.Tensor]:
        """Strictly causal chunk-snapshot write pass for Tier-2 parallel sequence training."""
        B, T, _ = h_mid.shape
        dev = h_mid.device
        C = min(self.chunk_size, max(1, T))
        # Pad tail cleanly to multiple of C
        pad = (C - (T % C)) % C
        if pad > 0:
            h_pad = F.pad(h_mid, (0, 0, 0, pad))
            val_pad = (
                F.pad(valid_mask.bool(), (0, pad), value=False)
                if valid_mask is not None
                else torch.cat([torch.ones((B, T), device=dev, dtype=torch.bool), torch.zeros((B, pad), device=dev, dtype=torch.bool)], dim=1)
            )
            surp_pad = (
                F.pad(token_surp.float(), (0, pad), value=0.0)
                if token_surp is not None
                else torch.zeros((B, T + pad), device=dev, dtype=torch.float32)
            )
        else:
            h_pad = h_mid
            val_pad = valid_mask.bool() if valid_mask is not None else torch.ones((B, T), device=dev, dtype=torch.bool)
            surp_pad = token_surp.float() if token_surp is not None else torch.zeros((B, T), device=dev, dtype=torch.float32)

        N_c = (T + pad) // C
        x_n = self.norm_write(h_pad.to(self.norm_write.weight.dtype))
        k_f = _safe_l2_normalize(F.silu(self.w_k(x_n).float()), eps=self.eps).view(B, N_c, C, self.d_k)
        v_f = self.w_v(x_n).float().view(B, N_c, C, self.d_v)
        q_hit_f = _safe_l2_normalize(F.silu(self.w_q(self.norm_query(h_pad.to(self.norm_query.weight.dtype))).float()), eps=self.eps).view(B, N_c, C, self.d_k)
        sal_f = (torch.sigmoid(self.w_sal(x_n).squeeze(-1).float() + self.alpha_surp.float() * surp_pad) * val_pad.float()).view(B, N_c, C)
        val_ch = val_pad.view(B, N_c, C)

        s_keys = torch.zeros((B, self.n_slots, self.d_k), device=dev, dtype=torch.float32)
        s_vals = torch.zeros((B, self.n_slots, self.d_v), device=dev, dtype=torch.float32)
        s_imp = torch.zeros((B, self.n_slots), device=dev, dtype=torch.float32)
        s_val = torch.zeros((B, self.n_slots), device=dev, dtype=torch.bool)

        snap_k, snap_v, snap_val, ow_list = [], [], [], []
        for c_i in range(N_c):
            snap_k.append(s_keys)
            snap_v.append(s_vals)
            snap_val.append(s_val)
            s_keys, s_vals, s_imp, s_val, ow_r = self._chunk_write_step(
                k_f[:, c_i], v_f[:, c_i], sal_f[:, c_i], val_ch[:, c_i],
                s_keys, s_vals, s_imp, s_val, q_hit_c=q_hit_f[:, c_i],
            )
            ow_list.append(ow_r)

        # Intra-chunk key orthogonality regularizer prevents key collapse
        eye_c = torch.eye(C, device=dev, dtype=torch.float32).view(1, 1, C, C)
        pair_v = (val_ch.unsqueeze(-1) & val_ch.unsqueeze(-2)).float() * (1.0 - eye_c)
        kk = torch.matmul(k_f, k_f.transpose(-1, -2))
        ortho_loss = (F.relu(kk.abs() - 0.35).pow(2) * pair_v).sum() / pair_v.sum().clamp_min(1.0)

        return {
            "slot_keys": torch.stack(snap_k, dim=1),    # [B, N_c, N_s, d_k]
            "slot_vals": torch.stack(snap_v, dim=1),    # [B, N_c, N_s, d_v]
            "slot_valid": torch.stack(snap_val, dim=1), # [B, N_c, N_s]
            "chunk_size": torch.tensor(C, device=dev),
            "pad": torch.tensor(pad, device=dev),
            "ortho_loss": ortho_loss,
            "overwrite_rate": torch.stack(ow_list).mean() if ow_list else torch.zeros((), device=dev),
        }

    def read_sequence(
        self,
        q_seq: torch.Tensor,  # [B, T, D]
        trace: dict[str, torch.Tensor],
        *,
        mask_slot_id: Optional[int] = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Read-only lookup across all chunks (used in Tier-2 parallel training & eval)."""
        B, T, _ = q_seq.shape
        orig_dtype = q_seq.dtype
        C = int(trace["chunk_size"].item())
        pad = int(trace["pad"].item())
        slot_keys = trace["slot_keys"]
        slot_vals = trace["slot_vals"]
        slot_valid = trace["slot_valid"]
        N_c = slot_keys.shape[1]

        q_in = F.pad(q_seq, (0, 0, 0, pad)) if pad > 0 else q_seq
        q_n = self.norm_query(q_in.to(self.norm_query.weight.dtype))
        q_f = _safe_l2_normalize(F.silu(self.w_q(q_n).float()), eps=self.eps).view(B, N_c, C, self.d_k)

        temp = torch.exp(self.log_temp.float().clamp(-2.0, 4.0))
        b_sink = self.b_sink.float().clamp(-2.0, self.sink_max)

        sims = torch.matmul(q_f, slot_keys.transpose(-1, -2))  # [B, N_c, C, N_s]
        mask = slot_valid.unsqueeze(2).expand_as(sims)
        if mask_slot_id is not None and 0 <= int(mask_slot_id) < self.n_slots:
            m_clone = mask.clone()
            m_clone[..., int(mask_slot_id)] = False
            mask = m_clone

        logits = torch.where(mask, temp * sims, torch.full_like(sims, -1.0e4))
        sink = b_sink.view(1, 1, 1, 1).expand(B, N_c, C, 1)
        probs_all = F.softmax(torch.cat([logits, sink], dim=-1), dim=-1)
        probs = probs_all[..., :-1]
        sink_prob = probs_all[..., -1]

        o_f = torch.matmul(probs, slot_vals).reshape(B, N_c * C, self.d_v)[:, :T, :]
        delta = torch.tanh(self.gate_out).to(orig_dtype) * self.w_o(self.norm_out(o_f.to(self.norm_out.weight.dtype))).to(orig_dtype)

        # Telemetry on last token
        p_last = probs[0, (T - 1) // C, (T - 1) % C]
        top_p, top_slot = p_last.max(dim=-1)
        stats = {
            "mean_attn_mass": float(probs.sum(dim=-1).mean().detach().item()),
            "last_sink_prob": float(sink_prob[0, (T - 1) // C, (T - 1) % C].detach().item()),
            "last_top_slot": int(top_slot.detach().item()),
            "last_top_prob": float(top_p.detach().item()),
        }
        return delta, stats

    @torch.no_grad()
    def streaming_absorb_tokens(
        self,
        h_mid: torch.Tensor,  # [1, T, D]
        token_surp: torch.Tensor,  # [1, T]
        state: Qwen4EpisodicState,
        *,
        sidecar: Optional[EpisodicMetadataSidecar] = None,
        source_label: str = "conversation",
        token_texts: Optional[Sequence[str]] = None,
        base_offset: int = 0,
        flush_end: bool = False,
    ) -> Qwen4EpisodicState:
        """Absorb streaming tokens into O(1) episodic staging buffer & flush on chunk boundaries."""
        B, T, _ = h_mid.shape
        assert B == 1, "Streaming sidecar currently supports B=1 interactive sessions."
        x_n = self.norm_write(h_mid.to(self.norm_write.weight.dtype))
        k_f = _safe_l2_normalize(F.silu(self.w_k(x_n).float()), eps=self.eps)
        v_f = self.w_v(x_n).float()
        q_hit_f = _safe_l2_normalize(F.silu(self.w_q(self.norm_query(h_mid.to(self.norm_query.weight.dtype))).float()), eps=self.eps)
        sal_f = torch.sigmoid(self.w_sal(x_n).squeeze(-1).float() + self.alpha_surp.float() * token_surp.float())

        s_k, s_v, s_imp, s_val = state.slot_keys.clone(), state.slot_vals.clone(), state.slot_imp.clone(), state.slot_valid.clone()
        b_k, b_v, b_qh, b_s, b_val = state.buf_keys.clone(), state.buf_vals.clone(), state.buf_q_hit.clone(), state.buf_sal.clone(), state.buf_valid.clone()
        pos = int(state.buf_pos)
        b_txts = list(state.buf_texts)
        b_srcs = list(state.buf_sources)
        b_offs = list(state.buf_offsets)

        for t_i in range(T):
            b_k[:, pos] = k_f[:, t_i]
            b_v[:, pos] = v_f[:, t_i]
            b_qh[:, pos] = q_hit_f[:, t_i]
            b_s[:, pos] = sal_f[:, t_i]
            b_val[:, pos] = True
            # Build readable short context window snippet around token t_i
            if token_texts:
                lo = max(0, t_i - 6)
                hi = min(len(token_texts), t_i + 10)
                snip = "".join(token_texts[lo:hi]).replace("\n", " ")
            else:
                snip = f"tok@{base_offset + t_i}"
            b_txts.append(snip)
            b_srcs.append(source_label)
            b_offs.append(base_offset + t_i)
            pos += 1

            if pos >= self.chunk_size:
                s_k, s_v, s_imp, s_val, _ = self._chunk_write_step(
                    b_k, b_v, b_s, b_val, s_k, s_v, s_imp, s_val,
                    q_hit_c=b_qh, sidecar=sidecar,
                    chunk_texts=b_txts, chunk_sources=b_srcs, chunk_offsets=b_offs,
                )
                b_val.zero_()
                b_txts.clear()
                b_srcs.clear()
                b_offs.clear()
                pos = 0

        if flush_end and pos > 0:
            s_k, s_v, s_imp, s_val, _ = self._chunk_write_step(
                b_k[:, :pos], b_v[:, :pos], b_s[:, :pos], b_val[:, :pos], s_k, s_v, s_imp, s_val,
                q_hit_c=b_qh[:, :pos], sidecar=sidecar,
                chunk_texts=b_txts, chunk_sources=b_srcs, chunk_offsets=b_offs,
            )
            b_val.zero_()
            b_txts.clear()
            b_srcs.clear()
            b_offs.clear()
            pos = 0

        return Qwen4EpisodicState(
            slot_keys=s_k, slot_vals=s_v, slot_imp=s_imp, slot_valid=s_val,
            buf_keys=b_k, buf_vals=b_v, buf_q_hit=b_qh, buf_sal=b_s, buf_valid=b_val,
            buf_pos=pos, buf_texts=b_txts, buf_sources=b_srcs, buf_offsets=b_offs,
        )

    @torch.no_grad()
    def streaming_read(
        self,
        q_step: torch.Tensor,  # [B, T, D]
        state: Qwen4EpisodicState,
        *,
        mask_slot_id: Optional[int] = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        B, T, _ = q_step.shape
        orig_dtype = q_step.dtype
        q_n = self.norm_query(q_step.to(self.norm_query.weight.dtype))
        q_f = _safe_l2_normalize(F.silu(self.w_q(q_n).float()), eps=self.eps)  # [B, T, d_k]
        temp = torch.exp(self.log_temp.float().clamp(-2.0, 4.0))
        b_sink = self.b_sink.float().clamp(-2.0, self.sink_max)

        sims = torch.matmul(q_f, state.slot_keys.float().transpose(-1, -2))  # [B, T, N_s]
        mask = state.slot_valid.unsqueeze(1).expand_as(sims)
        if mask_slot_id is not None and 0 <= int(mask_slot_id) < self.n_slots:
            m_clone = mask.clone()
            m_clone[..., int(mask_slot_id)] = False
            mask = m_clone
        logits = torch.where(mask, temp * sims, torch.full_like(sims, -1.0e4))
        sink = b_sink.view(1, 1, 1).expand(B, T, 1)
        probs_all = F.softmax(torch.cat([logits, sink], dim=-1), dim=-1)
        probs = probs_all[..., :-1]
        sink_prob = probs_all[..., -1]

        o_f = torch.matmul(probs, state.slot_vals.float())
        delta = torch.tanh(self.gate_out).to(orig_dtype) * self.w_o(self.norm_out(o_f.to(self.norm_out.weight.dtype))).to(orig_dtype)

        top_p, top_slot = probs[0, -1].max(dim=-1)
        return delta, {
            "last_sink_prob": float(sink_prob[0, -1].item()),
            "last_top_slot": int(top_slot.item()),
            "last_top_prob": float(top_p.item()),
            "mean_attn_mass": float(probs.sum(dim=-1).mean().item()),
        }


def build_sliding_window_causal_mask_4d(
    seq_len: int,
    window: int,
    *,
    valid_mask: Optional[torch.Tensor] = None,
    batch_size: int = 1,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build additive 4D causal sliding-window mask `[B, 1, L, L]` (0.0 attend, min_val masked).

    Token `q` attends to key `k` iff `0 <= q - k < window` AND `k` is non-pad.
    Padded query rows unmask `(q == k)` so softmax never emits NaN.
    """
    L = int(seq_len)
    W = max(1, int(window))
    B = int(valid_mask.shape[0]) if valid_mask is not None else int(batch_size)
    idx = torch.arange(L, device=device, dtype=torch.int64)
    diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # [L, L] = q - k
    in_win = (diff >= 0) & (diff < W)
    if valid_mask is not None:
        vm = valid_mask.to(device=device, dtype=torch.bool)
        if vm.shape[1] != L:
            vm = vm[:, :L]
        allow = in_win.unsqueeze(0) & vm.unsqueeze(1)
        diag = (diff == 0).unsqueeze(0)
        allow = allow | (diag & (~vm.unsqueeze(-1)))
    else:
        allow = in_win.unsqueeze(0).expand(B, L, L)
    min_val = torch.finfo(dtype).min if dtype.is_floating_point else -1.0e4
    mask = torch.zeros((B, 1, L, L), device=device, dtype=dtype)
    return mask.masked_fill(~allow.unsqueeze(1), min_val)


def _apply_qsa_window_mask(
    existing_mask: Any,
    *,
    window: int,
    valid_mask: Optional[torch.Tensor],
    batch_size: int,
    seq_len: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Any:
    """Restrict a QSA attention mask to local window `W` during Tier-2 episodic training."""
    W = max(1, int(window))
    L = int(seq_len)
    if L <= W:
        return existing_mask
    if existing_mask is None:
        return build_sliding_window_causal_mask_4d(
            L, W, valid_mask=valid_mask, batch_size=batch_size, device=device, dtype=dtype
        )
    if isinstance(existing_mask, torch.Tensor):
        if existing_mask.ndim == 4 and existing_mask.shape[-2] == L and existing_mask.shape[-1] == L:
            idx = torch.arange(L, device=existing_mask.device, dtype=torch.int64)
            out_of_win = ((idx.unsqueeze(1) - idx.unsqueeze(0)) >= W).view(1, 1, L, L)
            if existing_mask.dtype == torch.bool:
                return existing_mask & (~out_of_win)
            min_val = torch.finfo(existing_mask.dtype).min if existing_mask.dtype.is_floating_point else -1.0e4
            return existing_mask.masked_fill(out_of_win, min_val)
        if existing_mask.ndim == 2 and existing_mask.shape[-1] == L:
            eff_valid = existing_mask > 0
            if valid_mask is not None and valid_mask.shape == eff_valid.shape:
                eff_valid = eff_valid & valid_mask.to(device=eff_valid.device, dtype=torch.bool)
            return build_sliding_window_causal_mask_4d(
                L, W, valid_mask=eff_valid, batch_size=batch_size, device=device, dtype=dtype
            )
    return existing_mask


# ---------------------------------------------------------------------------
# 4. Unified Graft Wrapper (`DCPA_Qwen4_GraftWrapper`)
# ---------------------------------------------------------------------------


class DCPA_Qwen4_GraftWrapper(nn.Module):
    """Non-invasive DCPA T0 Full-Suite Wrapper around a frozen Qwen4 / Qwen3.5 / HF model.

    Hooks cleanly into existing decoder layers without modifying upstream HF modeling code:
      - Mounted `Qwen4PluginPack`s inject true-sparse Additive Dead-Zone residuals after `mlp`.
      - Optional `Qwen4EpisodicSlotBank` writes at midpoint (`write_layer`) & reads across
        `read_layers` (zero-init `gate_out = 0.0`).
      - Optional strict O(1) QSA sliding-window KV cache cap (`swa_window_cap`).
      - Captures live Glass-Box telemetry (plugin activations, episodic hits, `b_sink` mass).
    """

    def __init__(
        self,
        hf_model: nn.Module,
        *,
        model_id: str = "Qwen/Qwen4-35B-A3B-FP8",
        plugin_layers: str = "back_half",
        plugin_top_k: int = 2,
        multi_pack_competition_ratio: float = 0.10,
        multi_pack_min_act_rate: float = 0.04,
        enable_episodic: bool = False,
        ep_num_slots: int = 1024,
        ep_dk: int = 128,
        ep_dv: int = 512,
        ep_chunk_size: int = 64,
        ep_slot_decay: float = 0.9985,
        ep_write_threshold: float = 0.0,
        swa_window_cap: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.base_model = hf_model
        self.decoder_layers = find_decoder_layers(hf_model)
        n_layers = len(self.decoder_layers)
        d_model = infer_hidden_size(hf_model, self.decoder_layers)
        vocab_size = infer_vocab_size(hf_model)

        tcfg = find_text_config(hf_model)
        model_type = str(getattr(tcfg, "model_type", type(hf_model).__name__))

        linear_idxs = tuple(i for i, l in enumerate(self.decoder_layers) if is_linear_attn_layer(l))
        qsa_idxs = tuple(i for i in range(n_layers) if i not in linear_idxs)
        plug_idxs = parse_layer_indices(plugin_layers, n_layers)

        ep_write = max(0, (n_layers // 2) - 1)
        # Multi-hop read checkpoints spanning the second half of the model (every 4th layer + final layer)
        read_cands = [i for i in range(ep_write + 1, n_layers) if (i + 1) % 4 == 0 or i == n_layers - 1]
        if not read_cands:
            read_cands = [n_layers - 1]
        ep_reads = tuple(sorted(set(read_cands)))

        self.info = GraftBackboneInfo(
            model_id=str(model_id),
            model_type=model_type,
            n_total_layers=n_layers,
            hidden_size=d_model,
            vocab_size=vocab_size,
            qsa_layer_indices=qsa_idxs,
            linear_layer_indices=linear_idxs,
            plugin_layer_indices=plug_idxs,
            episodic_write_layer=ep_write,
            episodic_read_layers=ep_reads,
        )
        self.plugin_top_k = int(plugin_top_k)
        self.multi_pack_competition_ratio = float(multi_pack_competition_ratio)
        self.multi_pack_min_act_rate = float(multi_pack_min_act_rate)
        self.swa_window_cap = int(swa_window_cap) if swa_window_cap else None

        # Mounted plugins per absolute layer index: {layer_idx: {pack_id: tensor_dict}}
        self._mounted_packs: dict[str, Qwen4PluginPack] = {}
        self._layer_plugin_maps: dict[int, dict[str, dict[str, torch.Tensor]]] = {i: {} for i in plug_idxs}

        # Optional Tier-2 zero-init EpisodicSlotBank
        self.episodic_bank: Optional[Qwen4EpisodicSlotBank] = None
        if enable_episodic:
            ref_dev = self._layer_device(ep_write)
            self.episodic_bank = Qwen4EpisodicSlotBank(
                d_model=d_model,
                n_slots=ep_num_slots,
                d_k=ep_dk,
                d_v=ep_dv,
                chunk_size=ep_chunk_size,
                slot_decay=float(ep_slot_decay),
                write_threshold=float(ep_write_threshold),
            ).to(device=ref_dev)

        # Runtime hook state (cleared via clear_forward_cache / non-grad finally)
        self._hooks: list[Any] = []
        self._cur_token_surp: Optional[torch.Tensor] = None
        self._cur_valid_mask: Optional[torch.Tensor] = None
        self._cur_ep_trace: Optional[dict[str, torch.Tensor]] = None
        self._cur_ep_stream_state: Optional[Qwen4EpisodicState] = None
        self._cur_ep_sidecar: Optional[EpisodicMetadataSidecar] = None
        self._cur_ep_mask_slot: Optional[int] = None
        self._cur_telemetry_on: bool = False
        self._cur_grad_active: bool = False
        self._cur_forward_active: bool = False
        self._cur_qsa_train_window: Optional[int] = None
        self.last_plugin_attribution: dict[str, float] = {}
        self.last_plugin_mean_activation: dict[str, float] = {}
        self._sticky_eligible_packs: Optional[set[str]] = None
        # Optional base-agnostic Platonic Concept Router (replaces 2x-prefill Pass-1 global probe!)
        self.platonic_router: Optional[Any] = None
        self._platonic_base_tokenizer: Optional[Any] = None
        self.last_platonic_routing: dict[str, Any] = {}
        self.platonic_pass1_skipped_count: int = 0
        # Last v1.0 global Pass-1 probe eligibility decision `[B, P]` (CPU bool) for falsification diagnostics
        self.last_probe_eligible: Optional[torch.Tensor] = None
        self._cur_prompt_evidence: Optional[dict[str, tuple[float, float, int]]] = None
        self._cur_probe_mode: bool = False
        self._cur_probe_sr: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None
        self._cur_per_sample_elig: Optional[torch.Tensor] = None
        self.last_episodic_stats: dict[str, Any] = {}
        self.last_ortho_loss: Optional[torch.Tensor] = None
        self._cache_kwarg_name: str = "past_key_values"
        try:
            _fwd_params = inspect.signature(self.base_model.forward).parameters
            if "cache" in _fwd_params:
                self._cache_kwarg_name = "cache"
        except (TypeError, ValueError):
            pass

        self._install_hooks()

    def _layer_device(self, layer_idx: int) -> torch.device:
        for p in self.decoder_layers[layer_idx].parameters():
            return p.device
        return torch.device("cpu")

    def freeze_base(self) -> None:
        """Freeze 100% of upstream HF base model parameters read-only."""
        for p in self.base_model.parameters():
            p.requires_grad_(False)
        self.base_model.eval()

    def _install_hooks(self) -> None:
        self.remove_hooks()
        # 1. Plugin hooks on each target layer's MLP/MoE module (receives exact post-attention-normed `x`!)
        for abs_idx in self.info.plugin_layer_indices:
            mlp_mod = find_layer_mlp(self.decoder_layers[abs_idx])

            def _make_mlp_hook(layer_idx: int):
                def _post_hook(mod: nn.Module, inp: tuple[Any, ...], out: Any) -> Any:
                    l_packs = self._layer_plugin_maps.get(layer_idx)
                    if not l_packs:
                        return out
                    x_in = inp[0] if (isinstance(inp, tuple) and len(inp) > 0 and isinstance(inp[0], torch.Tensor)) else None
                    if x_in is None:
                        return out
                    rec = self.last_plugin_attribution if (self._cur_telemetry_on and not self._cur_probe_mode) else None
                    rec_mean = self.last_plugin_mean_activation if (self._cur_telemetry_on and not self._cur_probe_mode) else None
                    delta = compute_true_sparse_plugin_residual(
                        x_in,
                        l_packs,
                        plugin_top_k=self.plugin_top_k,
                        valid_mask=self._cur_valid_mask,
                        eligible_pack_ids=self._sticky_eligible_packs,
                        per_sample_eligible_mask=self._cur_per_sample_elig,
                        probe_only=self._cur_probe_mode,
                        probe_out_sr=self._cur_probe_sr,
                        competition_ratio=self.multi_pack_competition_ratio,
                        competition_min_act_rate=self.multi_pack_min_act_rate,
                        record_attribution=rec,
                        record_span_mean=rec_mean,
                        record_evidence=self._cur_prompt_evidence,
                    )
                    if isinstance(out, tuple):
                        return (out[0] + delta.to(dtype=out[0].dtype),) + out[1:]
                    return out + delta.to(dtype=out.dtype)

                return _post_hook

            self._hooks.append(mlp_mod.register_forward_hook(_make_mlp_hook(abs_idx)))

        # 2. Midpoint EpisodicSlotBank write & multi-hop read hooks on decoder layers
        write_idx = self.info.episodic_write_layer
        read_set = set(self.info.episodic_read_layers)
        for abs_idx in sorted({write_idx} | read_set):
            layer_mod = self.decoder_layers[abs_idx]

            def _make_ep_hook(layer_idx: int):
                def _layer_hook(mod: nn.Module, inp: tuple[Any, ...], out: Any) -> Any:
                    if self.episodic_bank is None or not self._cur_forward_active:
                        return out
                    h = out[0] if isinstance(out, tuple) else out
                    if not isinstance(h, torch.Tensor) or h.ndim != 3:
                        return out

                    # Write pass at midpoint (sequence training mode; streaming writes are handled explicitly).
                    # Always run deterministically on both forward and checkpoint recomputation so
                    # `torch.utils.checkpoint(..., use_reentrant=False)` saved-tensor counts match 1:1!
                    if layer_idx == write_idx and self._cur_ep_stream_state is None:
                        bank_dev = self.episodic_bank.w_k.weight.device
                        h_b = h.to(device=bank_dev)
                        surp_b = self._cur_token_surp.to(device=bank_dev) if self._cur_token_surp is not None else None
                        mask_b = self._cur_valid_mask.to(device=bank_dev) if self._cur_valid_mask is not None else None
                        if self._cur_grad_active:
                            with torch.enable_grad():
                                trace = self.episodic_bank.write_sequence(h_b.detach(), surp_b, mask_b)
                        else:
                            trace = self.episodic_bank.write_sequence(h_b, surp_b, mask_b)
                        self._cur_ep_trace = trace
                        self.last_ortho_loss = trace["ortho_loss"]

                    # Multi-hop read pass across deep layers
                    if layer_idx in read_set:
                        bank_dev = self.episodic_bank.w_k.weight.device
                        if self._cur_ep_stream_state is not None:
                            delta_b, stats = self.episodic_bank.streaming_read(
                                h.to(device=bank_dev),
                                self._cur_ep_stream_state,
                                mask_slot_id=self._cur_ep_mask_slot,
                            )
                        elif self._cur_ep_trace is not None:
                            delta_b, stats = self.episodic_bank.read_sequence(
                                h.to(device=bank_dev),
                                self._cur_ep_trace,
                                mask_slot_id=self._cur_ep_mask_slot,
                            )
                        else:
                            return out
                        self.last_episodic_stats = stats
                        h_new = h + delta_b.to(device=h.device, dtype=h.dtype)
                        return (h_new,) + out[1:] if isinstance(out, tuple) else h_new
                    return out

                return _layer_hook

            self._hooks.append(layer_mod.register_forward_hook(_make_ep_hook(abs_idx)))

        # 3. Training-Time QSA Sliding-Window Blindfold hooks (ONLY on QSA layers; leaves DeltaNet 100% untouched!)
        for abs_idx in self.info.qsa_layer_indices:
            layer_mod = self.decoder_layers[abs_idx]
            target_mod: Optional[nn.Module] = None
            mask_arg_idx: Optional[int] = None
            for cand in (layer_mod, getattr(layer_mod, "self_attn", None)):
                if cand is None:
                    continue
                try:
                    sig = inspect.signature(cand.forward)
                    p_names = list(sig.parameters.keys())
                    if "attention_mask" in p_names:
                        target_mod = cand
                        mask_arg_idx = p_names.index("attention_mask")
                        break
                except (TypeError, ValueError):
                    continue
            if target_mod is None or mask_arg_idx is None:
                continue

            def _make_qsa_blindfold_hook(pos_idx: int):
                def _pre_hook(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
                    W = self._cur_qsa_train_window
                    if W is None or W <= 0:
                        return None
                    h_in = args[0] if (args and isinstance(args[0], torch.Tensor)) else kwargs.get("hidden_states")
                    if not isinstance(h_in, torch.Tensor) or h_in.ndim != 3:
                        return None
                    B, L, _ = h_in.shape
                    if L <= W:
                        return None
                    if pos_idx < len(args):
                        orig_mask = args[pos_idx]
                        new_mask = _apply_qsa_window_mask(
                            orig_mask,
                            window=W,
                            valid_mask=self._cur_valid_mask,
                            batch_size=B,
                            seq_len=L,
                            device=h_in.device,
                            dtype=h_in.dtype,
                        )
                        new_args = list(args)
                        new_args[pos_idx] = new_mask
                        return tuple(new_args), kwargs
                    orig_mask = kwargs.get("attention_mask", None)
                    new_mask = _apply_qsa_window_mask(
                        orig_mask,
                        window=W,
                        valid_mask=self._cur_valid_mask,
                        batch_size=B,
                        seq_len=L,
                        device=h_in.device,
                        dtype=h_in.dtype,
                    )
                    new_kwargs = dict(kwargs)
                    new_kwargs["attention_mask"] = new_mask
                    return args, new_kwargs

                return _pre_hook

            self._hooks.append(target_mod.register_forward_pre_hook(_make_qsa_blindfold_hook(mask_arg_idx), with_kwargs=True))

    @contextlib.contextmanager
    def qsa_train_window_scope(self, window: Optional[int]):
        """Temporarily cap QSA attention to local window `window` across both forward AND backward recomputation."""
        prev = self._cur_qsa_train_window
        self._cur_qsa_train_window = int(window) if (window is not None and int(window) > 0) else None
        try:
            yield
        finally:
            self._cur_qsa_train_window = prev

    def clear_forward_cache(self) -> None:
        """Release transient per-step episodic traces/masks (call after `loss.backward()` in training)."""
        self._cur_token_surp = None
        self._cur_valid_mask = None
        self._cur_ep_trace = None
        self._cur_ep_stream_state = None
        self._cur_ep_mask_slot = None
        self._cur_telemetry_on = False
        self._cur_grad_active = False
        self._cur_forward_active = False

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    # --- Plugin mount / unmount ---

    def mount_plugin(self, pack: Qwen4PluginPack) -> None:
        pack.validate(self.info.plugin_layer_indices, self.info.hidden_size)
        self._mounted_packs[pack.pack_id] = pack
        self._sticky_eligible_packs = None
        for rel_i, abs_i in enumerate(pack.layer_indices):
            self._layer_plugin_maps[abs_i][pack.pack_id] = {
                "proto_keys": pack.proto_keys[rel_i],
                "tau": pack.tau[rel_i],
                "alpha": pack.alpha[rel_i],
                "w_gu": pack.w_gu[rel_i],
                "w_d": pack.w_d[rel_i],
            }

    def unmount_plugin(self, pack_id: str) -> bool:
        removed = self._mounted_packs.pop(pack_id, None) is not None
        self._sticky_eligible_packs = None
        for m in self._layer_plugin_maps.values():
            m.pop(pack_id, None)
        return removed

    def list_mounted_plugins(self) -> list[str]:
        return list(self._mounted_packs.keys())

    def attach_platonic_router(self, router: Optional[Any], *, base_tokenizer: Optional[Any] = None) -> None:
        """Attach a base-agnostic `PlatonicConceptRouter` to replace 2x-prefill NTP Pass-1 probing."""
        self.platonic_router = router
        if base_tokenizer is not None:
            self._platonic_base_tokenizer = base_tokenizer
        self._sticky_eligible_packs = None
        self.last_platonic_routing = {}

    def detach_platonic_router(self) -> None:
        self.platonic_router = None
        self._sticky_eligible_packs = None
        self.last_platonic_routing = {}

    def _decode_prompts_for_platonic_routing(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> list[str]:
        tok = self._platonic_base_tokenizer
        if tok is None:
            return []
        ids_cpu = input_ids.detach().cpu()
        am_cpu = attention_mask.detach().cpu() if attention_mask is not None else None
        texts: list[str] = []
        for b in range(int(ids_cpu.shape[0])):
            row = ids_cpu[b]
            if am_cpu is not None and am_cpu.ndim == 2 and am_cpu.shape[0] == ids_cpu.shape[0]:
                row = row[am_cpu[b] > 0]
            try:
                txt = tok.decode(row.tolist(), skip_special_tokens=False)
            except TypeError:
                txt = tok.decode(row.tolist())
            texts.append(str(txt))
        return texts

    # --- O(1) QSA KV Cache Sliding-Window Cap Helper ---

    def enforce_o1_kv_cache_cap(self, past_key_values: Any) -> Any:
        """Strictly cap QSA layers' KV cache to `self.swa_window_cap` tokens (enforces O(1) GPU memory)."""
        if self.swa_window_cap is None or past_key_values is None:
            return past_key_values
        W = int(self.swa_window_cap)
        # Support HF transformers >=4.56 / 5.x Cache objects (`layers[i].keys` / `layers[i].values`)
        if hasattr(past_key_values, "layers") and isinstance(past_key_values.layers, (list, tuple)):
            for layer in past_key_values.layers:
                k = getattr(layer, "keys", None)
                v = getattr(layer, "values", None)
                if (
                    isinstance(k, torch.Tensor)
                    and isinstance(v, torch.Tensor)
                    and k.ndim >= 3
                    and v.ndim >= 3
                    and k.shape[-2] > W
                ):
                    layer.keys = k[..., -W:, :].contiguous()
                    layer.values = v[..., -W:, :].contiguous()
            return past_key_values
        # Support HF DynamicCache / HybridCache (`key_cache` / `value_cache` lists)
        if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
            for i in range(len(past_key_values.key_cache)):
                k = past_key_values.key_cache[i]
                v = past_key_values.value_cache[i]
                if isinstance(k, torch.Tensor) and k.ndim >= 3 and k.shape[-2] > W:
                    past_key_values.key_cache[i] = k[..., -W:, :].contiguous()
                    past_key_values.value_cache[i] = v[..., -W:, :].contiguous()
            return past_key_values
        # Legacy tuple-of-tuples KV cache
        if isinstance(past_key_values, tuple):
            capped = []
            for item in past_key_values:
                if isinstance(item, tuple) and len(item) >= 2 and isinstance(item[0], torch.Tensor) and item[0].ndim >= 3 and item[0].shape[-2] > W:
                    capped.append((item[0][..., -W:, :].contiguous(), item[1][..., -W:, :].contiguous()) + item[2:])
                else:
                    capped.append(item)
            return tuple(capped)
        return past_key_values

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        *,
        labels: Optional[torch.Tensor] = None,
        token_surprise: Optional[torch.Tensor] = None,
        episodic_stream_state: Optional[Qwen4EpisodicState] = None,
        mask_episodic_slot: Optional[int] = None,
        qsa_train_window: Optional[int] = None,
        record_telemetry: bool = False,
        prompt_texts: Optional[Sequence[str]] = None,
        **hf_kwargs: Any,
    ) -> Any:
        self._cur_token_surp = token_surprise.detach() if token_surprise is not None else None
        self._cur_valid_mask = (attention_mask > 0) if attention_mask is not None else None
        self._cur_ep_trace = None
        self._cur_ep_stream_state = episodic_stream_state
        self._cur_ep_mask_slot = mask_episodic_slot
        self._cur_telemetry_on = bool(record_telemetry)
        self._cur_grad_active = bool(torch.is_grad_enabled())
        self._cur_forward_active = True
        prev_qsa_win = self._cur_qsa_train_window
        if qsa_train_window is not None:
            self._cur_qsa_train_window = int(qsa_train_window) if int(qsa_train_window) > 0 else None
        self.last_plugin_attribution = {pid: 0.0 for pid in self._mounted_packs}
        self.last_plugin_mean_activation = {pid: 0.0 for pid in self._mounted_packs}
        self.last_episodic_stats = {}
        self.last_ortho_loss = None

        call_kw = dict(hf_kwargs)
        if attention_mask is not None:
            call_kw["attention_mask"] = attention_mask
        if labels is not None:
            call_kw["labels"] = labels

        has_kv = (call_kw.get("past_key_values") is not None) or (call_kw.get("cache") is not None)
        is_cached_decode = bool(has_kv and input_ids.ndim == 2 and int(input_ids.shape[1]) < 4)
        use_platonic_route = bool(
            self.platonic_router is not None
            and not has_kv
            and not self._cur_grad_active
            and len(self._mounted_packs) >= 1
            and input_ids.ndim == 2
            and int(input_ids.shape[1]) >= 4
            and (prompt_texts is not None or self._platonic_base_tokenizer is not None)
        )
        use_global_probe = bool(
            not use_platonic_route
            and not has_kv
            and not self._cur_grad_active
            and len(self._mounted_packs) >= 2
            and self.multi_pack_competition_ratio > 0.0
            and input_ids.ndim == 2
            and int(input_ids.shape[1]) >= 4
        )
        if not is_cached_decode:
            self._sticky_eligible_packs = None
            self.last_probe_eligible = None
        self._cur_prompt_evidence = None
        self._cur_per_sample_elig = None
        self._cur_probe_mode = False
        self._cur_probe_sr = None

        try:
            if use_platonic_route:
                # Single-pass Platonic Concept Routing (~1–2 ms, skips full 4B Pass-1 probe!)
                t_pr0 = time.perf_counter()
                p_texts = (
                    list(prompt_texts)
                    if prompt_texts is not None
                    else self._decode_prompts_for_platonic_routing(input_ids, attention_mask)
                )
                p_order = list(self._layer_plugin_maps[self.info.plugin_layer_indices[0]].keys())
                if len(p_texts) == int(input_ids.shape[0]) and p_order:
                    pr_out = self.platonic_router.route_texts(p_texts, pack_order=p_order)
                    elig_bp = pr_out["eligible_mask"]  # [B, P]
                    self._cur_per_sample_elig = elig_bp
                    if int(input_ids.shape[0]) == 1:
                        self._sticky_eligible_packs = {
                            pid for j, pid in enumerate(p_order) if j < elig_bp.shape[1] and bool(elig_bp[0, j].item())
                        }
                    self.platonic_pass1_skipped_count += 1
                    self.last_platonic_routing = {
                        "latency_ms": (time.perf_counter() - t_pr0) * 1000.0,
                        "pack_order": p_order,
                        "eligible_mask": elig_bp.tolist(),
                        "margins": pr_out["margins"].tolist(),
                    }
            elif use_global_probe:
                # Pass 1: Global all-layer unperturbed dead-zone probe (0 SwiGLU FLOPs, prevents early-layer hijacking!)
                self._cur_probe_mode = True
                self._cur_probe_sr = []
                probe_kw = dict(call_kw)
                probe_kw.pop("labels", None)
                with torch.no_grad():
                    probe_out = self.base_model(input_ids=input_ids, **probe_kw)
                self._cur_probe_mode = False
                sr_list = self._cur_probe_sr
                self._cur_probe_sr = None

                if sr_list:
                    s_avg = torch.stack([s for s, _ in sr_list], dim=0).mean(dim=0)  # [B, P]
                    r_avg = torch.stack([r for _, r in sr_list], dim=0).mean(dim=0)  # [B, P]
                    s_max = s_avg.max(dim=-1, keepdim=True).values  # [B, 1]
                    if not bool((s_max > 0.0).any()):
                        self.last_probe_eligible = torch.zeros(tuple(s_avg.shape), dtype=torch.bool)
                        # Fast path: ALL mounted packs fell cleanly inside dead-zone across every layer -> return bare output directly!
                        if labels is None:
                            return probe_out
                    else:
                        elig_bp = (
                            (s_max <= 0.0)
                            | (s_avg >= self.multi_pack_competition_ratio * s_max)
                            | (r_avg >= self.multi_pack_min_act_rate)
                        )  # [B, P]
                        # Rows whose packs ALL stayed inside the dead-zone are effectively silent (record as no pack firing)
                        self.last_probe_eligible = (elig_bp & (s_max > 0.0)).detach().cpu()
                        self._cur_per_sample_elig = elig_bp
                        if int(input_ids.shape[0]) == 1:
                            p_order = list(self._layer_plugin_maps[self.info.plugin_layer_indices[0]].keys())
                            self._sticky_eligible_packs = {
                                pid for j, pid in enumerate(p_order) if j < elig_bp.shape[1] and bool(elig_bp[0, j].item())
                            }
                del probe_out

            out = self.base_model(input_ids=input_ids, **call_kw)
        finally:
            self._cur_probe_mode = False
            self._cur_probe_sr = None
            self._cur_per_sample_elig = None
            n_plug_l = max(1, len(self.info.plugin_layer_indices))
            if self._cur_telemetry_on and self.last_plugin_mean_activation:
                self.last_plugin_mean_activation = {
                    pid: val / float(n_plug_l) for pid, val in self.last_plugin_mean_activation.items()
                }
            self._cur_prompt_evidence = None
            if qsa_train_window is not None and not self._cur_grad_active:
                self._cur_qsa_train_window = prev_qsa_win
            if not self._cur_grad_active:
                self.clear_forward_cache()

        return out

    # --- Episodic Bank checkpoint save/load ---

    def save_episodic_bank(self, out_path: str | Path) -> Path:
        if self.episodic_bank is None:
            raise RuntimeError("EpisodicSlotBank is not enabled on this wrapper.")
        from safetensors.torch import save_file

        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tensors = {k: v.detach().to(device="cpu", dtype=torch.float32).contiguous() for k, v in self.episodic_bank.state_dict().items()}
        meta = {
            "format": QWEN4_EPISODIC_FORMAT,
            "base_model_id": self.info.model_id,
            "base_arch_fingerprint": self.info.arch_fingerprint(),
            "d_model": str(self.episodic_bank.D),
            "n_slots": str(self.episodic_bank.n_slots),
            "d_k": str(self.episodic_bank.d_k),
            "d_v": str(self.episodic_bank.d_v),
            "chunk_size": str(self.episodic_bank.chunk_size),
            "slot_decay": str(self.episodic_bank.slot_decay),
            "write_threshold": str(self.episodic_bank.write_threshold),
        }
        return _atomic_stage_and_commit(p, lambda dst: save_file(tensors, str(dst), metadata=meta))

    def load_episodic_bank(self, path: str | Path) -> dict[str, str]:
        from safetensors import safe_open

        p = Path(path)
        with safe_open(str(p), framework="pt", device="cpu") as f:
            meta = dict(f.metadata() or {})
            sd = {k: f.get_tensor(k) for k in f.keys()}
        if self.episodic_bank is None:
            ref_dev = self._layer_device(self.info.episodic_write_layer)
            self.episodic_bank = Qwen4EpisodicSlotBank(
                d_model=int(meta["d_model"]),
                n_slots=int(meta["n_slots"]),
                d_k=int(meta["d_k"]),
                d_v=int(meta["d_v"]),
                chunk_size=int(meta["chunk_size"]),
                slot_decay=float(meta.get("slot_decay", 0.9985)),
                write_threshold=float(meta.get("write_threshold", 0.0)),
            ).to(device=ref_dev)
        else:
            if "slot_decay" in meta:
                self.episodic_bank.slot_decay = float(meta["slot_decay"])
            if "write_threshold" in meta:
                self.episodic_bank.write_threshold = float(meta["write_threshold"])
        self.episodic_bank.load_state_dict(sd, strict=True)
        return meta


# ---------------------------------------------------------------------------
# 5. T0 Pillar 3: Whitened-LDA + Dual-Precision Hard-Lock Plugin Trainer
# ---------------------------------------------------------------------------


@dataclass
class Qwen4PluginReport:
    """Gate 5 diagnostic report for grafted Qwen4 domain / sleep plugins."""

    pack_id: str
    mode: str
    steps: int
    polish_steps: int
    n_hooked_layers: int
    experts_per_layer: int
    hidden_dim: int
    plugin_params: int
    active_layers: int
    train_nll_before: float
    train_nll_after: float
    val_nll_before: Optional[float]
    val_nll_after: Optional[float]
    val_nll_gain: Optional[float]
    anchor_max_logit_drift: float
    anchor_active_rate: float
    target_active_rate: float
    passed_zero_drift: bool
    passed_gain: bool
    base_arch_fingerprint: str
    completed: bool = True
    resumed_from_step: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _spherical_kmeans(x_hat: torch.Tensor, k: int, iters: int = 8) -> torch.Tensor:
    N, D = x_hat.shape
    if N == 0:
        return F.normalize(torch.ones((k, D), device=x_hat.device, dtype=torch.float32), dim=-1, eps=1e-6)
    if k <= 1 or N <= 1:
        return F.normalize(x_hat.mean(dim=0, keepdim=True), dim=-1, eps=1e-6).expand(k, -1).clone()
    mean_dir = F.normalize(x_hat.mean(dim=0), dim=-1, eps=1e-6)
    first = int((x_hat @ mean_dir).argmax().item())
    centers = [x_hat[first]]
    for _ in range(1, k):
        c_mat = torch.stack(centers, dim=0)
        nxt = int((x_hat @ c_mat.t()).max(dim=-1).values.argmin().item())
        centers.append(x_hat[nxt])
    centroids = F.normalize(torch.stack(centers, dim=0), dim=-1, eps=1e-6)
    for _ in range(max(1, iters)):
        assign = (x_hat @ centroids.t()).argmax(dim=-1)
        new_c = []
        for j in range(k):
            m = assign == j
            new_c.append(F.normalize(x_hat[m].mean(dim=0), dim=-1, eps=1e-6) if bool(m.any()) else centroids[j])
        centroids = torch.stack(new_c, dim=0)
    return centroids


@torch.no_grad()
def collect_qwen4_mlp_input_samples(
    wrapper: DCPA_Qwen4_GraftWrapper,
    batches: Sequence[dict[str, torch.Tensor]],
    *,
    max_per_layer: int = 2048,
    use_bf16: bool = True,
) -> list[torch.Tensor]:
    """Capture normalized post-attention-normed MLP inputs `[N_l, D]` across all hooked layers."""
    plug_layers = wrapper.info.plugin_layer_indices
    n_p = len(plug_layers)
    buckets: list[list[torch.Tensor]] = [[] for _ in range(n_p)]
    hooks: list[Any] = []
    quota = max(1, max_per_layer // max(len(batches), 1)) if max_per_layer > 0 else 0
    cur_mask_ref: list[Optional[torch.Tensor]] = [None]

    def _make_pre(rel_idx: int):
        def _hook(mod: nn.Module, inp: tuple[Any, ...]) -> None:
            if not inp or not isinstance(inp[0], torch.Tensor):
                return
            x = inp[0].detach().float()
            x_flat = x.reshape(-1, x.shape[-1])
            m = cur_mask_ref[0]
            if m is not None:
                mf = m.to(device=x_flat.device).reshape(-1).bool()
                if mf.shape[0] == x_flat.shape[0]:
                    x_flat = x_flat[mf]
            if x_flat.shape[0] == 0:
                return
            x_hat = F.normalize(x_flat, dim=-1, eps=1e-6)
            if quota > 0 and x_hat.shape[0] > quota:
                stride = max(1, x_hat.shape[0] // quota)
                x_hat = x_hat[::stride][:quota]
            buckets[rel_idx].append(x_hat.cpu())

        return _hook

    for rel_i, abs_i in enumerate(plug_layers):
        hooks.append(find_layer_mlp(wrapper.decoder_layers[abs_i]).register_forward_pre_hook(_make_pre(rel_i)))

    ref_dev = wrapper._layer_device(plug_layers[0])
    try:
        for b in batches:
            ids = b["input_ids"].to(ref_dev)
            am = b.get("attention_mask")
            am_d = am.to(ref_dev) if am is not None else None
            cur_mask_ref[0] = am_d
            with amp_autocast(ref_dev, enabled=use_bf16):
                wrapper(ids, attention_mask=am_d, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
        cur_mask_ref[0] = None

    out: list[torch.Tensor] = []
    for rel_i in range(n_p):
        if buckets[rel_i]:
            cat = torch.cat(buckets[rel_i], dim=0)
            if max_per_layer > 0 and cat.shape[0] > max_per_layer:
                stride = max(1, cat.shape[0] // max_per_layer)
                cat = cat[::stride][:max_per_layer]
            out.append(cat)
        else:
            out.append(torch.zeros((1, wrapper.info.hidden_size), dtype=torch.float32))
    return out


def _compute_masked_causal_nll(logits: torch.Tensor, input_ids: torch.Tensor, loss_mask: Optional[torch.Tensor]) -> torch.Tensor:
    """Memory-efficient masked causal NLL: only upcasts & runs FP32 CE on `w > 0` tokens.

    On 248K-vocab models (Qwen3.5/Qwen4) with response-only supervision (30-80 active tokens out of
    1536), slicing before `.float()` saves >4 GiB of FP32 logit/softmax/grad VRAM with bit-exact parity!
    """
    shift_labels = input_ids[:, 1:].to(device=logits.device, dtype=torch.long)
    if loss_mask is not None:
        w = loss_mask[:, 1:].to(device=logits.device, dtype=torch.float32)
        active = w > 0.0
        if bool(active.any().item()):
            sel_logits = logits[:, :-1, :][active].float()
            sel_labels = shift_labels[active]
            sel_w = w[active]
            ce = F.cross_entropy(sel_logits, sel_labels, reduction="none")
            return (ce * sel_w).sum() / sel_w.sum().clamp_min(1.0)
        return logits[:, :1, :1].sum().float() * 0.0
    # Chunk over sequence length when all tokens are active to avoid peak FP32 [B, T, V] spikes
    B, Tm1, V = logits[:, :-1, :].shape
    if B * Tm1 <= 256:
        return F.cross_entropy(logits[:, :-1, :].reshape(-1, V).float(), shift_labels.reshape(-1), reduction="mean")
    flat_l = logits[:, :-1, :].reshape(-1, V)
    flat_y = shift_labels.reshape(-1)
    n_tot = flat_y.shape[0]
    acc = torch.zeros((), device=logits.device, dtype=torch.float32)
    for start in range(0, n_tot, 256):
        end = min(start + 256, n_tot)
        acc = acc + F.cross_entropy(flat_l[start:end].float(), flat_y[start:end], reduction="sum")
    return acc / float(max(n_tot, 1))


@torch.no_grad()
def evaluate_batches_nll(
    wrapper: DCPA_Qwen4_GraftWrapper,
    batches: Sequence[dict[str, torch.Tensor]],
    *,
    use_bf16: bool = True,
) -> float:
    ref_dev = wrapper._layer_device(wrapper.info.plugin_layer_indices[0])
    num, den = 0.0, 0.0
    for b in batches:
        ids = b["input_ids"].to(ref_dev)
        am = b.get("attention_mask")
        am_d = am.to(ref_dev) if am is not None else None
        lm = b.get("loss_mask", am)
        lm_d = lm.to(ref_dev) if lm is not None else None
        with amp_autocast(ref_dev, enabled=use_bf16):
            out = wrapper(ids, attention_mask=am_d, use_cache=False)
        nll = _compute_masked_causal_nll(out.logits, ids, lm_d)
        w_sum = float(lm_d[:, 1:].float().sum().item()) if lm_d is not None else float(ids[:, 1:].numel())
        num += float(nll.item()) * max(w_sum, 1.0)
        den += max(w_sum, 1.0)
    return num / max(den, 1.0)


def train_qwen4_plugin(
    wrapper: DCPA_Qwen4_GraftWrapper,
    pack_id: str,
    train_batches: Sequence[dict[str, torch.Tensor]],
    anchor_batches: Sequence[dict[str, torch.Tensor]],
    *,
    val_batches: Optional[Sequence[dict[str, torch.Tensor]]] = None,
    mode: str = "domain",
    steps: int = 120,
    polish_steps: Optional[int] = None,
    experts_per_layer: int = 2,
    hidden_dim: int = 512,
    lr: float = 3e-3,
    anchor_repulsion_weight: float = 4.0,
    target_attraction_weight: float = 1.5,
    diversity_weight: float = 0.1,
    safety_margin: float = 0.025,
    tau_min: float = 0.35,
    lda_ridge: float = 0.08,
    use_bf16: Optional[bool] = None,
    log_every: int = 20,
    ckpt_path: Optional[str | Path] = None,
    save_every: int = 0,
    resume: bool = True,
    max_wall_hours: float = 0.0,
    prompt_format: Optional[str] = None,
) -> tuple[Qwen4PluginPack, Qwen4PluginReport]:
    """Train a zero-drift Additive Dead-Zone plugin onto a 100% frozen Qwen4 / HF base.

    Supports Drive-safe intermediate checkpoints (`ckpt_path`, `save_every`, `resume`, `max_wall_hours`)
    persisting full model + AdamW optimizer + Whitened-LDA calibration + phase/step state so Colab
    disconnects resume cleanly from the exact interrupted step.
    """
    t_start = time.time()
    wrapper.freeze_base()
    wrapper.unmount_plugin(pack_id)

    plug_layers = wrapper.info.plugin_layer_indices
    n_p = len(plug_layers)
    D = wrapper.info.hidden_size
    ref_dev = wrapper._layer_device(plug_layers[0])
    eff_bf16 = is_bf16_enabled(ref_dev, enabled=True) if use_bf16 is None else bool(use_bf16 and is_bf16_enabled(ref_dev, enabled=True))

    # Enable input grads + gradient checkpointing on frozen base so gradients flow cleanly through frozen layers
    if hasattr(wrapper.base_model, "enable_input_require_grads"):
        try:
            wrapper.base_model.enable_input_require_grads()
        except Exception:
            pass
    if ref_dev.type == "cuda":
        for ck_tgt in (
            wrapper.base_model,
            getattr(getattr(wrapper.base_model, "model", None), "language_model", None),
        ):
            if ck_tgt is not None and hasattr(ck_tgt, "gradient_checkpointing_enable"):
                try:
                    ck_tgt.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                except TypeError:
                    try:
                        ck_tgt.gradient_checkpointing_enable()
                    except Exception:
                        pass
                except Exception:
                    pass

    n_main = max(1, int(steps))
    n_polish = max(6, min(30, n_main // 4)) if polish_steps is None else max(0, int(polish_steps))
    calib_train_batches = list(train_batches[: min(len(train_batches), 16)])

    # Collect deterministic frozen-base hidden states (fast no-grad pass; keeps Drive ckpt compact!)
    target_h = collect_qwen4_mlp_input_samples(wrapper, calib_train_batches, max_per_layer=2048, use_bf16=eff_bf16)
    anchor_h = collect_qwen4_mlp_input_samples(wrapper, anchor_batches, max_per_layer=0, use_bf16=eff_bf16)

    # 0. Try resuming from existing Drive checkpoint if compatible
    ckpt_p = Path(ckpt_path) if ckpt_path else None
    loaded_ckpt: Optional[dict[str, Any]] = None
    if resume and ckpt_p is not None and ckpt_p.is_file():
        try:
            cand = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
            if (
                isinstance(cand, dict)
                and cand.get("format") == QWEN4_PLUGIN_CKPT_FORMAT
                and cand.get("pack_id") == pack_id
                and cand.get("base_arch_fingerprint") == wrapper.info.arch_fingerprint()
                and tuple(cand.get("layer_indices", ())) == plug_layers
                and int(cand.get("experts_per_layer", -1)) == int(experts_per_layer)
                and int(cand.get("hidden_dim", -1)) == int(hidden_dim)
                and (prompt_format is None or cand.get("prompt_format") == prompt_format)
            ):
                loaded_ckpt = cand
            else:
                print(f"  [Qwen4 Plugin:{pack_id}] Ignoring incompatible checkpoint {ckpt_p}; starting fresh.", flush=True)
        except Exception as e:
            print(f"  [Qwen4 Plugin:{pack_id}] Failed to load checkpoint {ckpt_p} ({e}); starting fresh.", flush=True)

    resumed_from_step = 0
    if loaded_ckpt is not None:
        train_nll_before = float(loaded_ckpt["train_nll_before"])
        val_nll_before = loaded_ckpt.get("val_nll_before")
        val_nll_before = float(val_nll_before) if val_nll_before is not None else None
        init_keys = loaded_ckpt["init_keys"].float().cpu()
        tau_train = loaded_ckpt["tau_train"].float().cpu()
        tau_target = loaded_ckpt["tau_target"].float().cpu()
        phase = str(loaded_ckpt.get("phase", "main"))
        main_step = int(loaded_ckpt.get("main_step", 0))
        polish_step = int(loaded_ckpt.get("polish_step", 0))
        sealed_mask_cpu = loaded_ckpt.get("sealed_mask")
        sealed_mask = sealed_mask_cpu.to(device=ref_dev, dtype=torch.bool) if sealed_mask_cpu is not None else torch.zeros((n_p, experts_per_layer), device=ref_dev, dtype=torch.bool)
        resumed_from_step = main_step + polish_step

        plugin_mod = TrainableQwen4Plugin(
            pack_id=pack_id,
            layer_indices=plug_layers,
            d_model=D,
            experts_per_layer=experts_per_layer,
            hidden_dim=hidden_dim,
            tau_min=tau_min,
            init_proto_keys=init_keys,
            init_tau=tau_train,
        ).to(device=ref_dev)
        plugin_mod.load_state_dict(loaded_ckpt["plugin_state_dict"], strict=True)

        # If user increased `--steps` after a previous polish/done run, reopen main loop cleanly
        if main_step < n_main and phase in ("polish", "done"):
            phase = "main"
            polish_step = 0
            plugin_mod.tau_floor.copy_(tau_train.to(ref_dev))
            plugin_mod.proto_keys_raw.requires_grad_(True)
        elif phase == "done" and polish_step < n_polish:
            phase = "polish"

        print(
            f"  [Qwen4 Plugin:{pack_id}] Resumed from {ckpt_p} | phase={phase} "
            f"| main={main_step}/{n_main} | polish={polish_step}/{n_polish}",
            flush=True,
        )
    else:
        # 1. Baseline measurements (train NLL & held-out val NLL)
        with torch.no_grad():
            train_nll_before = evaluate_batches_nll(wrapper, calib_train_batches, use_bf16=eff_bf16)
            val_nll_before = evaluate_batches_nll(wrapper, val_batches, use_bf16=eff_bf16) if val_batches else None

        # 2. Whitened-LDA discriminative prototype calibration across all hooked layers
        init_keys = torch.zeros((n_p, experts_per_layer, D), dtype=torch.float32)
        tau_train = torch.full((n_p, experts_per_layer), tau_min, dtype=torch.float32)
        tau_target = torch.full((n_p, experts_per_layer), tau_min, dtype=torch.float32)
        eye_d = torch.eye(D, dtype=torch.float32)

        for l_i in range(n_p):
            th = target_h[l_i]
            ah = anchor_h[l_i]
            a_mean = F.normalize(ah.mean(dim=0), dim=-1, eps=1e-6)
            m_a = (ah.t() @ ah) / float(max(ah.shape[0], 1)) + float(lda_ridge) * eye_d
            m_a_tight = (ah.t() @ ah) / float(max(ah.shape[0], 1)) + float(max(lda_ridge * 0.2, 0.01)) * eye_d

            if th.shape[0] > max(4, experts_per_layer * 2) and ah.shape[0] > 0:
                max_ov = torch.full((th.shape[0],), -1.0, dtype=torch.float32)
                for a0 in range(0, ah.shape[0], 2048):
                    ov_blk = (th @ ah[a0 : a0 + 2048].t()).max(dim=1).values
                    max_ov = torch.maximum(max_ov, ov_blk)
                k_disc = max(experts_per_layer * 2, int(th.shape[0] * 0.45))
                disc_idx = torch.topk(max_ov, k=min(k_disc, th.shape[0]), largest=False).indices
                th_disc = th[disc_idx]
            else:
                th_disc = th

            centroids_all = _spherical_kmeans(th, k=experts_per_layer, iters=8)
            centroids_disc = _spherical_kmeans(th_disc, k=experts_per_layer, iters=8)

            for e_i in range(experts_per_layer):
                cands: list[torch.Tensor] = []
                for mu_e in (centroids_disc[e_i], centroids_all[e_i]):
                    cands.append(F.normalize(mu_e, dim=-1, eps=1e-6))
                    sub = mu_e - torch.dot(mu_e, a_mean) * a_mean
                    if float(sub.norm().item()) > 1e-5:
                        cands.append(F.normalize(sub, dim=-1, eps=1e-6))
                    for m_mat in (m_a, m_a_tight):
                        try:
                            lda = torch.linalg.solve(m_mat, mu_e.unsqueeze(-1)).squeeze(-1)
                            if bool(torch.isfinite(lda).all()) and float(lda.norm().item()) > 1e-5:
                                cands.append(F.normalize(lda, dim=-1, eps=1e-6))
                        except RuntimeError:
                            pass
                best_k, best_margin, best_amax, best_q90, best_q75 = cands[0], -1e9, 1.0, 0.0, 0.0
                for c in cands:
                    ac = (ah @ c).clamp(-1.0, 1.0)
                    tc = (th @ c).clamp(-1.0, 1.0)
                    amax = float(ac.max().item()) if ac.numel() > 0 else 0.0
                    q90 = float(torch.quantile(tc, 0.90).item()) if tc.numel() > 0 else 0.0
                    q75 = float(torch.quantile(tc, 0.75).item()) if tc.numel() > 0 else 0.0
                    if q90 - amax > best_margin:
                        best_margin, best_k, best_amax, best_q90, best_q75 = q90 - amax, c, amax, q90, q75
                init_keys[l_i, e_i] = best_k
                hard_t = min(0.985, max(tau_min, best_amax + float(safety_margin)))
                tau_target[l_i, e_i] = hard_t
                tau_train[l_i, e_i] = hard_t if best_q90 > hard_t + 0.02 else min(0.95, max(tau_min, min(hard_t, best_q75 - 0.04)))

        plugin_mod = TrainableQwen4Plugin(
            pack_id=pack_id,
            layer_indices=plug_layers,
            d_model=D,
            experts_per_layer=experts_per_layer,
            hidden_dim=hidden_dim,
            tau_min=tau_min,
            init_proto_keys=init_keys,
            init_tau=tau_train,
        ).to(device=ref_dev)
        phase = "main"
        main_step = 0
        polish_step = 0
        sealed_mask = torch.zeros((n_p, experts_per_layer), device=ref_dev, dtype=torch.bool)

    anchor_h_dev = [t.to(ref_dev) for t in anchor_h]
    target_h_dev = [t.to(ref_dev) for t in target_h]
    tau_target_dev = tau_target.to(ref_dev)

    opt = torch.optim.AdamW(
        [
            {"params": [plugin_mod.w_gu, plugin_mod.w_d], "lr": float(lr), "weight_decay": 0.01},
            {"params": [plugin_mod.proto_keys_raw, plugin_mod.alpha_raw], "lr": float(lr) * 0.5, "weight_decay": 0.0},
        ]
    )
    if loaded_ckpt is not None and phase == "main" and loaded_ckpt.get("opt_main_state_dict") is not None:
        try:
            opt.load_state_dict(loaded_ckpt["opt_main_state_dict"])
        except Exception as e:
            print(f"  [Qwen4 Plugin:{pack_id}] Note: main optimizer state not restored ({e}); continuing with fresh AdamW.", flush=True)

    opt_p: Optional[torch.optim.Optimizer] = None

    def _persist_ckpt(cur_phase: str, cur_main: int, cur_polish: int) -> None:
        if ckpt_p is None:
            return
        payload = {
            "format": QWEN4_PLUGIN_CKPT_FORMAT,
            "pack_id": pack_id,
            "base_arch_fingerprint": wrapper.info.arch_fingerprint(),
            "layer_indices": list(plug_layers),
            "experts_per_layer": int(experts_per_layer),
            "hidden_dim": int(hidden_dim),
            "prompt_format": prompt_format,
            "phase": cur_phase,
            "main_step": int(cur_main),
            "polish_step": int(cur_polish),
            "train_nll_before": float(train_nll_before),
            "val_nll_before": float(val_nll_before) if val_nll_before is not None else None,
            "init_keys": init_keys.detach().cpu(),
            "tau_train": tau_train.detach().cpu(),
            "tau_target": tau_target.detach().cpu(),
            "sealed_mask": sealed_mask.detach().cpu(),
            "plugin_state_dict": {k: v.detach().cpu() for k, v in plugin_mod.state_dict().items()},
            "opt_main_state_dict": opt.state_dict() if cur_phase == "main" else None,
            "opt_polish_state_dict": opt_p.state_dict() if (opt_p is not None and cur_phase == "polish") else None,
            "saved_at_unix": time.time(),
        }
        atomic_save_torch_checkpoint(payload, ckpt_p)
        print(
            f"  [Checkpoint] Saved {ckpt_p} | phase={cur_phase} | main={cur_main}/{n_main} | polish={cur_polish}/{n_polish}",
            flush=True,
        )

    def _make_incomplete_report(cur_main: int, cur_polish: int) -> tuple[Qwen4PluginPack, Qwen4PluginReport]:
        p_cur = plugin_mod.to_pack()
        rep = Qwen4PluginReport(
            pack_id=pack_id,
            mode=str(mode),
            steps=cur_main,
            polish_steps=cur_polish,
            n_hooked_layers=n_p,
            experts_per_layer=int(experts_per_layer),
            hidden_dim=int(hidden_dim),
            plugin_params=p_cur.num_parameters(),
            active_layers=0,
            train_nll_before=float(train_nll_before),
            train_nll_after=float(train_nll_before),
            val_nll_before=float(val_nll_before) if val_nll_before is not None else None,
            val_nll_after=None,
            val_nll_gain=None,
            anchor_max_logit_drift=0.0,
            anchor_active_rate=0.0,
            target_active_rate=0.0,
            passed_zero_drift=False,
            passed_gain=False,
            base_arch_fingerprint=wrapper.info.arch_fingerprint(),
            completed=False,
            resumed_from_step=resumed_from_step,
        )
        return p_cur, rep

    # Save post-calibration checkpoint on fresh runs so calibration never needs repeating
    if loaded_ckpt is None and ckpt_p is not None:
        _persist_ckpt("main", 0, 0)

    def _cosine_mult(step_idx: int, total_steps: int, *, min_ratio: float = 0.15, warmup_steps: int = 0) -> float:
        if total_steps <= 1:
            return 1.0
        if warmup_steps > 0 and step_idx < warmup_steps:
            return 0.2 + 0.8 * (float(step_idx + 1) / float(warmup_steps))
        prog = float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps - 1))
        prog = max(0.0, min(1.0, prog))
        return float(min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog)))

    # 3. Main optimization loop (streams across ALL provided `train_batches`!)
    if phase == "main":
        main_warmup = min(15, max(0, n_main // 10)) if n_main >= 40 else 0
        for step_i in range(main_step, n_main):
            lr_mult = _cosine_mult(step_i, n_main, min_ratio=0.15, warmup_steps=main_warmup)
            opt.param_groups[0]["lr"] = float(lr) * lr_mult
            opt.param_groups[1]["lr"] = float(lr) * 0.5 * lr_mult
            opt.zero_grad(set_to_none=True)
            pack = plugin_mod.to_pack()
            wrapper.mount_plugin(pack)
            tb = train_batches[step_i % len(train_batches)]
            ids = tb["input_ids"].to(ref_dev)
            am = tb.get("attention_mask")
            am_d = am.to(ref_dev) if am is not None else None
            lm = tb.get("loss_mask", am)
            lm_d = lm.to(ref_dev) if lm is not None else None

            with amp_autocast(ref_dev, enabled=eff_bf16):
                out = wrapper(ids, attention_mask=am_d, use_cache=False)
            nll = _compute_masked_causal_nll(out.logits, ids, lm_d)

            rep_l = torch.zeros((), device=ref_dev, dtype=torch.float32)
            att_l = torch.zeros((), device=ref_dev, dtype=torch.float32)
            div_l = torch.zeros((), device=ref_dev, dtype=torch.float32)
            for l_i in range(n_p):
                k_l = pack.proto_keys[l_i]
                cos_a = anchor_h_dev[l_i] @ k_l.t()
                a_max_cur = cos_a.max(dim=0).values
                rep_m = torch.minimum(pack.tau[l_i], tau_target_dev[l_i]).unsqueeze(0) - 0.03
                rep_over = F.relu(cos_a - rep_m)
                rep_l = rep_l + rep_over.pow(2).mean() + 2.0 * rep_over.max(dim=0).values.pow(2).mean()

                cos_t = target_h_dev[l_i] @ k_l.t()
                k_top = max(1, cos_t.shape[0] // 4)
                top_t = torch.topk(cos_t, k=k_top, dim=0).values
                att_g = torch.maximum(
                    pack.tau[l_i] + 0.08,
                    a_max_cur + float(safety_margin) + 0.06,
                ).clamp(max=0.95).unsqueeze(0)
                att_l = att_l + F.relu(att_g - top_t).pow(2).mean()

                if experts_per_layer > 1 and diversity_weight > 0.0:
                    gram = k_l @ k_l.t()
                    div_l = div_l + F.relu(gram - torch.eye(experts_per_layer, device=ref_dev) - 0.35).pow(2).mean()

            nf = float(max(n_p, 1))
            loss = (
                nll
                + float(anchor_repulsion_weight) * (rep_l / nf)
                + float(target_attraction_weight) * (att_l / nf)
                + float(diversity_weight) * (div_l / nf)
            )
            loss.backward()
            nll_v = float(nll.item())
            rep_v = float((rep_l / nf).item())
            att_v = float((att_l / nf).item())
            del out, nll, rep_l, att_l, div_l, loss
            torch.nn.utils.clip_grad_norm_(plugin_mod.parameters(), 1.0)
            opt.step()
            main_step = step_i + 1

            if log_every > 0 and (main_step % log_every == 0 or main_step == 1 or main_step == n_main):
                print(
                    f"  [Qwen4 Plugin:{pack_id}] step {main_step}/{n_main} | nll={nll_v:.4f} "
                    f"| rep={rep_v:.5f} | att={att_v:.5f}",
                    flush=True,
                )
            # In sleep mode on few episodes, stop early once well-learned so `w_d` doesn't explode & cause repetition loops
            if str(mode) == "sleep" and main_step >= max(12, len(train_batches) * 4) and nll_v < 0.08 and rep_v < 1e-4:
                print(
                    f"  [Qwen4 Plugin:{pack_id}] Early-stopped sleep main at step {main_step}/{n_main} (nll={nll_v:.4f}) to prevent overfit residual explosion.",
                    flush=True,
                )
                break
            if ckpt_p is not None and save_every > 0 and (main_step % int(save_every) == 0) and main_step < n_main:
                _persist_ckpt("main", main_step, 0)
            if max_wall_hours > 0 and (time.time() - t_start) / 3600.0 >= float(max_wall_hours) and main_step < n_main:
                print(f"  [Wall-Clock] Reached {max_wall_hours}h during main phase; saving checkpoint & pausing cleanly.", flush=True)
                _persist_ckpt("main", main_step, 0)
                return _make_incomplete_report(main_step, 0)

        # 4. Dual-Precision Hard Dead-Zone Lock (`tau >= max_anchor_cos_all_precisions + safety_margin`)
        with torch.no_grad():
            anchor_h_fp32 = None
            if eff_bf16:
                wrapper.unmount_plugin(pack_id)
                anchor_h_fp32 = [t.to(ref_dev) for t in collect_qwen4_mlp_input_samples(wrapper, anchor_batches, max_per_layer=0, use_bf16=False)]

            final_proto = F.normalize(plugin_mod.proto_keys_raw, dim=-1, eps=1e-6)
            init_keys_dev = init_keys.to(device=ref_dev, dtype=torch.float32)
            sealed_mask = torch.zeros((n_p, experts_per_layer), device=ref_dev, dtype=torch.bool)

            for l_i in range(n_p):
                for e_i in range(experts_per_layer):
                    k_cur = final_proto[l_i, e_i]
                    a_cur = (anchor_h_dev[l_i] @ k_cur).max()
                    if anchor_h_fp32 is not None and anchor_h_fp32[l_i].numel() > 0:
                        a_cur = torch.maximum(a_cur, (anchor_h_fp32[l_i] @ k_cur).max())
                    t_cur_lock = float(torch.clamp(a_cur + float(safety_margin), min=float(tau_min)).item())
                    cur_hits = int(((target_h_dev[l_i] @ k_cur) > t_cur_lock).sum().item())

                    k_init = init_keys_dev[l_i, e_i]
                    a_init = (anchor_h_dev[l_i] @ k_init).max()
                    if anchor_h_fp32 is not None and anchor_h_fp32[l_i].numel() > 0:
                        a_init = torch.maximum(a_init, (anchor_h_fp32[l_i] @ k_init).max())
                    t_init_lock = float(torch.clamp(a_init + float(safety_margin), min=float(tau_min)).item())
                    init_hits = int(((target_h_dev[l_i] @ k_init) > t_init_lock).sum().item())

                    if cur_hits == 0 and init_hits > 0:
                        final_proto[l_i, e_i].copy_(k_init)

                plugin_mod.proto_keys_raw[l_i].copy_(final_proto[l_i])
                a_max = (anchor_h_dev[l_i] @ final_proto[l_i].t()).max(dim=0).values
                if anchor_h_fp32 is not None and anchor_h_fp32[l_i].numel() > 0:
                    a_max = torch.maximum(a_max, (anchor_h_fp32[l_i] @ final_proto[l_i].t()).max(dim=0).values)
                locked = torch.clamp(a_max + float(safety_margin), min=float(tau_min))
                insep = locked >= 0.995
                sealed_mask[l_i] = insep
                locked = torch.where(insep, torch.full_like(locked, 0.9999), locked)
                plugin_mod.tau_floor[l_i].copy_(locked)
                if bool(insep.any()):
                    plugin_mod.w_d.data[l_i, insep] = 0.0

        phase = "polish"
        polish_step = 0
        if ckpt_p is not None:
            _persist_ckpt("polish", main_step, 0)

    # 4b. Locked-Tau Polish (proto_keys & tau frozen -> adapt w_gu/w_d/alpha to exact locked dead-zone!)
    if phase == "polish":
        if n_polish > 0 and polish_step < n_polish:
            plugin_mod.proto_keys_raw.requires_grad_(False)
            opt_p = torch.optim.AdamW(
                [
                    {"params": [plugin_mod.w_gu, plugin_mod.w_d], "lr": float(lr) * 0.5, "weight_decay": 0.03},
                    {"params": [plugin_mod.alpha_raw], "lr": float(lr) * 0.35, "weight_decay": 0.0},
                ]
            )
            if loaded_ckpt is not None and loaded_ckpt.get("phase") == "polish" and loaded_ckpt.get("opt_polish_state_dict") is not None:
                try:
                    opt_p.load_state_dict(loaded_ckpt["opt_polish_state_dict"])
                except Exception as e:
                    print(f"  [Qwen4 Plugin:{pack_id}] Note: polish optimizer state not restored ({e}); continuing.", flush=True)

            for p_i in range(polish_step, n_polish):
                p_mult = _cosine_mult(p_i, n_polish, min_ratio=0.10, warmup_steps=0)
                opt_p.param_groups[0]["lr"] = float(lr) * 0.5 * p_mult
                opt_p.param_groups[1]["lr"] = float(lr) * 0.35 * p_mult
                opt_p.zero_grad(set_to_none=True)
                wrapper.mount_plugin(plugin_mod.to_pack())
                tb = train_batches[p_i % len(train_batches)]
                ids = tb["input_ids"].to(ref_dev)
                am = tb.get("attention_mask")
                am_d = am.to(ref_dev) if am is not None else None
                lm = tb.get("loss_mask", am)
                lm_d = lm.to(ref_dev) if lm is not None else None
                with amp_autocast(ref_dev, enabled=eff_bf16):
                    out = wrapper(ids, attention_mask=am_d, use_cache=False)
                nll_p = _compute_masked_causal_nll(out.logits, ids, lm_d)
                nll_p_v = float(nll_p.item())
                nll_p.backward()
                del out, nll_p
                torch.nn.utils.clip_grad_norm_([plugin_mod.w_gu, plugin_mod.w_d, plugin_mod.alpha_raw], 1.0)
                opt_p.step()
                with torch.no_grad():
                    for l_i in range(n_p):
                        if bool(sealed_mask[l_i].any()):
                            plugin_mod.w_d.data[l_i, sealed_mask[l_i]] = 0.0
                polish_step = p_i + 1
                if str(mode) == "sleep" and polish_step >= max(4, len(train_batches) * 2) and nll_p_v < 0.08:
                    break
                if ckpt_p is not None and save_every > 0 and (polish_step % int(save_every) == 0) and polish_step < n_polish:
                    _persist_ckpt("polish", main_step, polish_step)
                if max_wall_hours > 0 and (time.time() - t_start) / 3600.0 >= float(max_wall_hours) and polish_step < n_polish:
                    print(f"  [Wall-Clock] Reached {max_wall_hours}h during polish phase; saving checkpoint & pausing cleanly.", flush=True)
                    _persist_ckpt("polish", main_step, polish_step)
                    return _make_incomplete_report(main_step, polish_step)

        phase = "done"
        if ckpt_p is not None:
            _persist_ckpt("done", main_step, polish_step)

    # 5. Final Gate 5 Verification (per-batch unmounted-vs-mounted diff -> 0 GB RAM bloat + exact 0.0 drift!)
    with torch.no_grad():
        final_pack = Qwen4PluginPack(
            pack_id=pack_id,
            layer_indices=plug_layers,
            proto_keys=F.normalize(plugin_mod.proto_keys_raw, dim=-1, eps=1e-6).detach().clone(),
            tau=plugin_mod.tau_floor.detach().clone(),
            alpha=(F.softplus(plugin_mod.alpha_raw) + 0.1).detach().clone(),
            w_gu=plugin_mod.w_gu.detach().clone(),
            w_d=plugin_mod.w_d.detach().clone(),
        )
        max_drift = 0.0
        for ab in anchor_batches:
            ids = ab["input_ids"].to(ref_dev)
            am = ab.get("attention_mask")
            am_d = am.to(ref_dev) if am is not None else None
            wrapper.unmount_plugin(pack_id)
            with amp_autocast(ref_dev, enabled=eff_bf16):
                base_log = wrapper(ids, attention_mask=am_d, use_cache=False).logits.detach().float()
            wrapper.mount_plugin(final_pack)
            with amp_autocast(ref_dev, enabled=eff_bf16):
                cur_log = wrapper(ids, attention_mask=am_d, use_cache=False).logits.detach().float()
            d_val = float((cur_log - base_log).abs().max().item())
            if d_val > max_drift:
                max_drift = d_val

        wrapper.mount_plugin(final_pack)
        train_nll_after = evaluate_batches_nll(wrapper, calib_train_batches, use_bf16=eff_bf16)
        val_nll_after = evaluate_batches_nll(wrapper, val_batches, use_bf16=eff_bf16) if val_batches else None

        a_hits = a_tot = t_hits = t_tot = active_layers = 0
        for l_i in range(n_p):
            k_l = final_pack.proto_keys[l_i]
            t_l = final_pack.tau[l_i].unsqueeze(0)
            ca = anchor_h_dev[l_i] @ k_l.t()
            a_hits += int((ca > t_l).sum().item())
            a_tot += int(ca.numel())
            ct = target_h_dev[l_i] @ k_l.t()
            th_act = int((ct > t_l).sum().item())
            t_hits += th_act
            t_tot += int(ct.numel())
            if th_act > 0 and float(final_pack.w_d[l_i].abs().max().item()) > 0.0:
                active_layers += 1

    val_gain = (float(val_nll_before - val_nll_after) if (val_nll_before is not None and val_nll_after is not None) else None)
    passed_gain = bool((val_gain > 0.0) if val_gain is not None else (train_nll_before - train_nll_after > 0.0))
    report = Qwen4PluginReport(
        pack_id=pack_id,
        mode=str(mode),
        steps=n_main,
        polish_steps=n_polish,
        n_hooked_layers=n_p,
        experts_per_layer=int(experts_per_layer),
        hidden_dim=int(hidden_dim),
        plugin_params=final_pack.num_parameters(),
        active_layers=active_layers,
        train_nll_before=float(train_nll_before),
        train_nll_after=float(train_nll_after),
        val_nll_before=float(val_nll_before) if val_nll_before is not None else None,
        val_nll_after=float(val_nll_after) if val_nll_after is not None else None,
        val_nll_gain=val_gain,
        anchor_max_logit_drift=float(max_drift),
        anchor_active_rate=float(a_hits) / float(max(a_tot, 1)),
        target_active_rate=float(t_hits) / float(max(t_tot, 1)),
        passed_zero_drift=bool(max_drift < 1e-5 and a_hits == 0),
        passed_gain=passed_gain,
        base_arch_fingerprint=wrapper.info.arch_fingerprint(),
        completed=True,
        resumed_from_step=resumed_from_step,
    )
    return final_pack, report


# ---------------------------------------------------------------------------
# 6. T0 Pillar 4: Glass-Box Session, Surprise Heartbeat & Causal Citation Check
# ---------------------------------------------------------------------------


@dataclass
class GlassBoxStepEvent:
    """Mechanistically faithful per-token telemetry emitted by `GlassBoxSession`."""

    step: int
    token_id: int
    token_text: str
    surprise_nats: float
    surprise_z: float
    heartbeat_bpm: float
    plugin_activations: dict[str, float]
    episodic_slot: Optional[int] = None
    episodic_prob: float = 0.0
    episodic_sink_prob: float = 1.0
    episodic_source: Optional[str] = None
    episodic_snippet: Optional[str] = None
    episodic_overwritten_prev: Optional[str] = None
    episodic_causal_kl: Optional[float] = None
    abstention_warning: bool = False


def format_qwen4_chat_prompt(
    tokenizer: Any,
    prompt: str,
    *,
    enable_thinking: bool = False,
    system_prompt: Optional[str] = None,
    force_legacy: bool = False,
    history: Optional[Sequence[tuple[str, str]]] = None,
) -> tuple[str, str]:
    """Format a user prompt (plus optional L1 multi-turn history) with the tokenizer's native chat template.

    Returns `(formatted_prompt, prompt_format_tag)` so training (`tokenize_qa_batches`), plugin
    safetensors metadata, and `GlassBoxSession` inference stay 100% token-for-token aligned:
      - `"chatml_no_think"` / `"chatml_think"`: HF `apply_chat_template(..., enable_thinking=...)`
      - `"chat_template"`: HF `apply_chat_template(...)` without `enable_thinking` parameter
      - `"legacy_user_assistant"`: `"User: {prompt}\\nAssistant: "` fallback for base/stub tokenizers
      - `"raw"`: empty prompt
    """
    p_clean = str(prompt).strip()
    if not p_clean:
        return "", "raw"
    hist_pairs = [(str(u).strip(), str(a).strip()) for u, a in (history or ()) if str(u).strip()]
    if not force_legacy and hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        messages: list[dict[str, str]] = []
        if system_prompt and str(system_prompt).strip():
            messages.append({"role": "system", "content": str(system_prompt).strip()})
        for u_h, a_h in hist_pairs:
            messages.append({"role": "user", "content": u_h})
            if a_h:
                messages.append({"role": "assistant", "content": a_h})
        messages.append({"role": "user", "content": p_clean})
        try:
            txt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=bool(enable_thinking),
            )
            return str(txt), ("chatml_think" if enable_thinking else "chatml_no_think")
        except TypeError:
            try:
                txt = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                return str(txt), "chat_template"
            except Exception:
                pass
        except Exception:
            pass
    if hist_pairs:
        hist_txt = "\n".join(f"User: {u_h}\nAssistant: {a_h}" for u_h, a_h in hist_pairs)
        return f"{hist_txt}\nUser: {p_clean}\nAssistant: ", "legacy_user_assistant"
    return f"User: {p_clean}\nAssistant: ", "legacy_user_assistant"


def collect_stop_token_ids(tokenizer: Any, base_model: Optional[nn.Module] = None) -> set[int]:
    """Collect all valid EOS / ChatML stop token IDs (`eos_token_id`, `<|im_end|>`, `<|endoftext|>`)."""
    stop_ids: set[int] = set()

    def _add(val: Any) -> None:
        if val is None:
            return
        if isinstance(val, (list, tuple, set)):
            for v in val:
                _add(v)
        elif isinstance(val, int) and val >= 0:
            stop_ids.add(int(val))

    _add(getattr(tokenizer, "eos_token_id", None))
    if base_model is not None:
        gen_cfg = getattr(base_model, "generation_config", None)
        if gen_cfg is not None:
            _add(getattr(gen_cfg, "eos_token_id", None))
        cfg = getattr(base_model, "config", None)
        if cfg is not None:
            _add(getattr(cfg, "eos_token_id", None))

    unk_id = getattr(tokenizer, "unk_token_id", None)
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        for special_tok in ("<|im_end|>", "<|endoftext|>"):
            try:
                tid = tokenizer.convert_tokens_to_ids(special_tok)
                if isinstance(tid, int) and tid >= 0 and (unk_id is None or tid != unk_id):
                    stop_ids.add(int(tid))
            except Exception:
                pass
    return stop_ids


@dataclass
class Qwen4SleepEpisode:
    """Single daytime episode queued in `Qwen4SleepReplayRing` for offline sleep consolidation."""

    episode_id: str
    prompt: str
    response: str
    peak_surprise_z: float = 0.0
    reason: str = "pinned"  # "sidecar_grounded" | "high_surprise" | "pinned" | "teaching_qa"
    pinned: bool = False
    consolidated: bool = False
    night_id: int = 0
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Qwen4SleepEpisode":
        return cls(
            episode_id=str(d["episode_id"]),
            prompt=str(d["prompt"]),
            response=str(d["response"]),
            peak_surprise_z=float(d.get("peak_surprise_z", 0.0)),
            reason=str(d.get("reason", "pinned")),
            pinned=bool(d.get("pinned", False)),
            consolidated=bool(d.get("consolidated", False)),
            night_id=int(d.get("night_id", 0)),
            created_at=float(d.get("created_at", 0.0)),
        )


def _strip_think_tags(text: str) -> str:
    """Remove `<think>...</think>` blocks so sleep compiles clean System-1 answers, not chain-of-thought."""
    s = str(text or "").strip()
    while "<think>" in s and "</think>" in s:
        a = s.find("<think>")
        b = s.find("</think>", a)
        if b < 0:
            break
        s = (s[:a] + s[b + len("</think>") :]).strip()
    if s.startswith("<think>"):
        return ""
    return s.strip()


def _is_repetitive_garbage(text: str) -> bool:
    """Detect degenerate repetition loops (e.g. `the light of the sun, ...` or `Zn, Cu, Fe, ...`) before sleep capture."""
    s = str(text or "").strip()
    if len(s) < 24:
        return False
    # Check character-level n-gram repetition (catches CJK loops like `的"光"的"光"的"光"` too!)
    n_c = 5
    if len(s) >= 24:
        chunks = [s[i : i + n_c] for i in range(0, len(s) - n_c + 1, 2)]
        if len(chunks) >= 8 and (len(set(chunks)) / float(len(chunks))) < 0.48:
            return True
    words = s.lower().split()
    if len(words) >= 12:
        trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
        if trigrams and (len(set(trigrams)) / float(len(trigrams))) < 0.55:
            return True
    return False


_REFUSAL_MARKERS: tuple[str, ...] = (
    "i cannot provide",
    "i do not have access",
    "i don't have access",
    "do not mention",
    "no information regarding",
    "cannot confirm",
    "i am an ai assistant",
    "as an ai",
)


class Qwen4SleepReplayRing:
    """Persistent Daytime Capture -> Nighttime Multi-Night Compaction Ring for Qwen3.5/Qwen4 Grafting."""

    def __init__(self, ring_path: Optional[str | Path] = None, *, max_episodes: int = 128) -> None:
        self.ring_path: Optional[Path] = Path(ring_path) if ring_path is not None else None
        self.max_episodes = max(4, int(max_episodes))
        self.episodes: list[Qwen4SleepEpisode] = []
        self.nights_completed: int = 0
        if self.ring_path is not None and self.ring_path.is_file():
            self._load()

    def _load(self) -> None:
        assert self.ring_path is not None
        loaded: list[Qwen4SleepEpisode] = []
        max_night = 0
        with self.ring_path.open("r", encoding="utf-8", newline="\n") as f:
            for ln in f:
                s = ln.strip()
                if not s:
                    continue
                try:
                    ep = Qwen4SleepEpisode.from_dict(json.loads(s))
                    loaded.append(ep)
                    if ep.night_id > max_night:
                        max_night = ep.night_id
                except Exception:
                    continue
        self.episodes = loaded[-self.max_episodes :]
        self.nights_completed = max_night

    def _save(self) -> None:
        if self.ring_path is None:
            return
        lines = [
            json.dumps(ep.to_dict(), ensure_ascii=False, separators=(",", ":"))
            .replace("\u2028", "\\u2028")
            .replace("\u2029", "\\u2029")
            for ep in self.episodes
        ]
        atomic_write_text("\n".join(lines) + ("\n" if lines else ""), self.ring_path)

    @staticmethod
    def make_episode_id(prompt: str) -> str:
        norm = " ".join(str(prompt).strip().lower().split())
        return hashlib.blake2b(norm.encode("utf-8", errors="ignore"), digest_size=6).hexdigest()

    def add_episode(
        self,
        prompt: str,
        response: str,
        *,
        peak_surprise_z: float = 0.0,
        reason: str = "pinned",
        pinned: bool = False,
    ) -> Optional[Qwen4SleepEpisode]:
        p_c = str(prompt).strip()
        r_c = _strip_think_tags(response)
        if not p_c or not r_c:
            return None
        eid = self.make_episode_id(p_c)
        ep = Qwen4SleepEpisode(
            episode_id=eid,
            prompt=p_c,
            response=r_c,
            peak_surprise_z=float(peak_surprise_z),
            reason=str(reason),
            pinned=bool(pinned),
            consolidated=False,
            night_id=self.nights_completed,
            created_at=time.time(),
        )
        # Overwrite any existing episode for the exact same prompt so updated facts cleanly supersede stale ones
        for i, prev in enumerate(self.episodes):
            if prev.episode_id == eid:
                ep.pinned = bool(ep.pinned or prev.pinned)
                self.episodes[i] = ep
                self._save()
                return ep
        self.episodes.append(ep)
        while len(self.episodes) > self.max_episodes:
            evict_i = next((i for i, x in enumerate(self.episodes) if not x.pinned and x.consolidated), None)
            if evict_i is None:
                evict_i = next((i for i, x in enumerate(self.episodes) if not x.pinned), 0)
            self.episodes.pop(evict_i)
        self._save()
        return ep

    def select_for_compaction(self, max_episodes: int = 48) -> list[Qwen4SleepEpisode]:
        """Return ALL unconsolidated episodes + prior consolidated episodes for anti-forgetting multi-night compaction."""
        pending = [e for e in self.episodes if not e.consolidated]
        prior = [e for e in self.episodes if e.consolidated]
        # Keep all pinned + newest episodes within cap
        prior.sort(key=lambda e: (1 if e.pinned else 0, e.night_id, e.created_at), reverse=True)
        chosen = pending + prior[: max(0, int(max_episodes) - len(pending))]
        return chosen

    def mark_consolidated(self, episode_ids: Sequence[str]) -> int:
        id_set = set(episode_ids)
        self.nights_completed += 1
        n_marked = 0
        for ep in self.episodes:
            if ep.episode_id in id_set:
                ep.consolidated = True
                ep.night_id = self.nights_completed
                n_marked += 1
        self._save()
        return n_marked

    def clear(self) -> None:
        self.episodes.clear()
        self.nights_completed = 0
        self._save()

    def stats(self) -> dict[str, Any]:
        n_pend = sum(1 for e in self.episodes if not e.consolidated)
        n_cons = sum(1 for e in self.episodes if e.consolidated)
        n_pin = sum(1 for e in self.episodes if e.pinned)
        return {
            "total": len(self.episodes),
            "pending": n_pend,
            "consolidated": n_cons,
            "pinned": n_pin,
            "nights_completed": self.nights_completed,
            "ring_path": str(self.ring_path) if self.ring_path is not None else None,
        }


_BUILTIN_SLEEP_ANCHORS: tuple[dict[str, str], ...] = (
    {
        "prompt": "Write a clean Python function to merge overlapping intervals.",
        "response": (
            "def merge_intervals(intervals):\n"
            "    if not intervals:\n"
            "        return []\n"
            "    intervals.sort(key=lambda x: x[0])\n"
            "    merged = [intervals[0]]\n"
            "    for s, e in intervals[1:]:\n"
            "        if s <= merged[-1][1]:\n"
            "            merged[-1][1] = max(merged[-1][1], e)\n"
            "        else:\n"
            "            merged.append([s, e])\n"
            "    return merged"
        ),
    },
    {
        "prompt": "Write a SQL query to find the top 3 customers by total spend.",
        "response": "SELECT customer_id, SUM(amount) AS total_spend FROM orders GROUP BY customer_id ORDER BY total_spend DESC LIMIT 3;",
    },
    {
        "prompt": "Explain binary search time complexity on a sorted array of N elements.",
        "response": "Binary search halves the remaining interval on each step, running in O(log N) worst-case time and O(1) extra space.",
    },
    {
        "prompt": "What is the quorum size for a 5-node Raft consensus cluster?",
        "response": "For N = 5 nodes, the majority quorum is floor(5/2) + 1 = 3 healthy nodes.",
    },
    {
        "prompt": "How do you avoid mutable default argument bugs in Python?",
        "response": "Use None as the default value and allocate a fresh list or dict inside the function body when the parameter is None.",
    },
    {
        "prompt": "Why does TCP slow start double the congestion window per RTT?",
        "response": "Exponential growth rapidly probes available link bandwidth until hitting ssthresh or observing packet loss.",
    },
)


def _tokenize_qwen4_qa_rows(
    rows: Sequence[dict[str, Any]],
    tokenizer: Any,
    *,
    batch_size: int = 2,
    max_seq_len: int = 384,
    max_batches: Optional[int] = None,
    force_legacy_prompt: bool = False,
) -> tuple[list[dict[str, torch.Tensor]], str]:
    """Self-contained QA batch builder for in-session sleep consolidation (matches `train_qwen4_t0.py`)."""
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0) or 0
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, (list, tuple)):
        eos_id = eos_id[0] if eos_id else None
    _, fmt_tag = format_qwen4_chat_prompt(tokenizer, "probe", enable_thinking=False, force_legacy=force_legacy_prompt)

    encoded: list[tuple[list[int], list[float]]] = []
    for r in rows:
        p = str(r.get("prompt", "")).strip()
        resp = str(r.get("response", "")).strip()
        if not resp:
            continue
        p_txt, _ = format_qwen4_chat_prompt(tokenizer, p, enable_thinking=False, force_legacy=force_legacy_prompt)
        p_ids = tokenizer(p_txt, add_special_tokens=False)["input_ids"] if p_txt else []
        r_ids = tokenizer(resp, add_special_tokens=False)["input_ids"]
        if eos_id is not None:
            r_ids = r_ids + [int(eos_id)]
        if len(p_ids) + len(r_ids) > max_seq_len:
            keep_r = min(len(r_ids), max(32, max_seq_len // 2))
            r_ids = r_ids[:keep_r]
            keep_p = max(0, max_seq_len - len(r_ids))
            p_ids = p_ids[-keep_p:] if keep_p > 0 else []
        full_ids = p_ids + r_ids
        if len(full_ids) < 2:
            continue
        mask = ([0.0] * len(p_ids) + [1.0] * len(r_ids)) if p_ids else ([1.0] * len(full_ids))
        encoded.append((full_ids, mask))

    batches: list[dict[str, torch.Tensor]] = []
    bs = max(1, int(batch_size))
    for i in range(0, len(encoded), bs):
        if max_batches is not None and len(batches) >= int(max_batches):
            break
        chunk = encoded[i : i + bs]
        max_l = max(len(ids) for ids, _ in chunk)
        ids_t = torch.full((len(chunk), max_l), int(pad_id), dtype=torch.long)
        am_t = torch.zeros((len(chunk), max_l), dtype=torch.long)
        lm_t = torch.zeros((len(chunk), max_l), dtype=torch.float32)
        for b_i, (ids, msk) in enumerate(chunk):
            L = len(ids)
            ids_t[b_i, :L] = torch.tensor(ids, dtype=torch.long)
            am_t[b_i, :L] = 1
            lm_t[b_i, :L] = torch.tensor(msk, dtype=torch.float32)
        batches.append({"input_ids": ids_t, "attention_mask": am_t, "loss_mask": lm_t})
    return batches, fmt_tag


def consolidate_qwen4_sleep_ring(
    session: "GlassBoxSession",
    *,
    pack_id: str = "personal_sleep",
    out_plugin: Optional[str | Path] = None,
    anchors_jsonl: Optional[str | Path] = None,
    anchor_batches_limit: int = 24,
    steps: int = 45,
    polish_steps: int = 15,
    experts_per_layer: int = 2,
    hidden_dim: int = 128,
    lr: float = 1.2e-3,
    batch_size: int = 2,
    max_seq_len: int = 384,
    safety_margin: float = 0.04,
    clear_short_term_memory: bool = True,
    use_bf16: Optional[bool] = None,
    log_every: int = 15,
) -> tuple[Optional[Qwen4PluginPack], dict[str, Any]]:
    """Run in-session Milestone 2 offline sleep consolidation on `session.sleep_ring`!

    Reuses the already-loaded frozen `session.wrapper` (zero duplicate GPU model load!), isolates
    sibling plugins during training, enforces Gate 5 exact `0.0` drift, hot-mounts the refreshed
    `personal_sleep` pack, restores fast KV-cached inference (`gradient_checkpointing_disable`), and
    optionally wipes short-term episodic/Sidecar working memory to verify consolidated recall.
    """
    ring = session.sleep_ring
    if ring is None:
        raise RuntimeError("GlassBoxSession has no `sleep_ring` attached.")
    episodes = ring.select_for_compaction(max_episodes=48)
    if not episodes:
        raise ValueError("SleepReplayRing is empty — capture or pin at least 1 daytime episode before sleeping.")

    train_rows = [{"prompt": ep.prompt, "response": ep.response} for ep in episodes]
    anchor_rows: list[dict[str, Any]] = []
    if anchors_jsonl is not None and Path(anchors_jsonl).is_file():
        with Path(anchors_jsonl).open("r", encoding="utf-8", newline="\n") as f:
            for ln in f:
                s = ln.strip()
                if not s:
                    continue
                try:
                    anchor_rows.append(json.loads(s))
                except Exception:
                    continue
    if not anchor_rows:
        anchor_rows = list(_BUILTIN_SLEEP_ANCHORS)

    train_batches, prompt_fmt = _tokenize_qwen4_qa_rows(
        train_rows, session.tokenizer, batch_size=batch_size, max_seq_len=max_seq_len
    )
    anchor_batches, _ = _tokenize_qwen4_qa_rows(
        anchor_rows,
        session.tokenizer,
        batch_size=batch_size,
        max_seq_len=min(384, max_seq_len),
        max_batches=anchor_batches_limit,
    )

    wrapper = session.wrapper
    # Snapshot & temporarily isolate sibling plugins and episodic bank so calibration runs strictly on clean frozen base!
    sibling_packs = {pid: pk for pid, pk in wrapper._mounted_packs.items() if pid != pack_id}
    prev_self_pack = wrapper._mounted_packs.get(pack_id)
    ep_bak = wrapper.episodic_bank
    wrapper.episodic_bank = None
    for pid in list(wrapper._mounted_packs.keys()):
        wrapper.unmount_plugin(pid)

    pack: Optional[Qwen4PluginPack] = None
    summary: dict[str, Any] = {}
    need_clear_short_term = False
    try:
        cand_pack, report = train_qwen4_plugin(
            wrapper,
            pack_id=pack_id,
            train_batches=train_batches,
            anchor_batches=anchor_batches,
            mode="sleep",
            steps=int(steps),
            polish_steps=int(polish_steps),
            experts_per_layer=int(experts_per_layer),
            hidden_dim=int(hidden_dim),
            lr=float(lr),
            safety_margin=float(safety_margin),
            use_bf16=use_bf16,
            log_every=log_every,
            prompt_format=prompt_fmt,
        )
        summary = {
            **report.to_dict(),
            "prompt_format": prompt_fmt,
            "episodes_compacted": len(episodes),
            "pending_before": sum(1 for e in episodes if not e.consolidated),
            "saved": False,
            "out_plugin": str(out_plugin) if out_plugin is not None else None,
        }
        if report.passed_zero_drift:
            pack = cand_pack
            wrapper.mount_plugin(pack)
            if out_plugin is not None:
                save_qwen4_plugin_safetensors(
                    pack,
                    out_plugin,
                    backbone_info=wrapper.info,
                    save_dtype=torch.bfloat16,
                    metadata={
                        "mode": "sleep",
                        "prompt_format": prompt_fmt,
                        "episodes_compacted": str(len(episodes)),
                        "nights_completed": str(ring.nights_completed + 1),
                        "train_nll_before": f"{report.train_nll_before:.5f}",
                        "train_nll_after": f"{report.train_nll_after:.5f}",
                        "anchor_max_logit_drift": f"{report.anchor_max_logit_drift:.3e}",
                    },
                )
                summary["saved"] = True
            ring.mark_consolidated([ep.episode_id for ep in episodes])
            summary["nights_completed"] = ring.nights_completed
            need_clear_short_term = bool(clear_short_term_memory)
        else:
            # Keep previous valid sleep pack untouched on Gate 5 rejection
            wrapper.unmount_plugin(pack_id)
            if prev_self_pack is not None:
                wrapper.mount_plugin(prev_self_pack)
    finally:
        # Restore episodic bank FIRST so `session.reset_episodic_memory()` genuinely clears `ep_state` & `sidecar`!
        wrapper.episodic_bank = ep_bak
        if need_clear_short_term:
            session.reset_episodic_memory()
            summary["short_term_memory_cleared"] = True
        for sid, spk in sibling_packs.items():
            wrapper.mount_plugin(spk)
        for ck_tgt in (
            wrapper.base_model,
            getattr(getattr(wrapper.base_model, "model", None), "language_model", None),
        ):
            if ck_tgt is not None and hasattr(ck_tgt, "gradient_checkpointing_disable"):
                try:
                    ck_tgt.gradient_checkpointing_disable()
                except Exception:
                    pass
        wrapper.base_model.eval()
        wrapper.clear_forward_cache()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return pack, summary


_EN_CENTERING_PROBES: tuple[str, ...] = (
    # Science & encyclopedia
    "The weather forecast predicts mild rain across coastal areas tomorrow afternoon.",
    "Water boils at 100 degrees Celsius under standard sea-level atmospheric pressure.",
    # Programming & technical prompts (prevents code queries from drifting into a shared non-encyclopedia cone!)
    "Write a SQL query to aggregate monthly sales totals by region.",
    "Implement a hash table with linear probing and dynamic resizing in C++.",
    "Use Python to parse a CSV file and filter rows with missing timestamps.",
    # Everyday personal & conversational statements / questions
    "My neighbor adopted a golden retriever puppy from the shelter last weekend.",
    "Where did I leave my umbrella after the afternoon meeting yesterday?",
    "I bought a box of matcha cookies and two bottles of milk at the supermarket.",
    # General trivia & civic life
    "Paris is the capital of France and is famous for its museums and architecture.",
    "High-speed trains connect the northern harbor with the southern valley in two hours.",
)

# Exact parallel translations of `_EN_CENTERING_PROBES` so `mu_en` and `mu_zh` span identical
# registers (science + coding + daily chat + trivia) while isolating pure language shift.
_ZH_CENTERING_PROBES: tuple[str, ...] = (
    "今天下午沿海地区预计有小雨，气温变化比较平稳。",
    "标准大气压下水的沸点是摄氏一百度。",
    "写一条 SQL 查询语句，按地区汇总每个月的销售总额。",
    "用 C++ 实现一个支持线性探测和动态扩容的哈希表。",
    "用 Python 解析一个 CSV 文件并过滤掉缺少时间戳的行。",
    "我邻居上周末从收容所领养了一只金毛幼犬。",
    "昨天下午开完会后我把雨伞落在哪里了？",
    "我昨天在超市买了一盒抹茶饼干和两瓶牛奶。",
    "巴黎是法国的首都，以博物馆和建筑闻名。",
    "高速列车两个小时就能把北部港口和南部山谷连接起来。",
)


_GROUNDING_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "have", "has", "had", "was", "were",
        "are", "not", "but", "you", "your", "our", "their", "his", "her", "its", "can", "will",
        "would", "could", "should", "about", "into", "over", "after", "before", "based", "note",
        "notes", "user", "question", "answer", "here", "there", "where", "when", "what", "which",
        "who", "how", "why", "also", "just", "only", "very", "more", "some", "any", "all", "one",
        "two", "use", "uses", "used", "using", "new", "get", "set", "call", "called", "name",
        "named", "say", "said", "like", "make", "made", "each", "once", "then", "than", "them",
        "they", "she", "him", "out", "now", "way", "may", "own",
    }
)


def _answer_uses_sidecar(prompt: str, answer: str, sidecar_hits: Sequence[dict[str, Any]]) -> bool:
    """Verify the model's answer genuinely draws from retrieved sidecar text (prevents false-positive sleep pollution)."""
    if not sidecar_hits:
        return False
    # Strong multi-keyword lexical hits (overlap >= 2) are already tightly grounded to the query entity
    if max(int(h.get("overlap", 0)) for h in sidecar_hits) >= 2:
        return True
    # Require >=3-char content tokens OR alphanumeric codes containing a digit (e.g. "B4", "9443", "7") so 2-char words like "it" never false-match!
    tok_pat = r"(?:[A-Za-z0-9_]*\d[A-Za-z0-9_]*|[A-Za-z_]{3,})"
    p_toks = {t.lower() for t in re.findall(tok_pat, str(prompt))}
    a_toks = {t.lower() for t in re.findall(tok_pat, str(answer))}
    h_toks: set[str] = set()
    for h in sidecar_hits:
        h_toks.update(t.lower() for t in re.findall(tok_pat, str(h.get("text", ""))))
    novel_ascii = (h_toks - p_toks - _GROUNDING_STOPWORDS) & a_toks
    if novel_ascii:
        return True
    # Also check CJK 2-grams present in both retrieved note and answer (but not already in the question)
    p_zh = str(prompt)
    a_zh = str(answer)
    for h in sidecar_hits:
        for seq in re.findall(r"[\u4e00-\u9fff]{2,}", str(h.get("text", ""))):
            for i in range(len(seq) - 1):
                bg = seq[i : i + 2]
                if bg not in p_zh and bg in a_zh:
                    return True
    return False


class _EarlyStopMidpoint(Exception):
    """Internal control-flow sentinel to short-circuit forward pass right after midpoint layer `h_mid`."""


def _cjk_language_alpha(text: str) -> float:
    """Return smooth blend weight in `[0.0, 1.0]` indicating Chinese/CJK share for per-language centering."""
    s = str(text)
    if not s:
        return 0.0
    n_cjk = sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff")
    return float(min(1.0, (n_cjk * 2.5) / max(len(s), 1)))


class GlassBoxSession:
    """Interactive O(1) Glass-Box Session with Surprise Heartbeat, Episodic Provenance & Plugin Attribution."""

    def __init__(
        self,
        wrapper: DCPA_Qwen4_GraftWrapper,
        tokenizer: Any,
        *,
        surprise_ema_init: float = 2.2,
        surprise_std_init: float = 1.4,
        enable_sidecar_recall: bool = True,
        enable_semantic_index: bool = True,
        semantic_min_sim: float = 0.24,
        semantic_min_z: float = 1.8,
        archive_db_path: Optional[str | Path] = None,
        sleep_ring: Optional[Qwen4SleepReplayRing] = None,
        auto_capture_sleep: bool = True,
        sleep_capture_z_threshold: float = 1.6,
        multi_turn: bool = False,
        l1_window_turns: int = 4,
        semantic_encoder: Optional[Any] = None,
        spectral_whitener: Optional[Any] = None,
    ) -> None:
        self.wrapper = wrapper
        self.tokenizer = tokenizer
        self.semantic_encoder = semantic_encoder
        self.spectral_whitener = spectral_whitener
        self.s_ema = float(surprise_ema_init)
        self.s_std = float(surprise_std_init)
        self.ep_state: Optional[Qwen4EpisodicState] = (
            wrapper.episodic_bank.init_state(batch_size=1) if wrapper.episodic_bank is not None else None
        )
        self.sidecar: Optional[EpisodicMetadataSidecar] = (
            EpisodicMetadataSidecar(wrapper.episodic_bank.n_slots) if wrapper.episodic_bank is not None else None
        )
        self.archive: Any = None
        self._archive_sources: dict[int, str] = {}
        self._archive_seen_hashes: set[str] = set()
        self._source_full_texts: dict[str, list[str]] = {}
        self.enable_semantic_index: bool = bool(enable_semantic_index)
        self.semantic_min_sim: float = float(semantic_min_sim)
        self.semantic_min_z: float = float(semantic_min_z)
        self._cpu_vec_tids: list[int] = []
        self._cpu_vecs_fp16: list[torch.Tensor] = []  # Strictly Host CPU RAM (0 B GPU VRAM!)
        self._cpu_vec_zh_alpha: list[float] = []
        self._cpu_vec_texts: dict[int, str] = {}
        self._bg_mu_en_cpu: Optional[torch.Tensor] = None
        self._bg_mu_zh_cpu: Optional[torch.Tensor] = None
        self._bg_probe_units_cpu: Optional[torch.Tensor] = None  # [M, D] centered unit probes for z-score noise floor
        if enable_sidecar_recall:
            try:
                from dcpa.episodic_archive_v6 import ZeroVramEpisodicArchive

                self.archive = ZeroVramEpisodicArchive(db_path=archive_db_path)
            except Exception:
                self.archive = None
        self.sleep_ring: Optional[Qwen4SleepReplayRing] = sleep_ring
        self.auto_capture_sleep: bool = bool(auto_capture_sleep)
        self.sleep_capture_z_threshold: float = float(sleep_capture_z_threshold)
        self.multi_turn: bool = bool(multi_turn)
        self.l1_window_turns: int = max(1, int(l1_window_turns))
        self.chat_history: list[tuple[int, str, str]] = []  # Active L1 sliding window: [(turn_num, user, assistant)]
        self._turn_counter: int = 0
        self.last_turn: Optional[tuple[str, str, float]] = None
        self.total_tokens_seen: int = 0
        self.last_generation_meta: dict[str, Any] = {}

    def pin_last_turn_to_sleep(self) -> Optional[Qwen4SleepEpisode]:
        """Explicitly pin the previous `(prompt, response)` turn into `self.sleep_ring`."""
        if self.sleep_ring is None or self.last_turn is None:
            return None
        p, r, pz = self.last_turn
        return self.sleep_ring.add_episode(p, r, peak_surprise_z=pz, reason="pinned", pinned=True)

    def add_sleep_fact(self, prompt: str, response: str, *, pinned: bool = True) -> Optional[Qwen4SleepEpisode]:
        """Directly add a `Q => A` teaching pair into `self.sleep_ring`."""
        if self.sleep_ring is None:
            return None
        return self.sleep_ring.add_episode(prompt, response, peak_surprise_z=2.5, reason="teaching_qa", pinned=pinned)

    def reset_episodic_memory(self) -> None:
        if self.wrapper.episodic_bank is not None:
            self.ep_state = self.wrapper.episodic_bank.init_state(batch_size=1)
            self.sidecar = EpisodicMetadataSidecar(self.wrapper.episodic_bank.n_slots)
        if self.archive is not None:
            self.archive.clear()
        self._archive_sources.clear()
        self._archive_seen_hashes.clear()
        self._source_full_texts.clear()
        self._cpu_vec_tids.clear()
        self._cpu_vecs_fp16.clear()
        self._cpu_vec_zh_alpha.clear()
        self._cpu_vec_texts.clear()
        self.chat_history.clear()
        self._turn_counter = 0
        self.total_tokens_seen = 0

    @staticmethod
    def _format_spilled_turn(user_text: str, assistant_text: str) -> str:
        """Format an evicted L1 dialogue turn into a concise <=380-char episode for L3 0-VRAM CPU archiving."""
        u = str(user_text).strip()
        a = _strip_think_tags(str(assistant_text)).strip()
        if not u:
            return ""
        a_low = a.lower()
        skip_a = (
            not a
            or "```" in a
            or _is_repetitive_garbage(a)
            or any(m in a_low for m in _REFUSAL_MARKERS)
        )
        if skip_a:
            return f"User: {u[:340]}"
        return f"User: {u[:210]} | Assistant: {a[:140]}"

    @staticmethod
    def _pool_midpoint_hidden(h_mid: torch.Tensor) -> torch.Tensor:
        """Position-weighted causal mean pooling of `h_mid` (`[1, T, D]` or `[T, D]`) -> `[D]` FP32 CPU."""
        h2 = h_mid[0] if h_mid.ndim == 3 else h_mid
        h_f = h2.detach().float()
        T = int(h_f.shape[0])
        if T <= 1:
            return h_f.mean(dim=0).cpu()
        w = torch.linspace(0.4, 1.6, steps=T, device=h_f.device, dtype=torch.float32)
        w = w / w.sum().clamp_min(1e-6)
        return (h_f * w.unsqueeze(-1)).sum(dim=0).cpu()

    @torch.no_grad()
    def _extract_midpoint_vector(self, text: str, *, use_bf16: bool = True) -> Optional[torch.Tensor]:
        """Extract L3 semantic vector: uses lightweight `PlatonicTextEncoder` if attached, else frozen `h_mid` (+ optional spectral whitening)."""
        s = str(text).strip()
        if not s:
            return None
        if self.semantic_encoder is not None:
            if hasattr(self.semantic_encoder, "embed_prompts"):
                vec = self.semantic_encoder.embed_prompts([s])[0]
            else:
                vec = self.semantic_encoder.encode_texts([s], normalize=True, use_bf16=use_bf16)[0]
            return vec.detach().float().cpu()
        mid_idx = self.wrapper.info.episodic_write_layer
        in_dev = self.wrapper._layer_device(0)
        try:
            enc = self.tokenizer(s, return_tensors="pt", add_special_tokens=False)
        except TypeError:
            enc = self.tokenizer(s, return_tensors="pt")
        ids = enc["input_ids"]
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        if int(ids.shape[1]) == 0:
            return None
        ids = ids[:, :512].to(in_dev)

        captured: list[torch.Tensor] = []

        def _cap_early(mod: nn.Module, inp: tuple[Any, ...], out: Any) -> None:
            h = out[0] if isinstance(out, tuple) else out
            if isinstance(h, torch.Tensor) and h.ndim >= 2:
                captured.append(self._pool_midpoint_hidden(h))
            raise _EarlyStopMidpoint()

        hk = self.wrapper.decoder_layers[mid_idx].register_forward_hook(_cap_early)
        prev_active = self.wrapper._cur_forward_active
        self.wrapper._cur_forward_active = False
        try:
            with amp_autocast(in_dev, enabled=use_bf16):
                self.wrapper.base_model(input_ids=ids, use_cache=False)
        except _EarlyStopMidpoint:
            pass
        finally:
            hk.remove()
            self.wrapper._cur_forward_active = prev_active
        if not captured:
            return None
        v = captured[0]
        if self.spectral_whitener is not None:
            v = self.spectral_whitener.transform(v.unsqueeze(0), normalize=True)[0].cpu()
        return v

    @torch.no_grad()
    def _ensure_bg_stats(self, *, use_bf16: bool = True) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Lazily calibrate parallel EN/ZH background means `(mu_en, mu_zh)` & unit probes once (~0.15s)."""
        if self._bg_mu_en_cpu is not None and self._bg_mu_zh_cpu is not None:
            return self._bg_mu_en_cpu, self._bg_mu_zh_cpu, self._bg_probe_units_cpu
        en_vecs: list[torch.Tensor] = []
        zh_vecs: list[torch.Tensor] = []
        for p in _EN_CENTERING_PROBES:
            v = self._extract_midpoint_vector(p, use_bf16=use_bf16)
            if v is not None and bool(torch.isfinite(v).all()):
                en_vecs.append(v.float().cpu())
        for p in _ZH_CENTERING_PROBES:
            v = self._extract_midpoint_vector(p, use_bf16=use_bf16)
            if v is not None and bool(torch.isfinite(v).all()):
                zh_vecs.append(v.float().cpu())
        if not en_vecs and not zh_vecs:
            return None, None, None
        mu_en = torch.stack(en_vecs, dim=0).mean(dim=0) if en_vecs else torch.stack(zh_vecs, dim=0).mean(dim=0)
        mu_zh = torch.stack(zh_vecs, dim=0).mean(dim=0) if zh_vecs else mu_en
        centered_probes: list[torch.Tensor] = []
        for v in en_vecs:
            centered_probes.append(F.normalize(v - mu_en, dim=-1, eps=1e-6))
        for v in zh_vecs:
            centered_probes.append(F.normalize(v - mu_zh, dim=-1, eps=1e-6))
        self._bg_mu_en_cpu = mu_en.float().cpu()
        self._bg_mu_zh_cpu = mu_zh.float().cpu()
        self._bg_probe_units_cpu = torch.stack(centered_probes, dim=0).float().cpu() if centered_probes else None
        return self._bg_mu_en_cpu, self._bg_mu_zh_cpu, self._bg_probe_units_cpu

    @staticmethod
    def _split_archive_episodes(text: str, max_chars: int = 380) -> list[str]:
        """Split a reference document into concise, clean episodes for 0-VRAM FTS5 indexing."""
        clean = str(text).strip()
        if not clean:
            return []
        if len(clean) <= max_chars:
            return [clean]
        # Prefer paragraph breaks, then sentence-like splits, then fixed windows
        raw_parts: list[str] = []
        for para in clean.splitlines():
            p = para.strip()
            if not p:
                continue
            if len(p) <= max_chars:
                raw_parts.append(p)
            else:
                cur = ""
                for piece in p.replace(". ", ".\n").splitlines():
                    piece = piece.strip()
                    if not piece:
                        continue
                    if len(piece) > max_chars:
                        if cur:
                            raw_parts.append(cur)
                            cur = ""
                        for off in range(0, len(piece), max_chars):
                            raw_parts.append(piece[off : off + max_chars].strip())
                    elif not cur:
                        cur = piece
                    elif len(cur) + 1 + len(piece) <= max_chars:
                        cur = f"{cur} {piece}"
                    else:
                        raw_parts.append(cur)
                        cur = piece
                if cur:
                    raw_parts.append(cur)
        return [ep for ep in raw_parts if ep]

    def _index_into_zero_vram_archive(
        self,
        text: str,
        source_label: str,
        *,
        precomputed_mid: Optional[torch.Tensor] = None,
        semantic_text: Optional[str] = None,
        use_bf16: bool = True,
    ) -> int:
        """Index deduplicated text episodes into 0-VRAM SQLite FTS5 + CPU `h_mid` semantic table."""
        if self.archive is None:
            return 0
        episodes = self._split_archive_episodes(text)
        added = 0
        for ep in episodes:
            h = hashlib.blake2b(ep.encode("utf-8", errors="ignore"), digest_size=8).hexdigest()
            if h in self._archive_seen_hashes:
                continue
            self._archive_seen_hashes.add(h)
            tid = self.archive.add_text(ep, byte_offset=self.total_tokens_seen)
            if tid > 0:
                self._archive_sources[tid] = str(source_label)
                self._source_full_texts.setdefault(str(source_label), []).append(ep)
                if self.enable_semantic_index:
                    vec_src = (
                        str(semantic_text).strip()
                        if (semantic_text is not None and len(episodes) == 1 and str(semantic_text).strip())
                        else ep
                    )
                    vec_cpu: Optional[torch.Tensor] = None
                    if precomputed_mid is not None and len(episodes) == 1:
                        vec_cpu = self._pool_midpoint_hidden(precomputed_mid)
                    else:
                        vec_cpu = self._extract_midpoint_vector(vec_src, use_bf16=use_bf16)
                    if vec_cpu is not None and bool(torch.isfinite(vec_cpu).all()):
                        self._cpu_vec_tids.append(int(tid))
                        self._cpu_vecs_fp16.append(vec_cpu.to(dtype=torch.float16).cpu())
                        self._cpu_vec_zh_alpha.append(_cjk_language_alpha(vec_src))
                        self._cpu_vec_texts[int(tid)] = ep
                added += 1
        return added

    @torch.no_grad()
    def _search_cpu_semantic(
        self,
        query: str,
        *,
        top_k: int = 2,
        min_sim: Optional[float] = None,
        min_z: Optional[float] = None,
        use_bf16: bool = True,
    ) -> tuple[list[dict[str, Any]], float]:
        """Search Host CPU `h_mid` semantic vectors with per-language centered cosine + probe z-score (0 B GPU VRAM!)."""
        t0 = time.perf_counter()
        if not self.enable_semantic_index or not self._cpu_vecs_fp16:
            return [], 0.0
        q_vec = self._extract_midpoint_vector(query, use_bf16=use_bf16)
        if q_vec is None or not bool(torch.isfinite(q_vec).all()):
            return [], (time.perf_counter() - t0) * 1000.0
        mu_en, mu_zh, probe_units = self._ensure_bg_stats(use_bf16=use_bf16)

        mat = torch.stack(self._cpu_vecs_fp16, dim=0).float()  # [N, D] on CPU
        q_f = q_vec.float()
        if self.semantic_encoder is not None or self.spectral_whitener is not None:
            # Platonic / spectrally whitened spaces are already cross-lingually centered & isotropic!
            mat_c = mat
            q_c = q_f
        elif mu_en is not None and mu_zh is not None and mu_en.shape == q_f.shape:
            # Per-language centering cancels EN vs ZH language-direction shift while aligning cross-lingual concepts!
            q_alpha = _cjk_language_alpha(query)
            q_mu = q_alpha * mu_zh + (1.0 - q_alpha) * mu_en
            alphas = torch.tensor(self._cpu_vec_zh_alpha, dtype=torch.float32).unsqueeze(-1)  # [N, 1]
            doc_mus = alphas * mu_zh.unsqueeze(0) + (1.0 - alphas) * mu_en.unsqueeze(0)       # [N, D]
            mat_c = mat - doc_mus
            q_c = q_f - q_mu
        else:
            mat_c = mat
            q_c = q_f

        mat_n = F.normalize(mat_c, dim=-1, eps=1e-6)
        q_n = F.normalize(q_c, dim=-1, eps=1e-6)
        sims = torch.mv(mat_n, q_n).tolist()

        # Estimate query-specific background noise floor against unrelated neutral probes (trim top-2 to allow topic overlap)
        bg_mean, bg_std = 0.0, 0.08
        if probe_units is not None and probe_units.shape[-1] == q_n.shape[-1] and probe_units.shape[0] >= 4:
            bg_scores = sorted(torch.mv(probe_units, q_n).tolist())
            trimmed = bg_scores[:-2] if len(bg_scores) > 4 else bg_scores
            bg_mean = sum(trimmed) / max(len(trimmed), 1)
            bg_var = sum((x - bg_mean) ** 2 for x in trimmed) / max(len(trimmed), 1)
            bg_std = max(bg_var ** 0.5, 0.06)

        thr = float(self.semantic_min_sim if min_sim is None else min_sim)
        z_thr = float(self.semantic_min_z if min_z is None else min_z)
        enforce_z = bool(thr > 0.0 and z_thr > 0.0)
        cands: list[dict[str, Any]] = []
        for tid, sim_v in zip(self._cpu_vec_tids, sims):
            sv = float(sim_v)
            zv = (sv - bg_mean) / bg_std
            if sv >= thr and (not enforce_z or zv >= z_thr):
                cands.append(
                    {
                        "turn_id": int(tid),
                        "source": self._archive_sources.get(int(tid), "reference"),
                        "text": self._cpu_vec_texts.get(int(tid), ""),
                        "overlap": 0,
                        "bm25": 0.0,
                        "semantic_cos": round(sv, 3),
                        "semantic_z": round(zv, 2),
                        "match_via": "Platonic语义" if self.semantic_encoder is not None else "h_mid语义",
                    }
                )
        # Coarse similarity band (0.15) + recency tie-break so newer conflict overrides outrank older versions of the same topic!
        cands.sort(
            key=lambda h: (int(h["semantic_cos"] / 0.15), int(h["turn_id"]), float(h["semantic_cos"])),
            reverse=True,
        )
        return cands[: max(1, int(top_k))], (time.perf_counter() - t0) * 1000.0

    def search_sidecar_archive(
        self,
        query: str,
        *,
        top_k: int = 2,
        include_semantic: bool = True,
        semantic_min_sim: Optional[float] = None,
        use_bf16: bool = True,
    ) -> tuple[list[dict[str, Any]], float]:
        """Hybrid 0-VRAM Sidecar search: SQLite FTS5 keyword + centered CPU `h_mid` semantic cosine (newest override wins!)."""
        if self.archive is None:
            return [], 0.0
        fts_hits, fts_ms = self.archive.search(query, top_k=top_k)
        merged: dict[int, dict[str, Any]] = {}
        for h in fts_hits:
            merged[int(h.turn_id)] = {
                "turn_id": int(h.turn_id),
                "source": self._archive_sources.get(int(h.turn_id), "reference"),
                "text": h.text,
                "overlap": int(h.overlap),
                "bm25": float(h.bm25),
                "semantic_cos": None,
                "match_via": "FTS5",
            }

        sem_ms = 0.0
        # Run CPU centered `h_mid` semantic retrieval when enabled (especially critical for cross-lingual & paraphrase queries!)
        if include_semantic and self.enable_semantic_index and self._cpu_vecs_fp16:
            sem_hits, sem_ms = self._search_cpu_semantic(
                query,
                top_k=max(int(top_k) * 2, 4),
                min_sim=semantic_min_sim,
                use_bf16=use_bf16,
            )
            for sh in sem_hits:
                tid = int(sh["turn_id"])
                if tid in merged:
                    merged[tid]["semantic_cos"] = sh["semantic_cos"]
                    merged[tid]["semantic_z"] = sh.get("semantic_z")
                    merged[tid]["match_via"] = "FTS5+h_mid"
                else:
                    merged[tid] = sh

        eff_thr = float(self.semantic_min_sim if semantic_min_sim is None else semantic_min_sim)

        def _rank_key(h: dict[str, Any]) -> tuple[int, int, int, float, float]:
            ov = int(h["overlap"])
            cos_v = float(h["semantic_cos"]) if h.get("semantic_cos") is not None else 0.0
            tid = int(h["turn_id"])
            neg_bm25 = -float(h["bm25"])
            if ov >= 2:
                # Tier 3 — Strong multi-keyword entity match: newest override (`turn_id`) ALWAYS ranks #1!
                return (3, 0, tid, cos_v, neg_bm25)
            if ov == 1:
                # Tier 2 — Exact non-stopword content entity match (semantic-confirmed first, then newest `turn_id`)
                return (2, 1 if cos_v >= eff_thr else 0, tid, cos_v, neg_bm25)
            # Tier 1 — Pure `h_mid` semantic match (paraphrase / inflection / cross-lingual EN<->ZH, 0 keyword overlap)
            return (1, int(cos_v / 0.15), tid, cos_v, neg_bm25)

        ranked = list(merged.values())
        ranked.sort(key=_rank_key, reverse=True)
        return ranked[: max(1, int(top_k))], float(fts_ms + sem_ms)

    @torch.no_grad()
    def ingest_reference(self, text: str, *, source_label: str = "reference", use_bf16: bool = True) -> dict[str, Any]:
        """Stream a reference document into O(1) EpisodicSlotBank + 0-VRAM Sidecar Archive (FTS5 + CPU `h_mid`)."""
        if self.wrapper.episodic_bank is None or self.ep_state is None:
            arch_added = self._index_into_zero_vram_archive(text, source_label=source_label, use_bf16=use_bf16)
            return {
                "ingested_tokens": 0,
                "slots_valid": 0,
                "archive_episodes_added": arch_added,
                "cpu_semantic_vectors": len(self._cpu_vecs_fp16),
            }
        ref_dev = self.wrapper._layer_device(self.wrapper.info.episodic_write_layer)
        ids = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(ref_dev)
        T = int(ids.shape[1])
        if T == 0:
            return {
                "ingested_tokens": 0,
                "slots_valid": int(self.ep_state.slot_valid.sum().item()),
                "archive_episodes_added": 0,
                "cpu_semantic_vectors": len(self._cpu_vecs_fp16),
            }

        # Capture midpoint hidden states & causal token surprise in one forward pass
        captured_mid: list[torch.Tensor] = []

        def _cap(mod: nn.Module, inp: tuple[Any, ...], out: Any) -> None:
            h = out[0] if isinstance(out, tuple) else out
            captured_mid.append(h.detach())

        hk = self.wrapper.decoder_layers[self.wrapper.info.episodic_write_layer].register_forward_hook(_cap)
        try:
            with amp_autocast(ref_dev, enabled=use_bf16):
                out = self.wrapper(ids, episodic_stream_state=self.ep_state, use_cache=False)
        finally:
            hk.remove()

        logits = out.logits.float()
        surp = torch.zeros((1, T), device=logits.device, dtype=torch.float32)
        if T > 1:
            ce = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="none").view(1, T - 1)
            surp[:, 1:] = ((ce - self.s_ema) / max(self.s_std, 0.25)).clamp(-4.0, 4.0)

        tok_texts = [self.tokenizer.decode([int(tid)], skip_special_tokens=False) for tid in ids[0].tolist()]
        bank_dev = self.wrapper.episodic_bank.w_k.weight.device
        self.ep_state = self.wrapper.episodic_bank.streaming_absorb_tokens(
            captured_mid[0].to(bank_dev),
            surp.to(bank_dev),
            self.ep_state,
            sidecar=self.sidecar,
            source_label=source_label,
            token_texts=tok_texts,
            base_offset=self.total_tokens_seen,
            flush_end=True,
        )
        # Reuse `captured_mid[0]` directly for single-episode texts -> ZERO extra forward pass!
        arch_added = self._index_into_zero_vram_archive(
            text, source_label=source_label, precomputed_mid=captured_mid[0], use_bf16=use_bf16
        )
        self.total_tokens_seen += T
        return {
            "ingested_tokens": T,
            "slots_valid": int(self.ep_state.slot_valid.sum().item()),
            "archive_episodes_added": arch_added,
            "cpu_semantic_vectors": len(self._cpu_vecs_fp16),
        }

    @torch.no_grad()
    def generate_with_glassbox(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 0.9,
        verify_episodic_causality: bool = True,
        use_bf16: bool = True,
        apply_chat_template: bool = False,
        enable_thinking: bool = False,
        system_prompt: Optional[str] = None,
        force_legacy_prompt: bool = False,
        stop_strings: Optional[Sequence[str]] = None,
        min_new_tokens: int = 0,
        use_sidecar_recall: Optional[bool] = None,
        sidecar_top_k: int = 2,
        multi_turn: Optional[bool] = None,
    ) -> tuple[str, list[GlassBoxStepEvent]]:
        """Generate a response while recording mechanistically faithful Glass-Box Heartbeat telemetry."""
        ref_dev = self.wrapper._layer_device(self.wrapper.info.plugin_layer_indices[0])
        eff_multi_turn = self.multi_turn if multi_turn is None else bool(multi_turn)
        eff_l1_turns = max(1, int(self.l1_window_turns))
        active_history: list[tuple[str, str]] = (
            [(u, a) for _, u, a in self.chat_history[-eff_l1_turns:]] if eff_multi_turn else []
        )

        # Optional 0-VRAM Sidecar Exact Recall (injects only top-k winning spans into O(1) SWA window)
        sidecar_hits: list[dict[str, Any]] = []
        sidecar_ms: float = 0.0
        eff_prompt = prompt
        should_recall = (
            bool(use_sidecar_recall)
            if use_sidecar_recall is not None
            else bool(apply_chat_template and self.archive is not None and self.archive.stats().get("entries", 0) > 0)
        )
        if should_recall and self.archive is not None:
            sidecar_hits, sidecar_ms = self.search_sidecar_archive(prompt, top_k=sidecar_top_k, use_bf16=use_bf16)
            # Neural-to-Sidecar Page-Fault Bridge: ONLY used when CPU `h_mid` semantic index is disabled.
            # When `enable_semantic_index=True`, calibrated `h_mid` already evaluated semantic match cleanly
            # and must NOT be overridden by an uncalibrated 1-slot neural softmax!
            if (
                not sidecar_hits
                and not self.enable_semantic_index
                and self.wrapper.episodic_bank is not None
                and self.ep_state is not None
                and self.sidecar is not None
                and bool(self.ep_state.slot_valid.any().item())
            ):
                t_np = time.perf_counter()
                probe_txt, _ = format_qwen4_chat_prompt(
                    self.tokenizer, prompt, enable_thinking=False, force_legacy=force_legacy_prompt
                )
                try:
                    p_enc = self.tokenizer(probe_txt, return_tensors="pt", add_special_tokens=False)
                except TypeError:
                    p_enc = self.tokenizer(probe_txt, return_tensors="pt")
                p_ids = p_enc["input_ids"].to(ref_dev)
                with amp_autocast(ref_dev, enabled=use_bf16):
                    self.wrapper(p_ids, episodic_stream_state=self.ep_state, use_cache=False)
                ep_st = dict(self.wrapper.last_episodic_stats)
                top_p = float(ep_st.get("last_top_prob", 0.0))
                if top_p >= 0.25 and "last_top_slot" in ep_st:
                    s_id = int(ep_st["last_top_slot"])
                    prov = self.sidecar.lookup(s_id)
                    if prov is not None and prov.snippet.strip():
                        full_eps = self._source_full_texts.get(prov.source)
                        deref_txt = " ".join(full_eps[-2:]) if full_eps else prov.snippet
                        sidecar_hits = [
                            {
                                "turn_id": s_id,
                                "source": f"🧠 槽#{s_id}({top_p*100:.0f}%)→{prov.source}",
                                "text": deref_txt[:380],
                                "overlap": 0,
                                "bm25": 0.0,
                                "match_via": "海马体槽位指针",
                            }
                        ]
                        sidecar_ms = (time.perf_counter() - t_np) * 1000.0
            if sidecar_hits:
                lines = [
                    f"[{idx + 1}] (source={h['source']}, turn={h['turn_id']}) {h['text'][:380]}"
                    for idx, h in enumerate(sidecar_hits)
                ]
                mem_block = "\n".join(lines)
                eff_prompt = (
                    f"<retrieved_memory>\n{mem_block}\n</retrieved_memory>\n"
                    "The notes above are the user's own ingested reference records (ordered with the newest override first). "
                    "Use them directly to answer the question concisely, prioritizing the newest update if notes conflict.\n\n"
                    f"Question: {prompt}"
                )

        if apply_chat_template:
            model_prompt, prompt_fmt = format_qwen4_chat_prompt(
                self.tokenizer,
                eff_prompt,
                enable_thinking=enable_thinking,
                system_prompt=system_prompt,
                force_legacy=force_legacy_prompt,
                history=active_history,
            )
            eff_stop_strings: tuple[str, ...] = (
                tuple(stop_strings)
                if stop_strings is not None
                else (("\nUser:", "\nHuman:") if prompt_fmt == "legacy_user_assistant" else ())
            )
            try:
                enc = self.tokenizer(model_prompt, return_tensors="pt", add_special_tokens=False)
            except TypeError:
                enc = self.tokenizer(model_prompt, return_tensors="pt")
        else:
            model_prompt = eff_prompt
            prompt_fmt = "raw"
            eff_stop_strings = tuple(stop_strings) if stop_strings is not None else ()
            try:
                enc = self.tokenizer(model_prompt, return_tensors="pt", add_special_tokens=False)
            except TypeError:
                enc = self.tokenizer(model_prompt, return_tensors="pt")

        cur_ids = enc["input_ids"].to(ref_dev)
        if self.wrapper.swa_window_cap is not None and int(cur_ids.shape[1]) > int(self.wrapper.swa_window_cap):
            cur_ids = cur_ids[:, -int(self.wrapper.swa_window_cap) :].contiguous()
        stop_ids = collect_stop_token_ids(self.tokenizer, self.wrapper.base_model)
        cache_kw_name = getattr(self.wrapper, "_cache_kwarg_name", "past_key_values")

        events: list[GlassBoxStepEvent] = []
        gen_ids: list[int] = []
        past_kv: Any = None
        next_in = cur_ids
        stop_reason = "max_new_tokens"
        step0_top5: list[dict[str, Any]] = []
        step0_plug: dict[str, float] = {}
        final_text: Optional[str] = None

        # When 0-VRAM Sidecar already retrieved verbatim evidence into the active SWA window,
        # avoid injecting neural episodic_bank residual on top (prevents synthetic slot bias from corrupting digits).
        eff_ep_state = None if sidecar_hits else self.ep_state

        for step_i in range(max(1, int(max_new_tokens))):
            call_kw: dict[str, Any] = {
                "episodic_stream_state": eff_ep_state,
                "record_telemetry": True,
                "use_cache": True,
            }
            if past_kv is not None:
                call_kw[cache_kw_name] = past_kv
            with amp_autocast(ref_dev, enabled=use_bf16):
                out = self.wrapper(next_in, **call_kw)
            raw_kv = getattr(out, "cache", None)
            if raw_kv is None:
                raw_kv = getattr(out, "past_key_values", None)
            past_kv = self.wrapper.enforce_o1_kv_cache_cap(raw_kv)
            logits_last = out.logits[0, -1, :].float()
            probs = F.softmax(logits_last, dim=-1)

            if step_i == 0:
                step0_plug = dict(self.wrapper.last_plugin_attribution)
                k_top = min(5, int(probs.numel()))
                tp_vals, tp_ids = torch.topk(probs, k=k_top)
                for p_v, tid_v in zip(tp_vals.tolist(), tp_ids.tolist()):
                    step0_top5.append(
                        {
                            "id": int(tid_v),
                            "text": self.tokenizer.decode([int(tid_v)], skip_special_tokens=False),
                            "prob": round(float(p_v), 4),
                        }
                    )

            sample_logits = logits_last
            if step_i < int(min_new_tokens) and stop_ids:
                sample_logits = logits_last.clone()
                for sid in stop_ids:
                    if 0 <= sid < sample_logits.numel():
                        sample_logits[sid] = -1e9

            if temperature <= 0.0:
                nxt = int(sample_logits.argmax().item())
            else:
                p_t = F.softmax(sample_logits / float(temperature), dim=-1)
                sp, si = torch.sort(p_t, descending=True)
                cdf = torch.cumsum(sp, dim=-1)
                filt = torch.where(cdf - sp <= top_p, sp, torch.zeros_like(sp))
                filt = filt / filt.sum().clamp_min(1e-8)
                nxt = int(si[torch.multinomial(filt, 1)].item())

            if nxt in stop_ids:
                stop_reason = f"eos_token:{nxt}"
                break

            # Real Shannon surprise of the emitted token (nats -> relative z-score -> Heartbeat BPM)
            s_nats = float(-torch.log(probs[nxt].clamp_min(1e-9)).item())
            s_z = max(-3.0, min(4.0, (s_nats - self.s_ema) / max(self.s_std, 0.25)))
            self.s_ema = 0.96 * self.s_ema + 0.04 * s_nats
            bpm = 66.0 + max(0.0, s_z) * 20.0

            ep_stats = dict(self.wrapper.last_episodic_stats)
            ep_slot = None
            ep_prob = float(ep_stats.get("last_top_prob", 0.0))
            ep_sink = float(ep_stats.get("last_sink_prob", 1.0))
            ep_src = ep_snip = ep_prev = None
            ep_kl = None

            if ep_prob >= 0.15 and "last_top_slot" in ep_stats:
                ep_slot = int(ep_stats["last_top_slot"])
                if self.sidecar is not None:
                    prov = self.sidecar.lookup(ep_slot)
                    if prov is not None:
                        ep_src = prov.source
                        ep_snip = prov.snippet
                        ep_prev = prov.overwritten_prev
                # Optional lightweight counterfactual causal knock-out check!
                if verify_episodic_causality and step_i < 24 and self.wrapper.episodic_bank is not None:
                    with amp_autocast(ref_dev, enabled=use_bf16):
                        ko_out = self.wrapper(
                            torch.cat([cur_ids, torch.tensor([gen_ids], device=ref_dev, dtype=torch.long)], dim=1) if gen_ids else cur_ids,
                            episodic_stream_state=self.ep_state,
                            mask_episodic_slot=ep_slot,
                            use_cache=False,
                        )
                    p_ko = F.softmax(ko_out.logits[0, -1, :].float(), dim=-1).clamp_min(1e-9)
                    ep_kl = float((probs.clamp_min(1e-9) * (torch.log(probs.clamp_min(1e-9)) - torch.log(p_ko))).sum().item())

            tok_txt = self.tokenizer.decode([nxt], skip_special_tokens=False)
            events.append(
                GlassBoxStepEvent(
                    step=step_i,
                    token_id=nxt,
                    token_text=tok_txt,
                    surprise_nats=s_nats,
                    surprise_z=s_z,
                    heartbeat_bpm=bpm,
                    plugin_activations=dict(self.wrapper.last_plugin_attribution),
                    episodic_slot=ep_slot,
                    episodic_prob=ep_prob,
                    episodic_sink_prob=ep_sink,
                    episodic_source=ep_src,
                    episodic_snippet=ep_snip,
                    episodic_overwritten_prev=ep_prev,
                    episodic_causal_kl=ep_kl,
                    abstention_warning=bool(ep_sink > 0.95 and s_z > 1.8),
                )
            )
            gen_ids.append(nxt)

            if eff_stop_strings:
                dec_now = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
                hit_ss = next((ss for ss in eff_stop_strings if ss in dec_now), None)
                if hit_ss is not None:
                    final_text = dec_now.split(hit_ss, 1)[0].rstrip()
                    kept_events: list[GlassBoxStepEvent] = []
                    acc_len = 0
                    target_len = len(final_text)
                    for ev in events:
                        if acc_len >= target_len:
                            break
                        rem = target_len - acc_len
                        if len(ev.token_text) <= rem:
                            kept_events.append(ev)
                            acc_len += len(ev.token_text)
                        else:
                            kept_events.append(
                                GlassBoxStepEvent(
                                    step=ev.step,
                                    token_id=ev.token_id,
                                    token_text=ev.token_text[:rem],
                                    surprise_nats=ev.surprise_nats,
                                    surprise_z=ev.surprise_z,
                                    heartbeat_bpm=ev.heartbeat_bpm,
                                    plugin_activations=ev.plugin_activations,
                                    episodic_slot=ev.episodic_slot,
                                    episodic_prob=ev.episodic_prob,
                                    episodic_sink_prob=ev.episodic_sink_prob,
                                    episodic_source=ev.episodic_source,
                                    episodic_snippet=ev.episodic_snippet,
                                    episodic_overwritten_prev=ev.episodic_overwritten_prev,
                                    episodic_causal_kl=ev.episodic_causal_kl,
                                    abstention_warning=ev.abstention_warning,
                                )
                            )
                            break
                    events = kept_events
                    stop_reason = f"stop_string:{hit_ss!r}"
                    break

            next_in = torch.tensor([[nxt]], device=ref_dev, dtype=torch.long)

        if final_text is None:
            final_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)

        peak_z = max((e.surprise_z for e in events), default=0.0)
        self.last_turn = (prompt, final_text, float(peak_z))

        # Awake daytime auto-capture into `Qwen4SleepReplayRing` (Hippocampus -> Neocortex sleep queue!)
        sleep_captured_reason: Optional[str] = None
        if self.sleep_ring is not None and self.auto_capture_sleep and events and len(prompt.strip()) >= 4:
            clean_ans = _strip_think_tags(final_text)
            ans_low = clean_ans.lower()
            is_refusal = any(m in ans_low for m in _REFUSAL_MARKERS)
            is_loop = _is_repetitive_garbage(clean_ans)
            sleep_plug_fired = any(
                float(e.plugin_activations.get("personal_sleep", 0.0)) > 0.05 for e in events
            )
            if clean_ans and len(clean_ans) >= 4 and not is_refusal and not is_loop:
                if sidecar_hits and _answer_uses_sidecar(prompt, clean_ans, sidecar_hits):
                    self.sleep_ring.add_episode(
                        prompt, clean_ans, peak_surprise_z=float(peak_z), reason="sidecar_grounded", pinned=False
                    )
                    sleep_captured_reason = "sidecar_grounded"
                elif peak_z >= self.sleep_capture_z_threshold and not sleep_plug_fired:
                    self.sleep_ring.add_episode(
                        prompt, clean_ans, peak_surprise_z=float(peak_z), reason="high_surprise", pinned=False
                    )
                    sleep_captured_reason = f"high_surprise (+{peak_z:.1f}σ)"

        # Multi-turn O(1) L1 sliding window + automatic L3 0-VRAM CPU spill-over archiving!
        l1_spilled_sources: list[str] = []
        if eff_multi_turn:
            self._turn_counter += 1
            clean_hist_ans = _strip_think_tags(final_text).strip()
            self.chat_history.append((self._turn_counter, prompt.strip(), clean_hist_ans[:600]))
            self.total_tokens_seen += int(cur_ids.shape[1]) + len(gen_ids)
            while len(self.chat_history) > eff_l1_turns:
                old_num, old_u, old_a = self.chat_history.pop(0)
                spill_src = f"ChatTurn_#{old_num}"
                spill_txt = self._format_spilled_turn(old_u, old_a)
                if spill_txt and self.archive is not None:
                    # Compute `h_mid` vector & language alpha on pure `old_u` (no `User:/Assistant:` greeting fluff dilution!)
                    self._index_into_zero_vram_archive(
                        spill_txt,
                        source_label=spill_src,
                        semantic_text=old_u[:340],
                        use_bf16=use_bf16,
                    )
                    l1_spilled_sources.append(spill_src)

        self.last_generation_meta = {
            "prompt_format": prompt_fmt,
            "stop_reason": stop_reason,
            "generated_tokens": len(events),
            "step0_top5": step0_top5,
            "step0_plugin_activations": step0_plug,
            "sidecar_hits": sidecar_hits,
            "sidecar_lookup_ms": round(float(sidecar_ms), 3),
            "sleep_captured": sleep_captured_reason,
            "multi_turn": eff_multi_turn,
            "l1_active_turns": len(self.chat_history) if eff_multi_turn else 0,
            "l1_window_turns": eff_l1_turns,
            "l1_spilled_sources": l1_spilled_sources,
        }
        return final_text, events


def render_glassbox_html(
    prompt: str,
    response: str,
    events: Sequence[GlassBoxStepEvent],
    title: str = "DCPA-Qwen4 Glass-Box Heartbeat",
    diagnostic: Optional[dict[str, Any]] = None,
) -> str:
    """Render a self-contained HTML visualization for Jupyter / Google Colab outputs."""
    if not events:
        diag_html = ""
        if diagnostic:
            top3 = ", ".join(
                f"{t.get('text')!r}({t.get('prob', 0.0)*100:.1f}%)"
                for t in (diagnostic.get("step0_top5") or [])[:3]
            )
            plug_s = ", ".join(
                f"{k}={v:.3f}" for k, v in (diagnostic.get("step0_plugin_activations") or {}).items()
            ) or "none"
            diag_html = (
                f'<div style="margin-top:6px;font-size:12px;color:#92400e;background:#fef3c7;padding:6px 10px;border-radius:6px;">'
                f'诊断: format={_html.escape(str(diagnostic.get("prompt_format", "unknown")))} · '
                f'stop={_html.escape(str(diagnostic.get("stop_reason", "unknown")))} · '
                f'step0_top3=[{_html.escape(top3)}] · plugins={_html.escape(plug_s)}</div>'
            )
        return (
            f'<div style="font-family:ui-sans-serif,system-ui,sans-serif;border:1px solid #e5e7eb;border-radius:10px;'
            f'padding:12px 14px;background:#ffffff;color:#111827;max-width:780px;margin:8px 0;">'
            f'<b>♥ {_html.escape(title)}</b>: <span style="color:#6b7280;">(empty output)</span>'
            f'<div style="margin-top:6px;font-size:12px;color:#6b7280;"><b>问：</b>{_html.escape(prompt[:220])}</div>'
            f'{diag_html}</div>'
        )

    max_bpm = max(e.heartbeat_bpm for e in events)
    avg_bpm = sum(e.heartbeat_bpm for e in events) / len(events)
    peak_z = max(e.surprise_z for e in events)

    # Aggregate plugin peak activations
    plug_peaks: dict[str, float] = {}
    for e in events:
        for pid, val in e.plugin_activations.items():
            plug_peaks[pid] = max(plug_peaks.get(pid, 0.0), float(val))

    # Build inline SVG heartbeat polyline
    w_svg, h_svg = 720, 64
    pts = []
    n = max(len(events), 2)
    for i, e in enumerate(events):
        x = 6 + (w_svg - 12) * (i / max(n - 1, 1))
        norm = min(1.0, max(0.0, (e.heartbeat_bpm - 60.0) / 80.0))
        y = h_svg - 10 - norm * (h_svg - 20)
        pts.append(f"{x:.1f},{y:.1f}")
    poly = " ".join(pts)

    # Highlight high-surprise tokens inline
    tok_spans = []
    for e in events:
        esc = _html.escape(e.token_text)
        if e.surprise_z >= 1.5:
            tok_spans.append(
                f'<span title="s={e.surprise_nats:.2f} nats (+{e.surprise_z:.1f}σ) | {e.heartbeat_bpm:.0f} BPM" '
                f'style="background:#fef3c7;color:#92400e;border-bottom:2px solid #f59e0b;border-radius:3px;padding:0 2px;font-weight:600;">{esc}</span>'
            )
        else:
            tok_spans.append(esc)

    plug_badges = " ".join(
        f'<span style="display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;'
        f'background:{"#ede9fe" if v > 0 else "#f3f4f6"};color:{"#5b21b6" if v > 0 else "#6b7280"};margin-right:6px;">'
        f'🧩 {_html.escape(pid)}: {v:.3f}</span>'
        for pid, v in plug_peaks.items()
    ) or '<span style="font-size:12px;color:#6b7280;">无挂载插件</span>'

    cites = [e for e in events if e.episodic_slot is not None]
    cite_html = ""
    if cites:
        top_c = max(cites, key=lambda x: x.episodic_prob)
        kl_s = f" · 因果KL={top_c.episodic_causal_kl:.3f}" if top_c.episodic_causal_kl is not None else ""
        ow_s = f" (覆写旧值: {_html.escape(top_c.episodic_overwritten_prev)})" if top_c.episodic_overwritten_prev else ""
        cite_html = (
            f'<div style="margin-top:8px;padding:6px 10px;border-radius:6px;background:#ecfdf5;border:1px solid #a7f3d0;font-size:12px;color:#065f46;">'
            f'📌 海马体命中 <b>槽#{top_c.episodic_slot}</b> ({top_c.episodic_prob*100:.0f}%{kl_s}) · 来源: <b>{_html.escape(top_c.episodic_source or "memory")}</b>{ow_s}<br>'
            f'原文锚点: <code>{_html.escape(top_c.episodic_snippet or "")}</code></div>'
        )

    sidecar_html = ""
    if diagnostic and diagnostic.get("sidecar_hits"):
        s_hits = diagnostic["sidecar_hits"]
        s_ms = float(diagnostic.get("sidecar_lookup_ms", 0.0))
        hit_rows = []
        for idx, sh in enumerate(s_hits):
            tag = "最新优先" if idx == 0 else "历史对照"
            via = str(sh.get("match_via", "FTS5"))
            cos_v = sh.get("semantic_cos")
            via_s = f" · {via} cos={float(cos_v):.2f}" if cos_v is not None else f" · {via}"
            hit_rows.append(
                f'<div style="margin-top:3px;"><b>[{idx + 1} · {tag}{_html.escape(via_s)}] {_html.escape(str(sh.get("source", "ref")))}</b> '
                f'(turn#{int(sh.get("turn_id", 0))}, overlap={int(sh.get("overlap", 0))}): '
                f'<code>{_html.escape(str(sh.get("text", ""))[:220])}</code></div>'
            )
        sidecar_html = (
            f'<div style="margin-top:8px;padding:6px 10px;border-radius:6px;background:#eff6ff;border:1px solid #bfdbfe;font-size:12px;color:#1e3a8a;">'
            f'🗂️ <b>0-VRAM Sidecar 精准回查</b> ({len(s_hits)} 条命中 · {s_ms:.2f} ms · GPU 显存占用 0 B)'
            f'{"".join(hit_rows)}</div>'
        )

    sleep_cap_html = ""
    if diagnostic and diagnostic.get("sleep_captured"):
        sleep_cap_html = (
            f'<div style="margin-top:6px;padding:4px 10px;border-radius:6px;background:#faf5ff;border:1px solid #d8b4fe;'
            f'font-size:12px;color:#6b21a8;">🌙 <b>清醒自动捕获进睡眠环</b> ({_html.escape(str(diagnostic["sleep_captured"]))}) '
            f'— 待夜间点击「立即离线睡眠」沉淀进零漂移插件</div>'
        )

    spill_html = ""
    if diagnostic and diagnostic.get("l1_spilled_sources"):
        sp_s = ", ".join(str(x) for x in diagnostic["l1_spilled_sources"])
        spill_html = (
            f'<div style="margin-top:6px;padding:4px 10px;border-radius:6px;background:#f0fdfa;border:1px solid #99f6e4;'
            f'font-size:12px;color:#115e59;">📤 <b>L1 滑动窗口自动溢流归档</b>：<code>{_html.escape(sp_s)}</code> 已移入 L3 0-VRAM CPU 语义档案（GPU 显存恒定 O(1)）</div>'
        )

    return f"""
    <div style="font-family:ui-sans-serif,system-ui,sans-serif;border:1px solid #e5e7eb;border-radius:10px;padding:12px 14px;background:#ffffff;color:#111827;max-width:780px;margin:8px 0;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;font-size:13px;">
        <b>♥ {_html.escape(title)}</b>
        <span style="font-family:monospace;color:#d97706;">峰值 {max_bpm:.0f} BPM (均 {avg_bpm:.0f}) · 峰值惊奇 {peak_z:+.1f}σ</span>
      </div>
      <svg viewBox="0 0 {w_svg} {h_svg}" style="width:100%;height:58px;background:#f9fafb;border-radius:6px;border:1px solid #f3f4f6;">
        <polyline fill="none" stroke="#f59e0b" stroke-width="2.2" points="{poly}" />
      </svg>
      <div style="margin-top:8px;font-size:12px;color:#6b7280;"><b>问：</b>{_html.escape(prompt[:220])}</div>
      <div style="margin-top:4px;font-size:13.5px;line-height:1.6;white-space:pre-wrap;"><b>答：</b>{"".join(tok_spans)}</div>
      <div style="margin-top:8px;">{plug_badges}</div>
      {sleep_cap_html}
      {spill_html}
      {sidecar_html}
      {cite_html}
    </div>
    """


__all__ = [
    "QWEN4_PLUGIN_FORMAT",
    "QWEN4_PLUGIN_CKPT_FORMAT",
    "QWEN4_EPISODIC_FORMAT",
    "QWEN4_EPISODIC_CKPT_FORMAT",
    "atomic_save_torch_checkpoint",
    "atomic_write_text",
    "GraftBackboneInfo",
    "Qwen4PluginPack",
    "TrainableQwen4Plugin",
    "Qwen4PluginReport",
    "SlotProvenance",
    "EpisodicMetadataSidecar",
    "Qwen4EpisodicState",
    "Qwen4EpisodicSlotBank",
    "build_sliding_window_causal_mask_4d",
    "DCPA_Qwen4_GraftWrapper",
    "format_qwen4_chat_prompt",
    "collect_stop_token_ids",
    "Qwen4SleepEpisode",
    "Qwen4SleepReplayRing",
    "consolidate_qwen4_sleep_ring",
    "GlassBoxStepEvent",
    "GlassBoxSession",
    "find_decoder_layers",
    "parse_layer_indices",
    "quantize_fp8_blockwise",
    "dequantize_fp8_blockwise",
    "FrozenFP8LinearFunction",
    "FrozenFP8Linear",
    "patch_fp8_modules_for_frozen_training",
    "recompress_linear_to_frozen_fp8",
    "pin_ple_tables_to_cpu",
    "load_hf_qwen4_model",
    "compute_true_sparse_plugin_residual",
    "save_qwen4_plugin_safetensors",
    "load_qwen4_plugin_safetensors",
    "train_qwen4_plugin",
    "evaluate_batches_nll",
    "render_glassbox_html",
]
