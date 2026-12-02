"""Route-2 Weight Surgery & Grafting Engine: HuggingFace Llama/SmolLM2/Qwen -> DCPA v5 Unified Surprise.

Transplants pretrained Transformer backbone weights directly into `DCPAModelV5`:
  - Drops BPE `embed_tokens` & `lm_head` -> installs tokenizer-free `LocalByteEncoder + Surprise Patcher + LocalByteDecoder`
  - Keeps 25% of layers as exact `CausalSlidingWindowAttn` (W=128, `use_qk_norm=False`, exact `rope_theta` & `eps`)
  - Linearizes 75% of layers into O(1) `GatedDeltaNetLayer` (`W_q/W_k/W_v/W_o` + `RMSNorm` 1:1 copied, GQA auto-expanded!)
  - Transplants SwiGLU MLPs either 1:1 lossless (`mode="dense"`) or via energy-ranked Sparse Upcycling into
    `DecoupledMoE` (`mode="moe"`, Shared Expert + E Routed Experts + Surprise Adaptive Top-1->Top-2!)
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional

import torch

from dcpa.interfaces import DCPAV5Config
from dcpa.model_v5 import DCPAModelV5


def infer_dcpa_config_from_hf(
    hf_cfg: Mapping[str, Any],
    *,
    mode: str = "dense",
    swa_stride: int = 4,
    d_byte: int = 0,
    n_byte_heads: int = 0,
    byte_ffn_hidden: int = 0,
    num_experts: int = 8,
    shared_hidden: int = 0,
    routed_hidden: int = 0,
    swa_window: int = 128,
    grid_lanes: int = 16,
    grid_bytes: int = 4096,
    grid_segs: int = 768,
    use_qk_norm: Optional[bool] = None,
) -> DCPAV5Config:
    """Build an exact-shape `DCPAV5Config` from a HuggingFace Llama/SmolLM2/SmolLM3/Mistral/Qwen3 `config.json`."""
    if mode not in ("dense", "moe"):
        raise ValueError(f"mode must be 'dense' or 'moe', got {mode!r}")

    d_model = int(hf_cfg["hidden_size"])
    n_layers = int(hf_cfg["num_hidden_layers"])
    n_heads = int(hf_cfg["num_attention_heads"])
    h_ffn = int(hf_cfg["intermediate_size"])
    explicit_hd = hf_cfg.get("head_dim")
    d_head = int(explicit_hd) if explicit_hd is not None else (d_model // n_heads)
    if n_heads * d_head != d_model:
        raise ValueError(
            f"Unsupported decoupled attention width: n_heads({n_heads}) * head_dim({d_head}) != hidden_size({d_model}). "
            f"Use a model with n_heads * head_dim == hidden_size (e.g. SmolLM2-1.7B, SmolLM3-3B, Mistral-7B-v0.3, Qwen3-8B)."
        )
    rope_theta = float(hf_cfg.get("rope_theta", 10000.0))
    eps = float(hf_cfg.get("rms_norm_eps", 1e-5))
    model_type = str(hf_cfg.get("model_type", "")).lower()
    eff_qk_norm = (model_type == "qwen3") if use_qk_norm is None else bool(use_qk_norm)

    # Auto-scale byte codec cleanly with backbone width (512 for <=2048, 768 for >=3072)
    eff_d_byte = d_byte if d_byte > 0 else (768 if d_model >= 3072 else 512)
    eff_n_byte_heads = n_byte_heads if n_byte_heads > 0 else (eff_d_byte // 64)
    eff_byte_ffn = byte_ffn_hidden if byte_ffn_hidden > 0 else (2048 if eff_d_byte >= 768 else 1536)

    swa_indices = tuple(i for i in range(n_layers) if (i + 1) % swa_stride == 0)
    if not swa_indices:
        swa_indices = (n_layers - 1,)

    if mode == "dense":
        return DCPAV5Config(
            grid_lanes=grid_lanes,
            grid_bytes=grid_bytes,
            grid_segs=grid_segs,
            d_byte=eff_d_byte,
            n_byte_heads=eff_n_byte_heads,
            byte_window=32,
            n_enc_layers=2,
            n_dec_layers=2,
            byte_ffn_hidden=eff_byte_ffn,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            swa_layer_indices=swa_indices,
            swa_window=swa_window,
            delta_heads=n_heads,
            delta_dk=d_head,
            delta_dv=d_head,
            delta_chunk_size=64,
            delta_conv_kernel=4,
            num_experts=0,
            top_k_experts=0,
            shared_hidden=0,
            routed_hidden=0,
            dense_ffn_hidden=h_ffn,
            patcher_mode="surprise",
            lambda_fast_ce=0.10,
            use_surprise_memory=True,
            use_surprise_adaptive_moe=False,
            top_k_surprise=1,
            surprise_moe_threshold=1.25,
            rope_theta=rope_theta,
            eps=eps,
            use_qk_norm=eff_qk_norm,
            lr=1.5e-4 if d_model >= 3072 else 2e-4,
            weight_decay=0.05,
        )

    eff_shared = shared_hidden if shared_hidden > 0 else min(2048, max(256, (h_ffn // 4) // 64 * 64))
    eff_routed = routed_hidden if routed_hidden > 0 else min(1536, max(256, int(h_ffn * 3 // 16) // 64 * 64))
    return DCPAV5Config(
        grid_lanes=grid_lanes,
        grid_bytes=grid_bytes,
        grid_segs=grid_segs,
        d_byte=eff_d_byte,
        n_byte_heads=eff_n_byte_heads,
        byte_window=32,
        n_enc_layers=2,
        n_dec_layers=2,
        byte_ffn_hidden=eff_byte_ffn,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        swa_layer_indices=swa_indices,
        swa_window=swa_window,
        delta_heads=n_heads,
        delta_dk=d_head,
        delta_dv=d_head,
        delta_chunk_size=64,
        delta_conv_kernel=4,
        num_experts=num_experts,
        top_k_experts=1,
        shared_hidden=eff_shared,
        routed_hidden=eff_routed,
        dense_ffn_hidden=0,
        patcher_mode="surprise",
        lambda_fast_ce=0.10,
        use_surprise_memory=True,
        use_surprise_adaptive_moe=True,
        top_k_surprise=2,
        surprise_moe_threshold=1.25,
        rope_theta=rope_theta,
        eps=eps,
        use_qk_norm=eff_qk_norm,
        lr=1.5e-4 if d_model >= 3072 else 2e-4,
        weight_decay=0.05,
    )


def _expand_gqa_proj(w: torch.Tensor, target_rows: int, n_heads: int) -> tuple[torch.Tensor, bool]:
    """Expand GQA `k_proj`/`v_proj` `[n_kv_heads * d_head, D]` -> `[n_heads * d_head, D]` losslessly."""
    if w.shape[0] == target_rows:
        return w, False
    d_head = target_rows // n_heads
    if w.shape[0] % d_head != 0:
        raise ValueError(f"Cannot GQA-expand weight of shape {tuple(w.shape)} to {target_rows} rows (d_head={d_head})")
    n_kv = w.shape[0] // d_head
    if n_heads % n_kv != 0:
        raise ValueError(f"n_heads={n_heads} not divisible by n_kv_heads={n_kv}")
    rep = n_heads // n_kv
    expanded = w.view(n_kv, d_head, w.shape[1]).repeat_interleave(rep, dim=0).reshape(target_rows, w.shape[1])
    return expanded.contiguous(), True


def _resolve_key(sd: Mapping[str, torch.Tensor], *candidates: str) -> Optional[torch.Tensor]:
    for k in candidates:
        if k in sd:
            return sd[k]
    return None


@torch.no_grad()
def graft_hf_llama_state_dict(
    hf_sd: Mapping[str, torch.Tensor],
    model: DCPAModelV5,
    *,
    mlp_upcycle_noise_std: float = 0.005,
    seed: int = 42,
) -> dict[str, Any]:
    """Transplant HuggingFace Llama/SmolLM2/Qwen2 weights into `DCPAModelV5` in-place.

    Supports both:
      - `model.cfg.is_dense_backbone == True`  -> 1:1 exact SwiGLU MLP copy
      - `model.cfg.is_dense_backbone == False` -> Energy-ranked Sparse Upcycling into `DecoupledMoE`
    """
    cfg = model.cfg
    D = cfg.d_model
    H = cfg.n_heads
    gen = torch.Generator().manual_seed(seed)

    copied_tensors = 0
    copied_params = 0
    gqa_expanded_layers = 0
    copied_qk_norm_layers = 0
    skipped_qkv_biases = 0

    def _copy(dst: torch.Tensor, src: torch.Tensor) -> None:
        nonlocal copied_tensors, copied_params
        if dst.shape != src.shape:
            raise ValueError(f"Shape mismatch during graft: dst={tuple(dst.shape)} vs src={tuple(src.shape)}")
        dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
        copied_tensors += 1
        copied_params += dst.numel()

    # 1. Final RMSNorm
    norm_out_w = _resolve_key(hf_sd, "model.norm.weight", "norm.weight")
    if norm_out_w is not None:
        _copy(model.norm_out.weight, norm_out_w)

    # 2. Layer-by-layer backbone transplant
    for i, layer in enumerate(model.layers):
        p0 = f"model.layers.{i}"
        p1 = f"layers.{i}"

        in_norm = _resolve_key(hf_sd, f"{p0}.input_layernorm.weight", f"{p1}.input_layernorm.weight")
        post_norm = _resolve_key(hf_sd, f"{p0}.post_attention_layernorm.weight", f"{p1}.post_attention_layernorm.weight")
        wq = _resolve_key(hf_sd, f"{p0}.self_attn.q_proj.weight", f"{p1}.self_attn.q_proj.weight")
        wk = _resolve_key(hf_sd, f"{p0}.self_attn.k_proj.weight", f"{p1}.self_attn.k_proj.weight")
        wv = _resolve_key(hf_sd, f"{p0}.self_attn.v_proj.weight", f"{p1}.self_attn.v_proj.weight")
        wo = _resolve_key(hf_sd, f"{p0}.self_attn.o_proj.weight", f"{p1}.self_attn.o_proj.weight")
        w_gate = _resolve_key(hf_sd, f"{p0}.mlp.gate_proj.weight", f"{p1}.mlp.gate_proj.weight")
        w_up = _resolve_key(hf_sd, f"{p0}.mlp.up_proj.weight", f"{p1}.mlp.up_proj.weight")
        w_down = _resolve_key(hf_sd, f"{p0}.mlp.down_proj.weight", f"{p1}.mlp.down_proj.weight")

        for b_name in ("q_proj.bias", "k_proj.bias", "v_proj.bias"):
            if _resolve_key(hf_sd, f"{p0}.self_attn.{b_name}", f"{p1}.self_attn.{b_name}") is not None:
                skipped_qkv_biases += 1

        if any(t is None for t in (in_norm, post_norm, wq, wk, wv, wo, w_gate, w_up, w_down)):
            raise KeyError(f"Missing required HF weights for layer {i} under {p0}.* or {p1}.*")
        assert in_norm is not None and post_norm is not None
        assert wq is not None and wk is not None and wv is not None and wo is not None
        assert w_gate is not None and w_up is not None and w_down is not None

        wk_exp, exp_k = _expand_gqa_proj(wk, D, H)
        wv_exp, exp_v = _expand_gqa_proj(wv, D, H)
        if exp_k or exp_v:
            gqa_expanded_layers += 1

        # 2a. Sequence mixer (SWA or Gated DeltaNet)
        if getattr(layer, "is_swa", False):
            _copy(layer.attn.norm.weight, in_norm)  # type: ignore[union-attr]
            _copy(layer.attn.w_qkv.weight, torch.cat([wq, wk_exp, wv_exp], dim=0))  # type: ignore[union-attr]
            _copy(layer.attn.w_o.weight, wo)  # type: ignore[union-attr]
            if cfg.use_qk_norm:
                q_nw = _resolve_key(hf_sd, f"{p0}.self_attn.q_norm.weight", f"{p1}.self_attn.q_norm.weight")
                k_nw = _resolve_key(hf_sd, f"{p0}.self_attn.k_norm.weight", f"{p1}.self_attn.k_norm.weight")
                if q_nw is not None and k_nw is not None:
                    _copy(layer.attn.q_norm.weight, q_nw)  # type: ignore[union-attr]
                    _copy(layer.attn.k_norm.weight, k_nw)  # type: ignore[union-attr]
                    copied_qk_norm_layers += 1
        else:
            _copy(layer.norm.weight, in_norm)  # type: ignore[union-attr]
            _copy(layer.w_q.weight, wq)  # type: ignore[union-attr]
            _copy(layer.w_k.weight, wk_exp)  # type: ignore[union-attr]
            _copy(layer.w_v.weight, wv_exp)  # type: ignore[union-attr]
            _copy(layer.w_o.weight, wo)  # type: ignore[union-attr]
            # Keep causal short-conv at exact lag-0 identity `[1, 0, ..., 0]`
            layer.conv_w.zero_()  # type: ignore[union-attr]
            layer.conv_w[:, 0].fill_(1.0)  # type: ignore[union-attr]

        # 2b. MLP / MoE transplant
        moe = getattr(layer, "moe", None)
        if moe is None:
            # 1:1 Exact Dense SwiGLU copy
            ffn = layer.ffn  # type: ignore[union-attr]
            _copy(ffn.norm.weight, post_norm)
            _copy(ffn.w_gu.weight, torch.cat([w_gate, w_up], dim=0))
            _copy(ffn.w_d.weight, w_down)
        else:
            # Energy-ranked Sparse Upcycling into Shared Expert + E Routed Experts
            _copy(moe.norm.weight, post_norm)
            h_orig = w_gate.shape[0]
            g_f = w_gate.float()
            u_f = w_up.float()
            d_f = w_down.float()

            # Rank hidden channels by combined SwiGLU pathway energy so Shared Expert gets core universal features
            energy = (g_f.norm(dim=1) + u_f.norm(dim=1)) * d_f.norm(dim=0)
            order = torch.argsort(energy, descending=True)

            h_s = moe.shared_hidden
            h_r = moe.routed_hidden
            E = moe.num_experts

            shared_idx = order[: min(h_s, h_orig)]
            if shared_idx.numel() < h_s:
                pad = order[: h_s - shared_idx.numel()]
                shared_idx = torch.cat([shared_idx, pad], dim=0)

            _copy(moe.shared_w_gu.weight, torch.cat([g_f[shared_idx], u_f[shared_idx]], dim=0))
            _copy(moe.shared_w_d.weight, d_f[:, shared_idx])

            rem_idx = order[min(h_s, h_orig) :]
            if rem_idx.numel() == 0:
                rem_idx = order

            # Variance-preserving scale factor for routed output relative to original dense hidden width
            rem_ratio = max(1.0, float(rem_idx.numel()) / float(max(h_r, 1)))
            routed_scale = math.sqrt(min(rem_ratio, float(E))) / math.sqrt(float(max(moe.top_k, 1)))

            for e in range(E):
                # Strided interleaved partition across remaining neurons (wraps cleanly if E*h_r > len(rem))
                start = (e * h_r) % rem_idx.numel()
                e_pos = (torch.arange(h_r, dtype=torch.long) + start) % rem_idx.numel()
                e_idx = rem_idx[e_pos]

                gu_e = torch.cat([g_f[e_idx], u_f[e_idx]], dim=0)
                d_e = d_f[:, e_idx] * (1.0 / routed_scale)
                if mlp_upcycle_noise_std > 0.0:
                    gu_e = gu_e + torch.randn(gu_e.shape, generator=gen) * (mlp_upcycle_noise_std * gu_e.std().clamp_min(1e-4))
                    d_e = d_e + torch.randn(d_e.shape, generator=gen) * (mlp_upcycle_noise_std * d_e.std().clamp_min(1e-4))
                _copy(moe.w_gu.data[e], gu_e)
                _copy(moe.w_d.data[e], d_e)

            moe.b_bal.zero_()

    p_stats = model.count_parameters()
    backbone_total = p_stats["backbone_deltanet"] + p_stats["backbone_swa"] + p_stats["norm_out"]
    return {
        "mode": "dense" if cfg.is_dense_backbone else "moe_upcycle",
        "d_model": D,
        "n_layers": cfg.n_layers,
        "layers_swa": len(cfg.swa_layer_indices),
        "layers_deltanet": cfg.n_layers - len(cfg.swa_layer_indices),
        "copied_tensors": copied_tensors,
        "copied_params": copied_params,
        "backbone_total_params": backbone_total,
        "backbone_coverage_pct": round(100.0 * copied_params / max(backbone_total, 1), 2),
        "trainable_total_params": p_stats["trainable_total"],
        "active_avg_per_patch": p_stats["active_avg_per_patch"],
        "gqa_expanded_layers": gqa_expanded_layers,
        "copied_qk_norm_layers": copied_qk_norm_layers,
        "skipped_qkv_biases": skipped_qkv_biases,
    }


__all__ = ["graft_hf_llama_state_dict", "infer_dcpa_config_from_hf"]
