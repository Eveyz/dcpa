"""Standard 1D Rotary Position Embedding (RoPE) for arbitrary position tensors."""

from __future__ import annotations

import torch


def apply_rope_1d(
    x: torch.Tensor,
    positions: torch.Tensor,
    *,
    theta: float = 10000.0,
) -> torch.Tensor:
    """Apply standard 1D RoPE to `x [..., H, D_h]` using `positions [...]` (int/float).

    Computes sin/cos in float32 for numerical accuracy at long positions, returns `x.dtype`.
    """
    d_h = int(x.shape[-1])
    half = d_h // 2
    device = x.device
    orig_dtype = x.dtype

    inv_freq = 1.0 / (
        float(theta) ** (torch.arange(0, half, device=device, dtype=torch.float32) / float(half))
    )  # [half]
    pos_f = positions.to(device=device, dtype=torch.float32)  # [...]
    freqs = pos_f.unsqueeze(-1) * inv_freq  # [..., half]
    # Broadcast across head dimension (x is [..., H, D_h], freqs is [..., half] -> [..., 1, half])
    cos = freqs.cos().unsqueeze(-2)
    sin = freqs.sin().unsqueeze(-2)

    xf = x.float()
    x1 = xf[..., :half]
    x2 = xf[..., half:]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.cat([out1, out2], dim=-1).to(orig_dtype)


__all__ = ["apply_rope_1d"]
