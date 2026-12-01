"""Clean FP32-protected RMSNorm (uses PyTorch native F.rms_norm when available, zero custom Triton)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from dcpa.ops.fp32 import fp32_island


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with fp32_island(x.device):
            xf = x.float()
            if hasattr(F, "rms_norm"):
                y = F.rms_norm(xf, (self.dim,), self.weight.float(), self.eps)
            else:
                inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
                y = xf * inv * self.weight.float()
        return y.to(x.dtype)


__all__ = ["RMSNorm"]
