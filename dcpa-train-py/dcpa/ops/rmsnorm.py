"""Float32-protected RMSNorm matching dcpa-core-rs bit-for-bit, with Triton CUDA train + inference fusion."""

from __future__ import annotations

import torch
import torch.nn as nn

from dcpa.ops.triton_fused import (
    fused_add_rmsnorm,
    fused_residual_rmsnorm_inplace,
    fused_rmsnorm,
    fused_rmsnorm_inplace,
)
from dcpa.ops.triton_train_ops import fused_rmsnorm_autograd


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if torch.is_grad_enabled() or torch.compiler.is_compiling():
            y = fused_rmsnorm_autograd(x, self.weight, self.eps)
            if y is not None:
                return y
        return fused_rmsnorm(x, self.weight, self.eps)

    def forward_inplace(self, x: torch.Tensor) -> torch.Tensor:
        """In-place RMSNorm when running inference on owned buffers; autograd-safe fallback otherwise."""
        if torch.is_grad_enabled() or torch.compiler.is_compiling():
            y = fused_rmsnorm_autograd(x, self.weight, self.eps)
            if y is not None:
                return y
        return fused_rmsnorm_inplace(x, self.weight, self.eps)

    def forward_add(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Fused `RMSNorm(a + b)` avoiding intermediate `a + b` HBM write/read on CUDA inference."""
        if torch.is_grad_enabled() or torch.compiler.is_compiling():
            return self.forward(a + b)
        return fused_add_rmsnorm(a, b, self.weight, self.eps)

    def forward_residual_inplace(
        self,
        residual: torch.Tensor,
        delta: torch.Tensor,
        *,
        mutate_target: str = "delta",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused `(sum_out = residual + delta, y_norm = RMSNorm(sum_out))` with safe in-place write."""
        if torch.is_grad_enabled() or torch.compiler.is_compiling():
            s = residual + delta
            return s, self.forward(s)
        return fused_residual_rmsnorm_inplace(
            residual, delta, self.weight, self.eps, mutate_target=mutate_target
        )


__all__ = ["RMSNorm"]
