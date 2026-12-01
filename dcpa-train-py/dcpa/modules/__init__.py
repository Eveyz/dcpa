"""Core modules for DCPA v5 Minimalist Parallel."""

from dcpa.modules.byte_patcher import (
    DynamicBytePatcher,
    LocalByteDecoder,
    LocalByteEncoder,
    PatcherOutput,
)
from dcpa.modules.gated_deltanet import GatedDeltaNetLayer
from dcpa.modules.moe import DecoupledMoE, SwiGLUFFN
from dcpa.modules.sliding_window import (
    CausalSlidingWindowAttn,
    LocalTransformerBlock,
    SlidingWindowBackboneLayer,
)

__all__ = [
    "SwiGLUFFN",
    "DecoupledMoE",
    "CausalSlidingWindowAttn",
    "LocalTransformerBlock",
    "SlidingWindowBackboneLayer",
    "GatedDeltaNetLayer",
    "PatcherOutput",
    "LocalByteEncoder",
    "DynamicBytePatcher",
    "LocalByteDecoder",
]
