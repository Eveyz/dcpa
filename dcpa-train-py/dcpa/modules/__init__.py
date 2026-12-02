"""Core modules for DCPA v6 (Brain-Native Loop Hybrid + EpisodicSlotBank + Deep Top-0 MoE)."""

from dcpa.modules.byte_patcher import (
    DynamicBytePatcher,
    LocalByteDecoder,
    LocalByteEncoder,
    PatcherOutput,
)
from dcpa.modules.episodic_bank import EpisodicBankTrace, EpisodicSlotBank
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
    "EpisodicBankTrace",
    "EpisodicSlotBank",
    "PatcherOutput",
    "LocalByteEncoder",
    "DynamicBytePatcher",
    "LocalByteDecoder",
]
