"""Minimal pure-PyTorch ops for DCPA v5 (zero custom Triton kernels)."""

from dcpa.ops.fp32 import fp32_island
from dcpa.ops.rmsnorm import RMSNorm
from dcpa.ops.rope1d import apply_rope_1d
from dcpa.ops.static_grid import (
    StaticSegmentMap,
    build_static_segment_map,
    compute_effective_doc_boundaries,
    gather_seg_to_byte,
    static_segment_mean,
    static_segment_scatter_add,
    static_segment_scatter_at_mask,
)

__all__ = [
    "fp32_island",
    "RMSNorm",
    "apply_rope_1d",
    "StaticSegmentMap",
    "compute_effective_doc_boundaries",
    "static_segment_scatter_add",
    "static_segment_scatter_at_mask",
    "static_segment_mean",
    "gather_seg_to_byte",
    "build_static_segment_map",
]
