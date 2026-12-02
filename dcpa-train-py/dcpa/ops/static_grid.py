"""Minimal static-shape byte <-> patch routing primitives (S+1 overflow trash slot, zero syncs)."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class StaticSegmentMap:
    """Pure static-shape byte <-> patch routing map with overflow trash slot `S`."""

    byte_to_seg: torch.Tensor    # [P, T] int32 in [0, S] (S == overflow/pad trash slot)
    intra_seg_pos: torch.Tensor  # [P, T] int32 in [0, max_patch_len] (0-indexed within patch!)
    byte_overflow: torch.Tensor  # [P, T] bool  True for valid bytes mapped to trash slot S
    seg_counts: torch.Tensor     # [P]    int32 valid patch count per lane clamped to [0, S]
    seg_valid: torch.Tensor      # [P, S] bool  valid patch mask
    seg_doc_id: torch.Tensor     # [P, S] int32 >=0 for valid; unique negative sentinel for invalid
    seg_reset: torch.Tensor      # [P, S] bool  True at first patch of each document
    seg_lens: torch.Tensor       # [P, S] int32 byte length of each valid patch (0 for invalid)
    is_seg_start: torch.Tensor   # [P, T] bool  True on first byte of each valid patch
    is_seg_end: torch.Tensor     # [P, T] bool  True on last byte of each valid patch
    byte_valid: torch.Tensor     # [P, T] bool  True where doc_id_byte >= 0


def compute_effective_doc_boundaries(
    doc_id_byte: torch.Tensor,
    doc_start_byte: torch.Tensor,
    doc_end_byte: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute defensive `(byte_valid, eff_doc_start, eff_doc_end)` masks on `[P, T]`."""
    P, T = doc_id_byte.shape
    device = doc_id_byte.device
    byte_valid = doc_id_byte >= 0
    if T == 0:
        empty = torch.zeros((P, 0), device=device, dtype=torch.bool)
        return byte_valid, empty, empty
    if T == 1:
        return byte_valid, byte_valid, byte_valid

    ds_in = doc_start_byte.bool()
    de_in = doc_end_byte.bool()
    doc_change = doc_id_byte[:, 1:] != doc_id_byte[:, :-1]
    start_tail = (ds_in[:, 1:] | doc_change) & byte_valid[:, 1:]
    eff_doc_start = torch.cat([byte_valid[:, 0:1], start_tail], dim=1)
    end_head = (de_in[:, :-1] | start_tail | (~byte_valid[:, 1:])) & byte_valid[:, :-1]
    eff_doc_end = torch.cat([end_head, byte_valid[:, -1:]], dim=1)
    return byte_valid, eff_doc_start, eff_doc_end


def static_segment_scatter_add(
    values: torch.Tensor,
    byte_to_seg: torch.Tensor,
    grid_segs: int,
) -> torch.Tensor:
    """Scatter-add `values [P, T, ...]` into `[P, S+1, ...]` and slice `[:, :S]`."""
    P = values.shape[0]
    S = int(grid_segs)
    tail_shape = values.shape[2:]
    out = torch.zeros((P, S + 1, *tail_shape), device=values.device, dtype=values.dtype)
    idx = byte_to_seg.to(torch.long)
    while idx.ndim < values.ndim:
        idx = idx.unsqueeze(-1)
    if tail_shape:
        idx = idx.expand(values.shape)
    out = out.scatter_add(1, idx, values)
    return out[:, :S]


def static_segment_scatter_at_mask(
    values: torch.Tensor,
    mask: torch.Tensor,
    byte_to_seg: torch.Tensor,
    grid_segs: int,
) -> torch.Tensor:
    """Scatter exactly-one-per-patch masked values into `[P, S, ...]` (non-masked routed to trash `S`)."""
    S = int(grid_segs)
    m = mask.bool()
    m_b = m
    while m_b.ndim < values.ndim:
        m_b = m_b.unsqueeze(-1)
    masked_vals = torch.where(m_b, values, torch.zeros_like(values))
    masked_idx = torch.where(m, byte_to_seg.to(torch.long), torch.full_like(byte_to_seg, S, dtype=torch.long))
    return static_segment_scatter_add(masked_vals, masked_idx, S)


def static_segment_mean(
    values: torch.Tensor,
    byte_to_seg: torch.Tensor,
    seg_lens: torch.Tensor,
    grid_segs: int,
) -> torch.Tensor:
    """Compute exact per-patch mean `[P, S, ...]` safely (0 on empty/invalid patches)."""
    summed = static_segment_scatter_add(values.float(), byte_to_seg, grid_segs)
    denom = seg_lens.float().clamp_min(1.0)
    while denom.ndim < summed.ndim:
        denom = denom.unsqueeze(-1)
    valid = seg_lens > 0
    while valid.ndim < summed.ndim:
        valid = valid.unsqueeze(-1)
    return torch.where(valid, summed / denom, torch.zeros_like(summed)).to(values.dtype)


def static_segment_weighted_mean(
    values: torch.Tensor,
    weights: torch.Tensor,
    byte_to_seg: torch.Tensor,
    seg_lens: torch.Tensor,
    grid_segs: int,
) -> torch.Tensor:
    """Compute exact per-patch weighted mean `[P, S, ...]` safely (0 on empty/invalid patches)."""
    w_f = weights.float()
    w_b = w_f
    while w_b.ndim < values.ndim:
        w_b = w_b.unsqueeze(-1)
    summed = static_segment_scatter_add(values.float() * w_b, byte_to_seg, grid_segs)
    w_sum = static_segment_scatter_add(w_f, byte_to_seg, grid_segs).clamp_min(1e-6)
    while w_sum.ndim < summed.ndim:
        w_sum = w_sum.unsqueeze(-1)
    valid = seg_lens > 0
    while valid.ndim < summed.ndim:
        valid = valid.unsqueeze(-1)
    return torch.where(valid, summed / w_sum, torch.zeros_like(summed)).to(values.dtype)


def gather_seg_to_byte(
    seg_values: torch.Tensor,
    byte_to_seg: torch.Tensor,
) -> torch.Tensor:
    """Gather `[P, S, ...]` patch tensors back to `[P, T, ...]` with a zero trash slot at `S`."""
    P = seg_values.shape[0]
    tail = seg_values.shape[2:]
    zero_trash = torch.zeros((P, 1, *tail), device=seg_values.device, dtype=seg_values.dtype)
    padded = torch.cat([seg_values, zero_trash], dim=1)  # [P, S + 1, ...]
    idx = byte_to_seg.to(torch.long)
    while idx.ndim < padded.ndim:
        idx = idx.unsqueeze(-1)
    if tail:
        idx = idx.expand(P, byte_to_seg.shape[1], *tail)
    return padded.gather(1, idx)


def last_true_pos(mask: torch.Tensor) -> torch.Tensor:
    """O(1)-depth parallel last-True index along dim=1 (MPS/CUDA/CPU native, zero `cummax`!).

    For boolean `mask [P, T]`, returns int32 `pos [P, T]` where `pos[p, t] = max{j <= t : mask[p, j]}`
    (or `-1` if no True exists at or before `t`).
    """
    P, T = mask.shape
    dev = mask.device
    if T == 0:
        return torch.zeros((P, 0), device=dev, dtype=torch.int32)
    m = mask.bool()
    grp = m.to(torch.int64).cumsum(dim=1)  # each True has a strictly unique group id in 1..T
    t_idx = torch.arange(T, device=dev, dtype=torch.int32).unsqueeze(0).expand(P, T)
    scatter_idx = torch.where(m, grp, torch.zeros_like(grp))
    table = torch.full((P, T + 1), -1, device=dev, dtype=torch.int32).scatter(1, scatter_idx, t_idx)
    gathered = table.gather(1, grp)
    return torch.where(grp > 0, gathered, torch.full_like(gathered, -1))


def build_static_segment_map(
    boundaries: torch.Tensor,
    doc_id_byte: torch.Tensor,
    doc_start_byte: torch.Tensor,
    doc_end_byte: torch.Tensor,
    grid_segs: int,
    max_patch_len: int = 16,
) -> StaticSegmentMap:
    """Map causal end-of-patch boundaries `[P, T]` onto static `[P, S]` grid with trash slot `S`.

    Strictly causal invariant:
      `byte_to_seg[t]` = exclusive prefix sum of `eff_end[0..t-1]`, so byte `t`'s patch index
      and `intra_seg_pos[t]` depend ONLY on boundaries strictly before `t` (`< t`)!
    """
    P, T = boundaries.shape
    S = int(grid_segs)
    device = boundaries.device

    byte_valid, eff_doc_start, eff_doc_end = compute_effective_doc_boundaries(
        doc_id_byte, doc_start_byte, doc_end_byte
    )
    eff_end = (boundaries.bool() | eff_doc_end) & byte_valid

    if T > 1:
        prev_end = torch.cat([torch.zeros((P, 1), device=device, dtype=torch.bool), eff_end[:, :-1]], dim=1)
        is_seg_start = (prev_end | eff_doc_start) & byte_valid
        # Exclusive prefix sum of completed segments before t (monotonically 0, 1, 2...)
        seg_id_raw = prev_end.to(torch.int32).cumsum(dim=1)
    else:
        is_seg_start = byte_valid
        seg_id_raw = torch.zeros((P, T), device=device, dtype=torch.int32)

    byte_overflow = byte_valid & (seg_id_raw >= S)
    in_bounds = byte_valid & (~byte_overflow)
    byte_to_seg = torch.where(in_bounds, seg_id_raw, torch.full_like(seg_id_raw, S))

    is_seg_start_valid = is_seg_start & in_bounds
    is_seg_end_valid = eff_end & in_bounds

    # 0-indexed intra-patch byte position (strictly causal < t, MPS/CUDA/CPU native!)
    t_idx = torch.arange(T, device=device, dtype=torch.int32).unsqueeze(0).expand(P, T)
    last_start_pos = last_true_pos(is_seg_start | (~byte_valid))
    intra_seg_pos = torch.where(
        byte_valid,
        (t_idx - last_start_pos).clamp(0, int(max_patch_len)),
        torch.zeros_like(t_idx),
    )

    seg_lens = static_segment_scatter_add(in_bounds.to(torch.int32), byte_to_seg, S)  # [P, S]
    seg_valid = seg_lens > 0
    seg_counts = seg_valid.to(torch.int32).sum(dim=1)  # [P]

    # Scatter doc_id at each patch's first byte; assign unique negative sentinel to invalid slots
    raw_seg_doc = static_segment_scatter_at_mask(
        doc_id_byte.to(torch.int32), is_seg_start_valid, byte_to_seg, S
    )
    lane_off = (torch.arange(P, device=device, dtype=torch.int32) * S).unsqueeze(1)
    slot_off = torch.arange(S, device=device, dtype=torch.int32).unsqueeze(0)
    neg_sentinel = -(lane_off + slot_off + 2)
    seg_doc_id = torch.where(seg_valid, raw_seg_doc, neg_sentinel)

    if S > 1:
        doc_changed = seg_doc_id[:, 1:] != seg_doc_id[:, :-1]
        seg_reset = torch.cat([torch.ones((P, 1), device=device, dtype=torch.bool), doc_changed], dim=1)
    else:
        seg_reset = torch.ones((P, S), device=device, dtype=torch.bool)

    return StaticSegmentMap(
        byte_to_seg=byte_to_seg,
        intra_seg_pos=intra_seg_pos,
        byte_overflow=byte_overflow,
        seg_counts=seg_counts,
        seg_valid=seg_valid,
        seg_doc_id=seg_doc_id,
        seg_reset=seg_reset,
        seg_lens=seg_lens,
        is_seg_start=is_seg_start_valid,
        is_seg_end=is_seg_end_valid,
        byte_valid=byte_valid,
    )


__all__ = [
    "StaticSegmentMap",
    "compute_effective_doc_boundaries",
    "static_segment_scatter_add",
    "static_segment_scatter_at_mask",
    "static_segment_mean",
    "static_segment_weighted_mean",
    "gather_seg_to_byte",
    "last_true_pos",
    "build_static_segment_map",
]
