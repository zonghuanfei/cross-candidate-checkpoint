"""Archive and restore PACE-4 folded bases, one layer at a time."""

import torch

from . import kernels, pace_kernels
from .cuda import (
    HEADS,
    HEAD_SIZE,
    NUM_VALUES,
    RANK,
    STATE_SHAPE,
    PackedLayer,
    _check_ancestor,
)


def _check_fields(packed, scales, ancestor, batch):
    """The serving pool may leave gaps between consecutive candidates' fields."""
    layouts = (
        (packed, torch.uint8, (*STATE_SHAPE[:2], HEAD_SIZE // 2)),
        (scales, torch.float16, (*STATE_SHAPE[:2], HEAD_SIZE // 64)),
    )
    for tensor, dtype, shape in layouts:
        if (
            tensor.device != ancestor.device
            or tensor.dtype != dtype
            or tuple(tensor.shape) != (batch, *shape)
            or not tensor[0].is_contiguous()
            or tensor.stride(0) < tensor[0].numel()
        ):
            raise ValueError(
                f"expected {dtype} [{batch}, {shape}] with contiguous, distinct rows on the ancestor GPU"
            )


@torch.inference_mode()
def pack_base(packed, scales, ancestor):
    """Pass active rows only, excluding the engine's reserved padding slot."""
    _check_ancestor(ancestor)
    if packed.ndim != 4 or packed.shape[0] not in (16, 32, 128):
        raise ValueError("expected a group of 16, 32 or 128 live candidates")
    batch = packed.shape[0]
    _check_fields(packed, scales, ancestor, batch)
    device = ancestor.device
    with torch.cuda.device(device):
        tables = torch.empty((2, *STATE_SHAPE), dtype=torch.float32, device=device)
        factors = torch.empty(
            (2, HEADS, RANK, 2, HEAD_SIZE), dtype=torch.float16, device=device
        )
        codes = torch.empty((batch, NUM_VALUES // 4), dtype=torch.uint8, device=device)
        strides = packed.stride(0), scales.stride(0)
        pace_kernels.measure[(NUM_VALUES // 64,)](
            packed, scales, ancestor, tables, *strides, batch, num_warps=4
        )
        kernels.factorize[(2 * HEADS,)](tables, factors, RANK, True, num_warps=8)
        pace_kernels.encode[(NUM_VALUES // 64,)](
            packed, scales, ancestor, factors, codes, *strides, batch, num_warps=4
        )
    return PackedLayer(codes, factors)


@torch.inference_mode()
def restore_base(archive, ancestor, candidates=None, *, out=None):
    """Restore in selection order. Optional out=(S, SC) accepts live destination slot views."""
    _check_ancestor(ancestor)
    selected = archive._selected_codes(candidates)
    count = selected.shape[0]
    device = ancestor.device
    if out is None:
        packed = torch.empty(
            (count, HEADS, HEAD_SIZE, HEAD_SIZE // 2), dtype=torch.uint8, device=device
        )
        scales = torch.empty(
            (count, HEADS, HEAD_SIZE, HEAD_SIZE // 64),
            dtype=torch.float16,
            device=device,
        )
    else:
        packed, scales = out
        _check_fields(packed, scales, ancestor, count)
    with torch.cuda.device(device):
        codes = selected.to(device)
        factors = archive.factors.to(device)
        pace_kernels.decode[(NUM_VALUES // 512, count)](
            factors,
            codes,
            ancestor,
            packed,
            scales,
            packed.stride(0),
            scales.stride(0),
            num_warps=4,
        )
    return packed, scales
