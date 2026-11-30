"""Triton kernels operating directly on PACE-4 base fields, with live rows starting at 0."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .kernels import low_headers


@triton.jit
def _read_base(
    packed,
    scales,
    candidate,
    z,
    packed_stride: tl.constexpr,
    scale_stride: tl.constexpr,
):
    pair = tl.load(packed + candidate[:, None] * packed_stride + z[None, :] // 2)
    nibble = (pair.to(tl.int32) >> (4 * (z[None, :] % 2))) & 15
    scale = tl.load(scales + candidate[:, None] * scale_stride + z[None, :] // 64)
    return (nibble.to(tl.float32) - 8.0) * scale.to(tl.float32)


@triton.jit
def measure(
    packed,
    scales,
    root,
    tables,
    packed_stride: tl.constexpr,
    scale_stride: tl.constexpr,
    batch: tl.constexpr,
):
    z = tl.program_id(0) * 64 + tl.arange(0, 64)
    candidate = tl.arange(0, batch).to(tl.int64)
    delta = _read_base(packed, scales, candidate, z, packed_stride, scale_stride)
    delta -= tl.load(root + z)[None, :].to(tl.float32)
    lo, hi = tl.min(delta, 0), tl.max(delta, 0)
    tl.store(tables + z, (hi + lo) * 0.5)
    tl.store(tables + 786432 + z, (hi - lo) / 3.0)


@triton.jit
def encode(
    packed,
    scales,
    root,
    factors,
    codes,
    packed_stride: tl.constexpr,
    scale_stride: tl.constexpr,
    batch: tl.constexpr,
):
    tile = tl.program_id(0)
    z = tile * 64 + tl.arange(0, 64)
    candidate = tl.arange(0, batch).to(tl.int64)
    base = _read_base(packed, scales, candidate, z, packed_stride, scale_stride)
    delta = base - tl.load(root + z)[None, :].to(tl.float32)
    center, spacing = low_headers(factors, z, 2)
    code = tl.clamp(
        libdevice.rint((delta - center[None, :]) / spacing[None, :] + 1.5), 0.0, 3.0
    ).to(tl.int32)
    even, odd = tl.split(tl.reshape(code, (batch, 32, 2)))
    even, odd = tl.split(tl.reshape(even | (odd << 2), (batch, 16, 2)))
    tl.store(
        codes + candidate[:, None] * 196608 + tile * 16 + tl.arange(0, 16)[None, :],
        (even | (odd << 4)).to(tl.uint8),
    )


@triton.jit
def decode(
    factors,
    codes,
    root,
    packed,
    scales,
    packed_stride: tl.constexpr,
    scale_stride: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    z = tile * 512 + tl.arange(0, 512)
    byte = tl.load(codes + row * 196608 + z // 4)
    q = (byte.to(tl.int32) >> (2 * (z % 4))) & 3
    center, spacing = low_headers(factors, z, 2)
    values = (
        tl.load(root + z).to(tl.float32) + center + (q.to(tl.float32) - 1.5) * spacing
    )
    groups = tl.reshape(values, (8, 64))
    scale = (
        (tl.maximum(tl.max(tl.abs(groups), 1), 1.0e-8) / 7.0)
        .to(tl.float16)
        .to(tl.float32)
    )
    scale = tl.maximum(scale, 5.960464477539063e-8)
    nibbles = tl.clamp(libdevice.rint(groups / scale[:, None]) + 8.0, 1.0, 15.0).to(
        tl.int32
    )
    lo, hi = tl.split(tl.reshape(nibbles, (256, 2)))
    tl.store(
        packed + row * packed_stride + tile * 256 + tl.arange(0, 256),
        (lo | (hi << 4)).to(tl.uint8),
    )
    tl.store(scales + row * scale_stride + tile * 8 + tl.arange(0, 8), scale)
