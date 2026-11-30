"""NumPy reference for archiving the folded base of a PACE-4 (key group 64) layer."""

import numpy as np

from . import reference

GROUP_SIZE = 64


def pack_base(packed, scales, ancestor):
    """Archive [B,H,V,K/2] packed nibbles and [B,H,V,K/64] FP16 scales."""
    packed = np.asarray(packed)
    scales = np.asarray(scales)
    ancestor = np.asarray(ancestor)
    if ancestor.ndim != 3:
        raise ValueError("ancestor must have shape [H,V,K]")
    heads, values, keys = ancestor.shape
    if keys % GROUP_SIZE or min(ancestor.shape) == 0 or values != keys:
        raise ValueError("expected square state matrices with K divisible by 64")
    if (
        packed.dtype != np.uint8
        or packed.ndim != 4
        or packed.shape[1:] != (heads, values, keys // 2)
    ):
        raise ValueError("packed must be uint8 with shape [B,H,V,K/2]")
    if (
        not len(packed)
        or scales.dtype != np.float16
        or scales.shape != (*packed.shape[:3], keys // GROUP_SIZE)
    ):
        raise ValueError(
            "scales must be float16 with shape [B,H,V,K/64] for a nonempty batch"
        )

    q = np.empty((*packed.shape[:3], keys), dtype=np.uint8)
    q[..., 0::2] = packed & 15
    q[..., 1::2] = packed >> 4
    groups = (q.astype(np.float32) - 8).reshape(*scales.shape, GROUP_SIZE)
    base = (groups * scales[..., None]).reshape(len(packed), *ancestor.shape)
    return reference.pack(base, ancestor)


def restore_base(archive, ancestor, candidates=None):
    """Return new packed uint8 bases and FP16 scales, in candidate selection order."""
    base = archive.restore(ancestor, candidates)
    if base.shape[-1] % GROUP_SIZE:
        raise ValueError("PACE-4 requires K divisible by 64")
    groups = base.reshape(*base.shape[:-1], -1, GROUP_SIZE)
    scales = (np.maximum(np.abs(groups).max(axis=-1), 1e-8) / 7).astype(np.float16)
    scales = np.maximum(scales, np.float16(2.0**-24))
    q = np.clip(np.rint(groups / scales[..., None]) + 8, 1, 15).astype(np.uint8)
    q = q.reshape(base.shape)
    return q[..., 0::2] | (q[..., 1::2] << 4), scales
