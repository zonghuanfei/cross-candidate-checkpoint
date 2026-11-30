"""NumPy reference for the archive layout and rank-two quantization math."""

from dataclasses import dataclass

import numpy as np


def _factorize(table):
    residual = table.copy()
    heads, values, keys = residual.shape
    if values != keys:
        raise ValueError("the reference expects square state matrices")
    factors = np.empty((heads, 2, 2, keys), dtype=np.float16)
    for component in range(2):
        pivot = np.square(residual).sum(axis=-1).argmax(axis=-1)
        right = residual[np.arange(heads), pivot]
        left = (residual * right[:, None, :]).sum(axis=-1)
        right = (residual * left[:, :, None]).sum(axis=1)
        right /= np.maximum(np.linalg.norm(right, axis=-1, keepdims=True), 1e-14)
        left = (residual * right[:, None, :]).sum(axis=-1)
        factors[:, component, 0] = left
        factors[:, component, 1] = right
        residual -= left[:, :, None] * right[:, None, :]
    return factors


def _tables(factors):
    left = factors[:, :, :, 0, :].astype(np.float32)
    right = factors[:, :, :, 1, :].astype(np.float32)
    center, spacing = (left[..., :, None] * right[..., None, :]).sum(axis=2)
    return center, np.maximum(spacing, 2.0**-24)


@dataclass(frozen=True)
class ReferenceLayer:
    codes: np.ndarray
    factors: np.ndarray

    @property
    def nbytes(self):
        return self.codes.nbytes + self.factors.nbytes

    def restore(self, ancestor, candidates=None):
        ancestor = np.asarray(ancestor, dtype=np.float32)
        heads, width = self.factors.shape[1], self.factors.shape[-1]
        if ancestor.shape != (heads, width, width):
            raise ValueError("ancestor shape must match the archived state")
        codes = self.codes
        if candidates is not None:
            ids = np.asarray(list(candidates))
            if (
                ids.ndim != 1
                or not len(ids)
                or ids.dtype.kind not in "iu"
                or np.any((ids < 0) | (ids >= len(codes)))
            ):
                raise ValueError(
                    "expected a nonempty sequence of valid candidate indices"
                )
            codes = codes[ids]
        center, spacing = _tables(self.factors)
        unpacked = (codes[..., None] >> np.array([0, 2, 4, 6], dtype=np.uint8)) & 3
        levels = unpacked.reshape(len(codes), *center.shape).astype(np.float32)
        return (
            np.asarray(ancestor, dtype=np.float32) + center + (levels - 1.5) * spacing
        )


def pack(states, ancestor):
    """Pass the same BF16-rounded ancestor values to both pack and restore."""
    states = np.asarray(states, dtype=np.float32)
    ancestor = np.asarray(ancestor, dtype=np.float32)
    if (
        states.ndim != 4
        or min(states.shape) == 0
        or states.shape[1:] != ancestor.shape
        or ancestor.size % 4
    ):
        raise ValueError(
            "expected [B,H,V,K] states and a matching [H,V,K] ancestor; H*V*K must be divisible by four"
        )
    delta = states - ancestor
    low, high = delta.min(axis=0), delta.max(axis=0)
    factors = np.stack((_factorize((low + high) * 0.5), _factorize((high - low) / 3)))
    center, spacing = _tables(factors)
    levels = np.clip(np.rint((delta - center) / spacing + 1.5), 0, 3).astype(np.uint8)
    groups = levels.reshape(len(states), -1, 4)
    codes = (
        groups[..., 0]
        | (groups[..., 1] << 2)
        | (groups[..., 2] << 4)
        | (groups[..., 3] << 6)
    )
    return ReferenceLayer(codes, factors)
