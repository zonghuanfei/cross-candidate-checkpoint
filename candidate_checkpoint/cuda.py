"""Pause-time codec for one layer of Gated DeltaNet recurrent states."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from . import kernels

HEADS = 48
HEAD_SIZE = 128
RANK = 2
STATE_SHAPE = (HEADS, HEAD_SIZE, HEAD_SIZE)
NUM_VALUES = HEADS * HEAD_SIZE * HEAD_SIZE


def _check_ancestor(ancestor: torch.Tensor) -> None:
    if (
        not ancestor.is_cuda
        or ancestor.dtype != torch.bfloat16
        or tuple(ancestor.shape) != STATE_SHAPE
        or not ancestor.is_contiguous()
    ):
        raise ValueError(
            "ancestor must be a contiguous CUDA bfloat16 tensor of shape (48, 128, 128)"
        )


@dataclass(frozen=True)
class PackedLayer:
    """codes are private to each candidate; factors are shared by all candidates."""

    codes: torch.Tensor  # uint8 [candidates, NUM_VALUES // 4]
    factors: (
        torch.Tensor
    )  # float16 [center/spacing, head, rank, left/right, coordinate]

    @property
    def nbytes(self) -> int:
        return self.codes.nbytes + self.factors.nbytes

    def to_host(self) -> "PackedLayer":
        return PackedLayer(self.codes.cpu(), self.factors.cpu())

    def _selected_codes(self, candidates):
        count = self.codes.shape[0]
        if candidates is None:
            selected = self.codes
        else:
            ids = tuple(candidates)
            if not ids or any(type(i) is not int or not 0 <= i < count for i in ids):
                raise ValueError(f"candidates must contain indices in [0, {count})")
            if len(ids) == 1:
                selected = self.codes.narrow(0, ids[0], 1)
            else:
                index = torch.tensor(ids, device=self.codes.device, dtype=torch.long)
                selected = self.codes.index_select(0, index)
        return selected

    @torch.inference_mode()
    def restore(
        self, ancestor: torch.Tensor, candidates: Sequence[int] | None = None
    ) -> torch.Tensor:
        """Decode all or selected candidates into FP32, in the requested order."""
        _check_ancestor(ancestor)
        selected = self._selected_codes(candidates)
        device = ancestor.device
        with torch.cuda.device(device):
            # Select on the storage device first, so restoring one host-resident branch
            # transfers just its codes plus the shared factors.
            codes = selected.to(device)
            factors = self.factors.to(device)
            n = codes.shape[0]
            slots = torch.arange(n, device=device, dtype=torch.int32)
            out = torch.empty((n, *STATE_SHAPE), device=device, dtype=torch.float32)
            kernels.reload[(NUM_VALUES // 512, n)](
                factors,
                codes,
                ancestor,
                slots,
                slots,
                out,
                out.stride(0),
                RANK,
                num_warps=4,
            )
        return out


@torch.inference_mode()
def pack(states: torch.Tensor, ancestor: torch.Tensor) -> PackedLayer:
    """Encode FP32 states shaped [16 or 32, 48, 128, 128] relative to one BF16 ancestor."""
    _check_ancestor(ancestor)
    if (
        states.ndim != 4
        or tuple(states.shape[1:]) != STATE_SHAPE
        or states.shape[0] not in (16, 32)
        or states.dtype != torch.float32
        or states.device != ancestor.device
        or not states.is_contiguous()
    ):
        raise ValueError(
            "states must be contiguous FP32 [16 or 32, 48, 128, 128] on the ancestor's GPU"
        )

    device = states.device
    with torch.cuda.device(device):
        n = states.shape[0]
        slots = torch.arange(n, device=device, dtype=torch.int32)
        tables = torch.empty((2, *STATE_SHAPE), device=device, dtype=torch.float32)
        factors = torch.empty(
            (2, HEADS, RANK, 2, HEAD_SIZE), device=device, dtype=torch.float16
        )
        codes = torch.empty((n, NUM_VALUES // 4), device=device, dtype=torch.uint8)
        kernels.headers[(NUM_VALUES // 64,)](
            states, slots, ancestor, tables, states.stride(0), n, num_warps=4
        )
        kernels.factorize[(2 * HEADS,)](tables, factors, RANK, True, num_warps=8)
        kernels.issue[(NUM_VALUES // 64,)](
            states,
            slots,
            ancestor,
            factors,
            codes,
            states.stride(0),
            n,
            RANK,
            num_warps=4,
        )
    return PackedLayer(codes, factors)
