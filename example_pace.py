"""Archive a synthetic PACE base, offload it and restore one candidate or the entire group."""

import argparse

import numpy as np

from candidate_checkpoint import pace


def sample(batch, heads):
    rng = np.random.default_rng(2026)
    # Binary fractions here have exact BF16 representations.
    root = rng.integers(-32, 33, (heads, 128, 128)).astype(np.float32) / 32
    packed = np.empty((batch, heads, 128, 64), dtype=np.uint8)
    scales = np.empty((batch, heads, 128, 2), dtype=np.float16)
    for b in range(batch):
        state = root + rng.normal(0, 0.1, root.shape).astype(np.float32)
        groups = state.reshape(heads, 128, 2, 64)
        scales[b] = np.maximum(np.abs(groups).max(axis=-1) / 7, 2.0**-24)
        q = (np.rint(groups / scales[b, ..., None]) + 8).clip(1, 15).astype(np.uint8)
        q = q.reshape(root.shape)
        packed[b] = q[..., 0::2] | (q[..., 1::2] << 4)
    return packed, scales, root


def as_float(packed, scales):
    q = np.stack((packed & 15, packed >> 4), axis=-1).astype(np.float32)
    return ((q.reshape(*scales.shape, 64) - 8) * scales[..., None]).reshape(
        *packed.shape[:-1], -1
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--candidates", type=int, choices=(16, 32, 128), default=32)
    args = parser.parse_args()
    n = args.candidates
    packed, scales, root = sample(n, 48 if args.cuda else 2)
    chosen = [n - 1, 0]
    if args.cuda:
        import torch
        from candidate_checkpoint import pace_cuda

        ancestor = torch.from_numpy(root).cuda().bfloat16()

        # Padding between live rows exercises the engine's slot-strided storage layout.
        def slot_view(array):
            x = torch.from_numpy(array).cuda()
            padded = torch.empty(
                (n + 1, x[0].numel() + 16), device=x.device, dtype=x.dtype
            )
            view = padded[1:, : x[0].numel()].view_as(x)
            return view.copy_(x)

        archive = pace_cuda.pack_base(
            slot_view(packed), slot_view(scales), ancestor
        ).to_host()
        full = pace_cuda.restore_base(archive, ancestor)
        output = (torch.empty_like(full[0][:2]), torch.empty_like(full[1][:2]))
        selected = pace_cuda.restore_base(archive, ancestor, chosen, out=output)
        for part, all_rows in zip(selected, full):
            assert torch.equal(part, all_rows[chosen])
        expected = pace.pack_base(packed[:, :2], scales[:, :2], root[:2])
        ref = as_float(*pace.restore_base(expected, root[:2], chosen))
        value = as_float(*(field[:, :2].cpu().numpy() for field in selected))
        diff = np.linalg.norm(value - ref) / np.linalg.norm(ref)
        assert diff < 0.02, f"CUDA/NumPy relative discrepancy {diff:.6g}"
    else:
        archive = pace.pack_base(packed, scales, root)
        full = pace.restore_base(archive, root)
        selected = pace.restore_base(archive, root, chosen)
        for part, all_rows in zip(selected, full):
            np.testing.assert_array_equal(part, all_rows[chosen])

    bits = 8 * archive.nbytes / (n * root.size)
    np.testing.assert_allclose(bits, 2 + 1 / n)
    print(
        f"{n} candidates, {root.shape[0]} heads, {archive.nbytes:,} base archive bytes, {bits:.5f} bits/value"
    )
    print(f"Selected rows {chosen} match full recovery in both PACE fields.")


if __name__ == "__main__":
    main()
