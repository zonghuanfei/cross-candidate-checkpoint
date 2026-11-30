"""Run with python example.py, or python example.py --cuda --candidates 32."""

import argparse

import numpy as np

from candidate_checkpoint import reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--candidates", type=int, choices=(16, 32), default=32)
    args = parser.parse_args()
    count = args.candidates
    heads = 48 if args.cuda else 2
    rng = np.random.default_rng(42)
    # Multiples of 1/64 in this range are exactly representable as BF16.
    root = rng.integers(-64, 65, size=(heads, 128, 128)).astype(np.float32) / 64
    states = rng.standard_normal((count, heads, 128, 128), dtype=np.float32) * 0.05
    states += root
    last = count - 1

    if args.cuda:
        import torch
        from candidate_checkpoint.cuda import pack

        ancestor = torch.from_numpy(root).cuda().bfloat16()
        archive = pack(torch.from_numpy(states).cuda(), ancestor).to_host()
        selected = archive.restore(ancestor, [last]).cpu().numpy()
        complete = archive.restore(ancestor).cpu().numpy()
        expected = reference.pack(states[:, :2], root[:2]).restore(root[:2], [last])
        discrepancy = np.linalg.norm(selected[:, :2] - expected) / np.linalg.norm(
            expected
        )
        assert discrepancy < 0.01, f"CUDA/reference relative difference: {discrepancy}"
    else:
        archive = reference.pack(states, root)
        selected = archive.restore(root, [last])
        complete = archive.restore(root)

    np.testing.assert_array_equal(selected[0], complete[last])
    bits = archive.nbytes * 8 / states.size
    np.testing.assert_allclose(bits, 2 + 1 / count)
    error = np.linalg.norm(selected[0] - states[last]) / np.linalg.norm(states[last])
    print(f"{count} candidates, {heads} heads, {archive.nbytes:,} archive bytes")
    print(
        f"{bits:.5f} bits per element; relative error on the selected candidate: {error:.6f}"
    )
    print("Selected recovery matches the same candidate from full recovery.")


if __name__ == "__main__":
    main()
