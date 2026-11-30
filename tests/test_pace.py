import unittest

import numpy as np

from candidate_checkpoint import pace, reference


class FoldedBaseTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(334)
        self.root = np.zeros((1, 64, 64), dtype=np.float32)
        self.packed = rng.integers(0, 256, (5, 1, 64, 32), dtype=np.uint8)
        self.scales = rng.uniform(0.01, 0.2, (5, 1, 64, 1)).astype(np.float16)

    def test_archive_matches_independent_dense_input(self):
        q = np.empty((5, 1, 64, 64), dtype=np.float32)
        q[..., ::2] = self.packed % 16
        q[..., 1::2] = self.packed // 16
        dense = (q - 8.0) * self.scales
        direct = pace.pack_base(self.packed, self.scales, self.root)
        expected = reference.pack(dense, self.root)
        np.testing.assert_array_equal(direct.factors, expected.factors)
        np.testing.assert_array_equal(direct.codes, expected.codes)

        packed, scales = pace.restore_base(direct, self.root, [3])
        all_fields = pace.restore_base(direct, self.root)
        for one, full in zip((packed, scales), all_fields):
            np.testing.assert_array_equal(one, full[3:4])
        with self.assertRaises(ValueError):
            pace.restore_base(direct, self.root, [-1])

    def test_requantization_and_nibble_order(self):
        # Four exact levels repeated across every PACE group, with different scales per row.
        levels = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.float32)
        factors = np.zeros((2, 1, 2, 2, 64), dtype=np.float16)
        factors[1, 0, 0, 0, :] = 2 * (np.arange(64) % 2 + 1)
        factors[1, 0, 0, 1, :] = 1
        rows = [0b11100100, 0b00011011]
        codes = np.broadcast_to(np.array(rows, dtype=np.uint8)[:, None], (2, 1024))
        layer = reference.ReferenceLayer(codes, factors)
        packed, scale = pace.restore_base(layer, self.root, [1, 0])
        amp = (np.arange(64) % 2 + 1).reshape(1, 64, 1)
        for index, order in enumerate((levels[::-1], levels)):
            desired = np.broadcast_to(np.tile(order, 16) * amp, (1, 64, 64))
            sc = (3 * amp / 7).astype(np.float16)
            q = (np.rint(desired / sc) + 8).clip(1, 15).astype(np.uint8)
            np.testing.assert_array_equal(scale[index], sc)
            np.testing.assert_array_equal(
                packed[index], q[..., ::2] + 16 * q[..., 1::2]
            )


if __name__ == "__main__":
    unittest.main()
