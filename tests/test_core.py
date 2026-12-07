import unittest
import numpy as np
import torch
from star_ovcd import cstf, dctv
from star_ovcd.threshold import regularized_spec
from star_ovcd.data import semantic_labels, PALETTE, manifest


class CoreTests(unittest.TestCase):
    def test_semantic_exchange_and_reversal(self):
        r = np.zeros((2, 2, 3, 3), np.float32)
        r[:, 0] = 0.3
        r[0, 1] = 0.1
        r[1, 1] = 0.9
        t = cstf.transition(r, 0.3)
        np.testing.assert_array_equal(t, cstf.transition(r[::-1].copy(), 0.3))
        self.assertTrue(np.all(t > 0))
        np.testing.assert_array_equal(cstf.transition(np.stack([r[0], r[0]]), 0.3), 0.0)
        r[:, 0] = 1.0
        self.assertTrue(np.isfinite(cstf.transition(r, 0.3)).all())
        np.testing.assert_array_equal(cstf.transition(r, 0.3), 0.0)

    def test_cleanup_and_inclusive_cutoff(self):
        a = np.zeros((64, 64), np.uint8)
        a[5:30, 5:30] = 81
        a[40:45, 40:45] = 255
        y = cstf.decode(a, 81)
        self.assertTrue(y[10, 10])
        self.assertFalse(y[42, 42])
        self.assertFalse(cstf.decode(a, 256).any())

    def test_joint_xor_and_ties(self):
        scores = torch.zeros(49, 20, 20)
        scores[1 * 7 + 5] = 10
        bits, _ = dctv._decode(scores)
        self.assertTrue(np.all(bits == (1 | 16)))
        scores[5 * 7 + 5] = 10
        bits, _ = dctv._decode(scores)
        self.assertFalse(bits.any())

    def test_direction_temporal_transpose_and_own_pair_exclusion(self):
        torch.manual_seed(10)
        memory = dict(
            vectors=torch.randn(49, 12),
            labels=torch.arange(7).repeat_interleave(7),
            sources=torch.arange(49),
        )
        g = dctv.fit_geometry(memory, 0)
        changed = {k: v.clone() for k, v in memory.items()}
        changed["vectors"][0] = 999
        h = dctv.fit_geometry(changed, 0)
        torch.testing.assert_close(g["precision"], h["precision"], rtol=0, atol=0)
        x = torch.randn(2, 12, 3, 3)
        _, forward, _ = dctv.geometry_evidence(x, g)
        _, reverse, _ = dctv.geometry_evidence(x.flip(0), g)
        torch.testing.assert_close(forward, reverse.transpose(0, 1), rtol=0, atol=0)
        self.assertEqual(
            torch.count_nonzero(forward[torch.arange(7), torch.arange(7)]), 0
        )

    def test_reference_selection_order_independent(self):
        pools = [dctv.Reservoir(capacity=12), dctv.Reservoir(capacity=12)]
        torch.manual_seed(1)
        bank = dict(
            vectors=torch.randn(14, 4),
            labels=torch.arange(7).repeat(2),
            dates=torch.arange(2).repeat_interleave(7),
            coords=torch.tensor([[0, 0]] * 14),
        )
        quality = torch.ones(2, 1, 1)
        for p, ids in zip(pools, ([101, 102, 103], [103, 102, 101])):
            for sid in ids:
                p.add(sid, bank, quality)
        for k, a in pools[0].finish(3).items():
            np.testing.assert_array_equal(a, pools[1].finish(3)[k])

    def test_threshold_degenerate_and_histogram_scale(self):
        h = np.zeros(256, np.int64)
        self.assertEqual(regularized_spec(h, 10)["low_u8"], 256)
        h[72] = 100
        self.assertEqual(regularized_spec(h, 10)["low_u8"], 72)
        h[120:150] = np.arange(30)
        self.assertEqual(
            regularized_spec(h, 10)["low_u8"], regularized_spec(h * 3, 10)["low_u8"]
        )

    def test_official_splits_and_palette(self):
        for name, count in [
            ("levir", 2048),
            ("whu", 690),
            ("s2looking", 1000),
            ("second", 1694),
        ]:
            rows = manifest(name)["records"]
            self.assertEqual(len(rows), count)
            self.assertEqual(len({r["id"] for r in rows}), count)
        np.testing.assert_array_equal(
            semantic_labels(PALETTE[None]), np.arange(7)[None]
        )


if __name__ == "__main__":
    unittest.main()
