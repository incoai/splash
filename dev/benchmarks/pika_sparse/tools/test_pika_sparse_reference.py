"""Small, deterministic CPU checks. No model weights or external data."""

import unittest

import torch
from pika_sparse_reference import PikaSparseReference


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(11)

    def test_real_layouts_and_protected_calls(self):
        for frames, tiles, low, high in [(32, 224, 27, 112), (37, 280, 28, 140)]:
            ref = PikaSparseReference((frames, 15, 26), 0)
            self.assertEqual((ref.n, ref.min_keep, ref.max_keep), (tiles, low, high))
            self.assertEqual(int(ref.count.sum()), frames * 15 * 26)
        for s in range(6):
            for b in range(50):
                self.assertEqual(ref.is_dense(s, b), s < 2 or b in (0, 1, 45, 48, 49))
        self.assertIsNone(ref(None, None, None, step=0, block=30))
        with self.assertRaises(ValueError):
            ref.is_dense(6, 2)

    def test_route_threshold_floor_and_cap(self):
        ref = PikaSparseReference((1, 1, 64), 0)  # 16 tiles, keep 3..8
        scores = torch.zeros(3, 16, 16)
        scores[0, :, 10:14] = 1
        scores[1, :, 15] = 99
        scores[2] = 0.26516503
        mask = ref.route(scores)
        self.assertTrue(mask[:, ref.local].all())
        self.assertEqual(
            mask[0, 0].nonzero().flatten().tolist(), [0, 1, 10, 11, 12, 13]
        )
        self.assertEqual(mask[1, 15].nonzero().flatten().tolist(), [0, 14, 15])
        self.assertEqual(
            mask[2, 15].nonzero().flatten().tolist(), [0, 1, 2, 3, 4, 5, 14, 15]
        )

    def test_padded_edges_and_dense_identity(self):
        ref = PikaSparseReference((5, 6, 17), 3)
        ids = torch.tensor(
            [
                (t // 4 * 2 + y // 4) * 5 + x // 4
                for t in range(5)
                for y in range(6)
                for x in range(17)
            ]
        )
        self.assertTrue(torch.equal(ids, ref.row_tile))
        self.assertEqual(ref.count[-1].item(), 2)
        # Constant K within each tile makes the weighted centroid exact for any V.
        q, k, v = torch.randn(3, 1, 2, 513, 8, generator=self.rng)
        k[:, :, 3:] = k.index_select(-2, ids)
        k += 20
        dense = ((q @ k.transpose(-1, -2)) / 8**0.5).softmax(-1) @ v
        out = ref(q, k, v, step=5, block=47, chunk=83)
        torch.testing.assert_close(out, dense, atol=1e-5, rtol=1e-5)

    def test_distinct_fine_path_against_explicit_token_replacement(self):
        ref = PikaSparseReference((1, 1, 19), 2)
        q, k, v, fq, fk = torch.randn(5, 1, 1, 21, 4, generator=self.rng)
        actual = ref(q, k, v, step=2, block=2, fine_qk=(fq, fk), chunk=4)
        kt = k - k.mean(-2, keepdim=True)
        chunks = [slice(i, i + 4) for i in range(2, 21, 4)]

        def means(x):
            return torch.stack([x[0, 0, s].mean(0) for s in chunks])

        keep = ref.route(means(q) @ means(k).T / 2)
        self.assertTrue((~keep).any())
        for i in range(21):
            logits = fq[0, 0, i] @ fk[0, 0].T / 2
            values = v[0, 0].clone()
            if i >= 2:
                for j, s in enumerate(chunks):
                    if not keep[(i - 2) // 4, j]:
                        logits[s] = q[0, 0, i] @ kt[0, 0, s].mean(0) / 2
                        values[s] = v[0, 0, s].mean(0)
            torch.testing.assert_close(actual[0, 0, i], logits.softmax(-1) @ values)

    def test_no_skipped_tiles_and_shape_guard(self):
        ref = PikaSparseReference((1, 1, 2), 0)
        x = torch.randn(2, 1, 2, 8, generator=self.rng).bfloat16()
        out = ref(x, x, x, step=3, block=20)
        self.assertEqual(out.dtype, x.dtype)
        self.assertTrue(out.isfinite().all())
        with self.assertRaises(ValueError):
            ref(x[:, :, :1], x, x, step=3, block=20)


if __name__ == "__main__":
    unittest.main()
