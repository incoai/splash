"""Offline plan and raw RGB checks, using synthetic data."""

import importlib.util
import math
import tempfile
import unittest
from pathlib import Path

import h200_pair


class H200Tests(unittest.TestCase):
    def test_plan(self):
        p = h200_pair.plan(100, [str(i) for i in range(1003)])
        self.assertEqual(len(p["cases"]), 100)
        self.assertEqual(
            p["cases"][0], {"id": "M001", "index_zero_based": 5, "prompt": "5"}
        )
        self.assertEqual(
            p["cases"][-1], {"id": "M100", "index_zero_based": 997, "prompt": "997"}
        )
        self.assertEqual(len({c["prompt"] for c in p["cases"]}), 100)
        self.assertEqual(p["reference"], "A")
        self.assertEqual(
            (p["frames"], p["fps"], p["seed"], p["width"], p["height"]),
            (124, 24, 0, 832, 480),
        )
        self.assertEqual(p["text_encoder"], "vendor_bf16")
        self.assertEqual(dict(p["cells"]["Ct"], sparse=True), p["cells"]["CtB"])
        self.assertFalse(p["cells"]["Ct"]["sparse"])
        self.assertIn("dense_steps=2", p["sparse_config_for_CtB_only"])
        self.assertNotIn("prompt", h200_pair.plan(1)["cases"][0])

    def test_bad_source(self):
        for args in ((0,), (101,), (1, ["short"]), (1, [" "] * 1003)):
            with self.assertRaises(ValueError):
                h200_pair.plan(*args)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "PSNR requires NumPy")
    def test_whole_clip_psnr(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / name for name in ("A", "Ct", "CtB")]
            for p, data in zip(
                paths, ([0, 0, 0, 255, 255, 255], [0] * 6, [1, 1, 1, 254, 254, 254])
            ):
                p.write_bytes(bytes(data))
            result = h200_pair.score(paths, 6)
            self.assertAlmostEqual(result["Ct_vs_A_dB"], 10 * math.log10(2))
            self.assertAlmostEqual(result["CtB_vs_A_dB"], 20 * math.log10(255))
            self.assertGreater(result["delta_dB"], 0)
            with self.assertRaises(ValueError):
                h200_pair.score(paths, 5)
            with self.assertRaises(ValueError):
                h200_pair.score([paths[0]] * 3, 6)
            paths[1].write_bytes(paths[0].read_bytes())
            self.assertIsNone(h200_pair.score(paths, 6)["delta_dB"])


if __name__ == "__main__":
    unittest.main()
