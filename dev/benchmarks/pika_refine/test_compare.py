"""CPU checks with the reference sampler, small tensors and no weights."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import compare as bench
import numpy as np
import torch

SAMPLING = {
    "knots": [1000, 750, 500, 250, 100, 40, 0],
    "video_shift": 12,
    "audio_shift": 3,
    "method": "renoise",
}


def condition(height, width):
    geometry = SimpleNamespace(
        num_latent_frames=2,
        latent_height=height,
        latent_width=width,
        num_audio_latents=3,
    )
    return {"geometry": geometry}


class CompareTest(unittest.TestCase):
    def test_schedule(self):
        v, a = bench.ladders(SAMPLING, "cpu")
        self.assertEqual(len(v), 7)
        self.assertAlmostEqual(v[-2].item(), 1 / 3)
        self.assertAlmostEqual(a[-2].item(), 1 / 9)
        self.assertEqual((v[-1].item(), a[-1].item()), (0, 0))
        with self.assertRaises(ValueError):
            bench.ladders(dict(SAMPLING, audio_shift=12), "cpu")

    def test_paired_tail(self):
        calls = []

        def predict(noisy_image_or_video, noisy_audio, timestep, audio_timestep, **_):
            calls.append((noisy_image_or_video, noisy_audio, timestep, audio_timestep))
            return noisy_image_or_video, noisy_audio

        levels = bench.ladders(SAMPLING, "cpu")
        low, high = condition(2, 2), condition(4, 4)
        draft, audio = bench.sample(predict, low, levels)
        self.assertEqual(len(calls), 6)
        clean = bench.interpolate(draft, (4, 4))
        noise = bench.target_noise(high, "cpu")
        for x in (clean, clean + 0.15):
            bench.sample(predict, high, levels, clean=(x, audio), noise=noise)
        self.assertEqual(len(calls), 8)
        a, b = calls[-2:]
        torch.testing.assert_close(a[0], (2 * clean + noise[0]) / 3)
        torch.testing.assert_close(a[1], (8 * audio + noise[1]) / 9)
        torch.testing.assert_close(b[0] - a[0], torch.full_like(a[0], 0.1))
        self.assertTrue(torch.equal(a[1], b[1]))
        self.assertTrue(torch.all(b[2] == levels[0][-2]))
        self.assertTrue(torch.all(b[3] == levels[1][-2]))
        with self.assertRaises(ValueError):
            bench.sample(predict, high, levels, clean=(draft, audio), noise=noise)
        noise[0].fill_(float("nan"))
        with self.assertRaises(ValueError):
            bench.sample(predict, high, levels, clean=(clean, audio), noise=noise)

    def test_spatial_only(self):
        frames = torch.tensor([[[[0.0, 4.0], [8.0, 12.0]]]])
        video = torch.cat((frames, frames + 100), dim=0)[None]
        result = bench.interpolate(video, (4, 4))
        self.assertEqual(result[0, 0, 0, 1, 1].item(), 3)
        self.assertTrue(torch.all(result[:, 1] - result[:, 0] == 100))

    def test_mean_and_layout(self):
        mean = torch.arange(6).reshape(1, 2, 3, 1, 1) + 0.0001

        def encode(x, return_dict):
            self.assertEqual(x.shape, (1, 3, 5, 16, 16))
            self.assertAlmostEqual(
                x[0, 0, 0, 0, 0].item(), (1 - 0.485) / 0.229, places=5
            )
            return (SimpleNamespace(mode=lambda: mean),)

        vae = SimpleNamespace(
            vae=SimpleNamespace(encode=encode), device="cpu", video_mean=1, video_std=2
        )
        z = bench.reencode(vae, np.full((5, 16, 16, 3), 255, dtype=np.uint8))
        self.assertTrue(torch.equal(z, (mean.transpose(1, 2) - 1) / 2))

    def test_moviegen(self):
        data = "\n".join(map(str, range(1003))).encode()
        with patch.object(bench, "MOVIEGEN", bench.fingerprint(data)):
            self.assertEqual(bench.prompt_for(data, "M074"), (738, "737"))
            with self.assertRaises(ValueError):
                bench.prompt_for(data, "M000")
            with self.assertRaises(ValueError):
                bench.prompt_for(data + b"!", "M074")

    def test_fidelity(self):
        a = np.full((2, 16, 16, 3), 10, dtype=np.uint8)
        b = a.copy()
        b[0] += 1
        b[1] += 4
        scores = bench.fidelity(a, b)
        self.assertAlmostEqual(scores["mean_psnr_db"], 20 * np.log10(255 / 2))
        self.assertLess(scores["mean_ssim"], 1)
        same = bench.fidelity(a, a)
        self.assertEqual(same["mean_ssim"], 1)
        self.assertIsNone(same["mean_psnr_db"])
        self.assertEqual(same["exact_frames"], 2)

    def test_shared_costs(self):
        keys = (
            "round_trip lanczos control_mux noise "
            "latent_resize latent_step latent_decode_mux "
            "reencoded_resize reencoded_step reencoded_decode_mux"
        )
        stages = {k: {"seconds": 1} for k in keys.split()}
        stages["round_trip"]["seconds"] = 5
        self.assertEqual(
            bench.post_draft_seconds(stages),
            {"lanczos": 7, "latent": 4, "reencoded": 10},
        )

    def test_clip(self):
        pixels = np.zeros((5, 32, 64, 3), dtype=np.uint8)
        pixels[2:] = 255
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.mp4"
            bench.write_mp4(str(path), pixels, 24)
            decoded = bench.read_video(path, (64, 32), 5, 24)
            enlarged = bench.enlarge(decoded, (96, 48))
            self.assertEqual(enlarged.shape, (5, 48, 96, 3))
            self.assertLess(enlarged[1].mean(), enlarged[2].mean())
            with self.assertRaises(ValueError):
                bench.read_video(path, (64, 32), 4, 24)
            with self.assertRaises(ValueError):
                bench.read_video(path, (64, 32), 5, 12)


if __name__ == "__main__":
    unittest.main()
