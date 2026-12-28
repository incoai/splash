"""Adaptive visual token budgeting and image_url.detail tests for Inkling-2-Mini."""

import base64
import io
import unittest

import numpy as np
from PIL import Image, ImageDraw
from server import images
from server.chat_messages import media_details, media_part, media_urls


def png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def smooth_gradient(width: int = 2000, height: int = 2000) -> Image.Image:
    x = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
    y = np.linspace(0, 255, height, dtype=np.uint8)[:, None]
    r = np.broadcast_to(x, (height, width))
    g = np.broadcast_to(y, (height, width))
    b = ((r.astype(np.uint16) + g.astype(np.uint16)) // 2).astype(np.uint8)
    return Image.fromarray(np.stack([r, g, b], axis=-1), "RGB")


def dense_text_grid(width: int = 2000, height: int = 2000) -> Image.Image:
    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    for y in range(20, height - 20, 24):
        for x in range(20, width - 40, 14):
            draw.rectangle([x, y, x + 7, y + 12], fill=(0, 0, 0))
    return image


class AdaptiveVisionBudgetTest(unittest.TestCase):
    def test_fixed_default_preserves_ceiling_and_honors_explicit_detail(self):
        smooth_bytes = png_bytes(smooth_gradient())
        fixed_default = images.prepare_inkling(smooth_bytes)
        explicit_low = images.prepare_inkling(smooth_bytes, detail="low")
        explicit_high = images.prepare_inkling(smooth_bytes, detail="high")
        self.assertEqual(fixed_default.tokens, explicit_high.tokens)
        self.assertGreater(fixed_default.tokens, 2048)
        self.assertLessEqual(explicit_low.tokens, 256)

    def test_auto_budgets_follow_complexity_detail_and_image_count(self):
        smooth = smooth_gradient()
        dense = dense_text_grid()
        noise = Image.fromarray(
            np.random.default_rng(1).integers(0, 256, (2000, 2000, 3), dtype=np.uint8),
            "RGB",
        )
        self.assertLess(images.image_complexity_score(smooth), 0.08)
        self.assertGreaterEqual(images.image_complexity_score(dense), 0.08)
        self.assertGreaterEqual(images.image_complexity_score(noise), 0.28)

        smooth_bytes = png_bytes(smooth)
        dense_bytes = png_bytes(dense)
        noise_bytes = png_bytes(noise)

        auto_smooth = images.prepare_inkling(
            smooth_bytes, detail="auto", image_count=1, budget_mode="auto"
        )
        auto_dense = images.prepare_inkling(
            dense_bytes, detail="auto", image_count=1, budget_mode="auto"
        )
        auto_noise = images.prepare_inkling(
            noise_bytes, detail="auto", image_count=1, budget_mode="auto"
        )
        low = images.prepare_inkling(
            dense_bytes, detail="low", image_count=1, budget_mode="auto"
        )
        high = images.prepare_inkling(
            smooth_bytes, detail="high", image_count=1, budget_mode="auto"
        )
        multi = images.prepare_inkling(
            dense_bytes, detail="auto", image_count=4, budget_mode="auto"
        )

        self.assertLessEqual(auto_smooth.tokens, 576)
        self.assertGreaterEqual(auto_dense.tokens, 1024)
        self.assertGreater(auto_dense.tokens, auto_smooth.tokens)
        self.assertGreater(auto_noise.tokens, 2048)
        self.assertLessEqual(low.tokens, 256)
        self.assertGreater(high.tokens, 2048)
        self.assertGreaterEqual(multi.tokens, 256)
        self.assertLessEqual(multi.tokens, images.max_patches(images.MAX_PIXELS) // 16)

    def test_cache_key_and_message_details_stay_separated(self):
        url = "data:image/png;base64," + base64.b64encode(
            png_bytes(dense_text_grid())
        ).decode("ascii")
        cache = images.ImageCache(
            images.prepare_inkling, images.MAX_PIXELS, budget_mode="auto"
        )
        low = cache.describe(url, detail="low", image_count=1)
        auto = cache.describe(url, detail="auto", image_count=1)
        self.assertLessEqual(low.tokens, 256)
        self.assertGreaterEqual(auto.tokens, 1024)
        self.assertNotEqual(low.tokens, auto.tokens)

        messages = [
            {
                "role": "user",
                "content": [
                    media_part(url, "image_url", "low"),
                    media_part(url, "image_url", "auto"),
                    media_part(url, "image_url", "high"),
                ],
            }
        ]
        self.assertEqual(len(media_urls(messages, "image_url")), 3)
        self.assertEqual(media_details(messages, "image_url"), ["low", "auto", "high"])
        non_inkling = images.ImageCache(
            images.prepare, images.MAX_PIXELS, budget_mode="auto"
        )
        plain = non_inkling.describe(url, detail="low", image_count=2)
        self.assertGreater(plain.tokens, 0)


if __name__ == "__main__":
    unittest.main()
