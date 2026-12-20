"""Gemma 4's image preparation (server/images.py prepare_gemma4) against its
processor's sizes (Gemma4ImageProcessor's get_aspect_ratio_preserving_size,
transcribed below), and the placeholder widened between <|image> and
<image|>, as its processor does. dev/tools/gemma4_vision_parity.py compares
the pixels and the tower with mlx-vlm's own."""

import io
import math
import unittest

import numpy as np

from server import frontend, images, protocol
from server.chat_format import GEMMA4
from server.chat_messages import normalize_messages
from server.errors import APIError


def reference_size(height, width, patch=16, max_patches=2520, pool=3):
    """mlx-vlm's get_aspect_ratio_preserving_size, as it reads."""
    target_px = max_patches * (patch**2)
    factor = math.sqrt(target_px / (height * width))
    side_mult = pool * patch
    target_height = int(math.floor(factor * height / side_mult)) * side_mult
    target_width = int(math.floor(factor * width / side_mult)) * side_mult
    if target_height == 0 and target_width == 0:
        raise ValueError("Attempting to resize to a 0 x 0 image.")
    max_side_length = (max_patches // pool**2) * side_mult
    if target_height == 0:
        target_height = side_mult
        target_width = min(int(math.floor(width / height)) * side_mult, max_side_length)
    elif target_width == 0:
        target_width = side_mult
        target_height = min(
            int(math.floor(height / width)) * side_mult, max_side_length
        )
    return target_height, target_width


def png(height, width):
    from PIL import Image

    values = np.random.default_rng(height * 7919 + width).integers(
        0, 256, (height, width, 3), dtype=np.uint8
    )
    buffer = io.BytesIO()
    Image.fromarray(values).save(buffer, "PNG")
    return buffer.getvalue()


class Gemma4SizeTest(unittest.TestCase):
    def test_sizes_are_the_processors(self):
        for height, width in (
            (1080, 1920),
            (48, 48),
            (1, 1),
            (768, 768),
            (3000, 20),
            (20, 3000),
            (17, 4000),
            (513, 211),
        ):
            with self.subTest(height=height, width=width):
                self.assertEqual(
                    images.gemma4_size(height, width, 2520),
                    reference_size(height, width),
                )

    def test_every_supported_budget_sizes_as_the_processor(self):
        for budget in images.GEMMA4_SOFT_TOKEN_CHOICES:
            for height, width in ((1080, 1920), (517, 211), (3000, 20)):
                with self.subTest(budget=budget, height=height, width=width):
                    self.assertEqual(
                        images.gemma4_size(height, width, budget * 9),
                        reference_size(height, width, max_patches=budget * 9),
                    )
        # The largest budget's grid fits its position tables' 10240 rows a side
        # and the engine's patch limit.
        prepared = images.prepare_gemma4(png(1080, 1920), soft_tokens=1120)
        self.assertLessEqual(prepared.tokens, 1120)
        self.assertLessEqual(prepared.grid_height * prepared.grid_width, 16384)

    def test_prepared_grid_is_whole_pooling_windows_within_the_budget(self):
        prepared = images.prepare_gemma4(png(1080, 1920))
        self.assertEqual(prepared.grid_height % 3, 0)
        self.assertEqual(prepared.grid_width % 3, 0)
        self.assertLessEqual(prepared.tokens, images.GEMMA4_SOFT_TOKENS)
        self.assertEqual(
            prepared.tokens, prepared.grid_height * prepared.grid_width // 9
        )
        self.assertEqual(
            len(prepared.pixels), prepared.grid_height * prepared.grid_width * 768
        )
        # A small serving cap lowers the budget below 280 tokens.
        capped = images.prepare_gemma4(png(1080, 1920), images.MIN_PIXELS)
        self.assertLessEqual(capped.tokens, images.MIN_PIXELS // 256 // 9)


class Gemma4PlaceholderTest(unittest.TestCase):
    def test_placeholder_widens_between_the_image_brackets(self):
        ids = {"<|image|>": 9, "<|image>": 7, "<image|>": 8}

        class Tokenizer:
            def convert_tokens_to_ids(self, text):
                return ids[text]

        class App:
            tokenizer = Tokenizer()
            chat_format = GEMMA4
            max_context = 1000
            _image_tags = frontend.Frontend._image_tags
            _image_token_count = frontend.Frontend._image_token_count
            _span = staticmethod(frontend.Frontend._span)
            _expand_image_pads = frontend.Frontend._expand_image_pads

        # Its processor scales an image up or down to the budget: 6 tokens of
        # 3x3 patches fit 96x144 exactly.
        prepared = images.prepare_gemma4(png(96, 144), soft_tokens=6)
        self.assertEqual((prepared.grid_height, prepared.grid_width), (6, 9))
        tokens, spans, _ = App()._expand_image_pads([1, 9, 2], [prepared], [1])
        self.assertEqual(list(tokens), [1, 7, *[9] * 6, 8, 2])
        self.assertEqual((spans[0].offset, spans[0].tokens, spans[0].merge), (2, 6, 3))
        self.assertEqual(App()._image_token_count([1, 9, 2], [prepared]), len(tokens))
        request = protocol.RequestFrame.__new__(protocol.RequestFrame)
        object.__setattr__(request, "image_spans", spans)
        protocol._image_spans_check(request, len(tokens))


class Gemma4BudgetTest(unittest.TestCase):
    """A request's image budget: image_url.max_soft_tokens, else its detail,
    else the server's (--image-soft-tokens), checked against the tower's
    choices; a tower without a budget ignores it."""

    @staticmethod
    def messages(*image_urls):
        content = [{"type": "image_url", "image_url": url} for url in image_urls]
        return normalize_messages([{"role": "user", "content": content}], vision=True)

    def budgets(self, image_format, *image_urls, default=280):
        app = frontend.Frontend.__new__(frontend.Frontend)
        app.image_format = image_format
        app.image_soft_tokens = default
        return app._image_budgets(self.messages(*image_urls))

    def test_budget_of_each_image(self):
        url = "data:image/png;base64,"
        self.assertEqual(
            self.budgets(
                images.GEMMA4_IMAGES,
                {"url": url},
                {"url": url, "detail": "low"},
                {"url": url, "detail": "high"},
                {"url": url, "detail": "auto"},
                {"url": url, "max_soft_tokens": 560, "detail": "low"},
                url,
                default=140,
            ),
            [140, 70, 1120, 140, 560, 140],
        )
        self.assertEqual(
            self.budgets(images.QWEN_IMAGES, {"url": url, "detail": "low"}), [0]
        )
        for refused in ({"url": url, "max_soft_tokens": 300},):
            with self.assertRaises(APIError):
                self.budgets(images.GEMMA4_IMAGES, refused)
        for malformed in (
            {"url": url, "detail": "medium"},
            {"url": url, "max_soft_tokens": "70"},
        ):
            with self.assertRaises(APIError):
                self.messages(malformed)

    def test_cache_keeps_each_budget_apart(self):
        cache = images.ImageCache(images.prepare_gemma4)
        payload = png(517, 211)
        small = cache.describe(payload, images.MAX_PIXELS, 70)
        large = cache.describe(payload, images.MAX_PIXELS, 1120)
        self.assertEqual((small.soft_tokens, large.soft_tokens), (70, 1120))
        self.assertLessEqual(small.tokens, 70)
        self.assertGreater(large.tokens, 280)
        self.assertNotEqual(small.digest_lo, large.digest_lo)
        self.assertEqual(
            len(cache.prepare(payload, images.MAX_PIXELS, soft_tokens=70).pixels),
            small.grid_height * small.grid_width * 768,
        )


if __name__ == "__main__":
    unittest.main()
