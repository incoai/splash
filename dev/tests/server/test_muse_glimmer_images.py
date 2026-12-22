"""Muse Glimmer's image preparation (server/images.py prepare_muse) against
its reference processor, transformers' MuseGlimmerImageProcessor
(image_processing_muse_glimmer.py): the sizes its smart_resize gives,
pinned below as it returned them, and where the installed transformers has
it, run from its source on those and many more; the steps it takes to a
pinned size's pixels, transcribed below in Pillow; and its images through
the server: an image part's placeholder widened to its tokens between
<|image_start|> and <|image_end|> in Chat and Messages requests, refused
when the model serves text only, and a video part refused by a server
without the family's video format (test_muse_glimmer_videos.py serves
them)."""

import ast
import base64
import hashlib
import importlib.util
import io
import itertools
import json
import math
import random
import struct
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from dev.tests import server_fixtures as fixtures
from dev.tests.server.test_chat_formats import (
    muse_format,
    muse_ready,
    muse_tokenizer,
)
from server import constraints, images
from server.chat_format import MUSE_GLIMMER

# The reference's cap, max_image_tokens of the release's processor_config.json,
# which the serving default gives too, and the side of a token in pixels.
MAX_TOKENS = 4096
TOKEN = 28


def reference_smart_resize(module="image_processing_muse_glimmer.py"):
    """smart_resize of transformers' module of Muse Glimmer's processors
    (its image_processing_muse_glimmer.py, or video_processing_muse_glimmer.py
    for its videos), as the installed source writes it: the function alone,
    which is arithmetic, since its module imports torch. None where the
    installed transformers has no such file."""
    package = Path(importlib.util.find_spec("transformers").origin).parent
    source = package / "models/muse_glimmer" / module
    if not source.exists():
        return None
    functions = [
        node
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "smart_resize"
    ]
    scope = {"itertools": itertools, "math": math}
    exec(compile(ast.Module(functions, []), str(source), "exec"), scope)
    return scope.get("smart_resize")


def encoded(image, format="PNG", **options):
    buffer = io.BytesIO()
    image.save(buffer, format=format, **options)
    return buffer.getvalue()


def pattern(width, height, mode="RGB", seed=0):
    """An image of random values of `mode` (RGB, RGBA or LA)."""
    from PIL import Image

    channels = {"RGB": 3, "RGBA": 4, "LA": 2}[mode]
    values = np.random.default_rng(seed).integers(
        0, 256, (height, width, channels), dtype=np.uint8
    )
    return Image.fromarray(values, mode)


def reference_pixels(image):
    """The pixels the reference resizes an upright PIL image to, before it
    rescales and normalizes them, as its steps read: RGB as the mode
    converts (convert_to_rgb), at the size its smart_resize gives (SIZES,
    pinned as it returned them), with the filter the processor names
    (LANCZOS, resample 1 of the release's processor_config.json). Its own
    resize runs in torchvision, which no test here has: this is the same
    filter in Pillow, which says what Splash's pixels are, not that
    torchvision's are equal. An image of a size SIZES lacks is a KeyError:
    add the size as the reference resizes it."""
    from PIL import Image

    height, width = SIZES[image.height, image.width]
    rgb = image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    return rgb.tobytes(), (height // TOKEN, width // TOKEN)


class MuseSizeTest(unittest.TestCase):
    """The size an image is resized to is the reference's, for every size:
    whole 28-pixel tokens within the cap, the grid nearest its ratio. The
    sizes of SIZES and CAPPED_SIZES are the reference's as it returned
    them, checked without it; where the installed transformers has it, they
    and many more are checked against it."""

    def reference(self):
        reference = reference_smart_resize()
        if reference is None:
            self.skipTest("the installed transformers has no Muse Glimmer processor")
        return reference

    def test_sizes_the_reference_gives(self):
        for size, expected in SIZES.items():
            with self.subTest(size=size):
                self.assertEqual(images.muse_size(*size, images.MAX_PIXELS), expected)
        self.assertEqual(images.max_patches(images.MAX_PIXELS) // 4, MAX_TOKENS)

    def test_a_lower_serving_cap_gives_the_reference_s_sizes_at_its_tokens(self):
        for max_pixels, (tokens, sizes) in CAPPED_SIZES.items():
            self.assertEqual(images.max_patches(max_pixels) // 4, tokens)
            for size, expected in sizes.items():
                with self.subTest(max_pixels=max_pixels, size=size):
                    self.assertEqual(images.muse_size(*size, max_pixels), expected)

    def test_the_pinned_sizes_are_the_reference_s(self):
        reference = self.reference()
        for tokens, sizes in ((MAX_TOKENS, SIZES), *CAPPED_SIZES.values()):
            for size, expected in sizes.items():
                with self.subTest(tokens=tokens, size=size):
                    self.assertEqual(reference(*size, TOKEN, tokens), expected)

    def test_the_size_is_the_reference_s_on_many_sizes(self):
        reference = self.reference()
        sides = (1, 2, 13, 14, 15, 27, 28, 29, 41, 42, 56, 100, 224, 447, 448, 449)
        sides += (512, 640, 768, 1000, 1024, 1080, 1792, 1920, 2048, 2560, 3000)
        sides += (4096, 5000, 8192, 16000, 50000, 200000)
        generator = random.Random(183)
        sizes = [
            *itertools.product(range(1, 65), repeat=2),
            *itertools.product(sides, repeat=2),
            # Any shape, a side of one pixel to a hundred thousand.
            *(
                tuple(round(10 ** generator.uniform(0, 5)) for _ in range(2))
                for _ in range(20000)
            ),
        ]
        refused = 0
        for height, width in sizes:
            expected = reference(height, width, TOKEN, MAX_TOKENS)
            # The reference sizes a strip of one row of tokens longer than
            # its cap past the cap, which Splash refuses, and nothing else.
            over = expected[0] * expected[1] > MAX_TOKENS * TOKEN * TOKEN
            try:
                size = images.muse_size(height, width, images.MAX_PIXELS)
            except images.ImageError:
                size = None
            if size != (None if over else expected):
                self.fail(f"{height} x {width}: {size}, the reference {expected}")
            if over:
                refused += 1
                self.assertGreater(
                    max(height, width) / min(height, width), MAX_TOKENS, (height, width)
                )
                self.assertEqual(min(expected), TOKEN)
        self.assertGreater(refused, 0)

    def test_a_size_holds_whole_tokens_within_the_cap(self):
        generator = random.Random(7)
        for _ in range(2000):
            height, width = (round(10 ** generator.uniform(0, 4.3)) for _ in range(2))
            try:
                rows, columns = images.muse_size(height, width, images.MAX_PIXELS)
            except images.ImageError:
                continue
            self.assertEqual((rows % TOKEN, columns % TOKEN), (0, 0))
            self.assertGreaterEqual(min(rows, columns), TOKEN)
            self.assertLessEqual((rows // TOKEN) * (columns // TOKEN), MAX_TOKENS)

    def test_a_strip_longer_than_the_cap_and_a_budget_out_of_range_are_refused(self):
        for height, width in ((1, 200000), (200000, 1), (10, 2_000_000)):
            with self.subTest(size=(height, width)):
                with self.assertRaisesRegex(images.ImageError, "too narrow"):
                    images.muse_size(height, width, images.MAX_PIXELS)
        # The longest strip of one row of tokens is the cap's.
        self.assertEqual(
            images.muse_size(28, 28 * MAX_TOKENS, images.MAX_PIXELS),
            (28, 28 * MAX_TOKENS),
        )
        for arguments in ((0, 10, images.MAX_PIXELS), (10, 10, images.MAX_PIXELS + 1)):
            with self.subTest(arguments=arguments):
                with self.assertRaises(images.ImageError):
                    images.muse_size(*arguments)


# Sizes (height, width) and what the reference resizes them to at its cap,
# as its smart_resize returned them (transformers 5.15.1, patch_size 28 and
# max_tokens 4096, the arguments its processor passes it): these, and the
# sizes of the images MusePreparationTest prepares. A square between two
# sizes is as near the smaller as the larger: the reference takes the one a
# set of the candidates lists first.
SIZES = {
    (1, 1): (28, 28),
    (28, 28): (28, 28),
    (42, 28): (28, 28),
    (448, 448): (448, 448),
    (512, 512): (532, 532),
    (1024, 1024): (1036, 1036),
    (1080, 1920): (1092, 1932),
    (1920, 1080): (1932, 1092),
    (4000, 3000): (2044, 1540),
    (100, 10000): (112, 10024),
    (37, 251): (28, 224),
    (1, 114688): (28, 114688),
    # The other images MusePreparationTest prepares.
    (84, 56): (84, 56),
    (30, 50): (28, 56),
    (123, 457): (112, 448),
    (1300, 2200): (1288, 2184),
    (2100, 2800): (1540, 2044),
    (28, 56): (28, 56),
    (26, 19): (28, 28),
    (17, 33): (28, 56),
    (48, 64): (56, 84),
    (5000, 7200): (1484, 2128),
    # A shape whose grid is not its transpose's transposed.
    (20, 29): (28, 56),
    (29, 20): (28, 28),
}

# Serving caps below the default (max_pixels), the tokens each allows an
# image (its pixels in 16-pixel patches, four patches to a token), and sizes
# (height, width) with what the reference resizes them to within those
# tokens, as its smart_resize returned them (transformers 5.15.1).
CAPPED_SIZES = {
    65_536: (
        64,
        {
            (1, 1): (28, 28),
            (300, 500): (168, 280),
            (1080, 1920): (168, 280),
            (4000, 3000): (252, 196),
        },
    ),
    262_144: (
        256,
        {
            (1, 1): (28, 28),
            (300, 500): (308, 504),
            (1080, 1920): (336, 588),
            (4000, 3000): (504, 392),
        },
    ),
    1_048_576: (
        1024,
        {
            (1, 1): (28, 28),
            (300, 500): (308, 504),
            (1080, 1920): (672, 1176),
            (4000, 3000): (1008, 756),
        },
    ),
    3_000_000: (
        2929,
        {
            (1, 1): (28, 28),
            (300, 500): (308, 504),
            (1080, 1920): (1092, 1932),
            (4000, 3000): (1736, 1316),
        },
    ),
}


class MusePreparationTest(unittest.TestCase):
    def check_against_reference(self, image, payload=None):
        prepared = images.prepare_muse(payload or encoded(image), images.MAX_PIXELS)
        pixels, (rows, columns) = reference_pixels(image)
        self.assertEqual(prepared.tokens, rows * columns)
        self.assertEqual(
            (prepared.grid_height, prepared.grid_width, prepared.patch),
            (2 * rows, 2 * columns, images.MUSE_PATCH),
        )
        self.assertEqual((prepared.content_height, prepared.content_width), (0, 0))
        self.assertEqual(len(prepared.pixels), rows * TOKEN * columns * TOKEN * 3)
        self.assertEqual(prepared.pixels, pixels)
        return prepared

    def test_images_resize_into_the_grid_nearest_their_shape(self):
        from PIL import Image

        for height, width in PREPARED:
            with self.subTest(size=(height, width)):
                self.check_against_reference(pattern(width, height, seed=width))
        # An image of whole tokens already is not resampled.
        image = pattern(56, 84, seed=5)
        self.assertEqual(
            images.prepare_muse(encoded(image), images.MAX_PIXELS).pixels,
            image.tobytes(),
        )
        # An image of one colour is that colour at the size it is resized
        # to, as any filter whose weights sum to one keeps it.
        image = Image.new("RGB", (50, 30), (40, 90, 200))
        height, width = SIZES[30, 50]
        self.assertEqual(
            images.prepare_muse(encoded(image), images.MAX_PIXELS).pixels,
            bytes((40, 90, 200)) * (height * width),
        )

    def test_other_modes_convert_as_the_reference_converts_them(self):
        from PIL import Image

        # The processor composites nothing: a transparent pixel is the colour
        # it stores.
        rgba = pattern(56, 28, "RGBA", seed=3)
        prepared = self.check_against_reference(rgba)
        self.assertEqual(prepared.pixels, rgba.convert("RGB").tobytes())
        self.check_against_reference(pattern(19, 26, "LA", seed=4))
        self.check_against_reference(pattern(33, 17, seed=5).convert("L"))
        palette = pattern(33, 17, seed=5).convert(
            "P", palette=Image.Palette.ADAPTIVE, colors=8
        )
        self.check_against_reference(palette)
        self.check_against_reference(
            pattern(64, 48, seed=6),
            encoded(pattern(64, 48, seed=6), "WEBP", lossless=1),
        )

    def test_a_turned_image_takes_the_size_of_its_upright_sides(self):
        from PIL import ExifTags, Image, ImageOps

        # The grid nearest a shape is not always its transpose's transposed:
        # a camera's image is sized as it is shown, upright. Stored 20 pixels
        # high and 29 wide and turned a quarter, it is shown 29 high and 20
        # wide, and resized as SIZES has that size, not as it is stored.
        self.assertNotEqual(SIZES[20, 29][::-1], SIZES[29, 20])
        exif = Image.Exif()
        exif[ExifTags.Base.Orientation] = 6
        payload = encoded(pattern(29, 20, seed=1), exif=exif)
        upright = ImageOps.exif_transpose(Image.open(io.BytesIO(payload)))
        self.assertEqual((upright.height, upright.width), (29, 20))
        self.check_against_reference(upright, payload)

    def test_a_jpeg_past_the_source_limit_decodes_reduced_into_the_same_grid(self):
        from PIL import Image

        # 36 megapixels, more than any image but a JPEG may hold, decoded at
        # a fraction of its size that is still at least its grid's.
        image = Image.new("RGB", (7200, 5000), (40, 90, 200))
        payload = encoded(image, "JPEG")
        prepared = images.prepare_muse(payload, images.MAX_PIXELS)
        height, width = SIZES[5000, 7200]
        self.assertEqual(
            (prepared.grid_height, prepared.grid_width),
            (height // images.MUSE_PATCH, width // images.MUSE_PATCH),
        )
        self.assertEqual(len(prepared.pixels), height * width * 3)
        with self.assertRaisesRegex(images.ImageError, "pixel limit"):
            images.prepare_muse(encoded(image), images.MAX_PIXELS)

    def test_the_digest_covers_the_grid_and_pixels(self):
        prepared = images.prepare_muse(encoded(pattern(50, 30)), images.MAX_PIXELS)
        digest = hashlib.sha256(struct.pack("<II", 2, 4) + prepared.pixels).digest()
        self.assertEqual(
            (prepared.digest_lo, prepared.digest_hi), struct.unpack_from("<QQ", digest)
        )
        other = images.prepare_muse(encoded(pattern(50, 30, seed=9)), images.MAX_PIXELS)
        self.assertNotEqual(other.digest_lo, prepared.digest_lo)

    def test_undecodable_payloads_are_image_errors(self):
        with self.assertRaises(images.ImageError):
            images.prepare_muse(b"not an image", images.MAX_PIXELS)

    def test_its_format_is_a_value_of_the_image_formats(self):
        self.assertEqual(
            (images.MUSE_IMAGES.name, images.MUSE_IMAGES.patch), ("muse", 14)
        )
        self.assertIs(images.MUSE_IMAGES.prepare, images.prepare_muse)
        self.assertEqual(
            (MUSE_GLIMMER.image_pad, MUSE_GLIMMER.image_open, MUSE_GLIMMER.image_close),
            ("<|patch|>", "<|image_start|>", "<|image_end|>"),
        )
        # The tokens around an image's placeholder come two or none, and only
        # with a placeholder.
        for changes in (
            {"image_close": ""},
            {"image_open": ""},
            {"image_pad": None},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(MUSE_GLIMMER, **changes)

    def test_an_engine_that_serves_images_needs_its_image_tokens(self):
        tokenizer = muse_tokenizer()
        chat_format = muse_format(tokenizer)
        vision = replace(muse_ready(tokenizer), vision=True)
        constraints.check_capabilities(tokenizer, chat_format, vision)
        for changed, refusal in (
            ({"image_pad": "<|patch|>x"}, "image placeholder '<\\|patch\\|>x'"),
            ({"image_close": "<|image_end|>x"}, "image's tag '<\\|image_end\\|>x'"),
            ({"image_open": "x<|image_start|>"}, "image's tag 'x<\\|image_start\\|>'"),
        ):
            with self.subTest(changed=changed):
                with self.assertRaisesRegex(
                    constraints.TokenizerContractError, refusal
                ):
                    constraints.check_capabilities(
                        tokenizer, replace(chat_format, **changed), vision
                    )


# Images (height, width) prepared against the reference's steps; SIZES has
# the size the reference resizes each to.
PREPARED = (
    (1, 1),
    (28, 28),
    (84, 56),
    (30, 50),
    (123, 457),
    (1300, 2200),
    (2100, 2800),
)


def data_url(image):
    return "data:image/png;base64," + base64.b64encode(encoded(image)).decode()


class MuseImageRequestTest(fixtures.HarnessTestCase):
    """Images through the server with Muse Glimmer's format, template and
    tokenizer: the template writes one <|patch|> for an image part, which
    the frontend widens to the image's tokens and sets between
    <|image_start|> and <|image_end|>, as the reference processor does."""

    @classmethod
    def setUpClass(cls):
        cls.tokenizer = muse_tokenizer()
        ids = cls.tokenizer.convert_tokens_to_ids
        cls.patch, cls.start, cls.end = map(
            ids, ("<|patch|>", "<|image_start|>", "<|image_end|>")
        )
        cls.stop = ids("<|eot|>")

    def harness(self, *plans, **options):
        return super().harness(
            fixtures.FakeRuntime(*plans),
            tokenizer=self.tokenizer,
            chat_format=muse_format(self.tokenizer),
            image_format=images.MUSE_IMAGES,
            max_context=16384,
            **options,
        )

    def check_images(self, request, prepared_images):
        """The request's prompt holds each image as <|image_start|>, its
        tokens' placeholders and <|image_end|>, its span over the
        placeholders, and it gives the pixels of each in its 14-pixel
        patches by span."""
        frame = request.frame
        prompt = list(frame.prompt_tokens)
        self.assertEqual(len(frame.image_spans), len(prepared_images))
        for index, (span, prepared) in enumerate(
            zip(frame.image_spans, prepared_images)
        ):
            self.assertEqual(prompt[span.offset - 1], self.start)
            self.assertEqual(
                prompt[span.offset : span.offset + span.tokens],
                [self.patch] * prepared.tokens,
            )
            self.assertEqual(prompt[span.offset + span.tokens], self.end)
            self.assertEqual(
                (
                    span.tokens,
                    span.grid_height,
                    span.grid_width,
                    span.patch,
                    span.digest_lo,
                    span.digest_hi,
                    span.content_height,
                    span.content_width,
                ),
                (
                    prepared.tokens,
                    prepared.grid_height,
                    prepared.grid_width,
                    14,
                    prepared.digest_lo,
                    prepared.digest_hi,
                    0,
                    0,
                ),
            )
            self.assertEqual(
                span.pixel_bytes, span.grid_height * 14 * span.grid_width * 14 * 3
            )
            self.assertEqual(request.pixel_provider(index), prepared.pixels)
        for token in (self.start, self.end):
            self.assertEqual(prompt.count(token), len(prepared_images))
        self.assertEqual(
            prompt.count(self.patch), sum(p.tokens for p in prepared_images)
        )

    def test_chat_image_parts_widen_to_their_tokens_between_their_tags(self):
        first, second = pattern(90, 50, seed=1), pattern(41, 30, seed=2)
        harness = self.harness(fixtures.Plan([[self.stop]]))
        message = {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_url(first)}},
                {"type": "text", "text": "the"},
                {"type": "image_url", "image_url": {"url": data_url(second)}},
            ],
        }
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", fixtures.chat_body(messages=[message])
        )
        self.assertEqual(status, 200, payload)
        prepared = [
            images.prepare_muse(encoded(image), images.MAX_PIXELS)
            for image in (first, second)
        ]
        self.assertEqual([p.tokens for p in prepared], [8, 2])
        request = harness.backend.runtime.requests[0]
        self.check_images(request, prepared)
        # The text between two images is between their tags.
        prompt = list(request.frame.prompt_tokens)
        first_end = prompt.index(self.end)
        second_start = prompt.index(self.start, first_end)
        self.assertEqual(
            self.tokenizer.decode(prompt[first_end + 1 : second_start]), "the"
        )
        self.assertEqual(
            json.loads(payload)["usage"]["prompt_tokens"], len(prompt), payload
        )

    def test_messages_image_blocks_reach_the_same_spans_and_count(self):
        image = pattern(50, 30, seed=7)
        harness = self.harness(fixtures.Plan([[self.stop]]))
        data = base64.b64encode(encoded(image)).decode()
        body = fixtures.anthropic_body(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": data,
                            },
                        },
                        {"type": "text", "text": "the"},
                    ],
                }
            ]
        )
        status, _, payload = harness.request("POST", "/v1/messages", body)
        self.assertEqual(status, 200, payload)
        prepared = images.prepare_muse(encoded(image), images.MAX_PIXELS)
        request = harness.backend.runtime.requests[0]
        self.check_images(request, [prepared])
        # A count is the widened prompt's, its images' tags included.
        status, _, payload = harness.request("POST", "/v1/messages/count_tokens", body)
        self.assertEqual(status, 200, payload)
        self.assertEqual(
            json.loads(payload)["input_tokens"], len(request.frame.prompt_tokens)
        )

    def test_an_image_whose_tokens_and_tags_fill_the_context_is_refused(self):
        # The prompt is refused by its length with each image's two tags.
        image = pattern(56, 56, seed=3)
        message = {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": data_url(image)}}],
        }
        body = fixtures.chat_body(messages=[message])
        harness = self.harness(fixtures.Plan([[self.stop]]))
        status, _, payload = harness.request("POST", "/v1/chat/completions", body)
        self.assertEqual(status, 200, payload)
        tokens = len(harness.backend.runtime.requests[0].frame.prompt_tokens)
        for max_context, expected in ((tokens + 1, 200), (tokens, 400)):
            with self.subTest(max_context=max_context):
                harness = super().harness(
                    fixtures.FakeRuntime(fixtures.Plan([[self.stop]])),
                    tokenizer=self.tokenizer,
                    chat_format=muse_format(self.tokenizer),
                    image_format=images.MUSE_IMAGES,
                    max_context=max_context,
                )
                status, _, payload = harness.request(
                    "POST", "/v1/chat/completions", body
                )
                self.assertEqual(status, expected, payload)

    def test_a_model_serving_text_only_refuses_images_before_decoding(self):
        harness = self.harness(vision=False)
        message = {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,AAAA"},
                }
            ],
        }
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", fixtures.chat_body(messages=[message])
        )
        self.assertEqual(status, 400, payload)
        self.assertIn("image", json.loads(payload)["error"]["message"])
        self.assertEqual(harness.backend.runtime.requests, [])

    def test_a_video_part_is_refused(self):
        # Its template has a placeholder for a video, which a server without
        # the family's video format does not widen: a video part is refused
        # as for every family that takes none.
        harness = self.harness()
        for kind in ("video_url", "video"):
            part = {"type": kind, kind: {"url": "data:video/mp4;base64,AAAA"}}
            message = {"role": "user", "content": [part]}
            with self.subTest(kind=kind):
                status, _, payload = harness.request(
                    "POST",
                    "/v1/chat/completions",
                    fixtures.chat_body(messages=[message]),
                )
                self.assertEqual(status, 400, payload)
                self.assertEqual(
                    json.loads(payload)["error"]["message"],
                    f"{kind} content is not supported",
                )
        self.assertEqual(harness.backend.runtime.requests, [])


if __name__ == "__main__":
    unittest.main()
