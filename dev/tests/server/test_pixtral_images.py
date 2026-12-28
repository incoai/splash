"""Mistral 5's image preparation against mistral-common 2.0.0rc1, which its reference
server needs, and its images through the server."""

import base64
import hashlib
import io
import json
import tracemalloc
import unittest
from dataclasses import replace

import numpy as np
from PIL import Image

from dev.tests import server_fixtures as fixtures
from dev.tests.server.test_quoted_tokens import served
from server import constraints, images
from server import protocol as wire

# The (height, width) mistral-common resizes an image of a (height, width) to.
SIZES = {
    (1, 1): (28, 28),
    (28, 28): (28, 28),
    (29, 56): (56, 56),
    (480, 640): (504, 644),
    (1540, 1540): (1540, 1540),
    (1541, 1540): (1540, 1540),
    (3024, 4032): (1176, 1540),
    (20, 3000): (28, 1540),
    (1, 9000): (28, 1540),
}
# Of mistral-common's own test image (chat-v15-released-user-image-downscaled-p15j) as
# its golden file holds it, back in 8 bits.
GOLDEN = "92186d74ba7aa987509904a7fd8dc7e7a84473264c47a4b91dd690eb09df87f3"


def encoded(image, format="PNG", **options):
    buffer = io.BytesIO()
    image.save(buffer, format=format, **options)
    return buffer.getvalue()


def image_part(size):
    payload = base64.b64encode(encoded(Image.new("RGB", size))).decode()
    url = {"url": "data:image/png;base64," + payload}
    return {"type": "image_url", "image_url": url}


def golden_image():
    """_patterned_downscale_image of mistral-common's chat_released_cases.py."""
    width, height = 3850, 70
    y, x = np.mgrid[0:height, 0:width]
    red = (x + y) % 2 * 200 + (x * 55) // (width - 1)
    green = ((x // 2 + y) % 3) * 100 + (y * 55) // (height - 1)
    blue = ((x * 3 + y * 5) % 7) * 36
    return Image.fromarray(np.stack([red, green, blue], axis=-1).astype(np.uint8))


class PreparationTests(unittest.TestCase):
    def test_an_image_takes_mistral_common_s_size(self):
        for size, expected in SIZES.items():
            with self.subTest(size=size):
                self.assertEqual(
                    images.pixtral_size(*size, images.MAX_PIXELS), expected
                )

    def test_a_lower_cap_shortens_the_longer_side_until_the_tokens_fit(self):
        for cap in (images.MAX_PIXELS // 4, 65_536, 1024):
            tokens = images.max_patches(cap) // 4
            for size in ((2000, 3000), (1540, 1540), (30, 9000)):
                with self.subTest(cap=cap, size=size):
                    height, width = images.pixtral_size(*size, cap)
                    self.assertLessEqual(height // 28 * (width // 28), tokens)
        self.assertEqual(images.pixtral_size(2000, 3000, 65_536), (168, 252))

    def test_the_pixels_are_mistral_common_s(self):
        prepared = images.prepare_pixtral(encoded(golden_image()))
        self.assertEqual((prepared.grid_height, prepared.grid_width), (2, 110))
        self.assertEqual(hashlib.sha256(prepared.pixels).hexdigest(), GOLDEN)

    def test_each_row_is_the_mean_of_what_it_covers(self):
        rows = np.array([[0], [60], [120]], np.uint8)
        for size, expected in (
            (1, [60]),
            (2, [20, 100]),
            (3, [0, 60, 120]),
            (4, [0, 40, 80, 120]),
        ):
            with self.subTest(size=size):
                averaged = images.average_rows(rows, size)
                np.testing.assert_allclose(averaged[:, 0], expected, atol=1e-4)

    def test_a_large_image_takes_no_copy_of_it_in_floats(self):
        payload = encoded(Image.new("RGB", (4096, 4096)))
        self.addCleanup(tracemalloc.stop)
        tracemalloc.start()
        images.prepare_pixtral(payload)
        self.assertLess(tracemalloc.get_traced_memory()[1], 6 * 4096 * 4096 * 3)

    def test_a_line_of_pixels_does_not_grow_at_its_whole_length(self):
        self.addCleanup(tracemalloc.stop)
        tracemalloc.start()
        for size in ((100_000, 1), (1, 100_000)):
            payload = encoded(Image.new("RGB", size, (9, 90, 200)))
            for cap in (images.MAX_PIXELS, 1024):
                with self.subTest(size=size, cap=cap):
                    tracemalloc.reset_peak()
                    prepared = images.prepare_pixtral(payload, cap)
                    self.assertLess(tracemalloc.get_traced_memory()[1], 5_000_000)
                    self.assertEqual(set(prepared.pixels), {9, 90, 200})

    def test_a_transparent_image_lies_on_white_and_a_turned_one_stands(self):
        clear = Image.new("RGBA", (56, 28), (0, 0, 0, 0))
        self.assertEqual(set(images.prepare_pixtral(encoded(clear)).pixels), {255})
        exif = Image.Exif()
        exif[274] = 6  # Orientation: a quarter turn.
        turned = encoded(Image.new("RGB", (56, 28)), "JPEG", exif=exif)
        prepared = images.prepare_pixtral(turned)
        self.assertEqual((prepared.grid_height, prepared.grid_width), (4, 2))

    def test_a_token_stands_between_two_rows(self):
        prepared = images.prepare_pixtral(encoded(Image.new("RGB", (84, 56))))
        self.assertEqual(prepared.tokens, 7)
        self.assertEqual(prepared.placeholders(10, 12), [10] * 3 + [12] + [10] * 3)
        row = images.prepare_pixtral(encoded(Image.new("RGB", (84, 28))))
        self.assertEqual(row.placeholders(10, 12), [10] * 3)


class ServingTests(fixtures.HarnessTestCase):
    @classmethod
    def setUpClass(cls):
        cls.family = next(each for each in served() if each.name == "nemochonk")

    def answer(self, messages):
        """The request that the engine gets for the messages, and the answer's body."""
        stop = self.family.tokenizer.convert_tokens_to_ids("</s>")
        runtime = fixtures.FakeRuntime(fixtures.Plan([[stop]]))
        harness = self.harness(
            runtime,
            tokenizer=self.family.tokenizer,
            chat_format=self.family.chat_format,
            image_format=images.PIXTRAL_IMAGES,
            max_context=4096,
        )
        body = fixtures.chat_body(messages=messages)
        status, _, payload = harness.request("POST", "/v1/chat/completions", body)
        self.assertEqual(status, 200, payload)
        return runtime.requests[0], json.loads(payload)

    def test_images_widen_to_rows_of_their_tokens(self):
        ids = self.family.tokenizer.convert_tokens_to_ids
        pad, separator, end = map(ids, ("[IMG]", "[IMG_BREAK]", "[IMG_END]"))
        parts = [{"type": "text", "text": "Spelled [IMG][IMG_BREAK][IMG_END] "}]
        parts += [image_part((84, 56)), image_part((28, 28))]
        request, answer = self.answer([{"role": "user", "content": parts}])
        prompt, spans = list(request.frame.prompt_tokens), request.frame.image_spans
        self.assertEqual(
            [prompt[span.offset : span.offset + span.tokens + 1] for span in spans],
            [[pad] * 3 + [separator] + [pad] * 3 + [end], [pad, end]],
        )
        # What the text spells is no token of an image's.
        self.assertEqual([prompt.count(t) for t in (pad, separator, end)], [7, 1, 2])
        self.assertEqual(
            [(span.grid_height, span.grid_width, span.patch) for span in spans],
            [(4, 6, 14), (2, 2, 14)],
        )
        self.assertEqual(answer["usage"]["prompt_tokens"], len(prompt))

    def test_a_tool_s_image_stands_in_its_own_result(self):
        # Results sent in another order stand in their calls'.
        sizes = {"a": (84, 56), "b": (28, 28)}
        function = {"name": "read", "arguments": "{}"}
        calls = [{"id": i, "type": "function", "function": function} for i in sizes]
        messages = [
            {"role": "user", "content": "Compare."},
            {"role": "assistant", "content": "", "tool_calls": calls},
        ]
        for i in ("b", "a"):
            content = [{"type": "text", "text": i}, image_part(sizes[i])]
            messages.append({"role": "tool", "tool_call_id": i, "content": content})
        request, _ = self.answer(messages)
        spans = request.frame.image_spans
        self.assertEqual(
            [(span.grid_width * 14, span.grid_height * 14) for span in spans],
            list(sizes.values()),
        )
        prompt = self.family.decode(request.frame.prompt_tokens)
        self.assertLess(prompt.index("[IMG_END]a"), prompt.index("[IMG_END]b"))

    def test_an_engine_that_serves_images_needs_the_row_break(self):
        tokenizer, chat_format = self.family.tokenizer, self.family.chat_format
        stops = tuple(map(tokenizer.convert_tokens_to_ids, chat_format.stop_tokens))
        ready = wire.ReadyEvent(4, 4096, True, len(tokenizer), 9, stops)
        constraints.check_capabilities(tokenizer, chat_format, ready)
        with self.assertRaisesRegex(
            constraints.TokenizerContractError, "image's tag '\\[IMG_BREAK\\]x'"
        ):
            changed = replace(chat_format, image_break="[IMG_BREAK]x")
            constraints.check_capabilities(tokenizer, changed, ready)


if __name__ == "__main__":
    unittest.main()
