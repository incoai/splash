import base64
import gc
import hashlib
import io
import json
import random
import struct
import threading
import unittest
import zlib
from array import array
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from dev.tests.server_fixtures import (
    FOREVER,
    FakeRuntime,
    HarnessTestCase,
    ImagePadTokenizer,
    Plan,
    TemplateTokenizer,
    anthropic_body,
    chat_body,
    document_block,
    no_signed_thinking,
    pdf_bytes,
    png_data_url,
    render_pdf,
    response_events,
    responses_body,
)
from server import chat_messages, chat_templates, documents, errors, images
from server import protocol as native_wire
from server import server as api
from server.chat_format import QWEN
from server.dialects import anthropic as anthropic_dialect
from server.dialects import responses as responses_dialect


def png_bytes(width, height, color=(200, 30, 30)):
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="PNG")
    return buffer.getvalue()


def photo_bytes(width, height, **save):
    """A JPEG of smooth colours and fine stripes, as a photo has both."""
    import numpy as np
    from PIL import Image

    y = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, width, dtype=np.float32)[None, :]
    red = 127 + 100 * np.sin(2 * np.pi * (3 * x + 2 * y)) * np.cos(10 * np.pi * y)
    green = 255 * x * (1 - y) + 20 * np.sin(80 * np.pi * x)
    blue = 255 * (1 - x) * y + 20 * np.cos(60 * np.pi * y)
    rgb = np.stack(np.broadcast_arrays(red, green, blue), -1)
    buffer = io.BytesIO()
    Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(
        buffer, "JPEG", quality=90, **save
    )
    return buffer.getvalue()


def with_header_size(payload, height, width):
    """An image whose header gives it height and width, its data unchanged:
    what Pillow reads when it opens it, without decoding. A JPEG's frame
    header (SOFn) holds them, a PNG's IHDR with its CRC."""
    if payload.startswith(b"\x89PNG"):
        header = struct.pack(">II", width, height) + payload[24:29]
        crc = struct.pack(">I", zlib.crc32(b"IHDR" + header))
        return payload[:16] + header + crc + payload[33:]
    position = 2
    while payload[position + 1] not in set(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}:
        position += 2 + int.from_bytes(payload[position + 2 : position + 4], "big")
    size = struct.pack(">HH", height, width)
    return payload[: position + 5] + size + payload[position + 9 :]


def psnr(first, second):
    """The peak signal-to-noise ratio of two images' bytes, in dB."""
    import numpy as np

    first, second = (
        np.frombuffer(pixels, np.uint8).astype(np.float64) for pixels in (first, second)
    )
    return 10 * np.log10(255**2 / np.mean((first - second) ** 2))


class SmartResizeTest(unittest.TestCase):
    def test_sides_stay_patch_and_merge_aligned_inside_the_budget(self):
        for height, width in ((100, 300), (10_000, 300), (17, 3_000), (3000, 4000)):
            resized_height, resized_width = images.smart_resize(
                height, width, images.MAX_PIXELS
            )
            self.assertEqual(resized_height % 32, 0)
            self.assertEqual(resized_width % 32, 0)
            self.assertGreaterEqual(resized_height * resized_width, images.MIN_PIXELS)
            self.assertLessEqual(resized_height * resized_width, images.MAX_PIXELS)

    def test_small_images_are_upscaled_to_the_minimum_budget(self):
        self.assertEqual(images.smart_resize(64, 64, images.MAX_PIXELS), (256, 256))

    def test_serving_cap_bounds_large_images(self):
        height, width = images.smart_resize(2880, 1800, 1_000_000)
        self.assertLessEqual(height * width, 1_000_000)
        self.assertAlmostEqual(height / width, 2880 / 1800, delta=0.1)

    def test_extreme_aspect_ratio_is_rejected(self):
        with self.assertRaises(images.ImageError):
            images.smart_resize(10, 3000, images.MAX_PIXELS)

    def test_alignment_never_exceeds_a_small_serving_cap(self):
        rng = random.Random(42)
        shapes = [(1, 100), (100, 1), (1, 200), (200, 1)]
        shapes += [(rng.randint(1, 10000), rng.randint(1, 10000)) for _ in range(300)]
        for shape in shapes:
            if max(shape) / min(shape) > 200:
                continue
            for cap in (images.MIN_PIXELS, 70000, 100000, images.MAX_PIXELS):
                with self.subTest(shape=shape, cap=cap):
                    height, width = images.smart_resize(*shape, cap)
                    self.assertGreaterEqual(min(height, width), images.FACTOR)
                    self.assertEqual(height % images.FACTOR, 0)
                    self.assertEqual(width % images.FACTOR, 0)
                    self.assertLessEqual(height * width, cap)


class Hy4ImagesTest(unittest.TestCase):
    """Hy4-flash's images, prepared as llama.cpp's hy_v4_flash preprocessing
    resizes them (calc_size_preserved_ratio: sides rounded half up to whole
    32-pixel blocks, at least one; scaled into 4,096 to 4,194,304 pixels)."""

    def test_sides_round_as_llama_cpp_does(self):
        floor, rounding = images.HY4_MIN_PIXELS, images.round_half_up
        for shape, grid in (
            # Odd multiples of 16 sit on a half: Python's round would go to
            # even, as Qwen's does (192 x 384).
            ((208, 400), (224, 416)),
            ((48, 80), (64, 96)),
            # A side under half a block rounds up to one block.
            ((10, 1000), (32, 992)),
            ((333, 500), (320, 512)),
            # Upscaled to 4,096 pixels, not Qwen's 65,536.
            ((8, 8), (64, 64)),
            # Scaled down into 4,194,304 pixels.
            ((3000, 4000), (1760, 2336)),
        ):
            with self.subTest(shape=shape):
                self.assertEqual(
                    images.smart_resize(*shape, images.MAX_PIXELS, floor, rounding),
                    grid,
                )
        self.assertEqual(images.smart_resize(208, 400, images.MAX_PIXELS), (192, 384))
        # A cap down to Hy4's floor is a budget its resize takes.
        self.assertEqual(
            images.smart_resize(64, 64, floor, floor, rounding),
            (64, 64),
        )

    def test_rows_end_with_a_newline_token(self):
        prepared = images.HY4_IMAGES.prepare(png_bytes(500, 333), images.MAX_PIXELS)
        # 333 x 500 rounds to 320 x 512: a 20 x 32 patch grid, 10 merged rows
        # of 16 tokens and their newline.
        self.assertEqual((prepared.grid_height, prepared.grid_width), (20, 32))
        self.assertEqual(prepared.tokens, 10 * 17)
        qwen = images.prepare(png_bytes(500, 333), images.MAX_PIXELS)
        self.assertEqual(qwen.tokens, qwen.grid_height // 2 * (qwen.grid_width // 2))
        # A small image is upscaled to Hy4's 4,096 pixels, not Qwen's 65,536.
        small = images.HY4_IMAGES.prepare(png_bytes(40, 40), images.MAX_PIXELS)
        self.assertEqual((small.grid_height, small.grid_width), (4, 4))
        self.assertEqual(small.tokens, 2 * 3)

    def test_lanczos_resampling_and_a_cache_of_hy4_images(self):
        from PIL import Image

        buffer = io.BytesIO()
        noise = random.Random(3).randbytes(37 * 53 * 3)
        Image.frombytes("RGB", (53, 37), noise).save(buffer, format="PNG")
        payload = buffer.getvalue()
        prepared = images.HY4_IMAGES.prepare(payload, images.MAX_PIXELS)
        size = (prepared.grid_width * 16, prepared.grid_height * 16)
        expected = Image.frombytes("RGB", (53, 37), noise).resize(
            size, Image.Resampling.LANCZOS
        )
        self.assertEqual(prepared.pixels, expected.tobytes())
        cache = images.ImageCache(images.HY4_IMAGES.prepare)
        hy4 = cache.prepare(payload, images.MAX_PIXELS)
        self.assertEqual(hy4.pixels, prepared.pixels)
        self.assertIs(cache.prepare(payload, images.MAX_PIXELS), hy4)


class PrepareTest(unittest.TestCase):
    def test_prepare_returns_grid_pixels_and_content_digest(self):
        prepared = images.prepare(png_bytes(64, 64), images.MAX_PIXELS)
        # 64x64 upscales to the 256x256 minimum: a 16x16 patch grid.
        self.assertEqual((prepared.grid_height, prepared.grid_width), (16, 16))
        self.assertEqual(prepared.tokens, 64)
        self.assertEqual(len(prepared.pixels), 256 * 256 * 3)
        self.assertEqual(prepared.pixels[:3], bytes((200, 30, 30)))
        digest = hashlib.sha256(struct.pack("<II", 16, 16) + prepared.pixels).digest()
        self.assertEqual(
            (prepared.digest_lo, prepared.digest_hi),
            struct.unpack_from("<QQ", digest),
        )

    def test_digest_depends_on_content_not_encoding(self):
        red = images.prepare(png_bytes(64, 64), images.MAX_PIXELS)
        red_again = images.prepare(png_bytes(64, 64), images.MAX_PIXELS)
        blue = images.prepare(png_bytes(64, 64, (30, 30, 200)), images.MAX_PIXELS)
        self.assertEqual(
            (red.digest_lo, red.digest_hi), (red_again.digest_lo, red_again.digest_hi)
        )
        self.assertNotEqual(
            (red.digest_lo, red.digest_hi), (blue.digest_lo, blue.digest_hi)
        )

    def test_undecodable_payload_is_an_image_error(self):
        with self.assertRaises(images.ImageError):
            images.prepare(b"not an image", images.MAX_PIXELS)

    def test_source_limit_and_aspect_ratio_are_checked_before_decode(self):
        from PIL import Image

        normal = png_bytes(64, 64)
        wide = png_bytes(201, 1)
        with mock.patch.object(images, "MAX_SOURCE_PIXELS", 64 * 64):
            self.assertEqual(images.prepare(normal).tokens, 64)
        with mock.patch.object(images, "MAX_SOURCE_PIXELS", 64 * 64 - 1):
            with mock.patch.object(Image.Image, "convert") as convert:
                with self.assertRaisesRegex(images.ImageError, "source image exceeds"):
                    images.prepare(normal)
                convert.assert_not_called()
        with mock.patch.object(Image.Image, "convert") as convert:
            with self.assertRaisesRegex(images.ImageError, "aspect ratio"):
                images.prepare(wide)
            convert.assert_not_called()

    def test_a_jpeg_of_more_scans_than_the_bound_is_refused_before_decode(self):
        from PIL import Image, ImageFile

        # A progressive JPEG that restarts every 8 blocks, with its last scan
        # repeated, each repeat another pass of the decoder over every block.
        buffer = io.BytesIO()
        Image.new("L", (64, 64), 128).save(
            buffer, "JPEG", progressive=True, restart_marker_blocks=8
        )
        encoded = buffer.getvalue()
        last = encoded[encoded.rindex(b"\xff\xda") : -2]

        def repeated(scans):
            extra = last * (scans - encoded.count(b"\xff\xda"))
            return encoded[:-2] + extra + b"\xff\xd9"

        # Scans' bytes inside a segment, as an EXIF thumbnail's, or after the
        # image, as a motion photo's video, are not the image's scans.
        hidden = last * images.MAX_JPEG_SCANS
        length = (len(hidden) + 2).to_bytes(2, "big")
        carrying = encoded[:2] + b"\xff\xfe" + length + hidden + encoded[2:] + hidden
        # A reserved code has no length: in a scan whose data starts with one,
        # libjpeg passes over it at the first restart and reads the scans after.
        header = last[: 2 + int.from_bytes(last[2:4], "big")]
        reserved = encoded[:-2] + header + b"\xff\x02" + length + hidden + b"\xff\xd9"
        for prepare, tokens in ((images.prepare, 64), (images.prepare_inkling, 4)):
            with self.subTest(prepare=prepare.__name__):
                self.assertEqual(
                    prepare(repeated(images.MAX_JPEG_SCANS)).tokens, tokens
                )
                self.assertEqual(prepare(carrying).tokens, tokens)
                for crafted in (repeated(images.MAX_JPEG_SCANS + 1), reserved):
                    with mock.patch.object(ImageFile.ImageFile, "load") as load:
                        with self.assertRaises(images.ImageError) as refused:
                            prepare(crafted)
                        load.assert_not_called()
                    self.assertEqual(str(refused.exception), images.UNPROCESSABLE)

    def test_a_jpeg_past_the_source_limit_decodes_reduced_to_its_own_grid(self):
        # A 48 MP photo, past MAX_SOURCE_PIXELS: each preparation decodes it
        # at half its size, the smallest of a half, a quarter or an eighth
        # still at least the size it is resized to, which is its own sides',
        # as for any image, so its grid is too. Its pixels are those of the
        # whole decode resized, within 40 dB (57 here); turned upright by its
        # tag, its grid turns. A JPEG at the limit decodes whole.
        from PIL import Image, JpegImagePlugin

        payload = photo_bytes(8000, 6000)
        tag = Image.Exif()
        tag[0x0112] = 6
        turned = photo_bytes(8000, 6000, exif=tag)
        with Image.open(io.BytesIO(payload)) as decoded:
            whole = decoded.convert("RGB")
        resize = Image.Image.resize
        for prepare, size, resample in (
            (images.prepare, images.smart_resize, Image.Resampling.BICUBIC),
            (images.prepare_inkling, images.inkling_size, Image.Resampling.BILINEAR),
        ):
            with self.subTest(prepare=prepare.__name__):
                decoded = []

                def resizing(image, *args, **kwargs):
                    decoded.append(image.size)
                    return resize(image, *args, **kwargs)

                with mock.patch.object(Image.Image, "resize", resizing):
                    prepared = prepare(payload)
                    upright = prepare(turned)
                self.assertEqual(decoded, [(4000, 3000), (3000, 4000)])
                height, width = size(6000, 8000, images.MAX_PIXELS)
                reference = whole.resize((width, height), resample)
                if prepare is images.prepare:
                    self.assertEqual(
                        (prepared.grid_height, prepared.grid_width),
                        (height // 16, width // 16),
                    )
                else:
                    self.assertEqual(
                        (prepared.content_height, prepared.content_width),
                        (height, width),
                    )
                    canvas = Image.new(
                        "RGB", (prepared.grid_width * 20, prepared.grid_height * 20)
                    )
                    canvas.paste(reference, (0, 0))
                    reference = canvas
                self.assertGreater(psnr(prepared.pixels, reference.tobytes()), 40)
                self.assertEqual(
                    (upright.grid_height, upright.grid_width),
                    (prepared.grid_width, prepared.grid_height),
                )
                small = photo_bytes(64, 64)
                with (
                    mock.patch.object(images, "MAX_SOURCE_PIXELS", 64 * 64),
                    mock.patch.object(JpegImagePlugin.JpegImageFile, "draft") as draft,
                ):
                    prepare(small)
                draft.assert_not_called()

    def test_a_source_past_its_format_s_pixel_limit_is_refused_before_decode(self):
        # A PNG past MAX_SOURCE_PIXELS is refused naming its limit and a
        # JPEG's. A JPEG past MAX_JPEG_SOURCE_PIXELS is refused by Pillow's
        # decompression bomb check at 300 MP, in Anthropic's words, and by
        # its own limit where Pillow checks none. Neither is decoded.
        from PIL import Image, ImageFile

        png = with_header_size(png_bytes(64, 64), 6000, 8000)
        jpeg = with_header_size(photo_bytes(64, 64), 15000, 20000)
        for prepare in (images.prepare, images.prepare_inkling):
            with (
                self.subTest(prepare=prepare.__name__),
                mock.patch.object(ImageFile.ImageFile, "load") as load,
            ):
                for payload, message, pillow_limit in (
                    (
                        png,
                        "source image exceeds the pixel limit: 48000000 pixels > "
                        "33554432 for a PNG image, 67108864 for a JPEG",
                        Image.MAX_IMAGE_PIXELS,
                    ),
                    (jpeg, images.UNPROCESSABLE, Image.MAX_IMAGE_PIXELS),
                    (
                        jpeg,
                        "source image exceeds the pixel limit: 300000000 pixels > "
                        "67108864 for a JPEG image",
                        None,
                    ),
                ):
                    with (
                        mock.patch.object(Image, "MAX_IMAGE_PIXELS", pillow_limit),
                        self.assertRaises(images.ImageError) as refused,
                    ):
                        prepare(payload)
                    self.assertEqual(str(refused.exception), message)
                load.assert_not_called()

    def test_a_jpeg_past_the_source_limit_takes_the_scans_of_one_at_it(self):
        # Its decoder passes over every block once a scan, at its full size:
        # a 64 MiP JPEG takes 50 scans, half of one's at MAX_SOURCE_PIXELS,
        # and is refused past them before it is decoded.
        from PIL import Image, ImageFile

        buffer = io.BytesIO()
        Image.new("L", (64, 64), 128).save(buffer, "JPEG", progressive=True)
        encoded = buffer.getvalue()
        last = encoded[encoded.rindex(b"\xff\xda") : -2]

        def scans(count):
            extra = last * (count - encoded.count(b"\xff\xda"))
            payload = encoded[:-2] + extra + b"\xff\xd9"
            return with_header_size(payload, 8192, 8192)

        for prepare in (images.prepare, images.prepare_inkling):
            for count, decodes in ((50, True), (51, False)):
                with (
                    self.subTest(prepare=prepare.__name__, scans=count),
                    mock.patch.object(ImageFile.ImageFile, "load") as load,
                ):
                    # The load does nothing, which fails the conversion.
                    with self.assertRaises(images.ImageError) as refused:
                        prepare(scans(count))
                    self.assertEqual(str(refused.exception), images.UNPROCESSABLE)
                    self.assertEqual(load.called, decodes)

    def test_a_multi_picture_jpeg_past_the_source_limit_decodes_as_its_picture(self):
        # A phone's Ultra HDR photo is a multi-picture JPEG (MPO), which
        # Pillow opens as such: its picture, and a gain map after it. Past
        # MAX_SOURCE_PIXELS it decodes reduced as a JPEG of its picture does,
        # to the same grid and pixels.
        from PIL import Image

        with Image.open(io.BytesIO(photo_bytes(8000, 6000))) as decoded:
            picture = decoded.convert("RGB")
        jpeg, mpo = io.BytesIO(), io.BytesIO()
        picture.save(jpeg, "JPEG", quality=90)
        gain_map = picture.resize((500, 375))
        picture.save(mpo, "MPO", quality=90, save_all=True, append_images=[gain_map])
        with Image.open(mpo) as opened:
            self.assertEqual((opened.format, opened.n_frames), ("MPO", 2))
        for prepare in (images.prepare, images.prepare_inkling):
            with self.subTest(prepare=prepare.__name__):
                self.assertEqual(prepare(mpo.getvalue()), prepare(jpeg.getvalue()))

    def test_exif_orientation_is_applied_before_resizing(self):
        from PIL import Image

        def prepared(image, exif=None):
            buffer = io.BytesIO()
            image.save(buffer, format="PNG", **({"exif": exif} if exif else {}))
            image = images.prepare(buffer.getvalue(), images.MAX_PIXELS)
            return image.grid_height, image.grid_width, image.digest_lo

        stored = Image.new("RGB", (80, 40), (30, 30, 200))
        stored.paste((200, 30, 30), (0, 0, 80, 1))
        # Orientation 6 displays the stored image turned a quarter clockwise.
        tag = Image.Exif()
        tag[0x0112] = 6
        upright = stored.transpose(Image.Transpose.ROTATE_270)
        self.assertEqual(prepared(stored, tag), prepared(upright))
        # A malformed tag leaves the image as stored instead of failing it.
        malformed = b"Exif\x00\x00not a tiff header"
        self.assertEqual(prepared(stored, malformed), prepared(stored))

    def test_a_jpeg_decoded_reduced_to_a_square_turns_by_its_tag(self):
        # A JPEG past the source limit decodes reduced: 512x511 at half its
        # size is 256x256, square where its own sides are not. Turned a
        # quarter by its tag, its grid turns with its sides, as the upright
        # photo's does; the square decode hid the turn.
        from PIL import Image, JpegImagePlugin

        tag = Image.Exif()
        tag[0x0112] = 6
        stored = photo_bytes(512, 511, exif=tag.tobytes())
        upright = photo_bytes(511, 512)
        self.enterContext(mock.patch.object(images, "MAX_SOURCE_PIXELS", 256 * 256))
        decoded = []
        draft = JpegImagePlugin.JpegImageFile.draft

        def drafted(image, *args):
            result = draft(image, *args)
            decoded.append(image.size)
            return result

        with mock.patch.object(JpegImagePlugin.JpegImageFile, "draft", drafted):
            turned = images.prepare(stored, images.MIN_PIXELS)
        self.assertEqual(decoded, [(256, 256)])
        expected = images.prepare(upright, images.MIN_PIXELS)
        self.assertEqual(
            (turned.grid_height, turned.grid_width),
            (expected.grid_height, expected.grid_width),
        )
        self.assertEqual(
            (turned.grid_height, turned.grid_width), (256 // 16, 224 // 16)
        )

    def test_transparent_pixels_are_composited_onto_white(self):
        from PIL import Image

        # Opaque black on the top half, transparent pixels storing black below.
        rgba = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
        rgba.paste((0, 0, 0, 255), (0, 0, 256, 128))
        palette = Image.new("P", (256, 256), 0)
        palette.putpalette([0, 0, 0, 0, 0, 0])
        palette.paste(1, (0, 0, 256, 128))
        expected = bytes(256 * 128 * 3) + b"\xff" * (256 * 128 * 3)
        for image, encoding, params in (
            (rgba, "PNG", {}),
            (rgba.convert("LA"), "PNG", {}),
            (palette, "PNG", {"transparency": 0}),
            (palette, "GIF", {"transparency": 0}),
        ):
            with self.subTest(mode=image.mode, encoding=encoding):
                buffer = io.BytesIO()
                image.save(buffer, format=encoding, **params)
                prepared = images.prepare(buffer.getvalue(), images.MAX_PIXELS)
                self.assertEqual(prepared.pixels, expected)

    def test_small_image_preparation_obeys_cap_after_upscale(self):
        prepared = images.prepare(png_bytes(1, 100), images.MIN_PIXELS)
        self.assertLessEqual(len(prepared.pixels), 3 * images.MIN_PIXELS)


class DataUrlTest(unittest.TestCase):
    def test_base64_data_urls_decode_and_others_are_rejected(self):
        payload = png_bytes(64, 64)
        url = "data:image/png;base64," + base64.b64encode(payload).decode()
        self.assertEqual(images.decode_data_url(url), payload)
        # Wrapped at 76 columns as `base64` on Linux writes it, unpadded or
        # URL-safe, the same bytes.
        encoded = base64.b64encode(payload).decode()
        wrapped = "\n".join(encoded[i : i + 76] for i in range(0, len(encoded), 76))
        for variant in (
            wrapped + "\n",
            wrapped.replace("\n", "\r\n"),
            encoded.rstrip("="),
            base64.urlsafe_b64encode(payload).decode(),
        ):
            with self.subTest(variant=variant[-8:]):
                self.assertEqual(
                    images.decode_data_url("data:image/png;base64," + variant), payload
                )
        for invalid in (
            "https://example.com/x.png",
            "data:image/png,rawbytes",
            "data:image/png;base64,not*base64",
            "data:image/png;base64,abcde",
            None,
        ):
            with self.subTest(url=invalid):
                with self.assertRaises(images.ImageError):
                    images.decode_data_url(invalid)


class ImageCacheTest(unittest.TestCase):
    def test_cache_reuses_prepared_images_and_evicts_by_bytes(self):
        self.enterContext(
            mock.patch.object(images.ImageCache, "BUDGET_BYTES", 2 * 256 * 256 * 3)
        )
        cache = images.ImageCache()
        first = cache.prepare(png_bytes(64, 64), images.MAX_PIXELS)
        self.assertIs(cache.prepare(png_bytes(64, 64), images.MAX_PIXELS), first)
        self.assertEqual(cache.stats()["entries"], 1)
        cache.prepare(png_bytes(64, 64, (0, 200, 0)), images.MAX_PIXELS)
        cache.prepare(png_bytes(64, 64, (0, 0, 200)), images.MAX_PIXELS)
        self.assertEqual(cache.stats()["entries"], 2)
        self.assertLessEqual(cache.stats()["bytes"], cache.BUDGET_BYTES)
        # A different serving cap is a different preparation.
        cache.prepare(png_bytes(64, 64), 65_536)
        self.assertEqual(cache.stats()["entries"], 2)

    def test_the_cache_describes_images_after_their_pixels_go(self):
        self.enterContext(
            mock.patch.object(images.ImageCache, "BUDGET_BYTES", 256 * 256 * 3)
        )
        self.enterContext(mock.patch.object(images.ImageCache, "DESCRIPTIONS", 2))
        cache = images.ImageCache()
        prepare = mock.Mock(wraps=images.prepare)
        cache._prepare = prepare
        payloads = [png_bytes(64, 64, (0, 0, blue)) for blue in (100, 150, 200)]
        first = cache.describe(payloads[0], images.MAX_PIXELS)
        self.assertEqual(first.pixels, b"")
        cache.prepare(payloads[1], images.MAX_PIXELS)
        # The first's pixels went for the second's; its description stays,
        # and describing it decodes nothing.
        self.assertEqual(cache.stats()["entries"], 1)
        self.assertEqual(prepare.call_count, 2)
        self.assertEqual(cache.describe(payloads[0], images.MAX_PIXELS), first)
        self.assertEqual(prepare.call_count, 2)
        self.assertEqual(
            replace(cache.prepare(payloads[0], images.MAX_PIXELS), pixels=b""), first
        )
        self.assertEqual(prepare.call_count, 3)
        # The least recently described goes past the descriptions' count.
        cache.describe(payloads[2], images.MAX_PIXELS)
        cache.describe(payloads[1], images.MAX_PIXELS)
        self.assertEqual(prepare.call_count, 5)


class Qwen4ImageTokenizer(TemplateTokenizer, ImagePadTokenizer):
    """Renders Qwen4-35B-A3B's template, whose image placeholders it encodes
    as ImagePadTokenizer does."""

    def __init__(self):
        super().__init__(
            (
                Path(__file__).resolve().parents[1]
                / "fixtures/chat_templates/qwen4.jinja"
            ).read_text()
        )


def image_message(url=None):
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": "what is this?"},
            {
                "type": "image_url",
                "image_url": {"url": url or png_data_url()},
            },
        ],
    }


class ImageRequestTest(HarnessTestCase):
    def test_an_image_that_cannot_fit_names_the_image_options(self):
        # The vision scratch of a large image and its prompt's KV beside it
        # do not fit what a lone request may take: the client is told to
        # compact or send a smaller image, and of --max-memory and
        # --max-image-pixels, never of --max-context, which changes neither.
        native = (
            "the request's images need 551 MiB of vision scratch and image "
            "buffers, beside which the memory a lone request may take holds the "
            "KV of 41 tokens, fewer than the 66 of its tokens that take KV beside "
            "them; refused before it took any memory"
        )
        failure = api.engine_runtime.RequestFailed(
            1,
            b"capacity_exhausted",
            native.encode(),
            capacity_limit=native_wire.CapacityLimit.IMAGE_MEMORY,
            fits_tokens=40,
        )
        runtime = FakeRuntime(Plan(exception=failure), Plan(exception=failure))
        harness = self.harness(runtime, tokenizer=ImagePadTokenizer())
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", chat_body(messages=[image_message()])
        )
        self.assertEqual(status, 400)
        error = json.loads(payload)["error"]
        self.assertEqual(error["code"], "context_length_exceeded")
        tokens = len(runtime.requests[0].frame.prompt_tokens)
        self.assertEqual(
            error["message"],
            f"prompt does not fit in this server's memory: {tokens} tokens > 40 "
            "tokens it holds for this request now; send a smaller image, or "
            "restart the server with a larger --max-memory or a smaller "
            "--max-image-pixels",
        )
        body = anthropic_body()
        body["messages"] = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "what is this?"},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": png_data_url().split(",", 1)[1],
                        },
                    },
                ],
            }
        ]
        status, _, payload = harness.request("POST", "/v1/messages", body)
        self.assertEqual(status, 400)
        message = json.loads(payload)["error"]["message"]
        self.assertTrue(
            message.startswith(
                "prompt is too long: "
                f"{len(runtime.requests[1].frame.prompt_tokens)} tokens > 40 "
                "maximum input tokens"
            ),
            message,
        )
        for text in (error["message"], message):
            self.assertIn("--max-image-pixels", text)
            self.assertNotIn("--max-context", text)

    def test_image_parts_expand_placeholders_and_carry_spans_and_pixels(self):
        runtime = FakeRuntime(Plan([[4]]))
        harness = self.harness(runtime, tokenizer=ImagePadTokenizer())
        status, _, _ = harness.request(
            "POST", "/v1/chat/completions", chat_body(messages=[image_message()])
        )
        self.assertEqual(status, 200)
        request = runtime.requests[0].frame
        # 64x64 upscales to the 256x256 minimum: a 16x16 patch grid, 64 tokens.
        self.assertEqual(request.prompt_tokens, array("I", (101, *([50] * 64), 102)))
        (span,) = request.image_spans
        self.assertEqual(
            (span.offset, span.tokens, span.grid_height, span.grid_width),
            (1, 64, 16, 16),
        )
        pixels = runtime.requests[0].pixel_provider(0)
        self.assertEqual(len(pixels), 256 * 256 * 3)
        self.assertEqual(pixels[:3], bytes((200, 30, 30)))
        digest = hashlib.sha256(struct.pack("<II", 16, 16) + pixels).digest()
        self.assertEqual(
            (span.digest_lo, span.digest_hi), struct.unpack_from("<QQ", digest)
        )
        rendered, _ = harness.tokenizer.templates[-1]
        self.assertEqual(
            [part["type"] for part in rendered[0]["content"]], ["text", "image_url"]
        )
        # Repeats reuse the prepared image instead of decoding again.
        harness.request(
            "POST", "/v1/chat/completions", chat_body(messages=[image_message()])
        )
        self.assertEqual(harness.app.images.stats()["entries"], 1)
        self.assertEqual(runtime.requests[1].frame.image_spans, request.image_spans)

    def test_a_tower_with_newline_tokens_carries_them_in_its_span(self):
        # Hy4's format (PreparedImage.newline): the span holds a newline token
        # after each merged row, which the request frame's check takes from
        # the span's flag; Qwen's spans hold the merged grid alone (above).
        runtime = FakeRuntime(Plan([[4]]))
        harness = self.harness(
            runtime,
            tokenizer=ImagePadTokenizer(),
            image_format=images.HY4_IMAGES,
        )
        status, _, _ = harness.request(
            "POST", "/v1/chat/completions", chat_body(messages=[image_message()])
        )
        self.assertEqual(status, 200)
        request = runtime.requests[0].frame
        # 64x64 stays 64x64 (at least 4,096 pixels): a 4x4 patch grid, two
        # merged rows of two tokens and their newline.
        (span,) = request.image_spans
        self.assertEqual(
            (span.offset, span.tokens, span.grid_height, span.grid_width),
            (1, 6, 4, 4),
        )
        self.assertTrue(span.newline)
        self.assertEqual(request.prompt_tokens, array("I", (101, *([50] * 6), 102)))

    def screenshot_turns(self, runtime, **options):
        """A harness and a screenshot session's two turns: the second sends
        the first again, its answer and one more screenshot."""
        harness = self.harness(
            runtime, tokenizer=ImagePadTokenizer(), max_context=4096, **options
        )
        first = [image_message(png_data_url((200, 30, 30)))]
        second = [
            *first,
            {"role": "assistant", "content": "a red square"},
            image_message(png_data_url((30, 30, 200))),
        ]
        return harness, first, second

    def decodes(self, harness):
        """The images the frontend decodes from now on."""
        decoded = []
        prepare = harness.app.images._prepare

        def counted(payload, max_pixels):
            decoded.append(payload)
            return prepare(payload, max_pixels)

        self.enterContext(mock.patch.object(harness.app.images, "_prepare", counted))
        return decoded

    def test_a_request_carries_no_pixels_and_gives_those_the_engine_asks_for(self):
        # A turn carries its images' spans and none of their pixels, however
        # many screenshots its conversation holds: 1.8.0 sent every image's
        # pixels with every turn and refused a Claude Code session past about
        # 57 of them (#1089). The engine asks for the pixels of the images
        # its start encodes, which the request gives from the image cache,
        # and an image the cache describes is not decoded to describe it.
        runtime = FakeRuntime(Plan([[4]]), Plan([[4]]))
        harness, first, second = self.screenshot_turns(runtime)
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", chat_body(messages=first)
        )
        self.assertEqual(status, 200, payload)
        (sent,) = runtime.requests[0].frame.image_spans
        decoded = self.decodes(harness)
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", chat_body(messages=second)
        )
        self.assertEqual(status, 200, payload)
        request = runtime.requests[1]
        old, new = request.frame.image_spans
        self.assertEqual(replace(old, offset=sent.offset), sent)
        self.assertEqual(len(decoded), 1)
        pixels = [request.pixel_provider(index) for index in range(2)]
        self.assertEqual(
            [len(image) for image in pixels], [old.pixel_bytes, new.pixel_bytes]
        )
        self.assertEqual(
            [image[:3] for image in pixels],
            [bytes((200, 30, 30)), bytes((30, 30, 200))],
        )
        for span, image in zip((old, new), pixels):
            digest = hashlib.sha256(struct.pack("<II", 16, 16) + image).digest()
            self.assertEqual(
                (span.digest_lo, span.digest_hi), struct.unpack_from("<QQ", digest)
            )
        # Both from the image cache.
        self.assertEqual(len(decoded), 1)
        status = json.loads(harness.request("GET", "/status")[2])["image_cache"]
        self.assertEqual(set(status), {"entries", "bytes", "budget_bytes"})

    def test_the_pixels_the_engine_asks_for_decode_again_what_the_cache_let_go(self):
        runtime = FakeRuntime(Plan([[4]]))
        harness, first, _ = self.screenshot_turns(runtime)
        harness.request("POST", "/v1/chat/completions", chat_body(messages=first))
        (request,) = runtime.requests
        pixels = request.pixel_provider(0)
        harness.app.images = images.ImageCache(harness.app.images._prepare)
        decoded = self.decodes(harness)
        self.assertEqual(request.pixel_provider(0), pixels)
        self.assertEqual(len(decoded), 1)

    def test_a_request_s_images_count_against_the_body_budget_while_it_lives(self):
        # The data URLs a request holds for the pixels the engine asks for,
        # at its start or at a resume after its output began, count against
        # the request body budget while it lives, and no longer.
        runtime = FakeRuntime()
        harness, _, second = self.screenshot_turns(runtime)
        budget = harness.server.request_bodies
        sources = sum(
            len(message["content"][-1]["image_url"]["url"]) for message in second[::2]
        )
        held = Plan([[4]], block=True, after_terminal=True)
        runtime.plans[:] = [held]
        answered = {}

        def turn():
            answered["status"] = harness.request(
                "POST", "/v1/chat/completions", chat_body(messages=second)
            )[0]

        sending = threading.Thread(target=turn)
        sending.start()
        self.assertTrue(held.started.wait(5))
        self.assertEqual(budget.stats()["active"], sources)
        held.release.set()
        self.assertTrue(held.terminal.wait(5))
        # Its output began: a resume may still ask for them.
        self.assertEqual(budget.stats()["active"], sources)
        held.terminal_release.set()
        sending.join(5)
        self.assertEqual(answered["status"], 200)
        # This fixture archives its requests and calls, which hold what gives
        # their pixels; the real transport drops it at their end.
        runtime.requests.clear()
        runtime.calls.clear()
        for _ in range(500):
            if not budget.stats()["active"]:
                break
            threading.Event().wait(0.01)
        self.assertEqual(budget.stats()["active"], 0)

    def test_a_messages_turn_holds_its_data_urls_not_its_messages(self):
        # What gives a Messages turn's pixels holds its images' data URLs,
        # which it decodes; not the turn's messages, whose image blocks hold
        # every image's base64 again.
        runtime = FakeRuntime()
        harness, first, second = self.screenshot_turns(runtime)

        def blocks(messages):
            converted = []
            for message in messages:
                if isinstance(message["content"], str):
                    converted.append(message)
                    continue
                content = []
                for part in message["content"]:
                    if part["type"] != "image_url":
                        content.append(part)
                        continue
                    url = part["image_url"]["url"]
                    media_type, _, data = url.partition(";base64,")
                    source = {
                        "type": "base64",
                        "media_type": media_type.removeprefix("data:"),
                        "data": data,
                    }
                    content.append({"type": "image", "source": source})
                converted.append({"role": message["role"], "content": content})
            return converted

        status, _, payload = harness.request(
            "POST", "/v1/messages", anthropic_body(messages=blocks(first))
        )
        self.assertEqual(status, 200, payload)
        blocked = Plan([[4]], block=True)
        runtime.plans[:] = [blocked]
        answered = {}

        def turn():
            answered["status"] = harness.request(
                "POST", "/v1/messages", anthropic_body(messages=blocks(second))
            )[0]

        sending = threading.Thread(target=turn)
        sending.start()
        self.assertTrue(blocked.started.wait(5))
        (state,) = harness.backend.active.values()
        held, pending, seen = set(), [state.job.pixel_provider], set()
        while pending:
            value = pending.pop()
            if id(value) in seen:
                continue
            seen.add(id(value))
            if isinstance(value, str):
                held.add(value)
            elif isinstance(value, partial):
                pending += [*value.args, *value.keywords.values()]
            elif isinstance(value, dict):
                pending += [*value.keys(), *value.values()]
            elif isinstance(value, (list, tuple)):
                pending += value
        blocked.release.set()
        sending.join(5)
        self.assertEqual(answered["status"], 200)
        urls = [message["content"][-1]["image_url"]["url"] for message in second[::2]]
        self.assertEqual(set(urls), held)
        for url in urls:
            self.assertNotIn(url.partition(";base64,")[2], held)

    def test_language_only_rejects_media_before_decoding_or_rendering(self):
        runtime = FakeRuntime()
        harness = self.harness(
            runtime, tokenizer=ImagePadTokenizer(), max_context=65536, vision=False
        )
        image = png_data_url()
        pdf = base64.b64encode(pdf_bytes()).decode()
        pdf_url = "data:application/pdf;base64," + pdf
        chat = {
            "image_url": {"type": "image_url", "image_url": {"url": image}},
            "file": {
                "type": "file",
                "file": {"filename": "a.pdf", "file_data": pdf_url},
            },
        }
        responses = {
            "input_image": {"type": "input_image", "image_url": image},
            "input_file": {
                "type": "input_file",
                "filename": "a.pdf",
                "file_data": pdf_url,
            },
        }
        anthropic = {
            "image": {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": image.partition(",")[2],
                },
            },
            "document": {
                "type": "document",
                "source": {
                    "type": "base64",
                    "media_type": "application/pdf",
                    "data": pdf,
                },
            },
        }
        call = {
            "id": "call_1",
            "type": "function",
            "function": {"name": "look", "arguments": "{}"},
        }
        modality = {
            "image_url": "image",
            "input_image": "image",
            "image": "image",
            "file": "PDF",
            "input_file": "PDF",
            "document": "PDF",
        }
        # Every API, with each part in a user turn and in a tool result.
        cases = []
        for kind, part in chat.items():
            tool_result = [
                {"role": "user", "content": "look"},
                {"role": "assistant", "content": "", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "call_1", "content": [part]},
            ]
            for path in ("/v1/chat/completions", "/apply-template"):
                for messages in ([{"role": "user", "content": [part]}], tool_result):
                    cases.append((path, kind, chat_body(messages=messages)))
        for kind, part in responses.items():
            tool_result = [
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "look",
                    "arguments": "{}",
                },
                {"type": "function_call_output", "call_id": "call_1", "output": [part]},
            ]
            for items in ([{"role": "user", "content": [part]}], tool_result):
                cases.append(("/v1/responses", kind, responses_body(input=items)))
            # Stored history is normalized with the new input, like any item.
            history_id = f"resp_{kind}"
            harness.app.response_store.put(
                {"id": history_id}, [{"role": "user", "content": [part]}]
            )
            cases.append(
                (
                    "/v1/responses",
                    kind,
                    responses_body(input="again", previous_response_id=history_id),
                )
            )
        for kind, block in anthropic.items():
            tool_result = [
                {"role": "user", "content": "look"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "look",
                            "input": {},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "content": [block],
                        }
                    ],
                },
            ]
            for path in ("/v1/messages", "/v1/messages/count_tokens"):
                for messages in ([{"role": "user", "content": [block]}], tool_result):
                    cases.append((path, kind, anthropic_body(messages=messages)))
        with (
            mock.patch.object(
                images,
                "decode_data_url",
                wraps=images.decode_data_url,
            ) as decode,
            mock.patch.object(
                documents, "pdf_content", wraps=documents.pdf_content
            ) as render,
        ):
            for path, kind, body in cases:
                with self.subTest(path=path, kind=kind):
                    status, _, payload = harness.request("POST", path, body)
                    self.assertEqual(status, 400, payload)
                    self.assertEqual(
                        json.loads(payload)["error"]["message"],
                        f"{modality[kind]} input is not supported: "
                        "this model is serving without vision",
                    )
            decode.assert_not_called()
            render.assert_not_called()
        self.assertEqual(runtime.requests, [])
        self._wait_for_http_active(harness.server.request_bodies, 0)
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", chat_body()
        )
        self.assertEqual(status, 200, payload)

    def test_conversions_leave_media_to_message_normalization(self):
        image = png_data_url()
        document = document_block(title="Report", context="Fixture")
        anthropic = anthropic_dialect.to_chat_prompt
        responses = responses_dialect.to_chat_body
        with (
            mock.patch.object(images, "decode_data_url", side_effect=AssertionError),
            mock.patch.object(documents, "_render", side_effect=AssertionError),
        ):
            converted = {
                "responses": responses(
                    {},
                    [
                        {
                            "role": "user",
                            "content": [
                                {"type": "input_image", "image_url": image},
                                {"type": "input_file", "file_data": image},
                            ],
                        }
                    ],
                )[0]["messages"],
                "anthropic": anthropic(
                    {
                        "model": "m",
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "image",
                                        "source": {
                                            "type": "base64",
                                            "media_type": "image/png",
                                            "data": image.partition(",")[2],
                                        },
                                    },
                                    document,
                                ],
                            }
                        ],
                    },
                    thinking_resolver=no_signed_thinking,
                )["messages"],
            }
        for shape, messages in converted.items():
            with self.subTest(shape=shape):
                kinds = [part["type"] for part in messages[0]["content"]]
                self.assertEqual(kinds[0], "image_url")
                self.assertEqual(kinds[-1], "file")
                with self.assertRaisesRegex(api.APIError, "^image input"):
                    chat_messages.normalize_messages(messages, vision=False)
                with self.assertRaisesRegex(api.APIError, "^PDF input"):
                    chat_messages.normalize_messages(
                        [{"role": "user", "content": messages[0]["content"][1:]}],
                        vision=False,
                    )
        # The document's PDF renders after its title and context.
        self.assertEqual(
            documents.render_files(
                chat_messages.normalize_messages(converted["anthropic"], vision=True),
                deadline=FOREVER,
                without_slot=nullcontext,
            )[0]["content"][1:],
            [
                {"type": "text", "text": "Report\n"},
                {"type": "text", "text": "Fixture\n"},
                *render_pdf(),
            ],
        )

    def test_image_count_is_checked_before_decoding(self):
        # A request carries 1,024 images, the engine's count; the 1,025th is
        # refused before any is decoded.
        app = self.harness(FakeRuntime(), tokenizer=ImagePadTokenizer()).app
        part = image_message()["content"][1]
        limit = 1024
        messages = [
            {"role": "user", "content": [part] * limit},
            {"role": "tool", "content": [part]},
        ]
        with mock.patch.object(images, "decode_data_url") as decode:
            with self.assertRaisesRegex(api.APIError, "at most 1024 images"):
                app._prepare_images(messages, FOREVER, check_context=False)
            decode.assert_not_called()
        described = app._prepare_images(messages[:1], FOREVER, check_context=False)
        self.assertEqual(len(described), limit)
        self.assertEqual({image.pixels for image in described}, {b""})

    def test_image_context_is_checked_before_expanding_placeholders(self):
        app = self.harness(FakeRuntime(), tokenizer=ImagePadTokenizer()).app
        image = SimpleNamespace(
            tokens=app.max_context,
            pixels=b"",
            grid_height=16,
            grid_width=32,
            digest_lo=0,
            digest_hi=0,
        )
        pad = app.tokenizer.convert_tokens_to_ids(QWEN.image_pad)
        with self.assertRaisesRegex(api.APIError, "context window"):
            app._expand_image_pads([pad], [image], [0])

    def test_image_preparation_stops_at_the_context(self):
        app = self.harness(FakeRuntime()).app
        image = SimpleNamespace(tokens=app.max_context // 2, pixels=b"")
        messages = [
            {
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,AA=="},
                    }
                ]
                * 3
            }
        ]
        with (
            mock.patch.object(app.images, "describe", return_value=image) as describe,
            self.assertRaisesRegex(api.APIError, "context window"),
        ):
            app._prepare_images(messages, FOREVER)
        self.assertEqual(describe.call_count, 2)

    def test_image_preparation_stops_once_the_request_expires(self):
        app = self.harness(FakeRuntime()).app
        image = SimpleNamespace(tokens=1, pixels=b"")
        part = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
        clock = [100.0]

        def describe(*_args):
            # Each image takes a second.
            clock[0] += 1.0
            return image

        with (
            mock.patch.object(
                errors, "time", SimpleNamespace(monotonic=lambda: clock[0])
            ),
            mock.patch.object(
                app.images, "describe", side_effect=describe
            ) as described,
            self.assertRaises(api.APIError) as caught,
        ):
            app._prepare_images([{"content": [part] * 3}], 100.5)
        self.assertEqual(caught.exception.status, 504)
        self.assertEqual(described.call_count, 1)

    def test_an_image_request_leaves_no_charge_once_it_ends(self):
        # Qwen4's template rejects the medium effort, and none with thinking
        # off, which Splash then renders as high and as thinking off: a
        # Messages request without thinking renders so too. Jinja keeps the
        # frames of each error it raises in reference cycles, which hold the
        # request's: with the cycle collector off, as it is between its runs,
        # none of them may hold the request's images' sources, which the
        # request body budget charges while its job lives. Nor may a
        # template's refusal, or a generation whose effort, set in
        # chat_template_kwargs, the template rejected for the first time.
        enabled = gc.isenabled()
        gc.disable()
        if enabled:
            self.addCleanup(gc.enable)
        # The rejections the startup probe has met, and nothing else.
        self.enterContext(mock.patch.object(chat_templates, "_REJECTED_EFFORTS", set()))
        harness = self.harness(
            FakeRuntime(), tokenizer=Qwen4ImageTokenizer(), max_context=4096
        )
        image = {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": png_data_url().split(",", 1)[1],
            },
        }
        messages = anthropic_body(messages=[{"role": "user", "content": [image]}])
        for path, ask, body, expected in (
            (
                "/v1/chat/completions",
                "medium",
                chat_body(messages=[image_message()], reasoning_effort="medium"),
                200,
            ),
            (
                "/v1/chat/completions",
                "thinking off",
                chat_body(
                    messages=[image_message()],
                    chat_template_kwargs={"enable_thinking": False},
                ),
                200,
            ),
            ("/v1/messages", "thinking off", messages, 200),
            ("/v1/messages/count_tokens", "thinking off", messages, 200),
            (
                "/v1/chat/completions",
                "medium in chat_template_kwargs",
                chat_body(
                    messages=[image_message()],
                    chat_template_kwargs={"reasoning_effort": "medium"},
                ),
                200,
            ),
            (
                "/v1/chat/completions",
                "a preserve_thinking the template refuses",
                chat_body(
                    messages=[image_message()],
                    chat_template_kwargs={"preserve_thinking": "x"},
                ),
                400,
            ),
        ):
            with self.subTest(path=path, ask=ask):
                status, _, payload = harness.request("POST", path, body)
                self.assertEqual(status, expected, payload)
                # This fixture archives its requests and calls, which hold
                # what gives their pixels; the real transport drops it at
                # their end.
                harness.backend.runtime.requests.clear()
                harness.backend.runtime.calls.clear()
                self._wait_for_http_active(harness.server.request_bodies, 0)

    def test_an_image_that_cannot_be_decoded_is_refused_in_anthropic_s_words(self):
        # Half of a PNG, as a file cut short on its way: each tower's
        # preparation refuses it in the words Claude Code acts on, and a
        # Messages request that holds it gets them in a 400.
        payload = png_bytes(64, 64)
        cut = payload[: len(payload) // 2]
        for prepare in (images.prepare, images.prepare_inkling):
            with self.subTest(prepare=prepare.__name__):
                with self.assertRaises(images.ImageError) as refused:
                    prepare(cut)
                self.assertEqual(str(refused.exception), "Could not process image")
        runtime = FakeRuntime()
        harness = self.harness(runtime, tokenizer=ImagePadTokenizer())
        source = {
            "type": "base64",
            "media_type": "image/png",
            "data": base64.b64encode(cut).decode(),
        }
        status, _, body = harness.request(
            "POST",
            "/v1/messages",
            anthropic_body(
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "what is this?"},
                            {"type": "image", "source": source},
                        ],
                    }
                ]
            ),
        )
        self.assertEqual(status, 400, body)
        error = json.loads(body)
        self.assertEqual(error["type"], "error")
        self.assertEqual(
            (error["error"]["type"], error["error"]["message"]),
            ("invalid_request_error", "Could not process image"),
        )
        self.assertEqual(runtime.requests, [])

    def test_anthropic_and_responses_images_reach_the_same_pipeline(self):
        runtime = FakeRuntime(Plan([[4]]), Plan([[4]]))
        harness = self.harness(runtime, tokenizer=ImagePadTokenizer())
        url = png_data_url((30, 30, 200))
        media_type, _, data = url.partition(";base64,")
        status, _, _ = harness.request(
            "POST",
            "/v1/messages",
            anthropic_body(
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "before"},
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": media_type.removeprefix("data:"),
                                    "data": data,
                                },
                            },
                            {"type": "text", "text": "after"},
                        ],
                    }
                ]
            ),
        )
        self.assertEqual(status, 200)
        rendered, _ = harness.tokenizer.templates[-1]
        self.assertEqual(
            [part["type"] for part in rendered[0]["content"]],
            ["text", "image_url", "text"],
        )
        self.assertEqual(len(runtime.requests[0].frame.image_spans), 1)

        status, _, _ = harness.request(
            "POST",
            "/v1/responses",
            responses_body(
                input=[
                    {
                        "type": "message",
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "look"},
                            {"type": "input_image", "image_url": url},
                        ],
                    }
                ]
            ),
        )
        self.assertEqual(status, 200)
        self.assertEqual(len(runtime.requests[1].frame.image_spans), 1)
        self.assertEqual(
            runtime.requests[1].frame.image_spans, runtime.requests[0].frame.image_spans
        )

    def test_messages_stop_at_the_first_excess_image(self):
        class Unread(dict):
            def get(self, *args):
                raise AssertionError("read past the first excess image")

        # The image preflight runs even before validating individual blocks.
        images = [{"type": "image"}] * (native_wire.MAX_IMAGE_SPANS + 1)
        result = {"type": "tool_result", "content": [*images, Unread()]}
        body = anthropic_body(messages=[{"role": "user", "content": [result]}])
        with self.assertRaises(api.APIError) as refused:
            anthropic_dialect.to_chat_prompt(body, thinking_resolver=no_signed_thinking)
        self.assertEqual(
            refused.exception.message,
            "messages.0.content.0.tool_result.content.0.image: "
            "requests support at most 1024 images",
        )

    def test_a_messages_request_past_an_image_limit_names_its_oldest(self):
        # 1,025 images, the oldest in a tool result as Claude Code's Read
        # sends one: the refusal names that block, which Claude Code then
        # replaces with a note. 1,024 are taken. Their pixels travel
        # separately as the engine asks for them.
        runtime = FakeRuntime(Plan([[4]]), Plan([[4]]))
        harness = self.harness(
            runtime, tokenizer=ImagePadTokenizer(), max_context=131072
        )
        media_type, _, data = png_data_url((30, 200, 30)).partition(";base64,")
        image = {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": media_type.removeprefix("data:"),
                "data": data,
            },
        }

        def body(images):
            return anthropic_body(
                messages=[
                    {"role": "user", "content": "screenshot it"},
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "toolu_1",
                                "name": "screenshot",
                                "input": {},
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "toolu_1",
                                "content": [{"type": "text", "text": "ok"}, image],
                            },
                            {"type": "text", "text": "and these"},
                            *[image] * (images - 1),
                        ],
                    },
                ]
            )

        # A PDF can push the count over the limit only after its pages render.
        mixed = body(1024)
        mixed["messages"][-1]["content"].append(document_block())
        for path in ("/v1/messages", "/v1/messages/count_tokens"):
            for request in (body(1025), mixed):
                with self.subTest(path=path, pdf=request is mixed):
                    status, _, refused = harness.request("POST", path, request)
                    self.assertEqual(status, 400, refused)
                    self.assertEqual(
                        json.loads(refused)["error"]["message"],
                        "messages.2.content.0.tool_result.content.1.image: "
                        "requests support at most 1024 images",
                    )
        self.assertEqual(runtime.requests, [])
        status, _, taken = harness.request("POST", "/v1/messages", body(1024))
        self.assertEqual(status, 200, taken)
        self.assertEqual(len(runtime.requests[0].frame.image_spans), 1024)
        # The oldest in a user's own content.
        plain = anthropic_body(
            messages=[
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "yes"},
                {"role": "user", "content": [{"type": "text", "text": "these"}, image]},
                {"role": "assistant", "content": "seen"},
                {"role": "user", "content": [image] * 1024},
            ]
        )
        status, _, refused = harness.request("POST", "/v1/messages", plain)
        self.assertEqual(status, 400, refused)
        self.assertEqual(
            json.loads(refused)["error"]["message"],
            "messages.2.content.1.image: requests support at most 1024 images",
        )

    def test_chat_and_responses_past_an_image_limit_name_their_oldest(self):
        # As Messages does: one image past the limit, the oldest in a tool
        # result, is named in the refusal, as OpenAI's API names a field, so
        # that a client can take it out and go on. As many as the limit are
        # taken.
        limit = native_wire.MAX_IMAGE_SPANS
        runtime = FakeRuntime(Plan([[4]]), Plan([[4]]))
        harness = self.harness(
            runtime, tokenizer=ImagePadTokenizer(), max_context=131072
        )
        url = png_data_url((30, 200, 30))
        chat_image = {"type": "image_url", "image_url": {"url": url}}
        responses_image = {"type": "input_image", "image_url": url}
        call = {"id": "call_1", "type": "function"}

        def chat(images):
            return chat_body(
                messages=[
                    {"role": "user", "content": "screenshot it"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {**call, "function": {"name": "look", "arguments": "{}"}}
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_1",
                        "content": [{"type": "text", "text": "ok"}, chat_image],
                    },
                    {"role": "user", "content": [chat_image] * (images - 1)},
                ]
            )

        def responses(images):
            return responses_body(
                input=[
                    {"role": "user", "content": "screenshot it"},
                    {
                        "type": "function_call",
                        "call_id": "call_1",
                        "name": "look",
                        "arguments": "{}",
                    },
                    {
                        "type": "function_call_output",
                        "call_id": "call_1",
                        "output": [
                            {"type": "input_text", "text": "ok"},
                            responses_image,
                        ],
                    },
                    {"role": "user", "content": [responses_image] * (images - 1)},
                ]
            )

        oldest = {
            "/v1/chat/completions": (chat, "messages[2].content[1].image_url"),
            "/v1/chat/completions/count_tokens": (
                chat,
                "messages[2].content[1].image_url",
            ),
            "/v1/responses": (responses, "input[2].output[1].input_image"),
        }
        for path, (body, named) in oldest.items():
            with self.subTest(path=path):
                status, _, refused = harness.request("POST", path, body(limit + 1))
                self.assertEqual(status, 400, refused)
                self.assertEqual(
                    json.loads(refused)["error"]["message"],
                    f"{named}: requests support at most {limit} images",
                )
        self.assertEqual(runtime.requests, [])
        for path in ("/v1/chat/completions", "/v1/responses"):
            with self.subTest(path=path):
                status, _, taken = harness.request("POST", path, oldest[path][0](limit))
                self.assertEqual(status, 200, taken)
                self.assertEqual(len(runtime.requests[-1].frame.image_spans), limit)

    def test_image_limit_locations_are_in_the_original_client_input(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime, tokenizer=ImagePadTokenizer())
        image = {"type": "input_image", "image_url": png_data_url((30, 200, 30))}
        text = {"type": "input_text", "text": "look"}
        message = {"role": "user", "content": [text, image]}
        history = "resp_old"
        harness.app.response_store.put({"id": history}, [message])
        prior = "resp_three"
        harness.app.response_store.put({"id": prior}, [message, message, message])
        call = {
            "type": "function_call",
            "call_id": "a",
            "name": "look",
            "arguments": "{}",
        }
        result = {
            "type": "function_call_output",
            "call_id": "a",
            "output": {"content": [text, image, image, image]},
        }
        cases = [
            (
                "/v1/chat/completions",
                chat_body(messages=[message, message, message], stream=True),
                "messages[0].content[1].input_image: ",
            ),
            (
                "/v1/responses",
                responses_body(previous_response_id=history, input=[message, message]),
                "input[0].content[1].input_image: ",
            ),
            (
                "/v1/responses",
                responses_body(
                    input=[{"role": "user", "content": "look"}, call, result]
                ),
                "input[2].output.content[1].input_image: ",
            ),
            (
                "/v1/responses",
                responses_body(previous_response_id=prior, input="again"),
                "",
            ),
        ]
        with mock.patch.object(native_wire, "MAX_IMAGE_SPANS", 2):
            for endpoint, body, location in cases:
                with self.subTest(endpoint=endpoint, location=location):
                    status, _, refusal = harness.request("POST", endpoint, body)
                    self.assertEqual(status, 400, refusal)
                    self.assertEqual(
                        json.loads(refusal)["error"]["message"],
                        location + "requests support at most 2 images",
                    )
        self.assertEqual(runtime.requests, [])

    def test_tool_results_carry_images_like_user_content(self):
        runtime = FakeRuntime(Plan([[4]]), Plan([[4]]))
        harness = self.harness(runtime, tokenizer=ImagePadTokenizer())
        url = png_data_url((30, 200, 30))
        media_type, _, data = url.partition(";base64,")
        status, _, _ = harness.request(
            "POST",
            "/v1/messages",
            anthropic_body(
                messages=[
                    {"role": "user", "content": "screenshot it"},
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "toolu_1",
                                "name": "screenshot",
                                "input": {},
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "toolu_1",
                                "content": [
                                    {"type": "text", "text": "captured"},
                                    {
                                        "type": "image",
                                        "source": {
                                            "type": "base64",
                                            "media_type": media_type.removeprefix(
                                                "data:"
                                            ),
                                            "data": data,
                                        },
                                    },
                                ],
                            }
                        ],
                    },
                ]
            ),
        )
        self.assertEqual(status, 200)
        rendered, _ = harness.tokenizer.templates[-1]
        self.assertEqual(rendered[-1]["role"], "tool")
        self.assertEqual(
            [part["type"] for part in rendered[-1]["content"]], ["text", "image_url"]
        )
        request = runtime.requests[0].frame
        self.assertEqual(request.prompt_tokens, array("I", (101, *([50] * 64), 102)))
        (span,) = request.image_spans
        self.assertEqual((span.offset, span.tokens), (1, 64))

        status, _, _ = harness.request(
            "POST",
            "/v1/chat/completions",
            chat_body(
                messages=[
                    {"role": "user", "content": "screenshot it"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "type": "function",
                                "function": {"name": "screenshot", "arguments": "{}"},
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_1",
                        "content": [
                            {"type": "text", "text": "captured"},
                            {"type": "image_url", "image_url": {"url": url}},
                        ],
                    },
                ]
            ),
        )
        self.assertEqual(status, 200)
        rendered, _ = harness.tokenizer.templates[-1]
        self.assertEqual(rendered[-1]["role"], "tool")
        self.assertEqual(
            [part["type"] for part in rendered[-1]["content"]], ["text", "image_url"]
        )
        self.assertEqual(runtime.requests[1].frame.image_spans, request.image_spans)

        # Responses tool outputs use the same image pixels and span geometry,
        # including when the tool result is replayed from stored history.
        for stream in (False, True):
            status, _, payload = harness.request(
                "POST",
                "/v1/responses",
                responses_body(
                    stream=stream,
                    reasoning={"effort": "none"},
                    input=[
                        {"role": "user", "content": "screenshot it"},
                        {
                            "type": "function_call",
                            "call_id": "call_1",
                            "name": "screenshot",
                            "arguments": "{}",
                        },
                        {
                            "type": "function_call_output",
                            "call_id": "call_1",
                            "output": [
                                {"type": "input_text", "text": "captured"},
                                {"type": "input_image", "image_url": url},
                            ],
                        },
                    ],
                ),
            )
            self.assertEqual(status, 200, payload)
            response = (
                response_events(payload)[-1]["response"]
                if stream
                else json.loads(payload)
            )
            rendered, _ = harness.tokenizer.templates[-1]
            self.assertEqual(rendered[-1]["role"], "tool")
            self.assertEqual(rendered[-1]["tool_call_id"], "call_1")
            self.assertEqual(
                [part["type"] for part in rendered[-1]["content"]],
                ["text", "image_url"],
            )
            self.assertEqual(
                runtime.requests[-1].frame.image_spans, request.image_spans
            )
            self.assertEqual(
                runtime.requests[-1].pixel_provider(0),
                runtime.requests[0].pixel_provider(0),
            )
            status, _, payload = harness.request(
                "POST",
                "/v1/responses",
                responses_body(previous_response_id=response["id"], input="look again"),
            )
            self.assertEqual(status, 200, payload)
            self.assertEqual(
                runtime.requests[-1].frame.image_spans, request.image_spans
            )

    def test_responses_tool_images_reject_invalid_content_before_inference(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime, tokenizer=ImagePadTokenizer())
        for content in (
            {"type": "input_image", "image_url": "https://example.com/image.png"},
            {"type": "input_image", "image_url": "data:image/png;base64,@@@"},
            {"type": "input_file", "file_id": "not-supported"},
        ):
            with self.subTest(content=content):
                status, _, payload = harness.request(
                    "POST",
                    "/v1/responses",
                    responses_body(
                        input=[
                            {
                                "type": "function_call_output",
                                "call_id": "call_1",
                                "output": [content],
                            }
                        ]
                    ),
                )
                self.assertEqual(status, 400, payload)
        self.assertEqual(runtime.requests, [])

    def test_image_inputs_are_validated_before_inference(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime, tokenizer=ImagePadTokenizer())
        cases = (
            (
                [image_message("https://example.com/x.png")],
                "only data: image URLs",
            ),
            ([image_message("data:image/png;base64,@@@")], "not valid base64"),
            (
                [{"role": "user", "content": [{"type": "video", "video": "x"}]}],
                "video content is not supported",
            ),
            (
                [{"role": "user", "content": [{"type": "image_url", "image_url": 5}]}],
                "invalid image content part",
            ),
            (
                [
                    {
                        "role": "system",
                        "content": [{"type": "image_url", "image_url": {"url": "x"}}],
                    }
                ],
                "only text message content",
            ),
        )
        for messages, message in cases:
            with self.subTest(message=message):
                status, _, payload = harness.request(
                    "POST", "/v1/chat/completions", chat_body(messages=messages)
                )
                self.assertEqual(status, 400)
                self.assertIn(message, json.loads(payload)["error"]["message"])
        self.assertEqual(runtime.requests, [])


if __name__ == "__main__":
    unittest.main()
