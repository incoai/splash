import base64
import io
import json
import random
import struct
import unittest
import weakref
import zlib
from unittest import mock

from PIL import Image, PngImagePlugin

from server import images, systemone_images
from server.errors import APIError, ImageCountError
from server.protocol import MAX_IMAGE_SPANS
from server.systemone_images import Assets


def picture(fmt="PNG", size=(280, 280), color="red", **kwargs):
    output = io.BytesIO()
    Image.new("RGB", size, color).save(output, fmt, **kwargs)
    return output.getvalue()


def inline(raw, fmt="png"):
    return {"format": fmt, "data_base64": base64.b64encode(raw).decode("ascii")}


def catalog(assets, files=None, *, reserve=lambda size: None, checkpoint=lambda: None):
    return Assets(
        assets, {} if files is None else files, reserve=reserve, checkpoint=checkpoint
    )


def urls(parts):
    return [part["image_url"]["url"] for part in parts if part["type"] == "image_url"]


class AssetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.png = picture()
        cls.jpeg = picture("JPEG", color="blue")

    def refused(self, status, assets, files=None):
        with self.assertRaises(APIError) as caught:
            catalog(assets, files)
        self.assertEqual(caught.exception.status, status)

    def test_mixed_sources_use_the_part_first_and_share_urls_across_uses(self):
        reserved = []
        files = {"photo.png": self.jpeg}
        assets = catalog(
            {
                "a": {"type": "image", **inline(self.png)},
                "b": {"part": "photo.png", "data_base64": "ignored"},
            },
            files,
            reserve=reserved.append,
        )
        assets.validate_references("baab", {})
        first, second, again, last = urls(assets.parts("baab"))
        self.assertTrue(first.startswith("data:image/jpeg;base64,"))
        self.assertTrue(second.startswith("data:image/png;base64,"))
        self.assertIs(first, last)
        self.assertIs(second, again)
        self.assertIs(urls(assets.parts("a"))[0], second)
        self.assertEqual(assets.source_bytes, len(first) + len(second))
        self.assertEqual(sum(reserved), assets.source_bytes)
        self.assertEqual(files, {"photo.png": self.jpeg})
        for fmt in ("jpg", "jpeg"):
            with self.subTest(fmt=fmt):
                other = catalog({"photo": inline(self.jpeg, fmt)})
                self.assertEqual(urls(other.parts("photo")), [first])

    def test_reencoding_removes_metadata_without_turning_the_pixels(self):
        exif = Image.Exif()
        exif[274] = 6
        info = PngImagePlugin.PngInfo()
        info.add_text("Comment", "private")
        for fmt, options in (
            ("JPEG", {"comment": b"private", "progressive": True}),
            ("PNG", {"pnginfo": info, "transparency": (255, 0, 0)}),
        ):
            with self.subTest(fmt=fmt):
                raw = picture(
                    fmt, (280, 360), exif=exif, icc_profile=b"test", **options
                )
                assets = catalog({"ref": inline(raw, fmt.lower())})
                data = images.decode_data_url(urls(assets.parts("ref"))[0])
                with Image.open(io.BytesIO(data)) as result:
                    result.load()
                    self.assertEqual(result.size, (280, 360))
                    self.assertFalse(result.getexif())
                    self.assertNotIn("icc_profile", result.info)
                    self.assertNotIn("comment", result.info)
                    self.assertNotIn("Comment", result.info)
                    if fmt == "PNG":
                        self.assertEqual(result.convert("RGBA").getpixel((0, 0))[3], 0)

    def test_cached_sources_still_obey_the_format_and_each_requests_limits(self):
        cache = systemone_images.SourceCache()
        charges = []

        def read(assets):
            return Assets(
                assets, {}, reserve=charges.append, checkpoint=lambda: None, cache=cache
            )

        valid = inline(self.png)
        first = read({"a": valid})
        with mock.patch.object(systemone_images, "_process") as decode:
            self.assertEqual(read({"b": valid}).source_bytes, first.source_bytes)
            self.assertEqual(charges, [first.source_bytes] * 2)
            with self.assertRaises(APIError) as error:
                read({"a": inline(self.png, "jpg")})
            self.assertEqual(error.exception.status, 400)
            with mock.patch.object(systemone_images, "MAX_DECODED_PIXELS", 280**2):
                with self.assertRaises(APIError) as error:
                    read({"a": valid, "b": valid})
                self.assertEqual(error.exception.status, 413)
            with mock.patch.object(systemone_images, "MAX_REQUEST_BYTES", 1):
                with self.assertRaises(APIError) as error:
                    read({"a": valid})
                self.assertEqual(error.exception.status, 413)
            decode.assert_not_called()

    def test_oversize_cache_entries_are_served_without_being_kept(self):
        cache = systemone_images.SourceCache()
        cache._entries.budget_bytes = 1
        for _ in range(2):
            kind, data, pixels = cache.process(self.png, "png", 280**2, 0)
            self.assertEqual((kind, pixels), ("png", 280**2))
            self.assertTrue(data.startswith(b"\x89PNG"))
            self.assertEqual(cache._entries.bytes, 0)

    def test_rejects_paths_urls_wrong_types_and_forged_formats(self):
        png = inline(self.png)
        for asset in (
            None,
            [],
            {},
            "https://example.com/photo.png",
            {"path": "/tmp/photo.png"},
            {"url": "https://example.com/photo.png", **png},
            {"type": "video", **png},
            {"type": None, **png},
            {"data_base64": png["data_base64"]},
            {"format": "png"},
            inline(self.png, "PNG"),
            inline(self.jpeg, "png"),
            inline(self.png, "jpeg"),
            inline(picture("GIF")),
            inline(b"not a PNG"),
        ):
            with self.subTest(asset=type(asset)):
                self.refused(400, {"image": asset})
        for declared in ("jpg", "PNG", None, []):
            self.refused(
                400, {"image": {"part": "p", "format": declared}}, {"p": self.png}
            )
        self.refused(400, [])

    def test_inline_base64_requires_standard_alphabet_and_padding(self):
        text = inline(self.png)["data_base64"]
        for invalid in (
            None,
            7,
            "",
            "file:///tmp/photo.png",
            "data:image/png;base64," + text,
            text + "\n",
            text[:4] + " " + text[4:],
            text + "====",
            "🤖" + text,
            "-" + text[1:],
            text[:-1],
        ):
            with self.subTest(prefix=str(invalid)[:12]):
                self.refused(400, {"a": {"format": "png", "data_base64": invalid}})

    def test_each_file_has_exactly_one_owner(self):
        asset = {"part": "p"}
        files = {"p": self.png}
        self.refused(400, {}, files)
        self.refused(400, {"a": asset}, files | {"q": self.jpeg})
        self.refused(400, {"a": asset, "b": asset}, files)
        self.refused(400, {"a": {**asset, **inline(self.png)}})
        self.refused(400, {"a": asset}, {"p": "/tmp/image.png"})
        self.refused(400, {"a": {"part": []}}, files)
        for name in ("", "request"):
            self.refused(400, {"a": {"part": name}}, {name: self.png})

    def test_corruption_even_with_a_correct_chunk_crc_and_animation_are_rejected(self):
        pos = self.png.index(b"IDAT")
        end = pos + 4 + int.from_bytes(self.png[pos - 4 : pos], "big")
        bad_stream = bytearray(self.png)
        bad_stream[pos + 4] = 0
        bad_stream[end : end + 4] = zlib.crc32(bad_stream[pos:end]).to_bytes(4, "big")
        bad_crc = bytearray(self.png)
        bad_crc[end] ^= 1
        animated = picture(
            save_all=True, append_images=[Image.new("RGB", (280, 280), "blue")]
        )
        for raw in (
            self.png[:-1],
            self.jpeg[:-2],
            b"\xff\xd8\xff\x00\xff\xd9",
            bytes(bad_stream),
            bytes(bad_crc),
            animated,
        ):
            self.refused(400, {"a": {"part": "p"}}, {"p": raw})

    def test_early_end_markers_and_forged_trailers_do_not_hide_damage(self):
        pos = self.png.index(b"IDAT")
        size = int.from_bytes(self.png[pos - 4 : pos], "big")
        # Drop the internal checksum but repair the outer PNG chunk.
        truncated = self.png[pos : pos + size]
        forged = (
            self.png[: pos - 4]
            + (size - 4).to_bytes(4, "big")
            + truncated
            + zlib.crc32(truncated).to_bytes(4, "big")
            + self.png[pos + size + 8 :]
        )
        scan = self.jpeg.index(b"\xff\xda") + 2
        start = scan + int.from_bytes(self.jpeg[scan : scan + 2], "big")
        for raw in (
            forged,
            self.png + self.png,
            self.jpeg + self.jpeg,
            self.jpeg[:start] + b"\xff\xd9",
        ):
            self.refused(400, {"a": {"part": "file"}}, {"file": raw})
        with_thumbnail = picture("JPEG", comment=self.jpeg, restart_marker_blocks=8)
        catalog({"a": inline(with_thumbnail, "jpg")})

    def test_interlaced_png_requires_exact_row_count_across_idat_chunks(self):
        def chunk(kind, data):
            return (
                struct.pack(">I", len(data))
                + kind
                + data
                + struct.pack(">I", zlib.crc32(kind + data))
            )

        header = struct.pack(">IIBBBBB", 280, 280, 8, 2, 0, 0, 1)

        def interlaced(length):
            data = zlib.compress(bytes(length))
            return (
                b"\x89PNG\r\n\x1a\n"
                + chunk(b"IHDR", header)
                + chunk(b"IDAT", data[:10])
                + chunk(b"IDAT", data[10:])
                + chunk(b"IEND", b"")
            )

        # RGB black with 525 zero filter bytes in this image's seven passes.
        length = 280 * 280 * 3 + 525
        catalog({"a": inline(interlaced(length))})
        for delta in (-1, 1):
            self.refused(400, {"a": inline(interlaced(length + delta))})

    def test_inclusive_sides_and_file_size(self):
        for size in ((280, 1568), (1568, 280), (1568, 1568)):
            catalog({"a": inline(picture(size=size))})
        for status, sizes in (
            (400, ((279, 300), (600, 279))),
            (413, ((1569, 300), (600, 1569))),
        ):
            for size in sizes:
                self.refused(status, {"a": inline(picture(size=size))})
        self.refused(413, {"a": {"part": "p"}}, {"p": bytes((16 << 20) + 1)})
        # An extra decoded byte can fit in the same final base64 quartet.
        with mock.patch.object(systemone_images, "MAX_FILE_BYTES", len(self.png)):
            catalog({"a": inline(self.png)})
            self.refused(413, {"a": inline(self.png + b"x")})

    def test_reference_limits_are_utf8_bytes(self):
        asset = inline(self.png)
        for ref in ("", "\t \u3000", 5, "\ud800"):
            self.refused(400, {ref: asset})
        catalog({"🍒" * 256: asset})
        self.refused(413, {"🍒" * 256 + "a": asset})
        refs = {f"{i:02d}" + "é" * 511: asset for i in range(64)}
        catalog(refs).validate_references(list(refs), {})
        self.refused(413, refs | {"x": asset})

    def test_nested_strings_are_matched_before_escaping_and_keys_stay_text(self):
        ref = '.*"\\\n'
        value = {ref: ["栀子\t" + ref + "\x01", {"cat": "category"}, 1.5, True, None]}
        assets = catalog({ref: inline(self.png), "cat": inline(self.jpeg, "jpg")})
        assets.validate_references(value, {})
        parts = assets.parts(value)
        self.assertEqual(
            [p["type"] for p in parts],
            ["text", "image_url", "text", "image_url", "text"],
        )
        self.assertEqual(
            [p["text"] for p in parts if p["type"] == "text"],
            [
                "{" + json.dumps(ref) + ': ["栀子\\t',
                '\\u0001", {"cat": "',
                'egory"}, 1.5, true, null]}',
            ],
        )
        self.assertEqual(urls(parts), urls(assets.parts([ref, "cat"])))
        literals = {ref: [["\r\n", 0, False], {}, "🍒"], "cat": None}
        self.assertEqual(
            assets.parts(literals),
            [{"type": "text", "text": json.dumps(literals, ensure_ascii=False)}],
        )

    def test_leftmost_longest_nonoverlapping_matches_cross_block_boundaries(self):
        short, long = "a" * 1022 + "b", "a" * 1022 + "bc"
        assets = catalog(
            {
                short: inline(self.png),
                "bc": inline(picture(color="green")),
                long: inline(self.jpeg, "jpg"),
            }
        )
        prefix = "a" * 65535
        value = prefix + long + short + "bc"
        assets.validate_references(value, {})
        parts = assets.parts(value)
        self.assertEqual(parts[0], {"type": "text", "text": '"' + prefix})
        self.assertEqual(parts[-1], {"type": "text", "text": '"'})
        self.assertEqual(len(parts), 5)
        self.assertEqual(urls(parts), urls(assets.parts([long, short, "bc"])))
        with self.assertRaises(APIError):
            assets.validate_references(long, {})

    def test_only_original_values_count_including_singleton_questions(self):
        assets = catalog({name: inline(self.png) for name in ("noul", "frame", "eg")})
        questions = {
            "noul": {"type": "noul", "instructions": {"frame": ["eg"]}},
            "single": {"type": "choice", "criteria": {"noul": None}},
        }
        state = {"noul": "frame"}
        assets.parts("noul")
        with self.assertRaises(APIError) as caught:
            assets.validate_references(state, questions)
        self.assertEqual(caught.exception.status, 400)
        questions["single"]["criteria"]["noul"] = {"examples": [["see noul"]]}
        assets.validate_references(state, questions)
        questions["noul"]["instructions"] = {"eg": "frame"}
        with self.assertRaises(APIError):
            assets.validate_references(state, questions)

    def test_expanded_size_counts_utf8_structure_and_each_use_but_state_only_once(self):
        output = io.BytesIO()
        pixels = random.Random(7).randbytes(280 * 280 * 3)
        Image.frombytes("RGB", (280, 280), pixels).save(output, "PNG")
        assets = catalog({"@": inline(output.getvalue())})
        size = len(images.decode_data_url(urls(assets.parts("@"))[0]))
        questions = {
            "看": {"type": "noul", "instructions": "@"},
            "q": {"type": "choice", "criteria": {"x": ["@"]}},
        }
        shell = {"state": "", "questions": questions}
        overhead = len(json.dumps(shell, ensure_ascii=False).encode()) - 2
        count, padding = divmod((32 << 20) - overhead, size)
        state = "@" * (count - 2) + "z" * padding
        assets.validate_references(state, questions)
        for extra in ("z", "@"):
            with self.assertRaises(APIError) as caught:
                assets.validate_references(state + extra, questions)
            self.assertEqual(caught.exception.status, 413)

    def test_processed_bytes_have_a_separate_limit_from_data_urls(self):
        asset = inline(self.png)
        one = catalog({"a": asset})
        size = len(images.decode_data_url(urls(one.parts("a"))[0]))
        with mock.patch.object(systemone_images, "MAX_REQUEST_BYTES", 2 * size):
            both = catalog({"a": asset, "b": asset})
            self.assertGreater(both.source_bytes, 2 * size)
            self.refused(413, {"a": asset, "b": asset, "c": asset})

    def test_model_and_cache_salt_count_as_text_without_referencing_images(self):
        assets = catalog({"@": inline(self.png)})
        with self.assertRaisesRegex(APIError, "unreferenced"):
            assets.validate_references({}, {}, model="@", cache_salt="@")
        state = {"frame": "@"}
        size = len(images.decode_data_url(urls(assets.parts(state))[0]))
        shell = {"state": {"frame": ""}, "questions": {}, "model": "m"}
        budget = size + len(json.dumps(shell).encode())
        with mock.patch.object(systemone_images, "MAX_REQUEST_BYTES", budget):
            assets.validate_references(state, {}, model="m")
            with self.assertRaises(APIError) as caught:
                assets.validate_references(state, {}, model="m", cache_salt="session")
            self.assertEqual(caught.exception.status, 413)

    def test_limits_on_nested_values_and_consecutive_media_parts(self):
        assets = catalog({"x": inline(self.png)})
        cycle = []
        cycle.append(cycle)
        for invalid in (cycle, float("nan"), {1: "x"}):
            with self.assertRaises(APIError) as caught:
                assets.validate_references(invalid, {})
            self.assertEqual(caught.exception.status, 400)
        with self.assertRaises(ImageCountError):
            assets.parts("x" * (MAX_IMAGE_SPANS + 1))

    def test_callbacks_can_abort_and_are_not_retained_by_the_urls(self):
        class Request:
            checks_left = 100

            def checkpoint(self):
                self.checks_left -= 1
                if not self.checks_left:
                    raise ConnectionResetError

            def reserve(self, size):
                if not self.checks_left:
                    raise APIError(503, "request budget exhausted")

        request = Request()
        ref = weakref.ref(request)
        source = {"a": inline(self.png)}
        assets = catalog(source, checkpoint=request.checkpoint, reserve=request.reserve)
        parts = assets.parts("a")
        request.checks_left = 2
        with self.assertRaises(ConnectionResetError):
            assets.validate_references("z" * 65536, {})
        with self.assertRaises(APIError) as caught:
            catalog(source, reserve=request.reserve)
        self.assertEqual(caught.exception.status, 503)
        del request, assets
        self.assertIsNone(ref())
        self.assertTrue(urls(parts)[0].startswith("data:image/png;base64,"))
