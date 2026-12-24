"""Muse Glimmer's videos (server/videos.py) against its reference processor,
its video processor's arithmetic (video_processing_muse_glimmer.py with the
1.5 release's frame cells of 56 pixels): the frames it samples, the size it
resizes them to and the groups and times it makes of them; through the
server, a video part's placeholder widened as its processor widens it, the
spans and pixels the engine asks for, and the parts and videos refused; and
the engine binary's sandboxed decoder (server/video_worker.py) on clips that
dev/tools/write_test_clip.mm wrote (dev/tests/fixtures/videos)."""

import base64
import gc
import hashlib
import http.client
import io
import itertools
import json
import os
import random
import struct
import subprocess
import tempfile
import types
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

from dev.tests import server_fixtures as fixtures
from dev.tests.server.test_chat_formats import muse_format, muse_ready, muse_tokenizer
from dev.tests.server.test_muse_glimmer_images import reference_smart_resize
from dev.tests.server.test_video_worker import NO_SPACE, FillingDisk, no_space
from server import constraints, document_worker, images, video_worker, videos
from server.chat_format import MUSE_GLIMMER, QWEN
from server.connections import HttpAdmission
from server.errors import APIError
from server.protocol import MAX_IMAGE_SPANS

ROOT = Path(__file__).resolve().parents[3]
ENGINE = ROOT / "build" / "splash"
CLIPS = ROOT / "dev/tests/fixtures/videos"
# A frame's cells: 14-pixel patches merged 2 x 2 and pooled 2 x 2, at most
# 256 of them (max_video_frame_tokens of the release's processor_config.json).
CELL = 56
FRAME_TOKENS = 256


# Videos (frames, fps) and the indices the reference samples of them, as
# the 1.5 release's sample_frames returned them: in full, or as their count,
# the indices at a few positions and their sum. Where an index is a whole
# number that float64 lands just under, the reference truncates it:
# (2486, 10.0)'s 99th is 496, where 99 x 2485 / 495 is 497.
SAMPLES = (
    ((1, 30.0), [0, 0]),
    ((2, 30.0), [0, 1]),
    ((3, 30.0), [0, 2]),
    ((7, 2.0), [0, 1, 2, 3, 4, 6]),
    ((30, 10.0), [0, 5, 11, 17, 23, 29]),
    ((13, 1.0), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12]),
    (
        (301, 30000 / 1001),
        [0, 15, 31, 47, 63, 78, 94, 110, 126, 142]
        + [157, 173, 189, 205, 221, 236, 252, 268, 284, 300],
    ),
    ((1201, 24.0), (100, {1: 12, 2: 24, 97: 1175, 98: 1187, 99: 1200}, None)),
    ((2486, 10.0), (496, {99: 496, 198: 993, 495: 2485}, 616033)),
    ((2031, 25.0), (162, {69: 869}, 164352)),
    ((2476, 24.0), (206, {41: 494, 82: 989}, 254823)),
    (
        (100000, 30.0),
        (600, {1: 166, 2: 333, 299: 49916, 300: 50082, 599: 99999}, None),
    ),
)

# Video sizes (height, width) and what the reference resizes their frames
# to, as its smart_resize returned them (transformers 5.15.1).
SIZES = (
    ((1, 1), (56, 56)),
    ((120, 160), (112, 168)),
    ((240, 320), (224, 280)),
    ((160, 96), (168, 112)),
    ((360, 640), (336, 616)),
    ((720, 1280), (672, 1176)),
    ((1080, 1920), (672, 1176)),
    ((1920, 1080), (1176, 672)),
    ((2160, 3840), (672, 1176)),
    ((1080, 1080), (896, 896)),
    ((480, 854), (504, 896)),
)


class SamplingTest(unittest.TestCase):
    def test_the_frames_sampled_are_the_reference_s(self):
        for (total, fps), expected in SAMPLES:
            with self.subTest(total=total, fps=fps):
                indices = videos.sample_indices(total, fps, videos.MUSE_VIDEO)
                if isinstance(expected, list):
                    self.assertEqual(indices, expected)
                    continue
                count, at, total_sum = expected
                self.assertEqual(len(indices), count)
                self.assertEqual({index: indices[index] for index in at}, at)
                if total_sum is not None:
                    self.assertEqual(sum(indices), total_sum)

    def test_a_video_s_samples_are_whole_groups_from_its_first_frame_to_its_last(self):
        generator = random.Random(52262)
        for _ in range(3000):
            total = round(10 ** generator.uniform(0, 5.5))
            fps = generator.choice((1.0, 2.0, 10.0, 24.0, 25.0, 30000 / 1001, 60.0))
            indices = videos.sample_indices(total, fps, videos.MUSE_VIDEO)
            self.assertEqual(len(indices) % 2, 0)
            self.assertLessEqual(len(indices), min(600, max(total, 2)))
            self.assertEqual((indices[0], indices[-1]), (0, total - 1))
            self.assertEqual(indices, sorted(indices))
        # Two frames a second of the video, at most 600 of them.
        self.assertEqual(len(videos.sample_indices(300, 30.0, videos.MUSE_VIDEO)), 20)
        self.assertEqual(len(videos.sample_indices(301, 30.0, videos.MUSE_VIDEO)), 20)
        self.assertEqual(
            len(videos.sample_indices(10**6, 30.0, videos.MUSE_VIDEO)), 600
        )


class FrameSizeTest(unittest.TestCase):
    def test_the_size_is_the_reference_s_on_many_sizes(self):
        reference = reference_smart_resize("video_processing_muse_glimmer.py")
        if reference is None:
            self.skipTest("the installed transformers has no Muse Glimmer processor")
        generator = random.Random(56)
        sides = (1, 55, 56, 57, 100, 112, 360, 480, 720, 1080, 1920, 3840, 7680)
        sizes = [
            *itertools.product(sides, repeat=2),
            *itertools.product(range(1, 200, 7), repeat=2),
            *(
                tuple(round(10 ** generator.uniform(0, 4.2)) for _ in range(2))
                for _ in range(5000)
            ),
        ]
        for height, width in sizes:
            expected = reference(height, width, CELL, FRAME_TOKENS)
            over = expected[0] * expected[1] > FRAME_TOKENS * CELL * CELL
            try:
                size = videos.frame_size(height, width, videos.MUSE_VIDEO)
            except videos.VideoError:
                size = None
            # The reference sizes a strip of one row of cells longer than its
            # cap past the cap, which Splash refuses, and nothing else.
            if size != (None if over else expected):
                self.fail(f"{height} x {width}: {size}, the reference {expected}")

    def test_sizes_the_reference_gives(self):
        for size, expected in SIZES:
            with self.subTest(size=size):
                self.assertEqual(videos.frame_size(*size, videos.MUSE_VIDEO), expected)

    def test_a_frame_holds_whole_cells_within_its_cap(self):
        generator = random.Random(4)
        for _ in range(2000):
            height, width = (round(10 ** generator.uniform(0, 4)) for _ in range(2))
            try:
                rows, columns = videos.frame_size(height, width, videos.MUSE_VIDEO)
            except videos.VideoError:
                continue
            self.assertEqual((rows % CELL, columns % CELL), (0, 0))
            self.assertLessEqual((rows // CELL) * (columns // CELL), FRAME_TOKENS)
        self.assertEqual(videos.MUSE_VIDEO.cell, CELL)

    def test_a_frame_takes_no_more_patches_than_the_pixel_cap_allows(self):
        # The engine refuses a group of more patches than --max-image-patches,
        # which the server derives from the pixel cap (images.max_patches): a
        # frame of 256 cells takes 4,096 patches, all that 1,048,576 pixels
        # allow, and the format served under a lower cap takes fewer.
        self.assertEqual(videos.MUSE_VIDEO.within(images.MAX_PIXELS), videos.MUSE_VIDEO)
        generator = random.Random(4096)
        for max_pixels, tokens in (
            (images.MAX_PIXELS, 256),
            (1_048_576, 256),
            (1_048_575, 255),
            (1_000_000, 244),
            (images.MIN_PIXELS, 16),
        ):
            served = videos.MUSE_VIDEO.within(max_pixels)
            self.assertEqual(served.frame_tokens, tokens)
            for _ in range(500):
                height, width = (round(10 ** generator.uniform(0, 4)) for _ in range(2))
                try:
                    rows, columns = videos.frame_size(height, width, served)
                except videos.VideoError:
                    continue
                self.assertLessEqual(
                    (rows // served.patch) * (columns // served.patch),
                    images.max_patches(max_pixels),
                    f"{height} x {width} under {max_pixels} pixels",
                )

    def test_a_strip_longer_than_the_cap_is_refused(self):
        for height, width in ((56, 15000), (10, 20000), (20000, 10)):
            with self.subTest(size=(height, width)):
                with self.assertRaisesRegex(videos.VideoError, "too narrow"):
                    videos.frame_size(height, width, videos.MUSE_VIDEO)
        self.assertEqual(
            videos.frame_size(56, 56 * 256, videos.MUSE_VIDEO), (56, 56 * 256)
        )


class FakeVideo:
    """A video the fake worker decodes in place of the engine binary's: its
    frames, each its index's random values, at `fps`."""

    def __init__(self, frames=4, fps=2.0, height=224, width=224, sizes=None):
        self.frames, self.fps = frames, fps
        self.height, self.width = height, width
        # The size of each frame by its index, where they differ.
        self.sizes = sizes or {}
        self.calls = 0

    def frame(self, index):
        height, width = self.sizes.get(index, (self.height, self.width))
        generator = np.random.default_rng(index)
        return height, width, generator.integers(0, 256, (height, width, 3), np.uint8)

    def video_frames(self, binary, payload, suffix, choose, take, remaining):
        self.calls += 1
        indices = choose(self.frames, self.fps)
        for position, index in enumerate(indices):
            height, width, pixels = self.frame(index)
            take(position, height, width, bytearray(pixels.tobytes()))
        return indices

    def decoding(self):
        return mock.patch.object(video_worker, "video_frames", self.video_frames)

    def resized(self, index):
        """A frame as the reference resizes it, in Pillow."""
        from PIL import Image

        height, width, pixels = self.frame(index)
        size = videos.frame_size(height, width, videos.MUSE_VIDEO)
        image = Image.fromarray(pixels, "RGB")
        if (height, width) != size:
            image = image.resize(size[::-1], Image.Resampling.LANCZOS)
        return image.tobytes()

    def group_pixels(self, indices, group):
        return self.resized(indices[2 * group]) + self.resized(indices[2 * group + 1])


def data_url(payload=b"\0\0\0\x18ftypmp42", media_type="video/mp4"):
    return f"data:{media_type};base64," + base64.b64encode(payload).decode()


class PreparationTest(unittest.TestCase):
    def setUp(self):
        self.frame_bytes = HttpAdmission(videos.MAX_VIDEO_FRAME_BYTES)

    def prepare(self, video):
        with video.decoding():
            return videos.prepare(
                ENGINE, b"video", ".mp4", videos.MUSE_VIDEO, 60.0, self.frame_bytes
            )

    def test_frames_pair_into_groups_of_their_grid_pixels_digest_and_time(self):
        video = FakeVideo(frames=7, fps=2.0, height=200, width=300)
        prepared = self.prepare(video)
        indices = [0, 1, 2, 3, 4, 6]
        self.assertEqual(videos.frame_size(200, 300, videos.MUSE_VIDEO), (224, 336))
        self.assertEqual(len(prepared.groups), 3)
        self.assertEqual(prepared.timestamps, (0.0, 1.0, 2.0))
        for index, group in enumerate(prepared.groups):
            pixels = video.group_pixels(indices, index)
            self.assertEqual(
                (group.grid_height, group.grid_width, group.patch, group.pixels),
                (16, 24, 14, b""),
            )
            # The tower pools each frame's merged cells 2 x 2: a quarter of
            # an image's tokens of the grid.
            self.assertEqual((group.frames, group.pool, group.tokens), (2, 2, 24))
            self.assertEqual(prepared.pixels.read(index), pixels)
            digest = hashlib.sha256(struct.pack("<II", 16, 24) + pixels).digest()
            self.assertEqual(
                (group.digest_lo, group.digest_hi), struct.unpack_from("<QQ", digest)
            )
        self.assertEqual(prepared.tokens, 72)
        self.assertIsNone(prepared.described().pixels)

    def test_a_frame_of_its_grid_s_size_is_not_resampled(self):
        video = FakeVideo(frames=2, height=112, width=168)
        prepared = self.prepare(video)
        self.assertEqual(
            prepared.pixels.read(0),
            video.frame(0)[2].tobytes() + video.frame(1)[2].tobytes(),
        )

    def test_a_video_of_one_frame_takes_it_twice(self):
        video = FakeVideo(frames=1, fps=30.0)
        prepared = self.prepare(video)
        self.assertEqual(len(prepared.groups), 1)
        self.assertEqual(prepared.pixels.read(0), video.resized(0) * 2)

    def test_frames_that_change_size_and_a_strip_are_refused(self):
        with self.assertRaisesRegex(videos.VideoError, "change size"):
            self.prepare(FakeVideo(frames=4, sizes={2: (100, 100)}))
        with self.assertRaisesRegex(videos.VideoError, "too narrow"):
            self.prepare(FakeVideo(frames=2, height=10, width=20000))

    def test_a_video_s_frames_are_charged_whole_until_their_file_goes(self):
        # Three groups of two 224 x 336 frames, charged as the first frame
        # fixes their size, and given back as their file closes: by close,
        # once, or once nothing holds them.
        group = 2 * 224 * 336 * 3
        video = FakeVideo(frames=7, fps=2.0, height=200, width=300)
        prepared = self.prepare(video)
        self.assertEqual(
            self.frame_bytes.stats(),
            {"active": 3 * group, "capacity": videos.MAX_VIDEO_FRAME_BYTES},
        )
        prepared.pixels.close()
        prepared.pixels.close()
        self.assertEqual(self.frame_bytes.active, 0)
        prepared = self.prepare(video)
        self.assertEqual(self.frame_bytes.active, 3 * group)
        del prepared
        gc.collect()
        self.assertEqual(self.frame_bytes.active, 0)
        # A video refused as it decodes, or whose file a full disk cannot
        # make, gives back what it took.
        with self.assertRaisesRegex(videos.VideoError, "change size"):
            self.prepare(FakeVideo(frames=4, sizes={2: (100, 100)}))
        self.assertEqual(self.frame_bytes.active, 0)
        with (
            mock.patch.object(
                videos, "tempfile", types.SimpleNamespace(TemporaryFile=no_space)
            ),
            self.assertRaises(APIError) as caught,
        ):
            self.prepare(video)
        self.assertEqual(
            (caught.exception.status, caught.exception.code),
            (503, "video_unavailable"),
        )
        self.assertEqual(self.frame_bytes.active, 0)

    def test_the_frames_files_hold_a_request_at_its_most(self):
        # A request's most: the protocol's 1,024 spans, each a group of two
        # frames of 256 cells, 4,816,896 bytes, 4.59 GiB in all, which a
        # server holding no other request's frames always takes.
        largest = videos.MUSE_VIDEO.temporal * FRAME_TOKENS * CELL * CELL * 3
        self.assertEqual(largest, 4_816_896)
        self.assertGreaterEqual(videos.MAX_VIDEO_FRAME_BYTES, MAX_IMAGE_SPANS * largest)

    def test_data_urls_name_their_container(self):
        self.assertEqual(videos.decode_data_url(data_url(b"abc")), (b"abc", ".mp4"))
        self.assertEqual(
            videos.decode_data_url(data_url(b"abc", "video/quicktime")),
            (b"abc", ".mov"),
        )
        for url, refusal in (
            ("https://example.com/a.mp4", "only data: video URLs"),
            ("data:video/mp4,abc", "base64-encoded"),
            (data_url(b"abc", "video/webm"), "video/mp4, video/quicktime"),
            ("data:video/mp4;base64,a$b", "not valid base64"),
        ):
            with (
                self.subTest(url=url),
                self.assertRaisesRegex(videos.VideoError, refusal),
            ):
                videos.decode_data_url(url)
        with mock.patch.object(videos, "MAX_VIDEO_BYTES", 2):
            with self.assertRaisesRegex(videos.VideoError, "size limit"):
                videos.decode_data_url(data_url(b"abc"))


class MuseVideoFormatTest(unittest.TestCase):
    def test_its_format_widens_a_video_as_its_processor_does(self):
        self.assertEqual(
            (
                MUSE_GLIMMER.video_pad,
                MUSE_GLIMMER.video_open,
                MUSE_GLIMMER.video_separator,
                MUSE_GLIMMER.video_close,
                MUSE_GLIMMER.video_timestamp.format(timestamp=12.25),
            ),
            (
                "<|video|>",
                "<|vid_start|>",
                "<|vid_frame_separator|>",
                "<|vid_end|>",
                "Time: 12.2s",
            ),
        )
        self.assertIsNone(QWEN.video_pad)
        # A video's placeholder stands with all its parts, in a format that
        # takes images, or none of them do.
        for changes in (
            {"video_pad": None},
            {"video_close": ""},
            {"video_timestamp": ""},
            {"image_pad": None, "image_open": "", "image_close": ""},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(MUSE_GLIMMER, **changes)
        with self.assertRaises(ValueError):
            replace(QWEN, video_open="<|vid_start|>")

    def test_an_engine_that_serves_images_needs_its_video_tokens(self):
        tokenizer = muse_tokenizer()
        chat_format = muse_format(tokenizer)
        vision = replace(muse_ready(tokenizer), vision=True)
        constraints.check_capabilities(tokenizer, chat_format, vision)
        with self.assertRaisesRegex(
            constraints.TokenizerContractError, "video's tag '<\\|vid_end\\|>x'"
        ):
            constraints.check_capabilities(
                tokenizer, replace(chat_format, video_close="<|vid_end|>x"), vision
            )


def video_message(*parts):
    return {"role": "user", "content": list(parts)}


def video_part(url, kind="video_url"):
    return {"type": kind, kind: {"url": url}}


class MuseVideoRequestTest(fixtures.HarnessTestCase):
    """Videos through the server with Muse Glimmer's format, template and
    tokenizer, the engine binary's decoder replaced by a fake one: the
    template writes one <|video|> for a video part, which the frontend
    widens as the reference processor does."""

    @classmethod
    def setUpClass(cls):
        cls.tokenizer = muse_tokenizer()
        ids = cls.tokenizer.convert_tokens_to_ids
        cls.video, cls.open, cls.separator, cls.close = map(
            ids,
            ("<|video|>", "<|vid_start|>", "<|vid_frame_separator|>", "<|vid_end|>"),
        )
        cls.patch = ids("<|patch|>")
        cls.stop = ids("<|eot|>")

    def harness(self, *plans, **options):
        options.setdefault("video_format", videos.MUSE_VIDEO)
        options.setdefault("max_context", 16384)
        return super().harness(
            fixtures.FakeRuntime(*plans),
            tokenizer=self.tokenizer,
            chat_format=muse_format(self.tokenizer),
            image_format=images.MUSE_IMAGES,
            engine_binary=ENGINE,
            **options,
        )

    def text(self, text):
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def chat(self, harness, *parts):
        body = fixtures.chat_body(messages=[video_message(*parts)])
        status, _, payload = harness.request("POST", "/v1/chat/completions", body)
        return status, json.loads(payload)

    def test_a_video_widens_to_its_groups_each_after_its_time(self):
        video = FakeVideo(frames=4, fps=2.0)
        harness = self.harness(fixtures.Plan([[self.stop]]))
        with (
            video.decoding(),
            mock.patch.object(
                harness.app, "_tokenize", wraps=harness.app._tokenize
            ) as tokenize,
        ):
            status, payload = self.chat(
                harness, {"type": "text", "text": "the"}, video_part(data_url())
            )
        self.assertEqual(status, 200, payload)
        # Each group's time is tokenized once.
        times = [call.args[0] for call in tokenize.call_args_list]
        self.assertEqual(
            [text for text in times if text.startswith("Time:")],
            ["Time: 0.0s", "Time: 1.0s"],
        )
        request = harness.backend.runtime.requests[0]
        prompt = list(request.frame.prompt_tokens)
        start = prompt.index(self.open)
        # Frames 0 and 1 from 0.0 s, 2 and 3 from 1.0 s, each 224 x 224:
        # 4 x 4 cells of 56 pixels.
        widened = (
            [self.open]
            + self.text("Time: 0.0s")
            + [self.video] * 16
            + [self.separator]
            + self.text("Time: 1.0s")
            + [self.video] * 16
            + [self.close]
        )
        self.assertEqual(prompt[start : start + len(widened)], widened)
        self.assertEqual(prompt.count(self.video), 32)
        spans = request.frame.image_spans
        self.assertEqual(
            [span.offset for span in spans],
            [start + 1 + len(self.text("Time: 0.0s")), start + len(widened) - 17],
        )
        for index, span in enumerate(spans):
            self.assertEqual(
                (span.tokens, span.grid_height, span.grid_width, span.patch),
                (16, 16, 16, 14),
            )
            self.assertEqual((span.frames, span.pool), (2, 2))
            self.assertEqual(span.pixel_bytes, 2 * 224 * 224 * 3)
            pixels = request.pixel_provider(index)
            self.assertEqual(pixels, video.group_pixels([0, 1, 2, 3], index))
            digest = hashlib.sha256(struct.pack("<II", 16, 16) + pixels).digest()
            self.assertEqual(
                (span.digest_lo, span.digest_hi), struct.unpack_from("<QQ", digest)
            )
        self.assertEqual(payload["usage"]["prompt_tokens"], len(prompt))
        # A count is the widened prompt's.
        body = fixtures.chat_body(
            messages=[
                video_message({"type": "text", "text": "the"}, video_part(data_url()))
            ]
        )
        with video.decoding():
            counted = harness.app.count_tokens(body, deadline=fixtures.FOREVER)
        self.assertEqual(counted, len(prompt))

    def test_images_and_videos_take_spans_in_prompt_order(self):
        from PIL import Image

        video = FakeVideo(frames=4, fps=2.0, height=112, width=112)
        first = Image.new("RGB", (56, 56), (200, 10, 10))
        second = Image.new("RGB", (84, 56), (10, 200, 10))

        def image_url(image):
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            return (
                "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
            )

        harness = self.harness(fixtures.Plan([[self.stop]]))
        with video.decoding():
            status, payload = self.chat(
                harness,
                {"type": "image_url", "image_url": {"url": image_url(first)}},
                video_part(data_url()),
                {"type": "text", "text": "the"},
                {"type": "image_url", "image_url": {"url": image_url(second)}},
            )
        self.assertEqual(status, 200, payload)
        request = harness.backend.runtime.requests[0]
        prompt = list(request.frame.prompt_tokens)
        spans = request.frame.image_spans
        self.assertEqual(
            [prompt[span.offset] for span in spans],
            [self.patch, self.video, self.video, self.patch],
        )
        self.assertEqual([span.frames for span in spans], [1, 2, 2, 1])
        self.assertEqual(
            [span.offset for span in spans], sorted(span.offset for span in spans)
        )
        for index, image in ((0, first), (3, second)):
            prepared = images.prepare_muse(
                base64.b64decode(image_url(image).partition(",")[2]), images.MAX_PIXELS
            )
            self.assertEqual(request.pixel_provider(index), prepared.pixels)
        for index in (1, 2):
            self.assertEqual(
                request.pixel_provider(index),
                video.group_pixels([0, 1, 2, 3], index - 1),
            )

    def test_a_rendered_template_decodes_no_video(self):
        # /apply-template returns the prompt's text, which holds a video's
        # placeholder alone: its URL is checked, its frames not decoded.
        video = FakeVideo()
        harness = self.harness()
        body = fixtures.chat_body(messages=[video_message(video_part(data_url()))])
        with video.decoding():
            text = harness.app.apply_template(body, deadline=fixtures.FOREVER)
        self.assertEqual(text.count("<|video|>"), 1)
        self.assertEqual(video.calls, 0)
        bad = fixtures.chat_body(
            messages=[video_message(video_part(data_url(media_type="video/webm")))]
        )
        with self.assertRaisesRegex(APIError, "video data URLs must be one of"):
            harness.app.apply_template(bad, deadline=fixtures.FOREVER)

    def test_the_template_s_other_names_for_a_video_part_are_chat_s(self):
        video = FakeVideo()
        prompts = []
        for part in (
            video_part(data_url()),
            {"type": "video_url", "video_url": data_url()},
            video_part(data_url(), "video"),
            {"type": "video", "video": data_url()},
            {"type": "input_video", "video_url": data_url()},
        ):
            harness = self.harness(fixtures.Plan([[self.stop]]))
            with self.subTest(part=part["type"]), video.decoding():
                status, payload = self.chat(harness, part)
                self.assertEqual(status, 200, payload)
                prompts.append(
                    list(harness.backend.runtime.requests[0].frame.prompt_tokens)
                )
        self.assertEqual(len({tuple(prompt) for prompt in prompts}), 1)

    def test_video_is_refused_where_it_is_not_served(self):
        video = FakeVideo()
        for options, kind, refusal in (
            (
                {"vision": False},
                "video_url",
                "video input is not supported: this model is serving without vision",
            ),
            ({"video_format": None}, "video_url", "video_url content is not supported"),
            ({"video_format": None}, "video", "video content is not supported"),
            ({"video_format": None}, "input_video", "unsupported message content part"),
        ):
            harness = self.harness(**options)
            with self.subTest(options=options, kind=kind), video.decoding():
                status, payload = self.chat(harness, video_part(data_url(), kind))
                self.assertEqual(status, 400, payload)
                self.assertEqual(payload["error"]["message"], refusal)
                self.assertEqual(harness.backend.runtime.requests, [])
        self.assertEqual(video.calls, 0)
        self.assertEqual(
            self.harness().app.input_modalities, ["text", "image", "pdf", "video"]
        )
        self.assertEqual(
            self.harness(video_format=None).app.input_modalities,
            ["text", "image", "pdf"],
        )
        self.assertEqual(self.harness(vision=False).app.input_modalities, ["text"])

    def test_other_families_and_apis_refuse_video_as_before(self):
        # Qwen's format has no video placeholder: its frontend takes none.
        harness = super().harness(fixtures.FakeRuntime())
        status, _, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            fixtures.chat_body(messages=[video_message(video_part(data_url()))]),
        )
        self.assertEqual(status, 400, payload)
        self.assertEqual(
            json.loads(payload)["error"]["message"],
            "video_url content is not supported",
        )
        with self.assertRaisesRegex(ValueError, "video placeholder"):
            fixtures.make_frontend(
                fixtures.FakeTokenizer(),
                None,
                "test-model",
                128,
                2,
                2,
                vision=True,
                video_format=videos.MUSE_VIDEO,
            )
        # Responses has no video part.
        harness = self.harness()
        status, _, payload = harness.request(
            "POST",
            "/v1/responses",
            fixtures.responses_body(
                input=[
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_video", "video_url": data_url()}],
                    }
                ]
            ),
        )
        self.assertEqual(status, 400, payload)
        # A score request takes a prompt's images, not its videos.
        video = FakeVideo()
        with video.decoding():
            status, _, payload = harness.request(
                "POST",
                "/v1/score",
                {
                    "messages": [video_message(video_part(data_url()))],
                    "label_token_ids": [65, 66],
                    "reasoning_effort": "none",
                },
            )
        self.assertEqual(status, 400, payload)
        self.assertEqual(
            json.loads(payload)["error"]["message"],
            "video input is not supported in score requests",
        )
        self.assertEqual(video.calls, 0)
        self.assertEqual(harness.backend.runtime.requests, [])

    def test_bad_video_urls_are_refused_before_decoding(self):
        video = FakeVideo()
        harness = self.harness()
        for url, refusal in (
            ("https://example.com/a.mp4", "only data: video URLs are supported"),
            (
                data_url(media_type="video/webm"),
                "video data URLs must be one of video/mp4, video/quicktime",
            ),
        ):
            with self.subTest(url=url), video.decoding():
                status, payload = self.chat(harness, video_part(url))
                self.assertEqual((status, payload["error"]["message"]), (400, refusal))
        self.assertEqual(video.calls, 0)

    def test_spans_past_the_protocol_s_and_a_prompt_past_the_context_are_refused(self):
        # 300 groups a video at most: four of them hold 1,200.
        video = FakeVideo(frames=1200, fps=4.0, height=56, width=56)
        harness = self.harness()
        with video.decoding():
            status, payload = self.chat(harness, *[video_part(data_url())] * 4)
        self.assertEqual(status, 400, payload)
        self.assertEqual(
            payload["error"]["message"],
            "requests support at most 1024 images and pairs of video frames",
        )
        # Decoded once: the same video is described from the cache.
        self.assertEqual(video.calls, 1)
        # Its 300 tokens fill a context of 300.
        harness = self.harness(max_context=300)
        with video.decoding():
            status, payload = self.chat(harness, video_part(data_url()))
        self.assertEqual(status, 400, payload)
        self.assertEqual(payload["error"]["code"], "context_length_exceeded")

    def test_a_resent_video_is_decoded_again_only_for_its_pixels(self):
        video = FakeVideo()
        harness = self.harness(
            fixtures.Plan([[self.stop]]), fixtures.Plan([[self.stop]])
        )
        with video.decoding():
            for _ in range(2):
                status, payload = self.chat(harness, video_part(data_url()))
                self.assertEqual(status, 200, payload)
            self.assertEqual(video.calls, 1)
            first, second = harness.backend.runtime.requests
            self.assertEqual(first.frame.image_spans, second.frame.image_spans)
            self.assertEqual(second.pixel_provider(1), first.pixel_provider(1))
            self.assertEqual(video.calls, 2)
            self.assertEqual(second.pixel_provider(0), first.pixel_provider(0))
            self.assertEqual(video.calls, 2)
        # A video that decodes otherwise the second time fails the request.
        harness = self.harness(
            fixtures.Plan([[self.stop]]), fixtures.Plan([[self.stop]])
        )
        with video.decoding():
            self.chat(harness, video_part(data_url(b"other")))
            self.chat(harness, video_part(data_url(b"other")))
        provider = harness.backend.runtime.requests[1].pixel_provider
        with FakeVideo(height=112, width=112).decoding():
            with self.assertRaisesRegex(Exception, "decodes differently"):
                provider(0)

    def test_frames_a_full_disk_cannot_hold_refuse_the_request_for_now(self):
        # A video's frames go to a temporary file as they are decoded
        # (GroupPixels). A disk that cannot hold them refuses the request
        # with the 503 of a video the server cannot take now, as a decoder
        # that cannot start does, and the file is closed at once: as the
        # request is prepared, and where a resent video is decoded again for
        # the pixels the engine asks for. The disk fills as the video's one
        # group is written (FillingDisk): the rest of it is written again,
        # where the disk says why it takes no more; a buffered file, or a
        # write that left the rest unwritten, would let the request go on
        # with a group the file does not hold.
        files = []

        def temporary_file(**options):
            return FillingDisk.opened(files, **options)

        def full_disk():
            return mock.patch.object(
                videos, "tempfile", types.SimpleNamespace(TemporaryFile=temporary_file)
            )

        message = f"video frames could not be held on disk: {NO_SPACE}"
        video = FakeVideo(frames=2)
        pixels = video.group_pixels([0, 1], 0)
        harness = self.harness(
            fixtures.Plan([[self.stop]]), fixtures.Plan([[self.stop]])
        )
        with video.decoding():
            with full_disk():
                status, payload = self.chat(harness, video_part(data_url()))
            self.assertEqual(
                (status, payload["error"]["code"], payload["error"]["message"]),
                (503, "video_unavailable", message),
            )
            self.assertEqual(harness.backend.runtime.requests, [])
            self.assertEqual(len(files), 1)
            # Prepared for its first request, described for its second.
            for _ in range(2):
                status, payload = self.chat(harness, video_part(data_url()))
                self.assertEqual(status, 200, payload)
            provider = harness.backend.runtime.requests[1].pixel_provider
            with full_disk(), self.assertRaises(APIError) as caught:
                provider(0)
        self.assertEqual(
            (caught.exception.status, caught.exception.code, caught.exception.message),
            (503, "video_unavailable", message),
        )
        self.assertEqual(len(files), 2)
        for file in files:
            self.assertEqual(file.offered, [pixels, pixels[-1:]])
            self.assertTrue(file.closed)

    def test_a_video_past_the_frame_capacity_left_is_refused_for_now(self):
        # Room for three groups of two 224 x 224 frames across the server's
        # requests. A video's are charged whole as it is prepared and held
        # while its request is, here as long as the fake engine keeps it.
        group = 2 * 224 * 224 * 3
        harness = self.harness(
            fixtures.Plan([[self.stop]]), fixtures.Plan([[self.stop]])
        )
        frame_bytes = harness.app.videos.frame_bytes = HttpAdmission(3 * group)
        with FakeVideo(frames=4).decoding():
            status, payload = self.chat(harness, video_part(data_url(b"first")))
            self.assertEqual(status, 200, payload)
            self.assertEqual(frame_bytes.active, 2 * group)
            # Two more groups do not fit: refused before the engine sees the
            # request, as a body over the request body budget is.
            connection = http.client.HTTPConnection(
                *harness.server.server_address, timeout=3
            )
            self.addCleanup(connection.close)
            connection.request(
                "POST",
                "/v1/chat/completions",
                json.dumps(
                    fixtures.chat_body(
                        messages=[video_message(video_part(data_url(b"second")))]
                    )
                ),
                {"Content-Type": "application/json"},
            )
            response = connection.getresponse()
            error = json.loads(response.read())["error"]
        self.assertEqual(
            (response.status, response.getheader("Retry-After")), (503, "1")
        )
        self.assertEqual(
            (error["code"], error["message"]),
            ("frontend_overloaded", "video frame capacity is exhausted; retry shortly"),
        )
        self.assertEqual(len(harness.backend.runtime.requests), 1)
        self.assertEqual(frame_bytes.active, 2 * group)
        # One group fits in what is left.
        with FakeVideo(frames=2).decoding():
            status, payload = self.chat(harness, video_part(data_url(b"third")))
        self.assertEqual(status, 200, payload)
        self.assertEqual(len(harness.backend.runtime.requests), 2)
        self.assertEqual(
            harness.server.status()["http"]["video_frame_bytes"],
            {"active": 3 * group, "capacity": 3 * group},
        )
        self.assertIsNone(
            self.harness(video_format=None).server.status()["http"]["video_frame_bytes"]
        )


def clip_index(rgb, height, width, turned=False):
    """The index a frame of a clip of write_test_clip.mm holds in its blocks:
    along its top edge, or, turned a quarter clockwise, its right edge."""
    pixels = np.frombuffer(rgb, np.uint8).reshape(height, width, 3).astype(int)
    index = 0
    for bit in range(8):
        if turned:
            pixel = pixels[(2 * bit + 1) * height // 16, width - 1 - width // 20]
        else:
            pixel = pixels[height // 20, (2 * bit + 1) * width // 16]
        index = index << 1 | int(pixel.sum() > 3 * 128)
    return index


@unittest.skipUnless(ENGINE.exists(), "the engine binary is not built")
class VideoDecoderTest(fixtures.HarnessTestCase):
    """The engine binary's decoder in its sandbox, on clips of 30 frames of
    160 x 120 in H.264 and of 20 frames of 160 x 96 in HEVC shown turned a
    quarter, each at 10 frames a second."""

    def prepare(self, name, remaining=60.0):
        clip = (CLIPS / name).read_bytes()
        return videos.prepare(
            ENGINE,
            clip,
            Path(name).suffix,
            videos.MUSE_VIDEO,
            remaining,
            HttpAdmission(videos.MAX_VIDEO_FRAME_BYTES),
        )

    def check(self, prepared, indices, height, width, turned=False):
        frame = height * width * 3
        self.assertEqual(len(prepared.groups), len(indices) // 2)
        for group, image in enumerate(prepared.groups):
            self.assertEqual(
                (image.grid_height, image.grid_width), (height // 14, width // 14)
            )
            pixels = prepared.pixels.read(group)
            self.assertEqual(len(pixels), 2 * frame)
            found = [
                clip_index(pixels[at : at + frame], height, width, turned)
                for at in (0, frame)
            ]
            self.assertEqual(found, indices[2 * group : 2 * group + 2])

    def test_a_clip_decodes_in_its_sandbox_to_the_frames_sampled(self):
        prepared = self.prepare("circle.mp4")
        self.check(prepared, [0, 5, 11, 17, 23, 29], 112, 168)
        self.assertEqual(prepared.timestamps, (0.0, 1.1, 2.3))
        self.assertEqual([group.tokens for group in prepared.groups], [6, 6, 6])

    def test_a_turned_clip_decodes_upright(self):
        prepared = self.prepare("turned.mov")
        self.check(prepared, [0, 6, 12, 19], 168, 112, turned=True)
        self.assertEqual(prepared.timestamps, (0.0, 1.2))

    def test_the_decoder_starts_through_a_linked_folder(self):
        # As a packaged app's or a checkout's engine may be reached; the
        # kernel checks the binary by its real path.
        with tempfile.TemporaryDirectory() as folder:
            link = Path(folder, "engine")
            link.symlink_to(ENGINE.parent)
            prepared = videos.prepare(
                link / ENGINE.name,
                (CLIPS / "circle.mp4").read_bytes(),
                ".mp4",
                videos.MUSE_VIDEO,
                60.0,
                HttpAdmission(videos.MAX_VIDEO_FRAME_BYTES),
            )
        self.check(prepared, [0, 5, 11, 17, 23, 29], 112, 168)

    def test_the_sandbox_reads_no_other_file(self):
        clip = os.path.realpath(CLIPS / "circle.mp4")
        engine = os.path.realpath(ENGINE)
        with tempfile.NamedTemporaryFile(suffix=".mp4") as other:
            command = video_worker._sandbox(engine, os.path.realpath(other.name))
            refused = subprocess.run(
                [*command, engine, "video-frames", clip],
                input=b"0\n",
                capture_output=True,
                env={},
            )
        allowed = subprocess.run(
            [*video_worker._sandbox(engine, clip), engine, "video-frames", clip],
            input=b"0\n",
            capture_output=True,
            env={},
        )
        self.assertEqual(refused.returncode, video_worker.NOT_A_VIDEO, refused.stderr)
        self.assertIn(b"cannot be read", refused.stderr)
        self.assertEqual(allowed.returncode, 0, allowed.stderr)
        self.assertEqual(
            json.loads(allowed.stdout.split(b"\n")[0]), {"frames": 30, "fps": 10}
        )

    def test_what_is_not_a_video_is_refused_with_the_reason(self):
        with self.assertRaises(APIError) as caught:
            videos.prepare(
                ENGINE,
                b"not a video",
                ".mp4",
                videos.MUSE_VIDEO,
                60.0,
                HttpAdmission(videos.MAX_VIDEO_FRAME_BYTES),
            )
        self.assertEqual(caught.exception.status, 400)
        self.assertRegex(caught.exception.message, "^video could not be decoded: the ")
        self.assertFalse(document_worker._workers)

    def test_the_worker_s_limits(self):
        for patch, status, message in (
            (
                mock.patch.object(video_worker, "MAX_SECONDS", 0.0),
                400,
                "video processing exceeded the time limit",
            ),
            (
                mock.patch.object(
                    document_worker,
                    "_memory_bytes",
                    return_value=video_worker.MAX_MEMORY_BYTES + 1,
                ),
                400,
                "video processing exceeded the memory limit",
            ),
            (
                mock.patch.object(
                    video_worker,
                    "_sandbox",
                    return_value=[
                        document_worker.SANDBOX_EXEC,
                        "-p",
                        "(version 1)(deny default)",
                        "--",
                    ],
                ),
                503,
                "video decoder could not start",
            ),
        ):
            with self.subTest(message=message), patch:
                with self.assertRaises(APIError) as caught:
                    self.prepare("circle.mp4")
                self.assertEqual(
                    (caught.exception.status, caught.exception.message),
                    (status, message),
                )
        # A request with less time left than the worker's ends as timed out.
        with self.assertRaises(APIError) as caught:
            self.prepare("circle.mp4", remaining=0.0)
        self.assertEqual(caught.exception.status, 504)
        self.assertFalse(document_worker._workers)

    def test_a_clip_through_the_server(self):
        tokenizer = muse_tokenizer()
        stop = tokenizer.convert_tokens_to_ids("<|eot|>")
        harness = self.harness(
            fixtures.FakeRuntime(fixtures.Plan([[stop]])),
            tokenizer=tokenizer,
            chat_format=muse_format(tokenizer),
            image_format=images.MUSE_IMAGES,
            video_format=videos.MUSE_VIDEO,
            engine_binary=ENGINE,
            max_context=16384,
            timeout=60,
        )
        url = data_url((CLIPS / "turned.mov").read_bytes(), "video/quicktime")
        body = fixtures.chat_body(messages=[video_message(video_part(url))])
        status, _, payload = harness.request("POST", "/v1/chat/completions", body)
        self.assertEqual(status, 200, payload)
        request = harness.backend.runtime.requests[0]
        spans = request.frame.image_spans
        self.assertEqual(
            [(span.tokens, span.grid_height, span.grid_width) for span in spans],
            [(6, 12, 8)] * 2,
        )
        frame = 168 * 112 * 3
        for group, span in enumerate(spans):
            pixels = request.pixel_provider(group)
            self.assertEqual(len(pixels), span.pixel_bytes)
            self.assertEqual(
                [
                    clip_index(pixels[at : at + frame], 168, 112, True)
                    for at in (0, frame)
                ],
                [[0, 6], [12, 19]][group],
            )


if __name__ == "__main__":
    unittest.main()
