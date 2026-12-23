import itertools
import random
import struct
import tracemalloc
import unittest
from array import array
from dataclasses import astuple, replace
from pathlib import Path
from unittest import mock

from dev.tests import native_peer
from server import protocol as p

ROOT = Path(__file__).parents[3]
GOLDEN = ROOT / "dev/tests/engine/protocol_golden.txt"

# The request's fixed fields in wire order, and each one's payload offset.
REQUEST_FIELDS = (
    "request_id",
    "priority",
    "constraint",
    "absolute_deadline",
    "remaining_deadline",
    "max_output",
    "prompt_count",
    "image_span_count",
    "temperature",
    "top_p",
    "top_k",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
    "min_p",
    "seed",
    "score_count",
    "generation_prompt_tokens",
    "flags",
    "cache_salt_lo",
    "cache_salt_hi",
    "thinking_tokens",
    "thinking_end_count",
    "thinking_also_ends",
    "head_tokens",
    "thinking_start_count",
)
assert len(REQUEST_FIELDS) == len(p._REQUEST.format) - 1
OFFSET = dict(
    zip(
        REQUEST_FIELDS,
        itertools.accumulate(
            (struct.calcsize("<" + code) for code in p._REQUEST.format[1:]),
            initial=0,
        ),
    )
)


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def example_request():
    return native_peer.request_frame(
        request_id=0x0123456789ABCDEF,
        priority=p.RequestPriority.FOREGROUND,
        absolute_deadline_unix_micros=1_800_000_000_000_000,
        remaining_deadline_micros=45_000_000,
        logical_max_output_tokens=32_768,
        prompt_tokens=array("I", (0, 1, 42, 0x80000000, 0xFFFFFFFF)),
        sampling=p.SamplingParameters(
            f32(0.8), f32(0.95), 32, 1.5, -0.25, f32(1.1), f32(0.05)
        ),
        seed=0xFEDCBA9876543210,
        constraint=p.ConstraintMode.TOKEN_MASK,
        generation_prompt_tokens=2,
        head_tokens=2,
        cache_salt=0x00112233445566778899AABBCCDDEEFF,
        thinking_budget=p.ThinkingBudget(4096, (198, 248069), 248058, (200001, 200008)),
    )


def example_image_request():
    # Its own pixels 30 x 28 of the grid's 32 x 32, as protocol_test.cpp's.
    span = p.ImageSpan(
        1,
        1,
        2,
        2,
        0x1111222233334444,
        0x5555666677778888,
        content_height=30,
        content_width=28,
    )
    return replace(
        example_request(), prompt_tokens=array("I", (7, 3, 9)), image_spans=(span,)
    )


def example_image_pixels():
    """The pixels of example_image_request's image, as protocol_test.cpp's."""
    (span,) = example_image_request().image_spans
    return p.ImagePixelsFrame(
        0x0123456789ABCDEF,
        0,
        bytes((i * 7 + 1) & 0xFF for i in range(span.pixel_bytes)),
    )


def example_inkling_image_request():
    """One token of Inkling's image: 2x2 patches of 20 pixels, its own 33 x
    37 of them."""
    span = p.ImageSpan(1, 1, 2, 2, 7, 9, content_height=33, content_width=37, patch=20)
    return replace(
        example_request(), prompt_tokens=array("I", (7, 3, 9)), image_spans=(span,)
    )


def example_score_request():
    return replace(
        example_request(),
        logical_max_output_tokens=0,
        prompt_tokens=array("I", (5, 6, 7)),
        sampling=p.SamplingParameters(),
        constraint=p.ConstraintMode.NONE,
        score_tokens=(101, 202, 303),
        thinking_budget=None,
    )


def example_ignore_eos_request():
    return replace(
        example_request(),
        constraint=p.ConstraintMode.NONE,
        flags=p.RequestFlag.IGNORE_END_OF_SEQUENCE,
    )


def example_progress_request():
    return replace(example_request(), flags=p.RequestFlag.RETURN_PROGRESS)


def example_video_request():
    """An image, then a video's two groups of two frames, 4x8 patches pooled
    into two tokens each, as protocol_test.cpp's: the frame counts follow the
    thinking tokens. (Its patches' side is not on the wire.)"""
    image = p.ImageSpan(1, 1, 2, 2, 0x1111222233334444, 0x5555666677778888)
    group = p.ImageSpan(
        3, 2, 4, 8, 0x0102030405060708, 0x1112131415161718, frames=2, pool=2
    )
    second = replace(group, offset=6, digest_lo=0x2122232425262728)
    return replace(
        example_request(),
        prompt_tokens=array("I", (7, 3, 9, 4, 4, 8, 4, 4, 6)),
        image_spans=(image, group, second),
    )


def client_messages():
    return {
        "request": example_request(),
        "request_image": example_image_request(),
        "image_pixels": example_image_pixels(),
        "request_score": example_score_request(),
        "request_ignore_eos": example_ignore_eos_request(),
        "request_progress": example_progress_request(),
        "request_video": example_video_request(),
        "cancel": p.CancelFrame(91),
        # Mask row 1 forces two tokens after its path, row 2 one.
        "mask_response": p.MaskResponseFrame(
            91, 7, struct.pack("<3I", 0xFFFFFFFF, 0, 0xA5A5A5A5), (1, 40, 1, 41, 2, 50)
        ),
        "status_request": p.StatusRequestFrame(808),
        "release_request": p.ReleaseRequestFrame(808),
        "stop": p.StopFrame(91),
        "gpu_share": p.GpuShareFrame(808, 60),
    }


def engine_events():
    return {
        "ready": p.ReadyEvent(4, 524_288, False, 248_320, 9, (248_044, 248_046)),
        "ready_vision": p.ReadyEvent(
            4, 524_288, True, 150_144, 9, (150_001, 150_003, 150_005, 150_018)
        ),
        "start_failed_memory": p.StartFailedEvent(
            p.StartFailureKind.MEMORY_BUDGET,
            p.ShortfallBound.MAX_MEMORY,
            10_858_659_840,
            1_073_741_824,
            0,
            b"the plan's floors require 10858659840 bytes but the Metal memory "
            b"budget is 1073741824 bytes",
        ),
        "start_failed_context": p.StartFailedEvent(
            p.StartFailureKind.CONTEXT_BUDGET,
            p.ShortfallBound.DISK,
            0,
            0,
            73_721,
            b"--max-context 262144 exceeds the 73721 tokens the model and the SSD "
            b"cache's room for its KV allow",
        ),
        "start_failed_host": p.StartFailedEvent(
            p.StartFailureKind.HOST_MEMORY,
            p.ShortfallBound.DEVICE_MEMORY,
            0,
            0,
            0,
            b"the host has too little free memory to start",
        ),
        "start_failed_command_memory": p.StartFailedEvent(
            p.StartFailureKind.COMMAND_MEMORY,
            p.ShortfallBound.DEVICE_MEMORY,
            0,
            0,
            0,
            b"a start command ran out of GPU memory",
        ),
        "warming": p.WarmingEvent(3, 9),
        "start": p.StartEvent(
            91, 2, 4096, 4160, p.StateSource.DISK, True, p.ReuseEnd.KV_WITHOUT_STATE, 64
        ),
        "prompt_progress": p.PromptProgressEvent(91, 2048, 123456),
        "tokens": p.TokensEvent(91, 17, (10, 11, 12)),
        "mask_request_initial": p.MaskRequestEvent(91, 6, 4, (), ()),
        # A verify block's tree: the anchor, and two rows that follow it.
        "mask_request_verify": p.MaskRequestEvent(
            91, 7, 4, (101, 102, 103), (p.NO_PARENT, 0, 0)
        ),
        "pixels_request": p.PixelsRequestEvent(91, (0, 2, 3)),
        "done": p.DoneEvent(
            91, p.FinishReason.STOP, 4096, 512, 1000, 2000, 3500, (), 64, 350, 280, 50
        ),
        "done_scored": p.DoneEvent(
            91, p.FinishReason.STOP, 4096, 0, 1000, 0, 3500, (1.5, -2.25, 0.5), 32
        ),
        "done_bounded": p.DoneEvent(
            91, p.FinishReason.LENGTH, 4096, 63, 1000, 2000, 3500, (), bounded=True
        ),
        "error_request": p.ErrorEvent(
            p.FailureClass.REQUEST_ERROR,
            91,
            True,
            b"deadline_exceeded",
            b"request deadline expired",
        ),
        "error_retry_after": p.ErrorEvent(
            p.FailureClass.REQUEST_ERROR,
            91,
            True,
            b"kv_write_budget",
            b"the SSD cache's write budget is spent",
            21_600,
        ),
        "error_capacity": p.ErrorEvent(
            p.FailureClass.REQUEST_ERROR,
            91,
            False,
            b"kv_disk_quota",
            b"this request's KV needs more of the SSD cache",
            0,
            p.CapacityLimit.DISK_QUOTA,
            8191,
        ),
        "error_engine": p.ErrorEvent(
            p.FailureClass.ENGINE_UNHEALTHY,
            0,
            False,
            b"gpu_fault",
            b"Metal command buffer failed",
        ),
        "error_protocol": p.ErrorEvent(
            p.FailureClass.PROTOCOL_FATAL,
            0,
            False,
            b"bad_frame",
            b"stream framing cannot be trusted",
        ),
        "status_json": p.StatusJsonEvent(
            808, b'{\n  "schema_version": 6, "ready": true\n}'
        ),
    }


def read_golden():
    golden = {}
    for line in GOLDEN.read_text().splitlines():
        if line and not line.startswith("#"):
            name, data = line.split()
            golden[name] = bytes.fromhex(data)
    return golden


def parse_all(data):
    parser = p.FrameParser()
    frames = []
    offset = 0
    while offset < len(data):
        step = parser.consume(memoryview(data)[offset:])
        if step.issue:
            raise p.ProtocolError(step.issue)
        if not step.consumed_bytes:
            raise AssertionError("parser made no progress")
        offset += step.consumed_bytes
        if step.frame:
            frames.append(step.frame)
    if issue := parser.finish():
        raise p.ProtocolError(issue)
    return frames


def parser_issue(data):
    parser = p.FrameParser()
    offset = 0
    while offset < len(data):
        step = parser.consume(memoryview(data)[offset:])
        offset += step.consumed_bytes
        if step.issue:
            return step.issue
        if not step.consumed_bytes:
            break
    issue = parser.finish()
    if not issue:
        raise AssertionError("expected parser failure")
    return issue


def decode_event(data):
    """The server's view of one event the engine wrote."""
    (frame,) = parse_all(data)
    return p.decode_frame(frame)


def decode_client(data):
    """The engine's view of one client frame the server wrote."""
    ((message, _raw),) = native_peer.ClientFrameReader().feed(data)
    return message


def mutate_u16(data, offset, value):
    result = bytearray(data)
    struct.pack_into("<H", result, offset, value)
    return bytes(result)


def mutate_u32(data, offset, value):
    result = bytearray(data)
    struct.pack_into("<I", result, offset, value)
    return bytes(result)


def mutate_u64(data, offset, value):
    result = bytearray(data)
    struct.pack_into("<Q", result, offset, value)
    return bytes(result)


def exact_json(size):
    if size < 8:
        raise ValueError("JSON size is too small")
    return b'{"x":"' + b"a" * (size - 8) + b'"}'


class ProtocolPythonTests(unittest.TestCase):
    def assert_protocol_error(self, failure_class, code, callback):
        with self.assertRaises(p.ProtocolError) as caught:
            callback()
        self.assertEqual(caught.exception.issue.failure_class, failure_class)
        self.assertEqual(caught.exception.issue.code, code)
        return caught.exception.issue

    def assert_fatal_event(self, code, event):
        """An event that breaks the protocol fails the stream when read."""
        return self.assert_protocol_error(
            p.FailureClass.PROTOCOL_FATAL,
            code,
            lambda: decode_event(native_peer.serialize_event(event)),
        )

    def test_a_video_group_is_a_span_of_two_frames(self):
        """A video's group, two frames pooled 2x2, carries its frame count
        after the thinking tokens; a request of images alone carries none,
        and its bytes are as before."""
        video = example_video_request()
        data = p.serialize_message(video)
        ((message, _raw),) = native_peer.ClientFrameReader().feed(data)
        self.assertEqual(message, video)
        self.assertEqual(video.image_spans[1].pixel_bytes, 2 * 4 * 16 * 8 * 16 * 3)
        images = replace(video, image_spans=video.image_spans[:1])
        self.assertEqual(
            len(data) - len(p.serialize_message(images)),
            2 * p._IMAGE_SPAN.size + 4 * 3,
        )
        image = example_image_request()
        self.assertEqual(
            p.serialize_message(image).hex(), read_golden()["request_image"].hex()
        )
        group = video.image_spans[1]
        for change in (
            {"frames": 3},
            {"frames": 2, "pool": 1},
            {"frames": 1, "pool": 2},
            {"tokens": 8},
            {"grid_width": 6, "tokens": 1},
        ):
            spans = (
                video.image_spans[0],
                replace(group, **change),
                video.image_spans[2],
            )
            with self.subTest(change=change):
                issue = self.assert_protocol_error(
                    p.FailureClass.REQUEST_ERROR,
                    p.IssueCode.INVALID_COUNT,
                    lambda spans=spans: p.serialize_message(
                        replace(video, image_spans=spans)
                    ),
                )
        # The last change's even side of six patches is no whole token of a
        # group's, 2 x 2 merged patches pooled 2 x 2, refused in the
        # engine's words for its grid rule (imageSpansValidationError).
        self.assertEqual(
            issue.message,
            "image grid must span whole merged tokens a side and stay within "
            "the patch limit",
        )

    def test_client_frames_match_golden(self):
        golden = read_golden()
        for name, message in client_messages().items():
            with self.subTest(name=name):
                self.assertEqual(p.serialize_message(message).hex(), golden[name].hex())

    def test_events_decode_from_golden(self):
        golden = read_golden()
        for name, event in engine_events().items():
            with self.subTest(name=name):
                self.assertEqual(decode_event(golden[name]), event)

    def test_the_server_times_the_engine_by_its_own_budgets(self):
        """SUPERVISION is runtime/Supervision.hpp's, as the golden's
        supervision line holds it."""
        self.assertEqual(
            struct.unpack("<6I", read_golden()["supervision"]),
            astuple(p.SUPERVISION),
        )

    def test_a_request_carries_the_images_the_engine_takes(self):
        """MAX_IMAGE_SPANS is the engine's maxImageSpans, as the golden's
        image_spans line holds it: 1,024 images, a token each here, and no
        more."""
        self.assertEqual(
            struct.unpack("<I", read_golden()["image_spans"]), (p.MAX_IMAGE_SPANS,)
        )
        image = example_image_request()
        (span,) = image.image_spans

        def images(count):
            return replace(
                image,
                prompt_tokens=array("I", (7,) * (count + 1)),
                image_spans=tuple(
                    replace(span, offset=index) for index in range(count)
                ),
            )

        most = images(1024)
        ((message, _raw),) = native_peer.ClientFrameReader().feed(
            p.serialize_message(most)
        )
        self.assertEqual(message, most)
        issue = self.assert_protocol_error(
            p.FailureClass.REQUEST_ERROR,
            p.IssueCode.LIMIT_EXCEEDED,
            lambda: p.serialize_message(images(1025)),
        )
        self.assertIn("image span count", issue.message)

    def test_ready_and_start_failure_validation(self):
        """Warming counts its steps, Ready names its tokens and the start
        failure its class, each within what the engine may send."""
        # A warm-up has steps, and no more of them done than it has.
        for event in (p.WarmingEvent(0, 0), p.WarmingEvent(10, 9)):
            with self.subTest(event=event):
                self.assert_fatal_event(p.IssueCode.INVALID_COUNT, event)
        # A warming payload without its counts is below the minimum.
        warming = native_peer.serialize_event(p.WarmingEvent(3, 9))
        empty = mutate_u64(warming[: p.FRAME_HEADER_BYTES], 8, 0)
        self.assertEqual(parser_issue(empty).code, p.IssueCode.INVALID_PAYLOAD_LENGTH)
        for event in (
            p.ReadyEvent(4, 4096, False, 64, 9, ()),
            p.ReadyEvent(4, 4096, False, 64, 9, (1, 64)),
            p.ReadyEvent(4, 4096, False, 0, 9, (1,)),
            p.ReadyEvent(4, 4096, False, 64, 0, (1,)),
        ):
            with self.subTest(event=event):
                self.assert_fatal_event(p.IssueCode.INVALID_COUNT, event)
        self.assert_fatal_event(
            p.IssueCode.INVALID_ENUM_VALUE,
            p.StartFailedEvent(9, p.ShortfallBound.DISK, 0, 0, 0, b""),
        )
        self.assert_fatal_event(
            p.IssueCode.INVALID_ENUM_VALUE,
            p.StartFailedEvent(p.StartFailureKind.MODEL, 3, 0, 0, 0, b""),
        )
        # A stop count that does not match the payload breaks the frame.
        ready = bytearray(
            native_peer.serialize_event(p.ReadyEvent(4, 4096, False, 64, 9, (1, 2)))
        )
        struct.pack_into("<I", ready, p.FRAME_HEADER_BYTES + 17, 3)
        self.assert_protocol_error(
            p.FailureClass.PROTOCOL_FATAL,
            p.IssueCode.INVALID_PAYLOAD_LENGTH,
            lambda: decode_event(bytes(ready)),
        )

    def test_progress_wire_validation(self):
        # A request asks for its prompt's progress with a flag bit.
        request = example_progress_request()
        wire = p.serialize_message(request)
        self.assertEqual(
            struct.unpack_from("<I", wire, p.FRAME_HEADER_BYTES + OFFSET["flags"])[0], 2
        )
        self.assertEqual(decode_client(wire), request)
        for event in (
            p.PromptProgressEvent(0, 1, 0),
            p.PromptProgressEvent(1, p.MAX_PROMPT_TOKENS + 1, 0),
        ):
            with self.subTest(event=event):
                self.assert_fatal_event(p.IssueCode.INVALID_COUNT, event)

    def test_score_request_wire_layout_and_roundtrip(self):
        request = example_score_request()
        wire = p.serialize_message(request)
        self.assertEqual(
            struct.unpack_from(
                "<I", wire, p.FRAME_HEADER_BYTES + OFFSET["score_count"]
            )[0],
            len(request.score_tokens),
        )
        self.assertEqual(
            struct.unpack_from(
                "<3I", wire, p.FRAME_HEADER_BYTES + p.REQUEST_FIXED_BYTES + 4 * 3
            ),
            request.score_tokens,
        )
        self.assertEqual(decode_client(wire), request)

    def test_maximum_score_domain_roundtrips_without_truncation(self):
        request = replace(example_score_request(), score_tokens=tuple(range(255)))
        self.assertEqual(decode_client(p.serialize_message(request)), request)
        done = p.DoneEvent(
            91,
            p.FinishReason.STOP,
            3,
            0,
            1000,
            0,
            1000,
            tuple(float(index) for index in range(255)),
        )
        self.assertEqual(decode_event(native_peer.serialize_event(done)), done)

    def test_a_gpu_share_from_50_to_100_is_encoded(self):
        # Below 50 or above 100 names no request: it fails the stream, as
        # the engine reads it (protocol_test's GpuShareFrame range).
        for percent in (49, 10, 101):
            with self.subTest(percent=percent):
                self.assert_protocol_error(
                    p.FailureClass.PROTOCOL_FATAL,
                    p.IssueCode.LIMIT_EXCEEDED,
                    lambda: p.serialize_message(p.GpuShareFrame(808, percent)),
                )
        for percent in (50, 75, 100):
            with self.subTest(percent=percent):
                wire = p.serialize_message(p.GpuShareFrame(808, percent))
                self.assertEqual(
                    struct.unpack_from("<QI", wire, p.FRAME_HEADER_BYTES),
                    (808, percent),
                )

    def test_penalty_and_min_p_ranges_are_refused_by_the_encoder(self):
        request = example_request()
        wire = p.serialize_message(request)
        # presence, frequency, repetition and min_p follow top_k in the frame.
        offset = p.FRAME_HEADER_BYTES + OFFSET["presence_penalty"]
        names = ("presence_penalty", "frequency_penalty", "repetition_penalty", "min_p")
        self.assertEqual(
            struct.unpack_from("<4f", wire, offset),
            (1.5, -0.25, f32(1.1), f32(0.05)),
        )
        nan, inf = float("nan"), float("inf")
        for field, value in (
            (0, 2.5),
            (0, nan),
            (1, -2.5),
            (1, -inf),
            (2, 0.0),
            (2, -1.0),
            (2, inf),
            (3, -0.01),
            (3, 1.01),
            (3, nan),
            (3, inf),
        ):
            with self.subTest(field=field, value=value):
                invalid = replace(
                    request, sampling=replace(request.sampling, **{names[field]: value})
                )
                self.assert_protocol_error(
                    p.FailureClass.REQUEST_ERROR,
                    p.IssueCode.INVALID_SAMPLING,
                    lambda invalid=invalid: p.serialize_message(invalid),
                )
        # The kernels divide by a sampling temperature, and Metal flushes a
        # subnormal one to zero; one that rounds to zero in float32 is greedy.
        for value in (1e-40, float.fromhex("0x1.fffffcp-127")):
            with self.subTest(temperature=value):
                invalid = replace(
                    request, sampling=replace(request.sampling, temperature=value)
                )
                self.assert_protocol_error(
                    p.FailureClass.REQUEST_ERROR,
                    p.IssueCode.INVALID_SAMPLING,
                    lambda invalid=invalid: p.serialize_message(invalid),
                )
        for value in (float.fromhex("0x1p-126"), 1e-46):
            with self.subTest(temperature=value):
                valid = replace(
                    request, sampling=replace(request.sampling, temperature=value)
                )
                decoded = decode_client(p.serialize_message(valid))
                self.assertEqual(decoded.sampling.temperature, f32(value))
        # The limits, and any top_k, 0 keeping every token.
        for limit in (
            p.SamplingParameters(f32(0.8), f32(0.95), 32, -2.0, 2.0, 2.0**-149, 0.0),
            p.SamplingParameters(f32(0.8), f32(0.95), 32, 2.0, -2.0, f32(3.4e38), 1.0),
            p.SamplingParameters(f32(0.8), f32(0.95), 0),
            p.SamplingParameters(1.0, 1.0, 0xFFFFFFFF),
        ):
            valid = replace(request, sampling=limit)
            self.assertEqual(decode_client(p.serialize_message(valid)), valid)
        score = example_score_request()
        for name in names:
            with self.subTest(score=name):
                invalid = replace(
                    score, sampling=replace(score.sampling, **{name: 0.5})
                )
                self.assert_protocol_error(
                    p.FailureClass.REQUEST_ERROR,
                    p.IssueCode.INVALID_SAMPLING,
                    lambda invalid=invalid: p.serialize_message(invalid),
                )

    def test_image_pixels_frame_copies_pixels_once(self):
        span = p.ImageSpan(1, 56 * 48, 112, 96, 1, 2)
        pixels = p.ImagePixelsFrame(
            91, 3, bytes(range(256)) * (span.pixel_bytes // 256)
        )
        tracemalloc.start()
        try:
            frame = p.serialize_message(pixels)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLessEqual(peak, len(frame) + 1024 * 1024)
        payload = struct.pack("<QI", 91, 3) + pixels.pixels
        header = struct.pack(
            p._HEADER.format,
            b"SPLH",
            p.PROTOCOL_VERSION,
            int(p.FrameType.IMAGE_PIXELS),
            len(payload),
        )
        self.assertEqual(frame, header + payload)
        ((message, _raw),) = native_peer.ClientFrameReader().feed(frame)
        self.assertEqual(message, pixels)

    def test_an_image_pixels_frame_names_a_request_and_holds_pixels(self):
        for invalid, code in (
            (p.ImagePixelsFrame(0, 0, b"\0"), p.IssueCode.INVALID_REQUEST_ID),
            (p.ImagePixelsFrame(91, 0, b""), p.IssueCode.INVALID_PAYLOAD_LENGTH),
            (p.ImagePixelsFrame(91, 1 << 32, b"\0"), p.IssueCode.INVALID_REQUEST_ID),
        ):
            with self.subTest(invalid=invalid):
                self.assert_protocol_error(
                    p.FailureClass.REQUEST_ERROR
                    if invalid.request_id
                    else p.FailureClass.PROTOCOL_FATAL,
                    code,
                    lambda invalid=invalid: p.serialize_message(invalid),
                )

    def test_a_pixels_request_names_ascending_spans(self):
        for spans in ((), (2, 2), (3, 1)):
            with self.subTest(spans=spans):
                with self.assertRaises(p.ProtocolError):
                    decode_event(
                        native_peer.serialize_event(p.PixelsRequestEvent(91, spans))
                    )
        event = p.PixelsRequestEvent(91, (0, 2, 1023))
        self.assertEqual(decode_event(native_peer.serialize_event(event)), event)

    def test_request_frame_layout(self):
        span = p.ImageSpan(1, 56 * 48, 112, 96, 1, 2)
        request = replace(
            example_request(),
            prompt_tokens=array("I", range(span.tokens + 2)),
            image_spans=(span,),
        )
        frame = p.serialize_message(request)
        payload = (
            struct.pack(
                p._REQUEST.format,
                request.request_id,
                int(request.priority),
                int(request.constraint),
                request.absolute_deadline_unix_micros,
                request.remaining_deadline_micros,
                request.logical_max_output_tokens,
                len(request.prompt_tokens),
                len(request.image_spans),
                *astuple(request.sampling),
                request.seed,
                len(request.score_tokens),
                request.generation_prompt_tokens,
                int(request.flags),
                request.cache_salt & 0xFFFFFFFFFFFFFFFF,
                request.cache_salt >> 64,
                request.thinking_budget.tokens,
                len(request.thinking_budget.end),
                request.thinking_budget.also_ends,
                request.head_tokens,
                len(request.thinking_budget.start),
            )
            + struct.pack(f"<{len(request.prompt_tokens)}I", *request.prompt_tokens)
            # The span's wire fields, in their order; its patch side is not one.
            + struct.pack(
                p._IMAGE_SPAN.format,
                span.offset,
                span.tokens,
                span.grid_height,
                span.grid_width,
                span.content_height,
                span.content_width,
                span.digest_lo,
                span.digest_hi,
            )
            + struct.pack("<2I", *request.thinking_budget.end)
            + struct.pack("<2I", *request.thinking_budget.start)
        )
        header = struct.pack(
            p._HEADER.format,
            b"SPLH",
            p.PROTOCOL_VERSION,
            int(p.FrameType.REQUEST),
            len(payload),
        )
        self.assertEqual(frame, header + payload)

    def test_request_validation_runs_once(self):
        labels = []
        words = p._words

        def counted(values, label):
            labels.append(label)
            return words(values, label)

        with mock.patch.object(p, "_words", counted):
            p.serialize_message(example_score_request())
        self.assertEqual(labels, ["score tokens"])

    def test_score_request_rejects_generation_combinations(self):
        base = example_score_request()
        cases = (
            (replace(base, logical_max_output_tokens=8), p.IssueCode.INVALID_COUNT),
            (replace(base, score_tokens=(101,)), p.IssueCode.INVALID_COUNT),
            (replace(base, score_tokens=(101, 101)), p.IssueCode.INVALID_COUNT),
            (replace(base, score_tokens=tuple(range(256))), p.IssueCode.INVALID_COUNT),
            (
                replace(base, sampling=p.SamplingParameters(0.5, 1.0, 8)),
                p.IssueCode.INVALID_SAMPLING,
            ),
            (
                replace(base, sampling=p.SamplingParameters(0.0, 0.5, 0)),
                p.IssueCode.INVALID_SAMPLING,
            ),
            (
                replace(base, constraint=p.ConstraintMode.TOKEN_MASK),
                p.IssueCode.INVALID_CONSTRAINT,
            ),
            (
                replace(base, thinking_budget=p.ThinkingBudget(0, (248069,), 248069)),
                p.IssueCode.INVALID_COUNT,
            ),
            (
                replace(base, image_spans=(p.ImageSpan(0, 1, 2, 2, 1, 2),)),
                p.IssueCode.INVALID_COUNT,
            ),
        )
        for request, code in cases:
            with self.subTest(request=request):
                issue = self.assert_protocol_error(
                    p.FailureClass.REQUEST_ERROR,
                    code,
                    lambda request=request: p.serialize_message(request),
                )
                self.assertEqual(issue.request_id, request.request_id)
        # Ordinary generation still requires a positive output budget.
        self.assert_protocol_error(
            p.FailureClass.REQUEST_ERROR,
            p.IssueCode.LIMIT_EXCEEDED,
            lambda: p.serialize_message(
                replace(example_request(), logical_max_output_tokens=0)
            ),
        )

    def test_done_option_logits_wire_layout_and_roundtrip(self):
        done = p.DoneEvent(
            91, p.FinishReason.STOP, 4096, 0, 1000, 0, 3500, (1.5, -2.25, 0.5), 96
        )
        wire = native_peer.serialize_event(done)
        self.assertEqual(decode_event(wire), done)
        self.assertEqual(
            struct.unpack_from("<I", wire, p.FRAME_HEADER_BYTES + 42), (96,)
        )
        # A wrong logit count must fail closed, not truncate.
        self.assert_protocol_error(
            p.FailureClass.PROTOCOL_FATAL,
            p.IssueCode.INVALID_PAYLOAD_LENGTH,
            lambda: decode_event(
                mutate_u32(wire, p.FRAME_HEADER_BYTES + p._DONE.size - 4, 2)
            ),
        )
        # A Done payload without its option-logit count is below the minimum.
        size = p._DONE.size - 4
        short = mutate_u64(wire[: p.FRAME_HEADER_BYTES + size], 8, size)
        self.assertEqual(parser_issue(short).code, p.IssueCode.INVALID_PAYLOAD_LENGTH)

    def test_done_speculative_counts_round_trip_and_reject_inconsistent_totals(self):
        done = p.DoneEvent(
            91,
            p.FinishReason.LENGTH,
            20,
            100,
            1,
            2,
            3,
            (),
            drafted_tokens=210,
            accepted_draft_tokens=70,
            draft_cycles=30,
        )
        self.assertEqual(decode_event(native_peer.serialize_event(done)), done)
        for counts in ((7, 8, 1), (7, 0, 0), (0, 0, 1), (7, 0, 8)):
            with self.subTest(counts=counts):
                bad = replace(
                    done,
                    drafted_tokens=counts[0],
                    accepted_draft_tokens=counts[1],
                    draft_cycles=counts[2],
                )
                self.assert_protocol_error(
                    p.FailureClass.PROTOCOL_FATAL,
                    p.IssueCode.INVALID_COUNT,
                    lambda: decode_event(native_peer.serialize_event(bad)),
                )

    def test_done_option_logits_validation(self):
        base = dict(
            request_id=91,
            reason=p.FinishReason.STOP,
            prompt_tokens=4,
            completion_tokens=0,
            prefill_micros=100,
            decode_micros=0,
            wall_micros=200,
        )
        # Each scored-done invariant fails closed on the wire: too few or
        # non-finite logits, a finish other than stop, completion tokens or
        # decode time.
        for logits in ((1.0,), (1.0, float("nan")), (1.0, float("inf"))):
            with self.subTest(logits=logits):
                self.assert_fatal_event(
                    p.IssueCode.INVALID_COUNT,
                    p.DoneEvent(**base, option_logits=logits),
                )
        for field, value in (
            ("reason", p.FinishReason.LENGTH),
            ("reason", p.FinishReason.CANCELLED),
            ("completion_tokens", 1),
            ("decode_micros", 1),
        ):
            with self.subTest(field=field, value=value):
                self.assert_fatal_event(
                    p.IssueCode.INVALID_COUNT,
                    p.DoneEvent(**{**base, field: value}, option_logits=(1.0, 2.0)),
                )
        # Only a length end is bounded, by a flag byte.
        for reason, bounded in ((p.FinishReason.STOP, 1), (p.FinishReason.LENGTH, 2)):
            with self.subTest(reason=reason, bounded=bounded):
                self.assert_fatal_event(
                    p.IssueCode.INVALID_ENUM_VALUE,
                    p.DoneEvent(
                        91, reason, 4096, 512, 1000, 2000, 3500, (), bounded=bounded
                    ),
                )
        # More logits than score options do not fit a Done frame.
        self.assert_fatal_event(
            p.IssueCode.FRAME_TOO_LARGE,
            p.DoneEvent(**base, option_logits=tuple(float(i) for i in range(256))),
        )
        # Scored, generation and cancelled done events decode unchanged.
        for event in (
            p.DoneEvent(**base, option_logits=(1.0, 2.0)),
            p.DoneEvent(91, p.FinishReason.STOP, 4096, 512, 1000, 2000, 3500, ()),
            p.DoneEvent(91, p.FinishReason.LENGTH, 4096, 512, 1000, 2000, 3500, ()),
            p.DoneEvent(
                91, p.FinishReason.LENGTH, 4096, 63, 1000, 2000, 3500, (), bounded=True
            ),
            p.DoneEvent(91, p.FinishReason.CANCELLED, 4096, 128, 1000, 500, 1500, ()),
        ):
            with self.subTest(event=event):
                decoded = decode_event(native_peer.serialize_event(event))
                self.assertEqual(decoded, event)
                self.assertIs(type(decoded.reason), p.FinishReason)

    def test_an_inkling_image_request_round_trips_with_its_patch_side(self):
        request = example_inkling_image_request()
        self.assertEqual(request.image_spans[0].pixel_bytes, 4800)
        ((message, _raw),) = native_peer.ClientFrameReader(patch=20).feed(
            p.serialize_message(request)
        )
        self.assertEqual(message, request)

    def test_an_image_s_content_lies_inside_its_grid(self):
        # The engine's rule (imageSpansValidationError): the image's own
        # pixels are within the grid's, 40 a side here.
        request = example_inkling_image_request()
        (span,) = request.image_spans
        for content in ({"content_height": 41}, {"content_width": 41}):
            with self.subTest(content=content):
                outside = replace(request, image_spans=(replace(span, **content),))
                issue = self.assert_protocol_error(
                    p.FailureClass.REQUEST_ERROR,
                    p.IssueCode.INVALID_COUNT,
                    lambda outside=outside: p.serialize_message(outside),
                )
                self.assertIn("inside its grid", issue.message)
        whole = replace(span, content_height=40, content_width=40)
        p.serialize_message(replace(request, image_spans=(whole,)))

    def test_a_request_s_fingerprint_names_its_images(self):
        # An engine failure counts a request and its re-run against one
        # fingerprint, which its images' spans are part of.
        request = example_image_request()
        (span,) = request.image_spans
        self.assertEqual(
            p.request_fingerprint(replace(request, request_id=7, seed=3)),
            p.request_fingerprint(request),
        )
        self.assertNotEqual(
            p.request_fingerprint(
                replace(request, image_spans=(replace(span, digest_lo=1),))
            ),
            p.request_fingerprint(request),
        )

    def test_request_header_and_binary_prompt(self):
        request = example_request()
        wire = p.serialize_message(request)
        self.assertEqual(wire[:4], b"SPLH")
        self.assertEqual(
            struct.unpack_from("<HHQ", wire, 4),
            (
                p.PROTOCOL_VERSION,
                int(p.FrameType.REQUEST),
                p.REQUEST_FIXED_BYTES
                + 4 * len(request.prompt_tokens)
                + 4 * len(request.thinking_budget.end)
                + 4 * len(request.thinking_budget.start),
            ),
        )
        self.assertEqual(
            struct.unpack_from("<Q", wire, p.FRAME_HEADER_BYTES)[0], request.request_id
        )
        self.assertEqual(
            struct.unpack_from(
                "<I", wire, p.FRAME_HEADER_BYTES + OFFSET["prompt_count"]
            )[0],
            5,
        )
        self.assertEqual(
            struct.unpack_from(
                "<I", wire, p.FRAME_HEADER_BYTES + OFFSET["image_span_count"]
            )[0],
            0,
        )
        self.assertEqual(
            struct.unpack_from(
                "<II", wire, p.FRAME_HEADER_BYTES + OFFSET["generation_prompt_tokens"]
            ),
            (request.generation_prompt_tokens, request.flags),
        )
        self.assertEqual(
            struct.unpack_from(
                "<5I", wire, p.FRAME_HEADER_BYTES + p.REQUEST_FIXED_BYTES
            ),
            tuple(request.prompt_tokens),
        )

        image = example_image_request()
        wire = p.serialize_message(image)
        span_offset = (
            p.FRAME_HEADER_BYTES + p.REQUEST_FIXED_BYTES + 4 * len(image.prompt_tokens)
        )
        self.assertEqual(
            struct.unpack_from(
                "<I", wire, p.FRAME_HEADER_BYTES + OFFSET["image_span_count"]
            )[0],
            1,
        )
        # Offset, tokens, grid, the image's own pixels, digest; the thinking
        # end and start tokens follow the spans, and no pixels.
        self.assertEqual(
            struct.unpack_from("<IIIIIIQQ", wire, span_offset),
            (1, 1, 2, 2, 30, 28, 0x1111222233334444, 0x5555666677778888),
        )
        self.assertEqual(len(wire), span_offset + 40 + 16)
        self.assertEqual(decode_client(wire), image)

    def test_thinking_budget_follows_the_cache_salt(self):
        offset = p.FRAME_HEADER_BYTES + OFFSET["thinking_tokens"]
        request = example_request()
        wire = p.serialize_message(request)
        # Its tokens, end token count, also_ends, head end and start token
        # count follow the cache salt, and its end and start tokens end the
        # frame.
        self.assertEqual(
            struct.unpack_from("<5I", wire, offset), (4096, 2, 248058, 2, 2)
        )
        self.assertEqual(
            struct.unpack_from("<4I", wire, len(wire) - 16),
            (198, 248069, 200001, 200008),
        )
        self.assertEqual(decode_client(wire), request)
        # Without a budget the tokens word holds the sentinel, the others are
        # zero and no end or start token follows; a budget of 0 ends thinking
        # at once.
        for budget in (
            None,
            p.ThinkingBudget(0, (248069,), 248069),
            p.ThinkingBudget(
                7,
                (198,) * (p.MAX_THINKING_END_TOKENS - 1) + (248069,),
                248058,
                (200001, 200008),
            ),
        ):
            with self.subTest(budget=budget):
                request = replace(example_request(), thinking_budget=budget)
                encoded = p.serialize_message(request)
                if budget is None:
                    self.assertEqual(
                        struct.unpack_from("<5I", encoded, offset),
                        (0xFFFFFFFF, 0, 0, 2, 0),
                    )
                    self.assertEqual(len(encoded) + 16, len(wire))
                self.assertEqual(decode_client(encoded), request)
        for budget in (
            p.ThinkingBudget(0xFFFFFFFF, (248069,), 248069),
            p.ThinkingBudget(-1, (248069,), 248069),
            p.ThinkingBudget(True, (248069,), 248069),
            p.ThinkingBudget(4096, (1 << 32,), 248069),
            p.ThinkingBudget(4096, [248069], 248069),
            p.ThinkingBudget(4096, (248069,), 1.0),
            p.ThinkingBudget(4096, (), 248069),
            p.ThinkingBudget(4096, (198,) * p.MAX_THINKING_END_TOKENS + (248069,), 0),
            # Its start tokens are token ids within their limit too.
            p.ThinkingBudget(4096, (248069,), 248069, [200001]),
            p.ThinkingBudget(4096, (248069,), 248069, (1 << 32,)),
            p.ThinkingBudget(
                4096,
                (248069,),
                248069,
                (200001,) * p.MAX_THINKING_START_TOKENS + (200008,),
            ),
            # Only the last end token may end thinking.
            p.ThinkingBudget(4096, (248069, 248069), 248069),
            p.ThinkingBudget(4096, (248058, 248069), 248058),
        ):
            with self.subTest(budget=budget):
                issue = self.assert_protocol_error(
                    p.FailureClass.REQUEST_ERROR,
                    p.IssueCode.INVALID_COUNT,
                    lambda budget=budget: p.serialize_message(
                        replace(example_request(), thinking_budget=budget)
                    ),
                )
                self.assertEqual(issue.request_id, example_request().request_id)

    def test_generation_prompt_must_leave_a_prompt_token(self):
        request = example_request()
        for tokens in (len(request.prompt_tokens), 0xFFFFFFFF):
            with self.subTest(tokens=tokens):
                issue = self.assert_protocol_error(
                    p.FailureClass.REQUEST_ERROR,
                    p.IssueCode.INVALID_COUNT,
                    lambda tokens=tokens: p.serialize_message(
                        replace(request, generation_prompt_tokens=tokens)
                    ),
                )
                self.assertEqual(issue.request_id, request.request_id)

    def test_head_must_leave_a_prompt_token(self):
        request = example_request()
        for tokens in (len(request.prompt_tokens), 0xFFFFFFFF):
            with self.subTest(tokens=tokens):
                issue = self.assert_protocol_error(
                    p.FailureClass.REQUEST_ERROR,
                    p.IssueCode.INVALID_COUNT,
                    lambda tokens=tokens: p.serialize_message(
                        replace(request, head_tokens=tokens)
                    ),
                )
                self.assertEqual(issue.request_id, request.request_id)

    def test_request_flags_follow_the_generation_prompt(self):
        request = example_ignore_eos_request()
        wire = p.serialize_message(request)
        self.assertEqual(
            struct.unpack_from("<I", wire, p.FRAME_HEADER_BYTES + OFFSET["flags"])[0], 1
        )
        self.assertEqual(decode_client(wire), request)
        # Unconstrained generation with a thinking budget thinks strictly.
        strict = replace(request, flags=p.RequestFlag.STRICT_THINKING)
        self.assertEqual(decode_client(p.serialize_message(strict)), strict)
        # A thinking budget with a start opens thinking again after text.
        returns = replace(request, flags=p.RequestFlag.THINKING_RETURNS)
        self.assertEqual(decode_client(p.serialize_message(returns)), returns)
        # ... at a header, whose recipient is the start's token before its
        # last.
        header = replace(
            request,
            flags=p.RequestFlag.THINKING_RETURNS | p.RequestFlag.THINKING_HEADER,
        )
        self.assertEqual(decode_client(p.serialize_message(header)), header)
        # An undefined bit (bit 5 among them, which the frame sets itself
        # where a span holds frames), ignoring end-of-sequence where a
        # grammar or scoring decides the output, thinking strictly there or
        # without a thinking budget, opening thinking again without a
        # budget's start, or at a header without opening it again or with a
        # start of one token, fails the request.
        cases = (
            [
                (replace(request, flags=flags), p.IssueCode.INVALID_ENUM_VALUE)
                for flags in (
                    1 << 5,
                    1 << 7,
                    1 << 31,
                    0xFFFFFFFF,
                    True,
                    -1,
                    1 << 32,
                    1.0,
                )
            ]
            + [
                (replace(base, flags=flag), p.IssueCode.INVALID_CONSTRAINT)
                for base in (example_request(), example_score_request())
                for flag in (
                    p.RequestFlag.IGNORE_END_OF_SEQUENCE,
                    p.RequestFlag.STRICT_THINKING,
                )
            ]
            + [
                (
                    replace(strict, thinking_budget=None),
                    p.IssueCode.INVALID_CONSTRAINT,
                )
            ]
            + [
                (replace(returns, thinking_budget=budget), p.IssueCode.INVALID_COUNT)
                for budget in (None, p.ThinkingBudget(4096, (248069,), 248069))
            ]
            + [
                (
                    replace(header, flags=p.RequestFlag.THINKING_HEADER),
                    p.IssueCode.INVALID_COUNT,
                )
            ]
            + [
                (replace(header, thinking_budget=budget), p.IssueCode.INVALID_COUNT)
                for budget in (
                    None,
                    p.ThinkingBudget(4096, (248069,), 248069),
                    p.ThinkingBudget(4096, (248069,), 248069, (200008,)),
                )
            ]
        )
        for invalid, code in cases:
            with self.subTest(flags=invalid.flags, code=code):
                issue = self.assert_protocol_error(
                    p.FailureClass.REQUEST_ERROR,
                    code,
                    lambda invalid=invalid: p.serialize_message(invalid),
                )
                self.assertEqual(issue.request_id, request.request_id)

    def test_mtp_dump_request(self):
        # An ec_dump request carries its shard's absolute path after its
        # words, and only a text generation request does.
        request = replace(
            example_request(),
            flags=p.RequestFlag.MTP_DUMP,
            mtp_dump_path="/tmp/a shard.mtpd",
        )
        self.assertEqual(decode_client(p.serialize_message(request)), request)
        cases = [
            replace(request, mtp_dump_path=path)
            for path in (
                "",
                "relative.mtpd",
                "/a\0b",
                "/" + "x" * p.MAX_MTP_DUMP_PATH_BYTES,
            )
        ] + [
            replace(request, flags=p.RequestFlag(0)),
            replace(
                example_score_request(),
                flags=p.RequestFlag.MTP_DUMP,
                mtp_dump_path="/tmp/a shard.mtpd",
            ),
        ]
        for invalid in cases:
            with self.subTest(path=invalid.mtp_dump_path, flags=invalid.flags):
                self.assert_protocol_error(
                    p.FailureClass.REQUEST_ERROR,
                    p.IssueCode.INVALID_COUNT,
                    lambda invalid=invalid: p.serialize_message(invalid),
                )
        # Its hidden-only mode lists ascending prompt positions after the path.
        last = len(request.prompt_tokens) - 1
        listed = replace(request, mtp_dump_positions=(0, 1, last))
        self.assertEqual(decode_client(p.serialize_message(listed)), listed)
        for at in ((1, 1), (1, 0), (last + 1,), (-1,)):
            with self.subTest(positions=at):
                self.assert_protocol_error(
                    p.FailureClass.REQUEST_ERROR,
                    p.IssueCode.INVALID_COUNT,
                    lambda at=at: p.serialize_message(
                        replace(listed, mtp_dump_positions=at)
                    ),
                )
        self.assertNotEqual(p.request_fingerprint(listed), p.request_fingerprint(request))
        # Its path is part of what its retries share.
        self.assertNotEqual(
            p.request_fingerprint(
                replace(request, flags=p.RequestFlag(0), mtp_dump_path="")
            ),
            p.request_fingerprint(request),
        )

    def test_token_words_must_be_exact_uint32_ints(self):
        base = example_request()
        bad_values = (
            True,
            p.ConstraintMode.NONE,
            -1,
            0x100000000,
            1.0,
            "1",
            None,
        )
        # A bad word is caught wherever it sits, including the last one.
        for position in (0, 4):
            for bad in bad_values:
                words = [*range(5)]
                words[position] = bad
                with self.subTest(position=position, bad=bad):
                    request = replace(base, score_tokens=tuple(words))
                    with self.assertRaises(p.ProtocolError) as raised:
                        p.serialize_message(request)
                    self.assertEqual(
                        raised.exception.issue.code, p.IssueCode.LIMIT_EXCEEDED
                    )
                    self.assertIn(
                        "score tokens element must be an integer in [0, 4294967295]",
                        raised.exception.issue.message,
                    )
        with self.assertRaises(p.ProtocolError) as raised:
            p.serialize_message(replace(base, score_tokens=[1, 2, 3]))
        self.assertIn("must be a tuple of uint32", raised.exception.issue.message)
        # A prompt is its words, packed.
        for prompt in ((1, 2, 3), [1, 2, 3], array("i", (1, 2, 3)), array("Q", (1,))):
            with self.subTest(prompt=prompt):
                with self.assertRaises(p.ProtocolError) as raised:
                    p.serialize_message(replace(base, prompt_tokens=prompt))
                self.assertEqual(
                    raised.exception.issue.code, p.IssueCode.LIMIT_EXCEEDED
                )
                self.assertIn(
                    "prompt tokens must be an array of uint32 values",
                    raised.exception.issue.message,
                )

    def test_refresh_request_deadline_changes_only_the_absolute_deadline(self):
        request = example_request()
        wire = p.serialize_message(request)
        now = 1_900_000_000_000_000
        refreshed = p.refresh_request_deadline(wire, now)
        self.assertEqual(
            decode_client(refreshed),
            replace(
                request,
                absolute_deadline_unix_micros=now + request.remaining_deadline_micros,
            ),
        )
        offset = p.FRAME_HEADER_BYTES + OFFSET["absolute_deadline"]
        self.assertEqual(refreshed[:offset], wire[:offset])
        self.assertEqual(refreshed[offset + 8 :], wire[offset + 8 :])
        saturated = p.refresh_request_deadline(wire, 0xFFFFFFFFFFFFFFFF)
        self.assertEqual(
            decode_client(saturated).absolute_deadline_unix_micros,
            0xFFFFFFFFFFFFFFFF,
        )
        status = p.serialize_message(p.StatusRequestFrame(808))
        self.assertEqual(p.refresh_request_deadline(status, now), status)

    def test_refresh_request_deadline_leaves_an_unparsable_frame_alone(self):
        truncated = mutate_u16(
            p.serialize_message(p.StatusRequestFrame(808)),
            6,
            int(p.FrameType.REQUEST),
        )
        now = 1_900_000_000_000_000
        self.assertEqual(p.refresh_request_deadline(truncated, now), truncated)
        self.assertEqual(p.refresh_request_deadline(truncated[:8], now), truncated[:8])
        request = p.serialize_message(example_request())
        for size in range(p.FRAME_HEADER_BYTES + p.REQUEST_FIXED_BYTES):
            with self.subTest(size=size):
                self.assertEqual(
                    p.refresh_request_deadline(request[:size], now), request[:size]
                )

    def test_refresh_request_deadline_preserves_invalid_sampling_bits(self):
        request = example_request()
        wire = bytearray(p.serialize_message(request))
        # Signaling NaNs would be quieted by float32 -> Python float -> float32.
        struct.pack_into(
            "<II",
            wire,
            p.FRAME_HEADER_BYTES + OFFSET["temperature"],
            0x7F800001,
            0xFF800001,
        )
        now = 1_900_000_000_000_000
        expected = bytearray(wire)
        struct.pack_into(
            "<Q",
            expected,
            p.FRAME_HEADER_BYTES + OFFSET["absolute_deadline"],
            now + request.remaining_deadline_micros,
        )
        self.assertEqual(p.refresh_request_deadline(bytes(wire), now), bytes(expected))

    def test_client_frames_and_events_each_share_one_stream(self):
        clients = client_messages().values()
        stream = b"".join(p.serialize_message(message) for message in clients)
        self.assertEqual(
            [message for message, _raw in native_peer.ClientFrameReader().feed(stream)],
            list(clients),
        )
        events = engine_events().values()
        stream = b"".join(native_peer.serialize_event(event) for event in events)
        self.assertEqual(
            [p.decode_frame(frame) for frame in parse_all(stream)], list(events)
        )

    def test_one_byte_incremental_parser(self):
        events = list(engine_events().values())
        parser = p.FrameParser()
        frames = []
        for byte in b"".join(native_peer.serialize_event(event) for event in events):
            step = parser.consume(bytes((byte,)))
            self.assertEqual(step.consumed_bytes, 1)
            self.assertIsNone(step.issue)
            if step.frame:
                frames.append(step.frame)
        self.assertIsNone(parser.finish())
        self.assertEqual([p.decode_frame(frame) for frame in frames], events)

    def test_header_failures_are_protocol_fatal(self):
        valid = native_peer.serialize_event(engine_events()["tokens"])
        mutations = []
        bad_magic = bytearray(valid)
        bad_magic[0] = ord("X")
        mutations.append((bytes(bad_magic), p.IssueCode.BAD_MAGIC))
        mutations.extend(
            [
                (mutate_u16(valid, 4, 1), p.IssueCode.UNSUPPORTED_VERSION),
                (mutate_u16(valid, 6, 0x7777), p.IssueCode.UNKNOWN_FRAME_TYPE),
                (
                    mutate_u64(valid, 8, 0xFFFFFFFFFFFFFFFF),
                    p.IssueCode.FRAME_TOO_LARGE,
                ),
                (mutate_u64(valid, 8, 15), p.IssueCode.INVALID_PAYLOAD_LENGTH),
                (
                    b"ready\n".ljust(p.FRAME_HEADER_BYTES, b"r"),
                    p.IssueCode.BAD_MAGIC,
                ),
            ]
        )
        # The server never receives the frames it sends.
        mutations.extend(
            (p.serialize_message(message), p.IssueCode.UNKNOWN_FRAME_TYPE)
            for message in client_messages().values()
        )
        for wire, code in mutations:
            with self.subTest(code=code, header=wire[:12].hex()):
                issue = parser_issue(wire)
                self.assertEqual(issue.failure_class, p.FailureClass.PROTOCOL_FATAL)
                self.assertEqual(issue.code, code)

        # A caller that keeps feeding a failed parser is a bug.
        parser = p.FrameParser()
        first = parser.consume(mutations[0][0])
        self.assertEqual(first.issue.code, p.IssueCode.BAD_MAGIC)
        with self.assertRaisesRegex(RuntimeError, "used after it failed"):
            parser.consume(valid)

    def test_every_nonempty_truncation_is_fatal(self):
        wire = native_peer.serialize_event(engine_events()["error_request"])
        for cut in range(1, len(wire)):
            issue = parser_issue(wire[:cut])
            self.assertEqual(issue.failure_class, p.FailureClass.PROTOCOL_FATAL)
            self.assertEqual(issue.code, p.IssueCode.TRUNCATED_FRAME)
        self.assertIsNone(p.FrameParser().finish())

    def test_malformed_payloads_have_strict_classification(self):
        tokens = native_peer.serialize_event(p.TokensEvent(7, 0, (1, 2)))
        bad_tokens = mutate_u32(tokens, p.FRAME_HEADER_BYTES + 12, 3)
        self.assert_protocol_error(
            p.FailureClass.PROTOCOL_FATAL,
            p.IssueCode.INVALID_PAYLOAD_LENGTH,
            lambda: decode_event(bad_tokens),
        )

        error = native_peer.serialize_event(
            p.ErrorEvent(p.FailureClass.REQUEST_ERROR, 7, False, b"bad", b"message")
        )
        bad_error = mutate_u32(error, p.FRAME_HEADER_BYTES + 19, 0xFFFFFFFF)
        self.assert_protocol_error(
            p.FailureClass.PROTOCOL_FATAL,
            p.IssueCode.INVALID_PAYLOAD_LENGTH,
            lambda: decode_event(bad_error),
        )
        self.assert_fatal_event(
            p.IssueCode.INVALID_ERROR_CLASSIFICATION,
            p.ErrorEvent(p.FailureClass.ENGINE_UNHEALTHY, 7, False, b"bad", b""),
        )
        # Only a retryable error says when to retry.
        self.assert_fatal_event(
            p.IssueCode.INVALID_ERROR_CLASSIFICATION,
            p.ErrorEvent(p.FailureClass.REQUEST_ERROR, 7, False, b"bad", b"", 60),
        )
        # Only a request's capacity failure says what it lacked, and what fits
        # only with what it lacked.
        self.assert_fatal_event(
            p.IssueCode.INVALID_ENUM_VALUE,
            p.ErrorEvent(p.FailureClass.REQUEST_ERROR, 7, False, b"bad", b"", 0, 5),
        )
        self.assert_fatal_event(
            p.IssueCode.INVALID_ERROR_CLASSIFICATION,
            p.ErrorEvent(
                p.FailureClass.ENGINE_UNHEALTHY,
                0,
                False,
                b"bad",
                b"",
                0,
                p.CapacityLimit.MEMORY,
            ),
        )
        self.assert_fatal_event(
            p.IssueCode.INVALID_ERROR_CLASSIFICATION,
            p.ErrorEvent(p.FailureClass.REQUEST_ERROR, 7, False, b"bad", b"", 0, 0, 64),
        )

    def test_status_json_is_opaque_length_delimited_and_bounded(self):
        event = p.StatusJsonEvent(99, exact_json(p.MAX_STATUS_JSON_BYTES))
        self.assertEqual(decode_event(native_peer.serialize_event(event)), event)
        self.assert_fatal_event(p.IssueCode.LIMIT_EXCEEDED, p.StatusJsonEvent(99, b""))
        # One byte past the limit is refused at the header, before its payload.
        header = native_peer.serialize_event(p.StatusJsonEvent(99, b"{}"))[
            : p.FRAME_HEADER_BYTES
        ]
        too_large = mutate_u64(header, 8, 8 + p.MAX_STATUS_JSON_BYTES + 1)
        issue = parser_issue(too_large)
        self.assertEqual(issue.failure_class, p.FailureClass.PROTOCOL_FATAL)
        self.assertEqual(issue.code, p.IssueCode.FRAME_TOO_LARGE)

    def test_failure_taxonomy(self):
        errors = (
            p.ErrorEvent(
                p.FailureClass.REQUEST_ERROR,
                5,
                True,
                b"busy",
                b"retry this request",
            ),
            p.ErrorEvent(
                p.FailureClass.REQUEST_ERROR,
                5,
                False,
                b"capacity_exhausted",
                b"does not fit alone",
                0,
                p.CapacityLimit.MEMORY,
                4080,
            ),
            p.ErrorEvent(
                p.FailureClass.ENGINE_UNHEALTHY,
                0,
                False,
                b"metal_error",
                b"replace engine",
            ),
            p.ErrorEvent(
                p.FailureClass.PROTOCOL_FATAL,
                0,
                False,
                b"framing_error",
                b"close stream",
            ),
        )
        for expected in errors:
            self.assertEqual(
                decode_event(native_peer.serialize_event(expected)), expected
            )

        invalid = replace(
            example_request(),
            sampling=p.SamplingParameters(0.8, 0.0, 32),
        )
        self.assert_protocol_error(
            p.FailureClass.REQUEST_ERROR,
            p.IssueCode.INVALID_SAMPLING,
            lambda: p.serialize_message(invalid),
        )
        self.assert_fatal_event(
            p.IssueCode.INVALID_COUNT, p.ReadyEvent(0, 4096, False, 64, 9, (1,))
        )
        self.assert_fatal_event(
            p.IssueCode.INVALID_ENUM_VALUE, p.ReadyEvent(4, 4096, 2, 64, 9, (1,))
        )
        # A mask request's tokens are a tree: a parent each, the first the
        # root, and every other one's before it.
        for parents in ((0, 0), (p.NO_PARENT, 1), (p.NO_PARENT, p.NO_PARENT)):
            with self.subTest(parents=parents):
                self.assert_fatal_event(
                    p.IssueCode.INVALID_CONSTRAINT,
                    p.MaskRequestEvent(8, 1, 4, (101, 102), parents),
                )
        self.assert_fatal_event(
            p.IssueCode.INVALID_PAYLOAD_LENGTH,
            p.MaskRequestEvent(8, 1, 4, (101, 102), (p.NO_PARENT,)),
        )

    def test_unnamed_request_failures_are_fatal(self):
        """A client frame's failure is its request's error only when the
        frame names the request; one that names none fails the stream, as
        the engine classifies it (protocol_test.cpp)."""
        for message, code, failure_class in (
            (
                replace(example_request(), request_id=0),
                p.IssueCode.INVALID_REQUEST_ID,
                p.FailureClass.PROTOCOL_FATAL,
            ),
            (
                replace(example_request(), request_id=-1),
                p.IssueCode.INVALID_REQUEST_ID,
                p.FailureClass.PROTOCOL_FATAL,
            ),
            (
                p.CancelFrame(0),
                p.IssueCode.INVALID_REQUEST_ID,
                p.FailureClass.PROTOCOL_FATAL,
            ),
            (
                p.StopFrame(0),
                p.IssueCode.INVALID_REQUEST_ID,
                p.FailureClass.PROTOCOL_FATAL,
            ),
            (
                p.MaskResponseFrame(0, 7, bytes(4), ()),
                p.IssueCode.INVALID_REQUEST_ID,
                p.FailureClass.PROTOCOL_FATAL,
            ),
            (
                p.MaskResponseFrame(91, 0, bytes(4), ()),
                p.IssueCode.INVALID_REQUEST_ID,
                p.FailureClass.REQUEST_ERROR,
            ),
            (
                p.StatusRequestFrame(-1),
                p.IssueCode.INTEGER_OVERFLOW,
                p.FailureClass.PROTOCOL_FATAL,
            ),
        ):
            with self.subTest(message=message):
                issue = self.assert_protocol_error(
                    failure_class,
                    code,
                    lambda message=message: p.serialize_message(message),
                )
                self.assertEqual(
                    issue.request_id,
                    91 if failure_class is p.FailureClass.REQUEST_ERROR else 0,
                )

    def test_overflow_lengths_fail_before_allocation(self):
        valid = native_peer.serialize_event(engine_events()["tokens"])
        claimed = struct.unpack_from("<Q", valid, 8)[0]
        issue = parser_issue(mutate_u64(valid, 8, claimed + 1))
        self.assertEqual(issue.failure_class, p.FailureClass.PROTOCOL_FATAL)
        self.assertEqual(issue.code, p.IssueCode.TRUNCATED_FRAME)

        enormous = mutate_u64(valid, 8, 0xFFFFFFFFFFFFFFFF)
        issue = parser_issue(enormous[: p.FRAME_HEADER_BYTES])
        self.assertEqual(issue.code, p.IssueCode.FRAME_TOO_LARGE)

        # A request past the frame limit is that request's error, found
        # before its frame is allocated.
        with mock.patch.object(p, "MAX_FRAME_PAYLOAD_BYTES", 1024):
            issue = self.assert_protocol_error(
                p.FailureClass.REQUEST_ERROR,
                p.IssueCode.FRAME_TOO_LARGE,
                lambda: p.serialize_message(
                    replace(example_request(), prompt_tokens=array("I", (7,) * 300))
                ),
            )
        self.assertEqual(issue.request_id, example_request().request_id)

    def test_random_malformed_inputs_and_valid_frame_mutations_do_not_crash(self):
        random_source = random.Random(0x5EED1234)
        for _ in range(3000):
            data = random_source.randbytes(random_source.randrange(257))
            parser = p.FrameParser()
            offset = 0
            steps = 0
            failed = False
            while offset < len(data) and not failed:
                size = min(random_source.randrange(1, 32), len(data) - offset)
                step = parser.consume(memoryview(data)[offset : offset + size])
                self.assertLessEqual(step.consumed_bytes, size)
                failed = step.issue is not None
                self.assertTrue(step.consumed_bytes or failed)
                offset += step.consumed_bytes
                if step.frame:
                    try:
                        p.decode_frame(step.frame)
                    except p.ProtocolError:
                        pass
                steps += 1
                self.assertLess(steps, 1024)
            if not failed:
                parser.finish()

        valid = native_peer.serialize_event(engine_events()["done_scored"])
        for _ in range(2000):
            mutated = bytearray(valid)
            for _ in range(random_source.randrange(1, 5)):
                mutated[random_source.randrange(len(mutated))] = (
                    random_source.randrange(256)
                )
            parser = p.FrameParser()
            offset = 0
            failed = False
            while offset < len(mutated) and not failed:
                step = parser.consume(memoryview(mutated)[offset:])
                failed = step.issue is not None
                self.assertTrue(step.consumed_bytes or failed)
                offset += step.consumed_bytes
                if step.frame:
                    try:
                        p.decode_frame(step.frame)
                    except p.ProtocolError:
                        pass
            if not failed:
                parser.finish()


if __name__ == "__main__":
    unittest.main()
