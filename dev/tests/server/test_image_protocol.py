"""The image engine's stream as the server writes and reads it
(server/image_protocol.py): the golden bytes the engine's codec agrees on
(dev/tests/engine/image_protocol_golden.txt), each frame's rules, the
parser's failures, and the refusals between the image and the video
codecs."""

import hashlib
import struct
import unittest
from dataclasses import replace
from pathlib import Path

from dev.tests import image_peer, video_peer
from dev.tests.server import test_video_protocol
from server import image_protocol as i
from server import protocol
from server import video_protocol as v

ROOT = Path(__file__).parents[3]
GOLDEN = ROOT / "dev/tests/engine/image_protocol_golden.txt"
VIDEO_GOLDEN = ROOT / "dev/tests/engine/video_protocol_golden.txt"
# The video golden file's SHA-256: the image frames leave it as it is.
VIDEO_GOLDEN_SHA256 = "f674cb1b968cc410037033b4b2fb652340d7ca319239ddc097ae8a78c686327f"

# 2048x2048, the DiT's steps, seed 42.
IMAGE_REQUEST = i.ImageRequestFrame(92, "image-int8-6", 2048, 2048, 0, 42, (5, 6, 7))


def client_messages():
    return {"image_request": IMAGE_REQUEST}


def engine_events():
    return {
        "image_ready": i.ImageReadyEvent(1, 32768, 8192, 16, 20_000_000),
        "image_output": i.ImageOutputEvent(
            92, 2, 1, 1_234_567, i.ImageOutputFormat.RGB8, bytes(range(6))
        ),
    }


def read_golden(path=GOLDEN):
    golden = {}
    for line in path.read_text().splitlines():
        if line and not line.startswith("#"):
            name, data = line.split()
            golden[name] = bytes.fromhex(data)
    return golden


def parse_all(data, parser=None):
    parser = parser or i.ImageFrameParser()
    frames = []
    offset = 0
    while offset < len(data):
        step = parser.consume(memoryview(data)[offset:])
        if step.issue:
            raise protocol.ProtocolError(step.issue)
        if not step.consumed_bytes:
            raise AssertionError("parser made no progress")
        offset += step.consumed_bytes
        if step.frame:
            frames.append(step.frame)
    if issue := parser.finish():
        raise protocol.ProtocolError(issue)
    return frames


def parser_issue(data, parser=None):
    return test_video_protocol.parser_issue(data, parser or i.ImageFrameParser())


def decode_event(data):
    """The server's view of one event the image engine wrote."""
    (frame,) = parse_all(data)
    return i.decode_frame(frame)


def mutate(data, offset, code, value):
    result = bytearray(data)
    struct.pack_into(code, result, offset, value)
    return bytes(result)


class ImageProtocolTests(unittest.TestCase):
    def assert_protocol_error(self, failure_class, code, callback):
        with self.assertRaises(protocol.ProtocolError) as caught:
            callback()
        self.assertEqual(caught.exception.issue.failure_class, failure_class)
        self.assertEqual(caught.exception.issue.code, code)
        return caught.exception.issue

    def assert_fatal_event(self, code, event):
        return self.assert_protocol_error(
            protocol.FailureClass.PROTOCOL_FATAL,
            code,
            lambda: decode_event(image_peer.serialize_event(event)),
        )

    def test_client_frames_match_golden(self):
        golden = read_golden()
        for name, message in client_messages().items():
            with self.subTest(name=name):
                self.assertEqual(i.serialize_message(message).hex(), golden[name].hex())
                ((read, _),) = image_peer.ClientFrameReader().feed(golden[name])
                self.assertEqual(read, message)

    def test_events_decode_from_golden(self):
        golden = read_golden()
        self.assertEqual(set(golden), {*client_messages(), *engine_events()})
        for name, event in engine_events().items():
            with self.subTest(name=name):
                self.assertEqual(decode_event(golden[name]), event)
                self.assertEqual(image_peer.serialize_event(event), golden[name])

    def test_the_video_golden_file_is_unchanged(self):
        digest = hashlib.sha256(VIDEO_GOLDEN.read_bytes()).hexdigest()
        self.assertEqual(digest, VIDEO_GOLDEN_SHA256)

    def test_the_video_streams_shared_frames_are_the_image_streams(self):
        """Cancel is the video stream's bytes; VideoProgress, Error and
        StartFailed of the video golden decode in the image stream to the
        same events."""
        video = read_golden(VIDEO_GOLDEN)
        self.assertEqual(
            bytes(i.serialize_message(protocol.CancelFrame(92))), video["cancel"]
        )
        events = test_video_protocol.engine_events()
        for name in ("video_progress", "error_request", "error_engine", "start_failed"):
            with self.subTest(name=name):
                self.assertEqual(decode_event(video[name]), events[name])
                self.assertEqual(image_peer.serialize_event(events[name]), video[name])

    def test_the_video_codec_refuses_image_frames(self):
        """A video server reading an image engine, or a video engine sent an
        image request, fails at the header as an unknown frame type."""
        golden = read_golden()
        for name in ("image_ready", "image_output", "image_request"):
            with self.subTest(name=name):
                issue = test_video_protocol.parser_issue(golden[name], v.FrameParser())
                self.assertEqual(issue.code, protocol.IssueCode.UNKNOWN_FRAME_TYPE)
                self.assertEqual(
                    issue.failure_class, protocol.FailureClass.PROTOCOL_FATAL
                )
        for frame_type in (0x0008, 0x010E, 0x010F):
            with self.subTest(frame_type=frame_type):
                self.assert_protocol_error(
                    protocol.FailureClass.PROTOCOL_FATAL,
                    protocol.IssueCode.UNKNOWN_FRAME_TYPE,
                    lambda: v.decode_frame(v.Frame(frame_type, bytes(64))),
                )
        self.assert_protocol_error(
            protocol.FailureClass.PROTOCOL_FATAL,
            protocol.IssueCode.UNKNOWN_FRAME_TYPE,
            lambda: v.serialize_message(IMAGE_REQUEST),
        )

    def test_the_image_codec_refuses_video_frames(self):
        """An image server reading a video engine, or an image engine sent a
        video request, fails at the header as an unknown frame type."""
        video = read_golden(VIDEO_GOLDEN)
        for name in ("video_ready", "video_output", "video_request"):
            with self.subTest(name=name):
                issue = parser_issue(video[name])
                self.assertEqual(issue.code, protocol.IssueCode.UNKNOWN_FRAME_TYPE)
        for frame_type in (0x0007, 0x010C, 0x010D):
            with self.subTest(frame_type=frame_type):
                self.assert_protocol_error(
                    protocol.FailureClass.PROTOCOL_FATAL,
                    protocol.IssueCode.UNKNOWN_FRAME_TYPE,
                    lambda: i.decode_frame(i.Frame(frame_type, bytes(64))),
                )
        self.assert_protocol_error(
            protocol.FailureClass.PROTOCOL_FATAL,
            protocol.IssueCode.UNKNOWN_FRAME_TYPE,
            lambda: i.serialize_message(test_video_protocol.VIDEO_REQUEST),
        )
        with self.assertRaises(ValueError):
            image_peer.decode_client_frame(0x0007, b"")
        with self.assertRaises(ValueError):
            video_peer.decode_client_frame(0x0008, b"")

    def test_image_requests_are_validated(self):
        for code, change in (
            (protocol.IssueCode.LIMIT_EXCEEDED, {"prompt_tokens": ()}),
            (protocol.IssueCode.INVALID_COUNT, {"width": 0}),
            (protocol.IssueCode.INVALID_COUNT, {"height": 0}),
            (protocol.IssueCode.INVALID_ENUM_VALUE, {"flags": 1}),
            (protocol.IssueCode.INVALID_ENUM_VALUE, {"dit": ""}),
            (protocol.IssueCode.INVALID_ENUM_VALUE, {"dit": "Image"}),
            (protocol.IssueCode.INVALID_ENUM_VALUE, {"seed": 2**64}),
            (protocol.IssueCode.INVALID_ENUM_VALUE, {"prompt_tokens": (2**32,)}),
        ):
            with self.subTest(change=change):
                invalid = replace(IMAGE_REQUEST, **change)
                self.assert_protocol_error(protocol.FailureClass.REQUEST_ERROR, code,
                                           lambda: i.serialize_message(invalid))  # fmt: skip
        # Without its id, a request's failure fails the stream.
        self.assert_protocol_error(
            protocol.FailureClass.PROTOCOL_FATAL,
            protocol.IssueCode.INVALID_REQUEST_ID,
            lambda: i.serialize_message(replace(IMAGE_REQUEST, request_id=0)),
        )
        self.assert_protocol_error(
            protocol.FailureClass.PROTOCOL_FATAL,
            protocol.IssueCode.UNKNOWN_FRAME_TYPE,
            lambda: i.serialize_message(protocol.StopFrame(92)),
        )

    def test_image_events_are_validated(self):
        ready = engine_events()["image_ready"]
        output = engine_events()["image_output"]
        for code, event in (
            (protocol.IssueCode.INVALID_COUNT, replace(ready, max_prompt_tokens=0)),
            (protocol.IssueCode.INVALID_COUNT, replace(ready, max_canvas_side=0)),
            (protocol.IssueCode.INVALID_COUNT, replace(ready, max_canvas_pixels=0)),
            (protocol.IssueCode.LIMIT_EXCEEDED, replace(ready, max_references=17)),
            (protocol.IssueCode.LIMIT_EXCEEDED,
             replace(ready, max_canvas_pixels=i.MAX_IMAGE_CANVAS_PIXELS + 1)),
            (protocol.IssueCode.INVALID_COUNT, replace(output, pixels=bytes(5))),
            (protocol.IssueCode.INVALID_COUNT, replace(output, width=0, pixels=b"")),
            (protocol.IssueCode.INVALID_ENUM_VALUE, replace(output, format=1)),
            (protocol.IssueCode.INVALID_ENUM_VALUE, replace(output, request_id=0)),
            (protocol.IssueCode.INVALID_COUNT,
             v.VideoProgressEvent(92, v.VideoPhase.DENOISE, 7, 6, 0, 0)),
        ):  # fmt: skip
            with self.subTest(event=event):
                self.assert_fatal_event(code, event)
        # A stage 1 engine announces no references.
        stage1 = replace(ready, max_references=0)
        self.assertEqual(decode_event(image_peer.serialize_event(stage1)), stage1)

    def test_payload_bounds(self):
        """An image request's bound is the frame cap; an output's, three
        bytes per pixel of the largest canvas."""
        self.assertEqual(
            i._payload_bounds(i.ImageFrameType.IMAGE_REQUEST), (38, 256 << 20)
        )
        self.assertEqual(
            i._payload_bounds(i.ImageFrameType.IMAGE_OUTPUT), (25, 25 + 60_000_000)
        )
        self.assertEqual(i._payload_bounds(i.ImageFrameType.IMAGE_READY), (24, 24))
        valid = read_golden()["image_output"]
        for code, data in (
            (protocol.IssueCode.BAD_MAGIC, b"X" + valid[1:]),
            (protocol.IssueCode.UNSUPPORTED_VERSION, mutate(valid, 4, "<H", 2)),
            (protocol.IssueCode.UNKNOWN_FRAME_TYPE, mutate(valid, 6, "<H", 0x7777)),
            # The engine never sends what the server sends.
            (protocol.IssueCode.UNKNOWN_FRAME_TYPE, mutate(valid, 6, "<H", 0x0008)),
            (protocol.IssueCode.FRAME_TOO_LARGE, mutate(valid, 8, "<Q", 25 + 60_000_001)),
            (protocol.IssueCode.INVALID_PAYLOAD_LENGTH, mutate(valid, 8, "<Q", 24)),
        ):  # fmt: skip
            with self.subTest(code=code):
                issue = parser_issue(data)
                self.assertEqual(issue.code, code)
                self.assertEqual(
                    issue.failure_class, protocol.FailureClass.PROTOCOL_FATAL
                )

    def test_truncation_at_every_boundary(self):
        data = read_golden()["image_output"]
        for cut in range(1, len(data)):
            with self.subTest(cut=cut):
                issue = parser_issue(data[:cut])
                self.assertEqual(issue.code, protocol.IssueCode.TRUNCATED_FRAME)
        self.assertIsNone(i.ImageFrameParser().finish())

    def test_events_arrive_one_after_another(self):
        golden = read_golden()
        video = read_golden(VIDEO_GOLDEN)
        stream = (
            golden["image_ready"] + video["video_progress"] + golden["image_output"]
        )
        frames = []
        parser = i.ImageFrameParser()
        for byte in stream:
            step = parser.consume(bytes((byte,)))
            self.assertEqual((step.consumed_bytes, step.issue), (1, None))
            if step.frame:
                frames.append(i.decode_frame(step.frame))
        self.assertEqual(
            frames,
            [
                engine_events()["image_ready"],
                test_video_protocol.engine_events()["video_progress"],
                engine_events()["image_output"],
            ],
        )


if __name__ == "__main__":
    unittest.main()
