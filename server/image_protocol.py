"""The server's side of the image engine's stream.

It encodes client frames and decodes the image engine's events;
``runtime/video/protocol/ImageProtocol.*`` does the reverse.
``dev/tests/engine/image_protocol_golden.txt`` pins the bytes both sides
agree on.

The image engine speaks the video stream (server/video_protocol.py): the same
magic and version, and three frame types of its own, ImageRequest,
ImageReady and ImageOutput. Its progress is the video stream's
VideoProgress, and Cancel, Error and StartFailed are the engine protocol's
payloads, as in the video stream. The video codec does not know the image
types and the image codec does not know the video ones, so a frame sent to
the other engine, or an event of the other engine, fails at its header as
an unknown frame type.
"""

from __future__ import annotations

import array
import struct
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from enum import IntEnum
from typing import TypeAlias

from . import protocol
from . import video_protocol as video
from .protocol import (
    FRAME_HEADER_BYTES,
    MAX_ERROR_STRING_BYTES,
    MAX_FRAME_PAYLOAD_BYTES,
    MAX_PROMPT_TOKENS,
    CancelFrame,
    ErrorEvent,
    FailureClass,
    IssueCode,
    ParseStep,
    ProtocolError,
    ProtocolIssue,
    StartFailedEvent,
)
from .video_protocol import VIDEO_PROTOCOL_VERSION, VideoProgressEvent, valid_dit_name

# The video stream's header (video_protocol): magic, version, type, payload
# length.
_MAGIC = b"SPLV"
_HEADER = struct.Struct("<4sHHQ")
_HEADER_START = struct.Struct("<4sH")
# The references an ImageReady may announce at most (the model card's 16).
MAX_IMAGE_REFERENCES = 16
# The largest canvas an ImageReady may announce, in pixels, which bounds an
# ImageOutput's payload: 60 MB of RGB at 20 MP.
MAX_IMAGE_CANVAS_PIXELS = 20_000_000

# The last field is the reference count, 0: the engine takes no references.
_IMAGE_REQUEST = struct.Struct("<QBBIIIQII")
# Concurrent requests, prompt tokens, canvas side, references, canvas pixels.
_IMAGE_READY = struct.Struct("<IIIIQ")
_VIDEO_PROGRESS = struct.Struct("<QBIIQQ")
_IMAGE_OUTPUT = struct.Struct("<QIIQB")
# The engine protocol's fixed parts of Cancel, Error and StartFailed
# (server/protocol.py), which bound their frames here.
_CANCEL_BYTES = 8
_ERROR_FIXED_BYTES = 27
_START_FAILED_FIXED_BYTES = 26

assert _HEADER.size == FRAME_HEADER_BYTES
assert _IMAGE_REQUEST.size == 38
assert _IMAGE_READY.size == 24
assert _VIDEO_PROGRESS.size == 33
assert _IMAGE_OUTPUT.size == 25
assert _IMAGE_OUTPUT.size + 3 * MAX_IMAGE_CANVAS_PIXELS <= MAX_FRAME_PAYLOAD_BYTES


# A type the video stream also has keeps its id and its payload.
class ImageFrameType(IntEnum):
    CANCEL = 0x0002
    IMAGE_REQUEST = 0x0008

    ERROR = 0x0105
    START_FAILED = 0x0109
    VIDEO_PROGRESS = 0x010B
    IMAGE_READY = 0x010E
    IMAGE_OUTPUT = 0x010F


assert ImageFrameType.CANCEL == video.VideoFrameType.CANCEL
assert ImageFrameType.ERROR == video.VideoFrameType.ERROR
assert ImageFrameType.START_FAILED == video.VideoFrameType.START_FAILED
assert ImageFrameType.VIDEO_PROGRESS == video.VideoFrameType.VIDEO_PROGRESS
# The image types are none of the video stream's.
assert not {
    ImageFrameType.IMAGE_REQUEST,
    ImageFrameType.IMAGE_READY,
    ImageFrameType.IMAGE_OUTPUT,
} & set(video.VideoFrameType._value2member_map_)

# The frame types the image engine sends; the others are the server's.
_EVENT_TYPES = frozenset(
    {
        ImageFrameType.ERROR,
        ImageFrameType.START_FAILED,
        ImageFrameType.VIDEO_PROGRESS,
        ImageFrameType.IMAGE_READY,
        ImageFrameType.IMAGE_OUTPUT,
    }
)


class ImageOutputFormat(IntEnum):
    RGB8 = 0


@dataclass(slots=True, frozen=True)
class ImageRequestFrame:
    """One image of an image model, of a prompt of the text encoder's token
    ids, on a canvas of width x height (multiples of 32). Answered by
    VideoProgressEvents, then the image's ImageOutputEvent, or an
    ErrorEvent."""

    request_id: int
    # The DiT's name (valid_dit_name): its weights' dit-<name>/.
    dit: str
    width: int
    height: int
    # Denoising steps: 0 for the DiT's own.
    steps: int
    seed: int
    prompt_tokens: tuple[int, ...]
    # Reserved: 0.
    flags: int = 0


@dataclass(slots=True, frozen=True)
class ImageReadyEvent:
    """Sent once the image engine takes requests; a start that fails sends a
    StartFailedEvent instead. Its bounds are the engine's: a presentation's
    tokens, a canvas's side and pixels, and the references a request takes
    (0 before editing)."""

    max_concurrent_requests: int
    max_prompt_tokens: int
    max_canvas_side: int
    max_references: int
    max_canvas_pixels: int


@dataclass(slots=True, frozen=True)
class ImageOutputEvent:
    """The decoded canvas of the request, which ends it: uint8 RGB
    [height][width][3]."""

    request_id: int
    width: int
    height: int
    # From the request's arrival.
    wall_micros: int
    format: ImageOutputFormat
    pixels: bytes = dataclass_field(repr=False)


ClientMessage: TypeAlias = ImageRequestFrame | CancelFrame
ImageEvent: TypeAlias = (
    ImageReadyEvent
    | VideoProgressEvent
    | ImageOutputEvent
    | ErrorEvent
    | StartFailedEvent
)


@dataclass(slots=True, frozen=True)
class Frame:
    type: ImageFrameType
    payload: bytes


def _issue(
    failure_class: FailureClass, code: IssueCode, message: str, request_id: int = 0
) -> ProtocolIssue:
    return ProtocolIssue(failure_class, code, request_id, message)


def _fail(
    failure_class: FailureClass, code: IssueCode, message: str, request_id: int = 0
) -> None:
    raise ProtocolError(_issue(failure_class, code, message, request_id))


def _fatal(code: IssueCode, message: str, request_id: int = 0) -> None:
    """An event that breaks the protocol: the stream is not trusted."""
    _fail(FailureClass.PROTOCOL_FATAL, code, message, request_id)


def _fail_request(code: IssueCode, message: str, request_id: int = 0) -> None:
    """A client frame's failure fails the request it names; one that names
    none fails the stream, as the engine classifies it."""
    _fail(
        FailureClass.REQUEST_ERROR if request_id else FailureClass.PROTOCOL_FATAL,
        code,
        message,
        request_id,
    )


def _allocation_issue(message: str) -> ProtocolIssue:
    return _issue(FailureClass.ENGINE_UNHEALTHY, IssueCode.ALLOCATION_FAILURE, message)


def _integer(value: object, maximum: int, label: str) -> int:
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError(f"{label} must be an integer in [0, {maximum}]")
    return value


def _u8(value: object, label: str) -> int:
    return _integer(value, 0xFF, label)


def _u32(value: object, label: str) -> int:
    return _integer(value, 0xFFFFFFFF, label)


def _u64(value: object, label: str) -> int:
    return _integer(value, 0xFFFFFFFFFFFFFFFF, label)


def _words(values: object, label: str) -> array.array:
    """A tuple of uint32 words as an array, laid out as the frame carries them."""
    if type(values) is not tuple:
        raise ValueError(f"{label} must be a tuple of uint32 values")
    if set(map(type, values)) == {int}:
        try:
            return array.array("I", values)
        except OverflowError:
            pass
    return array.array("I", (_u32(value, f"{label} element") for value in values))


def _payload_bounds(frame_type: ImageFrameType) -> tuple[int, int]:
    match frame_type:
        case ImageFrameType.IMAGE_REQUEST:
            bounds = (_IMAGE_REQUEST.size, MAX_FRAME_PAYLOAD_BYTES)
        case ImageFrameType.CANCEL:
            bounds = (_CANCEL_BYTES, _CANCEL_BYTES)
        case ImageFrameType.IMAGE_READY:
            bounds = (_IMAGE_READY.size, _IMAGE_READY.size)
        case ImageFrameType.VIDEO_PROGRESS:
            bounds = (_VIDEO_PROGRESS.size, _VIDEO_PROGRESS.size)
        case ImageFrameType.IMAGE_OUTPUT:
            bounds = (
                _IMAGE_OUTPUT.size,
                _IMAGE_OUTPUT.size + 3 * MAX_IMAGE_CANVAS_PIXELS,
            )
        case ImageFrameType.ERROR:
            bounds = (
                _ERROR_FIXED_BYTES,
                _ERROR_FIXED_BYTES + MAX_ERROR_STRING_BYTES * 2,
            )
        case ImageFrameType.START_FAILED:
            bounds = (
                _START_FAILED_FIXED_BYTES,
                _START_FAILED_FIXED_BYTES + MAX_ERROR_STRING_BYTES,
            )
    return bounds[0], min(bounds[1], MAX_FRAME_PAYLOAD_BYTES)


def _payload_length_issue(
    frame_type: ImageFrameType, payload_bytes: int
) -> ProtocolIssue | None:
    minimum, maximum = _payload_bounds(frame_type)
    name = frame_type.name.lower()
    if payload_bytes > maximum:
        return _issue(
            FailureClass.PROTOCOL_FATAL,
            IssueCode.FRAME_TOO_LARGE,
            f"{name} payload length {payload_bytes} exceeds its safe limit {maximum}",
        )
    if payload_bytes < minimum:
        return _issue(
            FailureClass.PROTOCOL_FATAL,
            IssueCode.INVALID_PAYLOAD_LENGTH,
            f"{name} payload length {payload_bytes} is below its required minimum "
            f"{minimum}",
        )
    return None


def _frame(frame_type: ImageFrameType, payload_bytes: int) -> bytearray:
    """A frame's header, in a buffer sized for the payload written after it."""
    frame = bytearray(FRAME_HEADER_BYTES + payload_bytes)
    _HEADER.pack_into(
        frame, 0, _MAGIC, VIDEO_PROTOCOL_VERSION, int(frame_type), payload_bytes
    )
    return frame


def _image_headed(frame: bytearray) -> bytearray:
    """An engine protocol frame, its type and payload kept, under the video
    stream's magic and version."""
    _HEADER_START.pack_into(frame, 0, _MAGIC, VIDEO_PROTOCOL_VERSION)
    return frame


def _image_request_frame(request: ImageRequestFrame) -> bytearray:
    try:
        request_id = _u64(request.request_id, "image request id")
        if not request_id:
            raise ValueError("image request id must be non-zero")
    except ValueError as error:
        _fail_request(IssueCode.INVALID_REQUEST_ID, str(error))
    try:
        if not valid_dit_name(request.dit):
            raise ValueError(
                "image DiT name is 1 to 64 of a-z, 0-9, '.', '_' and '-', without '..'"
            )
        dit = request.dit.encode()
        if _u8(request.flags, "image request flags"):
            raise ValueError(
                "image request flags must be 0: the image protocol defines none"
            )
        width = _u32(request.width, "image width")
        height = _u32(request.height, "image height")
        steps = _u32(request.steps, "image steps")
        seed = _u64(request.seed, "image seed")
        tokens = _words(request.prompt_tokens, "prompt tokens")
    except ValueError as error:
        _fail_request(IssueCode.INVALID_ENUM_VALUE, str(error), request_id)
    if not width or not height:
        _fail_request(
            IssueCode.INVALID_COUNT,
            "an image request needs a width and a height",
            request_id,
        )
    if not tokens or len(tokens) > MAX_PROMPT_TOKENS:
        _fail_request(
            IssueCode.LIMIT_EXCEEDED,
            "an image prompt holds 1 token or more, within the prompt limit",
            request_id,
        )
    payload_bytes = _IMAGE_REQUEST.size + len(dit) + 4 * len(tokens)
    if issue := _payload_length_issue(ImageFrameType.IMAGE_REQUEST, payload_bytes):
        _fail_request(issue.code, issue.message, request_id)
    frame = _frame(ImageFrameType.IMAGE_REQUEST, payload_bytes)
    _IMAGE_REQUEST.pack_into(
        frame,
        FRAME_HEADER_BYTES,
        request_id,
        len(dit),
        0,
        width,
        height,
        steps,
        seed,
        len(tokens),
        0,
    )
    at = FRAME_HEADER_BYTES + _IMAGE_REQUEST.size
    frame[at : at + len(dit)] = dit
    at += len(dit)
    frame[at : at + 4 * len(tokens)] = memoryview(tokens).cast("B")
    return frame


def serialize_message(message: ClientMessage) -> bytearray:
    """Validate and serialize one client message as a whole frame, built in
    one buffer. A Cancel is the engine protocol's (protocol.serialize_message)
    under the video stream's header."""
    try:
        if isinstance(message, ImageRequestFrame):
            return _image_request_frame(message)
        if isinstance(message, CancelFrame):
            return _image_headed(protocol.serialize_message(message))
    except MemoryError as error:
        raise ProtocolError(
            _allocation_issue("allocation failed while serializing a client frame")
        ) from error
    _fail(
        FailureClass.PROTOCOL_FATAL,
        IssueCode.UNKNOWN_FRAME_TYPE,
        "message is not an image protocol client message",
    )


def _checked_frame(frame: Frame) -> tuple[ImageFrameType, bytes]:
    try:
        frame_type = ImageFrameType(frame.type)
    except (TypeError, ValueError) as error:
        raise ProtocolError(
            _issue(
                FailureClass.PROTOCOL_FATAL,
                IssueCode.UNKNOWN_FRAME_TYPE,
                "frame type is not defined by image protocol",
            )
        ) from error
    if type(frame.payload) is not bytes:
        _fatal(IssueCode.INVALID_PAYLOAD_LENGTH, "frame payload must be bytes")
    if issue := _payload_length_issue(frame_type, len(frame.payload)):
        raise ProtocolError(issue)
    return frame_type, frame.payload


def _decode_event(frame: Frame) -> ImageEvent:
    frame_type, payload = _checked_frame(frame)
    if frame_type in (ImageFrameType.ERROR, ImageFrameType.START_FAILED):
        # The engine protocol's payloads, which its codec checks.
        return protocol.decode_frame(
            protocol.Frame(protocol.FrameType(frame_type), payload)
        )
    if frame_type is ImageFrameType.VIDEO_PROGRESS:
        # The video stream's payload, which its codec checks.
        return video.decode_frame(
            video.Frame(video.VideoFrameType.VIDEO_PROGRESS, payload)
        )
    if frame_type is ImageFrameType.IMAGE_READY:
        concurrent, tokens, side, references, pixels = _IMAGE_READY.unpack(payload)
        if not concurrent or not tokens or not side or not pixels:
            _fatal(
                IssueCode.INVALID_COUNT,
                "image ready capacities but its references must be non-zero",
            )
        if references > MAX_IMAGE_REFERENCES or pixels > MAX_IMAGE_CANVAS_PIXELS:
            _fatal(
                IssueCode.LIMIT_EXCEEDED,
                f"image ready announces at most {MAX_IMAGE_REFERENCES} references "
                f"and {MAX_IMAGE_CANVAS_PIXELS} canvas pixels",
            )
        return ImageReadyEvent(concurrent, tokens, side, references, pixels)
    if frame_type is ImageFrameType.IMAGE_OUTPUT:
        request_id, width, height, wall, fmt = _IMAGE_OUTPUT.unpack_from(payload)
        if not request_id or fmt not in ImageOutputFormat._value2member_map_:
            _fatal(
                IssueCode.INVALID_ENUM_VALUE,
                "image output request id or format is invalid",
                request_id,
            )
        pixels = payload[_IMAGE_OUTPUT.size :]
        if not width or not height or len(pixels) != width * height * 3:
            _fatal(
                IssueCode.INVALID_COUNT,
                "image output must hold height x width x 3 bytes",
                request_id,
            )
        return ImageOutputEvent(
            request_id, width, height, wall, ImageOutputFormat(fmt), pixels
        )
    _fatal(IssueCode.UNKNOWN_FRAME_TYPE, "frame type is not an image protocol event")


def decode_frame(frame: Frame) -> ImageEvent:
    """Decode and strictly validate one image engine event."""

    try:
        return _decode_event(frame)
    except MemoryError as error:
        raise ProtocolError(
            _allocation_issue("allocation failed while decoding protocol message")
        ) from error


class ImageFrameParser:
    """Incremental, one-frame-at-a-time parser of image engine events, as
    video_protocol.FrameParser is: a client frame type or a video engine
    event is an unknown frame type, and an engine protocol frame has bad
    magic."""

    def __init__(self):
        self._header = bytearray()
        self._reading_payload = False
        self._current_type = ImageFrameType.IMAGE_READY
        self._expected_payload_bytes = 0
        self._payload = bytearray()
        self._terminal_issue: ProtocolIssue | None = None

    def _fail(self, consumed: int, issue: ProtocolIssue) -> ParseStep:
        self._terminal_issue = issue
        return ParseStep(consumed, issue=issue)

    def _reset_current_frame(self) -> None:
        self._header.clear()
        self._reading_payload = False
        self._expected_payload_bytes = 0
        self._payload.clear()

    def _parse_header(self) -> ProtocolIssue | None:
        magic, version, raw_type, payload_bytes = _HEADER.unpack(self._header)
        if magic != _MAGIC:
            return _issue(
                FailureClass.PROTOCOL_FATAL,
                IssueCode.BAD_MAGIC,
                "frame magic is not SPLV",
            )
        if version != VIDEO_PROTOCOL_VERSION:
            return _issue(
                FailureClass.PROTOCOL_FATAL,
                IssueCode.UNSUPPORTED_VERSION,
                "unsupported video protocol version",
            )
        if raw_type not in _EVENT_TYPES:
            return _issue(
                FailureClass.PROTOCOL_FATAL,
                IssueCode.UNKNOWN_FRAME_TYPE,
                "frame type is not an image protocol event",
            )
        self._current_type = ImageFrameType(raw_type)
        if issue := _payload_length_issue(self._current_type, payload_bytes):
            return issue
        self._expected_payload_bytes = payload_bytes
        self._payload.clear()
        self._reading_payload = True
        return None

    def consume(self, data: bytes | bytearray | memoryview) -> ParseStep:
        """Consume up to one frame and report exactly how many bytes were used."""

        if self._terminal_issue:
            raise RuntimeError("frame parser used after it failed")
        try:
            view = memoryview(data).cast("B")
        except (TypeError, ValueError) as error:
            return self._fail(
                0,
                _issue(
                    FailureClass.PROTOCOL_FATAL,
                    IssueCode.INVALID_PAYLOAD_LENGTH,
                    f"parser input must be a contiguous byte buffer: {error}",
                ),
            )

        consumed = 0
        while consumed < len(view):
            if not self._reading_payload:
                count = min(
                    FRAME_HEADER_BYTES - len(self._header), len(view) - consumed
                )
                self._header.extend(view[consumed : consumed + count])
                consumed += count
                if len(self._header) < FRAME_HEADER_BYTES:
                    return ParseStep(consumed)
                if issue := self._parse_header():
                    return self._fail(consumed, issue)

            needed = self._expected_payload_bytes - len(self._payload)
            count = min(needed, len(view) - consumed)
            try:
                self._payload.extend(view[consumed : consumed + count])
            except MemoryError:
                return self._fail(
                    consumed,
                    _allocation_issue(
                        "allocation failed while receiving frame payload"
                    ),
                )
            consumed += count
            if len(self._payload) == self._expected_payload_bytes:
                try:
                    payload = bytes(self._payload)
                except MemoryError:
                    return self._fail(
                        consumed,
                        _allocation_issue(
                            "allocation failed while publishing frame payload"
                        ),
                    )
                frame = Frame(self._current_type, payload)
                self._reset_current_frame()
                return ParseStep(consumed, frame)
        return ParseStep(consumed)

    def finish(self) -> ProtocolIssue | None:
        """Finish EOF processing, making any partial frame terminally fatal."""

        if self._terminal_issue:
            raise RuntimeError("frame parser used after it failed")
        if not self._header and not self._reading_payload:
            return None
        if not self._reading_payload:
            message = (
                f"stream ended after {len(self._header)} of "
                f"{FRAME_HEADER_BYTES} frame-header bytes"
            )
        else:
            message = (
                f"stream ended after {len(self._payload)} of "
                f"{self._expected_payload_bytes} "
                f"{self._current_type.name.lower()} payload bytes"
            )
        self._terminal_issue = _issue(
            FailureClass.PROTOCOL_FATAL, IssueCode.TRUNCATED_FRAME, message
        )
        return self._terminal_issue
