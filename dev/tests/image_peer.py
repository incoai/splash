"""The image engine's side of its stream, for fake image engines and golden
tests; production is server/image_protocol.py. VideoProgress, Error and
StartFailed are the video stream's frames (video_peer)."""

import struct
from dataclasses import astuple

from dev.tests import video_peer
from server import image_protocol as wire
from server import protocol, video_protocol

_HEADER = struct.Struct("<4sHHQ")
_IMAGE_REQUEST = struct.Struct("<QBBIIIQII")
_ID = struct.Struct("<Q")


def _frame(frame_type: wire.ImageFrameType, payload: bytes) -> bytes:
    return (
        _HEADER.pack(b"SPLV", wire.VIDEO_PROTOCOL_VERSION, frame_type, len(payload))
        + payload
    )


def serialize_event(event) -> bytes:
    """Header and payload exactly as the image engine writes them, without
    validation, so fakes can send the server invalid events."""
    match event:
        case wire.ImageReadyEvent():
            return _frame(
                wire.ImageFrameType.IMAGE_READY, struct.pack("<IIIIQ", *astuple(event))
            )
        case wire.ImageOutputEvent():
            *header, pixels = astuple(event)
            return _frame(
                wire.ImageFrameType.IMAGE_OUTPUT,
                struct.pack("<QIIQB", *header) + pixels,
            )
        case (
            video_protocol.VideoProgressEvent()
            | protocol.ErrorEvent()
            | protocol.StartFailedEvent()
        ):
            return video_peer.serialize_event(event)
    raise TypeError(f"{type(event).__name__} is not an image engine event")


def _decode_image_request(payload: bytes) -> wire.ImageRequestFrame:
    number, name, flags, width, height, steps, seed, count, _ = (
        _IMAGE_REQUEST.unpack_from(payload)
    )
    at = _IMAGE_REQUEST.size + name
    dit = bytes(payload[_IMAGE_REQUEST.size : at]).decode()
    tokens = struct.unpack_from(f"<{count}I", payload, at)
    return wire.ImageRequestFrame(
        number, dit, width, height, steps, seed, tokens, flags
    )


def decode_client_frame(frame_type: int, payload: bytes) -> wire.ClientMessage:
    """One client frame's message, read as the image engine reads it but
    without checking the rules the server's encoder already enforced."""
    match frame_type:
        case wire.ImageFrameType.IMAGE_REQUEST:
            return _decode_image_request(payload)
        case wire.ImageFrameType.CANCEL:
            return protocol.CancelFrame(*_ID.unpack(payload))
    raise ValueError(f"frame type {frame_type:#06x} is not an image client frame")


class ClientFrameReader:
    """Splits the server's byte stream into image client frames."""

    def __init__(self):
        self._buffer = bytearray()

    def feed(self, data) -> list[tuple[wire.ClientMessage, bytes]]:
        """Each complete frame in what has arrived so far, as its message and
        its raw bytes."""
        self._buffer.extend(data)
        frames = []
        while len(self._buffer) >= _HEADER.size:
            magic, version, frame_type, payload_bytes = _HEADER.unpack_from(
                self._buffer
            )
            if (magic, version) != (b"SPLV", wire.VIDEO_PROTOCOL_VERSION):
                raise ValueError("image client frame header is invalid")
            end = _HEADER.size + payload_bytes
            if len(self._buffer) < end:
                break
            raw = bytes(self._buffer[:end])
            del self._buffer[:end]
            frames.append((decode_client_frame(frame_type, raw[_HEADER.size :]), raw))
        return frames
