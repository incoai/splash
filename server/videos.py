"""Decode videos into the temporal groups of frames a vision tower encodes."""

import hashlib
import os
import tempfile
import threading
import weakref
from dataclasses import dataclass, replace

from . import video_worker
from .connections import HttpAdmission
from .errors import APIError, held_on_disk, remaining_request_time, write_all
from .images import (
    MERGE,
    MUSE_PATCH,
    PreparedImage,
    base64_limit,
    data_url_header,
    decode_base64,
    digest,
    max_patches,
    nearest_grid,
)
from .lru import LRUCache

MAX_VIDEO_BYTES = 64 * 1024 * 1024
# For the frame files of all requests at once; a video past what is left gets a 503.
MAX_VIDEO_FRAME_BYTES = 16 * 1024 * 1024 * 1024
VIDEO_TYPES = {"video/mp4": ".mp4", "video/quicktime": ".mov"}


class VideoError(ValueError):
    pass


@dataclass(frozen=True)
class VideoFormat:
    """How a family's vision tower takes a video: a token is `pool` x `pool` cells of
    MERGE x MERGE patches, a group `temporal` frames."""

    fps: float
    max_frames: int
    frame_tokens: int
    patch: int
    pool: int
    temporal: int

    @property
    def cell(self) -> int:
        """The side of a frame's token in pixels."""
        return self.patch * MERGE * self.pool

    @property
    def max_pixel_bytes(self) -> int:
        """The RGB bytes of the largest video a request carries."""
        return self.max_frames * self.frame_tokens * self.cell * self.cell * 3

    def within(self, max_pixels: int) -> "VideoFormat":
        """The format under the image pixel cap, which the engine applies to frames."""
        tokens = max_patches(max_pixels) // (MERGE * self.pool) ** 2
        return replace(self, frame_tokens=min(self.frame_tokens, tokens))


# From the release's processor_config.json.
MUSE_VIDEO = VideoFormat(
    fps=2.0,
    max_frames=600,
    frame_tokens=256,
    patch=MUSE_PATCH,
    pool=2,
    temporal=2,
)


def decode_data_url(url) -> tuple[bytes, str]:
    """A video data URL's bytes and its container's file suffix."""
    if not isinstance(url, str) or not url.startswith("data:"):
        raise VideoError("only data: video URLs are supported")
    header, start = data_url_header(url)
    media_type, *options = header.removeprefix("data:").split(";")
    if "base64" not in options:
        raise VideoError("video data URLs must be base64-encoded")
    if media_type not in VIDEO_TYPES:
        raise VideoError(f"video data URLs must be one of {', '.join(VIDEO_TYPES)}")
    if len(url) - start > base64_limit(MAX_VIDEO_BYTES):
        raise VideoError("video exceeds the size limit")
    try:
        payload = decode_base64(url, start)
    except (ValueError, TypeError) as error:
        raise VideoError("video data URL is not valid base64") from error
    if len(payload) > MAX_VIDEO_BYTES:
        raise VideoError("video exceeds the size limit")
    return payload, VIDEO_TYPES[media_type]


def sample_indices(total: int, fps: float, video_format: VideoFormat) -> list[int]:
    """The frames the reference samples, in whole groups: its float64 linspace counts
    the first half from the start and the second from the end, truncated."""
    group = video_format.temporal
    count = int(total * video_format.fps / fps)
    count = min(max(group, count), video_format.max_frames, total)
    count = max(group, count // group * group)
    start, end = 0.0, float(total - 1)
    step = (end - start) / (count - 1)
    return [
        int(start + step * index)
        if index < count // 2
        else int(end - step * (count - 1 - index))
        for index in range(count)
    ]


def frame_size(height: int, width: int, video_format: VideoFormat) -> tuple[int, int]:
    """The size of each resized frame, at most frame_tokens tokens."""
    if height <= 0 or width <= 0:
        raise VideoError("video dimensions must be positive")
    cell = video_format.cell
    grid = nearest_grid(height, width, cell, video_format.frame_tokens)
    if grid is None:
        raise VideoError(
            f"video is too narrow: one row of {cell}-pixel tokens along it exceeds "
            f"the limit of {video_format.frame_tokens} tokens a frame"
        )
    rows, columns = grid
    return rows * cell, columns * cell


class GroupPixels:
    """A video's pixels in a private temporary file, charged whole to `frame_bytes`
    until it is closed."""

    def __init__(self, group_bytes: int, groups: int, frame_bytes: HttpAdmission):
        self.group_bytes = group_bytes
        size = groups * group_bytes
        if not frame_bytes.acquire(size):
            raise APIError(
                503,
                "video frame capacity is exhausted; retry shortly",
                "frontend_overloaded",
            )
        try:
            with held_on_disk("video frames", "video_unavailable"):
                self._file = tempfile.TemporaryFile(buffering=0)
        except BaseException:
            frame_bytes.release(size)
            raise
        # Runs once: by close, or once nothing holds the pixels.
        self._closing = weakref.finalize(
            self, _close_charged, self._file, frame_bytes, size
        )

    def append(self, pixels) -> None:
        with held_on_disk("video frames", "video_unavailable"):
            write_all(self._file, pixels)

    def read(self, group: int) -> bytes:
        with held_on_disk("video frames", "video_unavailable"):
            pixels = os.pread(
                self._file.fileno(), self.group_bytes, group * self.group_bytes
            )
        if len(pixels) != self.group_bytes:
            raise VideoError("video pixels are missing")
        return pixels

    def close(self) -> None:
        self._closing()


def _close_charged(file, frame_bytes, size):
    try:
        file.close()
    finally:
        frame_bytes.release(size)


@dataclass(frozen=True, eq=False)
class PreparedVideo:
    # Their own pixels are empty: `pixels` holds them.
    groups: tuple[PreparedImage, ...]
    # When each group's first frame is shown, in seconds.
    timestamps: tuple[float, ...]
    # None in a description.
    pixels: GroupPixels | None = None

    @property
    def tokens(self) -> int:
        return sum(group.tokens for group in self.groups)

    def described(self) -> "PreparedVideo":
        return replace(self, pixels=None)


def prepare(
    binary, payload, suffix, video_format, remaining, frame_bytes
) -> PreparedVideo:
    """Decode and prepare a video as the reference processor does."""
    preparation = _Preparation(video_format, frame_bytes)
    try:
        video_worker.video_frames(
            binary, payload, suffix, preparation.choose, preparation.take, remaining
        )
    except BaseException:
        if preparation.pixels is not None:
            preparation.pixels.close()
        raise
    return PreparedVideo(
        tuple(preparation.groups), preparation.timestamps, preparation.pixels
    )


class _Preparation:
    """A video's frames as the worker decodes them, resized and paired into groups."""

    def __init__(self, video_format, frame_bytes):
        self.video_format = video_format
        self.frame_bytes = frame_bytes
        self.timestamps = self.source = self.size = self.pixels = None
        self.groups = []
        self.frames = []

    def choose(self, total, fps):
        indices = sample_indices(total, fps, self.video_format)
        self.timestamps = tuple(
            index / fps for index in indices[:: self.video_format.temporal]
        )
        return indices

    def take(self, height, width, rgb):
        from PIL import Image

        video_format = self.video_format
        if self.source is None:
            self.source = (height, width)
            self.size = frame_size(height, width, video_format)
            self.pixels = GroupPixels(
                video_format.temporal * self.size[0] * self.size[1] * 3,
                len(self.timestamps),
                self.frame_bytes,
            )
        if (height, width) != self.source:
            raise VideoError("the video's frames change size")
        target_height, target_width = self.size
        frame = Image.frombuffer("RGB", (width, height), rgb, "raw", "RGB", 0, 1)
        if (height, width) != self.size:
            frame = frame.resize(
                (target_width, target_height), Image.Resampling.LANCZOS
            )
        self.frames.append(frame.tobytes())
        if len(self.frames) < video_format.temporal:
            return
        pixels = b"".join(self.frames)
        self.frames.clear()
        grid_height = target_height // video_format.patch
        grid_width = target_width // video_format.patch
        digest_lo, digest_hi = digest(grid_height, grid_width, pixels)
        self.pixels.append(pixels)
        self.groups.append(
            PreparedImage(
                grid_height,
                grid_width,
                b"",
                digest_lo,
                digest_hi,
                video_format.patch,
                frames=video_format.temporal,
                pool=video_format.pool,
            )
        )


class VideoCache:
    """The descriptions of prepared videos, without pixels; one decodes at a time."""

    DESCRIPTIONS = 256

    def __init__(self, binary, video_format):
        self.binary = binary
        self.video_format = video_format
        self.frame_bytes = HttpAdmission(MAX_VIDEO_FRAME_BYTES)
        self._lock = threading.Lock()
        self._decoding = threading.Lock()
        self._descriptions = LRUCache(self.DESCRIPTIONS)

    @staticmethod
    def key(payload: bytes, suffix: str) -> bytes:
        hashed = hashlib.sha256(suffix.encode() + b"\0")
        hashed.update(payload)
        return hashed.digest()

    def describe(self, payload, suffix, deadline, without_slot) -> PreparedVideo:
        """The cached description, or the video prepared now under `without_slot`."""
        key = self.key(payload, suffix)
        with self._lock:
            described = self._descriptions.get(key)
        if described is not None:
            return described
        with without_slot():
            return self.prepare(payload, suffix, deadline, key)

    def prepare(self, payload, suffix, deadline, key=None) -> PreparedVideo:
        key = key or self.key(payload, suffix)
        if not self._decoding.acquire(timeout=remaining_request_time(deadline)):
            raise APIError(504, "request timed out", "request_timeout")
        try:
            prepared = prepare(
                self.binary,
                payload,
                suffix,
                self.video_format,
                remaining_request_time(deadline),
                self.frame_bytes,
            )
        finally:
            self._decoding.release()
        with self._lock:
            self._descriptions.put(key, prepared.described(), 1)
        return prepared


class RequestVideos:
    """One request's videos; a cached one is decoded again when its pixels are read."""

    def __init__(self, cache, urls, prepared, deadline):
        self._cache = cache
        self._urls = urls
        self._prepared = list(prepared)
        self._deadline = deadline
        self._lock = threading.Lock()

    def pixels(self, video: int, group: int) -> bytes:
        with self._lock:
            prepared = self._prepared[video]
            if prepared.pixels is None:
                payload, suffix = decode_data_url(self._urls[video])
                decoded = self._cache.prepare(payload, suffix, self._deadline)
                if decoded.groups != prepared.groups:
                    decoded.pixels.close()
                    raise VideoError("the video decodes differently each time")
                self._prepared[video] = prepared = decoded
        return prepared.pixels.read(group)
