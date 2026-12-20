"""Prepare videos as the served family's vision tower takes them
(VideoFormat), as its reference processor does: decoded in a sandboxed
worker of the engine binary (video_worker.py), its frames sampled at the
format's rate, each resized into the grid nearest the video's shape within
the format's tokens a frame (images.nearest_grid), and paired into the
temporal groups the tower encodes as one span each, with the time each
begins.

The engine handles normalization and vision inference. A group's grid and a
digest of its frames identify it as an image's do; the descriptions of the
videos resent in chat history are cached, and the pixels of a request's
videos are held in a temporary file until the request ends, those of all
requests within MAX_VIDEO_FRAME_BYTES.
"""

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
    decode_base64,
    digest,
    max_patches,
    nearest_grid,
)
from .lru import LRUCache

MAX_VIDEO_BYTES = 64 * 1024 * 1024
# The most bytes the frames' files of all the server's requests hold at once
# (GroupPixels), each video's charged whole as its first frame fixes their
# size; a video past what is left is refused with a 503 to retry. Three
# requests at their most fit: 1,024 groups (the protocol's spans) of Muse
# Glimmer's largest, 4,816,896 bytes, are 4.59 GiB; so do twelve 5-minute
# 720p videos of 1.42 GB. Unbounded, the 32 requests the server admits by
# default could hold 147 GiB of the Mac's disk, 588 GiB at 64 lanes.
MAX_VIDEO_FRAME_BYTES = 16 * 1024 * 1024 * 1024
# The containers a video arrives in, by its data URL's media type: what
# AVFoundation reads them as.
VIDEO_TYPES = {"video/mp4": ".mp4", "video/quicktime": ".mov"}


class VideoError(ValueError):
    pass


@dataclass(frozen=True)
class VideoFormat:
    """How a family's vision tower takes a video, as its processor's
    configuration states it: the frames it samples a second of video (fps),
    at most max_frames of them; each frame resized into cells of `patch`
    pixels merged MERGE x MERGE and averaged `pool` x `pool` into one token,
    at most frame_tokens of them (max_video_frame_tokens); and `temporal`
    frames a group (temporal_patch_size), which the tower encodes as one
    span."""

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
        """The RGB bytes of the largest video a request carries: max_frames
        frames of frame_tokens tokens each, which the engine stages beside
        its images (--max-video-bytes)."""
        return self.max_frames * self.frame_tokens * self.cell * self.cell * 3

    def within(self, max_pixels: int) -> "VideoFormat":
        """The format served under the image pixel cap (--max-image-pixels):
        the engine holds a group's grid, one frame's patches, to the patches
        the cap allows (images.max_patches), as it holds an image's, so a
        frame takes no more tokens than those make, as Muse Glimmer's images
        take no more than the cap's (images.muse_size): max_pixels / 4,096
        for its frames, all 256 from 1,048,576 pixels up, 16 at the least."""
        tokens = max_patches(max_pixels) // (MERGE * self.pool) ** 2
        return replace(self, frame_tokens=min(self.frame_tokens, tokens))


# Its release's video processor (processor_config.json): 2 frames a second,
# at most 600, of at most 256 tokens, which the tower pools 2 x 2 after its
# last norm (video_compression_ratio 4 of its vision_config).
MUSE_VIDEO = VideoFormat(
    fps=2.0,
    max_frames=600,
    frame_tokens=256,
    patch=MUSE_PATCH,
    pool=2,
    temporal=2,
)


def decode_data_url(url) -> tuple[bytes, str]:
    """A video data URL's bytes and the suffix of its container's files."""
    if not isinstance(url, str) or not url.startswith("data:"):
        raise VideoError("only data: video URLs are supported")
    header, _, encoded = url.partition(",")
    media_type, *options = header.removeprefix("data:").split(";")
    if "base64" not in options:
        raise VideoError("video data URLs must be base64-encoded")
    if media_type not in VIDEO_TYPES:
        raise VideoError(f"video data URLs must be one of {', '.join(VIDEO_TYPES)}")
    if len(encoded) > base64_limit(MAX_VIDEO_BYTES):
        raise VideoError("video exceeds the size limit")
    try:
        payload = decode_base64(encoded)
    except (ValueError, TypeError) as error:
        raise VideoError("video data URL is not valid base64") from error
    if len(payload) > MAX_VIDEO_BYTES:
        raise VideoError("video exceeds the size limit")
    return payload, VIDEO_TYPES[media_type]


def sample_indices(total: int, fps: float, video_format: VideoFormat) -> list[int]:
    """The frames the reference samples of a video of `total` frames at
    `fps`: the format's rate's share of them, at least a group's and at most
    max_frames and all of them, rounded down to whole groups (a video of one
    frame takes it twice); spread evenly from the first to the last, as the
    reference's linspace spreads them in float64, its first half counted
    from the start and its second from the end, truncated."""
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
    """The size each frame of a video of height x width is resized to: the
    grid nearest its shape of the format's tokens, at most frame_tokens."""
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
    """A video's `groups` groups' pixels, one after another in a private
    temporary file, each of `group_bytes`: what the engine asks for, which a
    video at the limits holds about 1.4 GB of. The file's whole size is
    charged to `frame_bytes`, the server's gate on its requests' frames
    (VideoCache), before the file is made: a video past what the gate has
    left is refused at once with the 503 of an overloaded server, as a body
    over the request body budget is. Each group is written unbuffered as it
    comes (write_all), where read finds it at once, so a disk that cannot
    hold it, as a full one, refuses the request at that write with the 503
    of a video the server cannot take now (held_on_disk), and closing the
    file has nothing left to write. The file goes, and its charge with it,
    once closed or once nothing holds them."""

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
        # Run once: by close, or once nothing holds them.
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
    """Close a video's frames' `file` and give back its charge."""
    try:
        file.close()
    finally:
        frame_bytes.release(size)


@dataclass(frozen=True, eq=False)
class PreparedVideo:
    # Its temporal groups in order, each an image of `temporal` frames
    # (PreparedImage.frames), whose pixels are empty: they are `pixels`'.
    groups: tuple[PreparedImage, ...]
    # The time each group's first frame is shown, in seconds.
    timestamps: tuple[float, ...]
    # The groups' pixels; None in a description.
    pixels: GroupPixels | None = None

    @property
    def tokens(self) -> int:
        """The tokens its groups' frames take, without the text around them."""
        return sum(group.tokens for group in self.groups)

    def described(self) -> "PreparedVideo":
        return replace(self, pixels=None)


def prepare(
    binary, payload, suffix, video_format, remaining, frame_bytes
) -> PreparedVideo:
    """Decode a video in the engine binary's worker, within the `remaining`
    seconds of its request, and prepare it as the format's processor does:
    its sampled frames (sample_indices) resized with the Lanczos filter the
    processor names (images.prepare_muse) into the grid nearest the video's
    shape (frame_size), in patches of the format's side, each pair one group
    whose digest covers both frames and the grid, as an image's covers its
    pixels. The grid is the first frame's; a video whose frames change size
    is refused. Its groups' file is charged to `frame_bytes`
    (GroupPixels)."""
    preparation = _Preparation(video_format, frame_bytes)
    try:
        indices = video_worker.video_frames(
            binary, payload, suffix, preparation.choose, preparation.take, remaining
        )
    except BaseException:
        if preparation.pixels is not None:
            preparation.pixels.close()
        raise
    # Each group is shown from its first frame's time on; the reference
    # writes it to a tenth of a second.
    timestamps = tuple(
        index / preparation.fps for index in indices[:: video_format.temporal]
    )
    return PreparedVideo(tuple(preparation.groups), timestamps, preparation.pixels)


class _Preparation:
    """A video's frames as the worker decodes them, resized, and paired into
    groups as each pair is complete."""

    def __init__(self, video_format, frame_bytes):
        self.video_format = video_format
        self.frame_bytes = frame_bytes
        self.fps = self.group_count = None
        self.source = self.size = self.pixels = None
        self.groups = []
        self.frames = []

    def choose(self, total, fps):
        self.fps = fps
        indices = sample_indices(total, fps, self.video_format)
        self.group_count = len(indices) // self.video_format.temporal
        return indices

    def take(self, position, height, width, rgb):
        from PIL import Image

        video_format = self.video_format
        if self.source is None:
            self.source = (height, width)
            self.size = frame_size(height, width, video_format)
            self.pixels = GroupPixels(
                video_format.temporal * self.size[0] * self.size[1] * 3,
                self.group_count,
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
        if position % video_format.temporal < video_format.temporal - 1:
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
    """The descriptions of videos as prepared, without their pixels, keyed
    by their bytes: a video resent in chat history is decoded again only
    where the engine asks for its pixels. One worker decodes at a time, as
    one renders PDFs (documents._render_lock), and a request in preparation
    waits for it and decodes without its preparation slot. The frames it
    decodes for all requests hold at most MAX_VIDEO_FRAME_BYTES (frame_bytes),
    and a video past them is refused at once: waiting for room would hold
    the worker from every other request."""

    DESCRIPTIONS = 256

    def __init__(self, binary, video_format):
        # The engine binary, whose video-frames command decodes.
        self.binary = binary
        self.video_format = video_format
        # The bytes of the frames' files the server holds (GroupPixels),
        # which /status reports.
        self.frame_bytes = HttpAdmission(MAX_VIDEO_FRAME_BYTES)
        self._lock = threading.Lock()
        self._decoding = threading.Lock()
        self._descriptions = LRUCache(self.DESCRIPTIONS, self.DESCRIPTIONS)

    @staticmethod
    def key(payload: bytes, suffix: str) -> bytes:
        """What the cache keeps the video of `payload`, a file of `suffix`, by."""
        hashed = hashlib.sha256(suffix.encode() + b"\0")
        hashed.update(payload)
        return hashed.digest()

    def describe(self, payload, suffix, deadline, without_slot) -> PreparedVideo:
        """The video `payload` as prepared before `deadline`: its description
        where the cache remembers it, else prepared now under
        `without_slot`, its pixels with it."""
        key = self.key(payload, suffix)
        with self._lock:
            described = self._descriptions.get(key)
        if described is not None:
            return described
        with without_slot():
            return self.prepare(payload, suffix, deadline, key)

    def prepare(self, payload, suffix, deadline, key=None) -> PreparedVideo:
        """The video `payload` prepared before `deadline`, its pixels with it,
        once the worker is free."""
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
            if self._descriptions.get(key) is None:
                self._descriptions.put(key, prepared.described(), 1)
        return prepared


class RequestVideos:
    """The videos of one request, which give their groups' pixels as the
    engine asks for them (runtime.PixelProvider) until the request ends:
    those decoded as the request was prepared, and the others decoded again
    before its `deadline`, when first asked."""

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
