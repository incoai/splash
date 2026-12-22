"""Decode a video in a disposable, sandboxed process of the engine binary
(its video-frames command) with supervised memory and time budgets, as PDFs
render in theirs: the process is a document_worker.Worker."""

import json
import os
import select
import struct
import subprocess
import tempfile
from contextlib import ExitStack
from pathlib import Path

from . import document_worker
from .errors import APIError, held_on_disk, write_all

MAX_SECONDS = 60.0
MAX_MEMORY_BYTES = 1024 * 1024 * 1024
# A decoded frame's pixels at most: a frame of 8K, the largest the Mac's
# decoders take.
MAX_FRAME_PIXELS = 8192 * 4320
# The decoder's track line at most, and its reason on stderr.
MAX_LINE_BYTES = 4096
READ_BYTES = 1 << 20
# A frame as the decoder writes it: its upright width and height,
# little-endian; its RGB rows follow. Its time is its index's (videos.py).
FRAME_HEADER = struct.Struct("<II")
# sysexits(3)'s EX_DATAERR: the decoder could not take the file as a video,
# and says why on stderr.
NOT_A_VIDEO = 65
# The decoder parses whatever video a request sends, so it runs under a
# profile that refuses all that decoding does without: it reads the system's
# libraries, its own binary and the one video file, and the metadata of the
# folders on the way to its binary, which CoreFoundation resolves its bundle
# by; it writes only to the descriptors it is given. VideoToolbox decodes in
# its own service, com.apple.coremedia.videodecoder, which runs sandboxed by
# the system and hands each frame back as an IOSurface, which the decoder
# maps through IOSurfaceRootUserClient; the decoder's conversion to RGB finds
# no GPU and converts on the CPU. Of the sysctls it reads only whether the
# Mac is a virtual machine, which VideoToolbox asks. It learns nothing of
# other processes (document_worker.PROFILE). _sandbox() names the binary, the
# video and the folders on the way to the binary by their real paths, which
# the kernel checks.
PROFILE = """(version 1)
(deny default)
(allow sysctl-read (sysctl-name "kern.hv_vmm_present"))
(allow file-read*
  (literal "/")
  (subpath "/System")
  (subpath "/usr/lib")
  (literal (param "ENGINE"))
  (literal (param "VIDEO")))
(allow process-exec (literal (param "ENGINE")))
(allow mach-lookup (xpc-service-name "com.apple.coremedia.videodecoder"))
(allow iokit-open (iokit-user-client-class "IOSurfaceRootUserClient"))
(deny process-info*)
(allow process-info* (target self))
"""


def _sandbox(engine, video):
    """sandbox-exec's command that runs the engine binary at the real path
    `engine` under PROFILE on the video at the real path `video`, the
    folders on the way to the binary named; paths go in as parameters,
    which need no quoting, as the document worker's do."""
    parameters = {"ENGINE": engine, "VIDEO": video}
    folders = sorted({str(path) for path in Path(engine).parents})
    filters = []
    for index, folder in enumerate(folders):
        parameters[f"FOLDER{index}"] = folder
        filters.append(f'\n  (literal (param "FOLDER{index}"))')
    return [
        document_worker.SANDBOX_EXEC,
        *(f"-D{name}={value}" for name, value in parameters.items()),
        "-p",
        PROFILE + f"(allow file-read-metadata{''.join(filters)})\n",
        "--",
    ]


class _Decoder:
    """The decoder's worker, its output read as it comes between the
    worker's checks of its time and memory."""

    def __init__(self, worker):
        self.worker = worker
        self.fd = worker.process.stdout.fileno()

    def read(self, size):
        """`size` bytes, or fewer where the decoder ends first."""
        buffer = bytearray(size)
        view = memoryview(buffer)
        filled = 0
        while filled < size:
            self.worker.check()
            ready, _, _ = select.select([self.fd], [], [], document_worker.POLL_SECONDS)
            if not ready:
                continue
            count = os.readv(self.fd, [view[filled : filled + READ_BYTES]])
            if not count:
                break
            filled += count
        view.release()
        del buffer[filled:]
        return buffer

    def line(self):
        """The first line of its output, without its end."""
        found = bytearray()
        while not found.endswith(b"\n") and len(found) <= MAX_LINE_BYTES:
            byte = self.read(1)
            if not byte:
                break
            found += byte
        return bytes(found).rstrip(b"\n")

    def failure(self, errors):
        """Why the decoder ended before its output did, once it has ended;
        its worker's wait raises the errors of its supervision and of a
        sandbox that could not start it."""
        self.worker.process.stdout.close()
        status = self.worker.wait()
        if status == NOT_A_VIDEO:
            errors.seek(0)
            reason = errors.read(MAX_LINE_BYTES).decode(errors="replace")
            reason = reason.strip().splitlines()[-1] if reason.strip() else ""
            return APIError(
                400, f"video could not be decoded: {reason.removeprefix('error: ')}"
            )
        if status:
            return self.worker.failed()
        return APIError(
            500, "video decoder returned an invalid result", "video_decoder_failed"
        )


def video_frames(binary, payload, suffix, choose, take, remaining):
    """Decode the video `payload`, a file of `suffix`, in a worker within the
    `remaining` seconds of its request, infinite when it has no deadline, and
    the worker's own limits: `choose` gives the indices of the frames wanted
    from the video's frame count and rate, ascending, a frame named twice
    taken twice, and `take` takes each of them in turn, as its index among
    those, its height and width and its RGB rows. Returns what `choose`
    gave."""
    worker = document_worker.Worker(
        name="video decoder",
        work="video processing",
        code="video_unavailable",
        max_seconds=MAX_SECONDS,
        max_memory_bytes=MAX_MEMORY_BYTES,
        remaining=remaining,
    )
    engine = os.path.realpath(binary)
    # Left in this order, the worker's process stops before its files close.
    with ExitStack() as files, worker:
        # The video, private and named, for AVFoundation opens a file by its
        # path, and written whole before the decoder starts, unbuffered, so
        # that closing it has nothing left to write (write_all); a disk that
        # cannot hold it or the decoder's error output refuses the video
        # with the 503 of one the server cannot take now (held_on_disk).
        with held_on_disk("video", worker.code):
            video = files.enter_context(
                tempfile.NamedTemporaryFile(suffix=suffix, buffering=0)
            )
            write_all(video, payload)
        with held_on_disk("video decoder's error output", worker.code):
            errors = files.enter_context(tempfile.TemporaryFile())
        # The kernel checks the sandbox's paths by their real ones.
        path = os.path.realpath(video.name)
        process = worker.start(
            subprocess.Popen,
            [*_sandbox(engine, path), engine, "video-frames", path],
            # Unbuffered: the indices go at once, and a closed pipe has
            # nothing left to flush.
            bufsize=0,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errors,
            cwd="/",
            env={},
        )
        decoder = _Decoder(worker)
        try:
            track = json.loads(decoder.line())
            frames, fps = track["frames"], track["fps"]
        except (ValueError, KeyError, TypeError):
            raise decoder.failure(errors) from None
        indices = choose(frames, fps)
        try:
            process.stdin.write(" ".join(map(str, indices)).encode() + b"\n")
            process.stdin.close()
        except OSError:
            raise decoder.failure(errors) from None
        for position in range(len(indices)):
            header = decoder.read(FRAME_HEADER.size)
            if len(header) < FRAME_HEADER.size:
                raise decoder.failure(errors)
            width, height = FRAME_HEADER.unpack(header)
            if width * height > MAX_FRAME_PIXELS:
                raise APIError(
                    400,
                    f"video frames exceed the pixel limit: {width} x {height} > "
                    f"{MAX_FRAME_PIXELS} pixels",
                )
            rgb = decoder.read(width * height * 3)
            if len(rgb) < width * height * 3:
                raise decoder.failure(errors)
            take(position, height, width, rgb)
        return indices
