"""Decode a video in a sandboxed engine process within time and memory budgets."""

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
# An 8K frame, the largest the Mac's decoders take.
MAX_FRAME_PIXELS = 8192 * 4320
# Of the decoder's track line, and of its reason on stderr.
MAX_LINE_BYTES = 4096
# A frame's width and height; its RGB rows follow.
FRAME_HEADER = struct.Struct("<II")
# sysexits(3)'s EX_DATAERR; the reason is on stderr.
NOT_A_VIDEO = 65
# VideoToolbox decodes in a service of its own, which returns frames as IOSurfaces, and
# asks whether the Mac is a virtual machine.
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
    """Takes real paths, which go in as parameters and need no quoting."""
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
    """The decoder's output, read between the worker's checks of its time and memory."""

    def __init__(self, worker):
        self.worker = worker
        self.fd = worker.process.stdout.fileno()
        # select.select takes no descriptor past 1023, and each connection holds one.
        self.poller = select.poll()
        self.poller.register(self.fd, select.POLLIN)

    def read(self, size):
        """`size` bytes, or fewer where the decoder ends first."""
        buffer = bytearray(size)
        view = memoryview(buffer)
        filled = 0
        while filled < size:
            self.worker.check()
            if not self.poller.poll(1000 * document_worker.POLL_SECONDS):
                continue
            count = os.readv(self.fd, [view[filled:]])
            if not count:
                break
            filled += count
        view.release()
        del buffer[filled:]
        return buffer

    def line(self):
        found = bytearray()
        while not found.endswith(b"\n") and len(found) <= MAX_LINE_BYTES:
            byte = self.read(1)
            if not byte:
                break
            found += byte
        return bytes(found).rstrip(b"\n")

    def failure(self, errors):
        """Why the decoder ended early; the worker's own errors raise."""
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
    """`choose` gives ascending indices, repeats allowed, from the frame count and rate;
    `take` gets the height, width and RGB rows of each in turn."""
    worker = document_worker.Worker(
        name="video decoder",
        work="video processing",
        code="video_unavailable",
        max_seconds=MAX_SECONDS,
        max_memory_bytes=MAX_MEMORY_BYTES,
        remaining=remaining,
    )
    engine = os.path.realpath(binary)
    # In this order the process stops before its files close.
    with ExitStack() as files, worker:
        # Named, as AVFoundation opens a path; unbuffered: closing writes nothing.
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
            # Unbuffered: a closed pipe has nothing left to flush.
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
        for _ in indices:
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
            take(height, width, rgb)
