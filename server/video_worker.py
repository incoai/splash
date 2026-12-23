"""Decode a video or a sound in a disposable, sandboxed process of the engine
binary (its video-frames and sound-samples commands) with supervised memory and
time budgets, as PDFs render in theirs: the process is a
document_worker.Worker."""

import json
import math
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
# For the user's own file, which may be of 8K: decoding that took up to 1.5 GiB.
MAX_FILE_MEMORY_BYTES = 2 * 1024 * 1024 * 1024
# A decoded frame's pixels at most: a frame of 8K, the largest the Mac's
# decoders take.
MAX_FRAME_PIXELS = 8192 * 4320
# The decoder's track line at most, with the times of 15 seconds at 3,000 frames
# a second, and its reason on stderr.
MAX_LINE_BYTES = 1 << 20
READ_BYTES = 1 << 20
# A frame as the decoder writes it: its upright width and height,
# little-endian; its RGB rows follow. Its time is its index's (videos.py).
FRAME_HEADER = struct.Struct("<II")
# A sample as the decoder writes it: its left and its right side in fp32.
SAMPLE_BYTES = 8
# sysexits(3)'s EX_DATAERR: the decoder could not take the file as a video or a
# sound, and says why on stderr.
NOT_A_VIDEO = 65
# The decoder parses whatever file a request sends, so it runs under a
# profile that refuses all that decoding does without: it reads the system's
# libraries, its own binary and the one file, and the metadata of the
# folders on the way to its binary, which CoreFoundation resolves its bundle
# by; it writes only to the descriptors it is given. VideoToolbox decodes in
# its own service, com.apple.coremedia.videodecoder, which runs sandboxed by
# the system and hands each frame back as an IOSurface, which the decoder
# maps through IOSurfaceRootUserClient; the decoder's conversion to RGB finds
# no GPU and converts on the CPU. Of the sysctls it reads only whether the
# Mac is a virtual machine, which VideoToolbox asks. It learns nothing of
# other processes (document_worker.PROFILE). _sandbox() names the binary, the
# file and the folders on the way to the binary by their real paths, which
# the kernel checks.
PROFILE = """(version 1)
(deny default)
(allow sysctl-read (sysctl-name "kern.hv_vmm_present"))
(allow file-read*
  (literal "/")
  (subpath "/System")
  (subpath "/usr/lib")
  (literal (param "ENGINE"))
  (literal (param "FILE")))
(allow process-exec (literal (param "ENGINE")))
(allow mach-lookup (xpc-service-name "com.apple.coremedia.videodecoder"))
(allow iokit-open (iokit-user-client-class "IOSurfaceRootUserClient"))
(deny process-info*)
(allow process-info* (target self))
"""
# A sound is decoded in the process itself, by the codec that the registrar of
# audio components finds; Apple Lossless's asks the audio server too.
SOUND_PROFILE = """(allow mach-lookup
  (global-name "com.apple.audio.AudioComponentRegistrar")
  (global-name "com.apple.audio.audiohald"))
"""


def _reason(output):
    """Why the engine binary could not read a file, as its error output ends."""
    lines = output.decode(errors="replace").strip().splitlines()
    return lines[-1].removeprefix("error: ") if lines else "the decoder failed"


def _sandbox(engine, file, profile=PROFILE):
    """sandbox-exec's command that runs the engine binary at the real path
    `engine` under `profile` on the file at the real path `file`, the
    folders on the way to the binary named; paths go in as parameters,
    which need no quoting, as the document worker's do."""
    parameters = {"ENGINE": engine, "FILE": file}
    folders = sorted({str(path) for path in Path(engine).parents})
    filters = []
    for index, folder in enumerate(folders):
        parameters[f"FOLDER{index}"] = folder
        filters.append(f'\n  (literal (param "FOLDER{index}"))')
    return [
        document_worker.SANDBOX_EXEC,
        *(f"-D{name}={value}" for name, value in parameters.items()),
        "-p",
        profile + f"(allow file-read-metadata{''.join(filters)})\n",
        "--",
    ]


class _Decoder:
    """The engine binary's `command` on the file at `path` as `worker`, its
    error output in one of `files` and its output read as it comes between the
    worker's checks of its time and memory. Its errors name `what` it decodes."""

    def __init__(self, what, worker, files, binary, path, command, profile=PROFILE):
        self.what, self.worker = what, worker
        engine = os.path.realpath(binary)
        with held_on_disk(f"{worker.name}'s error output", worker.code):
            self.errors = files.enter_context(tempfile.TemporaryFile())
        # The kernel checks the sandbox's paths by their real ones.
        path = os.path.realpath(path)
        name, *words = command
        self.process = worker.start(
            subprocess.Popen,
            [*_sandbox(engine, path, profile), engine, name, path, *map(str, words)],
            # Unbuffered: the indices go at once, and a closed pipe has
            # nothing left to flush.
            bufsize=0,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.errors,
            cwd="/",
            env={},
        )
        self.fd = self.process.stdout.fileno()

    def read(self, size, end=None):
        """`size` bytes, or fewer where the decoder ends first or, having
        written `end`, waits."""
        buffer = bytearray(size)
        view = memoryview(buffer)
        filled = 0
        while filled < size and not (end and buffer.endswith(end, 0, filled)):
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
        """The first line of its output, after which it waits for the indices
        of the frames wanted."""
        return self.read(MAX_LINE_BYTES, b"\n")

    def end(self):
        """The decoder's exit status, once it has ended, which one that still
        writes or waits for indices does as its pipes close; its worker's wait
        raises the errors of its supervision and of a sandbox that could not
        start it."""
        self.process.stdin.close()
        self.process.stdout.close()
        return self.worker.wait()

    def failure(self):
        """Why the decoder ended before its output did."""
        status = self.end()
        if status == NOT_A_VIDEO:
            self.errors.seek(0)
            told = _reason(self.errors.read(MAX_LINE_BYTES))
            return APIError(400, f"{self.what} could not be decoded: {told}")
        if status:
            return self.worker.failed()
        return APIError(
            500,
            f"{self.worker.name} returned an invalid result",
            f"{self.what}_decoder_failed",
        )


def video_frames(binary, payload, suffix, choose, take, remaining):
    """Decode the video `payload`, a file of `suffix`, in a worker within the
    `remaining` seconds of its request, infinite when it has no deadline, and
    the worker's own limits: `choose` gives the indices of the frames wanted
    from the video's frame count and rate, ascending, a frame named twice
    taken twice, and `take` takes each of them in turn, as its index among
    those, its height and width and its RGB rows. Returns what `choose`
    gave."""
    worker = _worker("video", MAX_SECONDS, MAX_MEMORY_BYTES, remaining)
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
        return _decode(worker, files, binary, video.name, choose, take)


def file_frames(binary, path, seconds, choose, take):
    """The frames of the user's own video at `path`, as video_frames decodes
    a request's, for as long as that takes: 15 seconds of 4K at 60 frames a
    second may take longer than a request may. `choose` gets the times of its
    first whole `seconds` too: when each frame is shown, and the last's end. The
    frames are as macOS shows them without HDR, and with square pixels."""
    worker = _worker("video", math.inf, MAX_FILE_MEMORY_BYTES, math.inf)
    with ExitStack() as files, worker:
        return _decode(worker, files, binary, path, choose, take, seconds)


def file_sound(binary, path, rate, count, counted):
    """The sound of the user's own file at `path`, decoded as file_frames does
    its frames: how many samples it has at `rate` a second, or, where they are
    not `counted`, how many were read, and the first `count` of them."""
    command = ["sound-samples", rate, count, *(["counted"] if counted else [])]
    worker = _worker("sound", math.inf, MAX_FILE_MEMORY_BYTES, math.inf)
    with ExitStack() as files, worker:
        decoder = _Decoder(
            "sound", worker, files, binary, path, command, PROFILE + SOUND_PROFILE
        )
        output = decoder.read(MAX_LINE_BYTES + count * SAMPLE_BYTES)
        line, _, samples = bytes(output).partition(b"\n")
        if decoder.end() or len(samples) % SAMPLE_BYTES:
            raise decoder.failure()
        try:
            return int(json.loads(line)["samples"]), samples
        except (ValueError, KeyError, TypeError):
            raise decoder.failure() from None


def _worker(what, max_seconds, max_memory_bytes, remaining):
    return document_worker.Worker(
        name=f"{what} decoder",
        work=f"{what} processing",
        code=f"{what}_unavailable",
        max_seconds=max_seconds,
        max_memory_bytes=max_memory_bytes,
        remaining=remaining,
    )


def _decode(worker, files, binary, path, choose, take, seconds=None):
    """Run the decoder on the video at `path` as `worker`."""
    command, told = ["video-frames"], ["frames", "fps"]
    if seconds is not None:
        command.append(seconds)
        told.append("times")
    decoder = _Decoder("video", worker, files, binary, path, command)
    try:
        track = json.loads(decoder.line())
        told = [track[name] for name in told]
    except (ValueError, KeyError, TypeError):
        raise decoder.failure() from None
    indices = choose(*told)
    try:
        decoder.process.stdin.write(" ".join(map(str, indices)).encode() + b"\n")
        decoder.process.stdin.close()
    except OSError:
        raise decoder.failure() from None
    for position in range(len(indices)):
        header = decoder.read(FRAME_HEADER.size)
        if len(header) < FRAME_HEADER.size:
            raise decoder.failure()
        width, height = FRAME_HEADER.unpack(header)
        if width * height > MAX_FRAME_PIXELS:
            raise APIError(
                400,
                f"video frames exceed the pixel limit: {width} x {height} > "
                f"{MAX_FRAME_PIXELS} pixels",
            )
        rgb = decoder.read(width * height * 3)
        if len(rgb) < width * height * 3:
            raise decoder.failure()
        take(position, height, width, rgb)
    return indices
