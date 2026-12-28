"""The video decoder's worker with a stand-in for the engine's decoder, which
test_muse_glimmer_videos runs."""

import errno
import io
import math
import os
import resource
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

from server import document_worker, video_worker
from server.errors import APIError

# Why a full disk refuses a write (ENOSPC).
NO_SPACE = os.strerror(errno.ENOSPC)


class FillingDisk(io.BytesIO):
    """A temporary file on a disk that fills: its first write takes all but the last
    byte, and each later one fails with ENOSPC."""

    def __init__(self):
        super().__init__()
        self.offered = []

    def write(self, data):
        self.offered.append(bytes(data))
        if len(self.offered) > 1:
            raise OSError(errno.ENOSPC, NO_SPACE)
        return super().write(memoryview(data)[:-1])

    @classmethod
    def opened(cls, files, buffering=-1, **options):
        """Opens one as tempfile does: raw where `buffering` is 0, else buffered, which
        reports a write whole until it flushes."""
        files.append(cls())
        return files[-1] if buffering == 0 else io.BufferedRandom(files[-1])


def no_space(**options):
    """A temporary file a full disk cannot make."""
    raise OSError(errno.ENOSPC, NO_SPACE)


# Three frames at 10 a second, then each frame asked for at 2 x 1 pixels, its bytes its
# index.
DECODER = r"""
import struct, sys
sys.stdout.buffer.write(b'{"frames": 3, "fps": 10}\n')
sys.stdout.buffer.flush()
for index in map(int, sys.stdin.readline().split()):
    sys.stdout.buffer.write(struct.pack("<II", 2, 1) + bytes([index]) * 6)
sys.stdout.buffer.flush()
"""
# A decoder that never writes, and one that ends its output but not itself.
SLEEPING = "import time; time.sleep(10)"
CLOSED = "import os, time; os.close(1); time.sleep(10)"
# One that refuses the file as a video and says why, as the binary's does.
UNDECODABLE = (
    "import sys; sys.stderr.write('error: the file is not a video\\n'); "
    f"sys.exit({video_worker.NOT_A_VIDEO})"
)


def decode(remaining=60.0):
    """The tracks video_frames chose from and the frames it took, choosing a
    track's first frame and its last twice."""
    tracks, taken = [], []

    def choose(frames, fps):
        tracks.append((frames, fps))
        return [0, frames - 1, frames - 1]

    def take(height, width, rgb):
        taken.append((height, width, bytes(rgb)))

    video_worker.video_frames(sys.executable, b"video", ".mp4", choose, take, remaining)
    return tracks, taken


class VideoWorkerTests(unittest.TestCase):
    def decoder(self, script, children):
        """Run `script` in place of the decoder, as video_frames starts it."""
        start = subprocess.Popen

        def spawn(command, **kwargs):
            process = start([sys.executable, "-c", script], **kwargs)
            children.append(process)
            self.addCleanup(document_worker._stop, process)
            return process

        return mock.patch.object(video_worker.subprocess, "Popen", spawn)

    def refusal(self, script, remaining=60.0):
        """The status, message and code video_frames fails with where
        `script` decodes, which it leaves stopped and forgotten."""
        children = []
        with self.decoder(script, children):
            with self.assertRaises(APIError) as caught:
                decode(remaining)
        self.assertEqual(len(children), 1)
        self.assertIsNotNone(children[0].poll())
        self.assertFalse(document_worker._workers)
        error = caught.exception
        return error.status, error.message, error.code

    def test_frames_come_as_the_decoder_writes_them(self):
        children = []
        with self.decoder(DECODER, children):
            tracks, taken = decode()
        self.assertEqual(tracks, [(3, 10)])
        self.assertEqual(taken, [(1, 2, bytes([index]) * 6) for index in (0, 2, 2)])
        self.assertIsNotNone(children[0].poll())
        self.assertFalse(document_worker._workers)

    def test_a_server_of_many_connections_reads_the_decoder(self):
        # Its pipe's descriptor is past those select.select takes.
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        self.addCleanup(resource.setrlimit, resource.RLIMIT_NOFILE, (soft, hard))
        resource.setrlimit(resource.RLIMIT_NOFILE, (2048, hard))
        held = [os.open(os.devnull, os.O_RDONLY)]
        while held[-1] < 1024:
            held.append(os.dup(held[0]))
        try:
            with self.decoder(DECODER, []):
                _, taken = decode()
        finally:
            for descriptor in held:
                os.close(descriptor)
        self.assertEqual(len(taken), 3)

    def test_the_request_s_deadline_times_it_out(self):
        # Whether the decoder writes nothing or ends its output and hangs.
        for script in (SLEEPING, CLOSED):
            with self.subTest(script=script):
                self.assertEqual(
                    self.refusal(script, remaining=0.5),
                    (504, "request timed out", "request_timeout"),
                )

    def test_the_worker_s_own_time_limit_is_a_request_error(self):
        with mock.patch.object(video_worker, "MAX_SECONDS", 0.1):
            self.assertEqual(
                self.refusal(SLEEPING, remaining=math.inf)[:2],
                (400, "video processing exceeded the time limit"),
            )

    def test_the_memory_budget_stops_it(self):
        with mock.patch.object(
            document_worker,
            "_memory_bytes",
            return_value=video_worker.MAX_MEMORY_BYTES + 1,
        ):
            self.assertEqual(
                self.refusal(SLEEPING)[:2],
                (400, "video processing exceeded the memory limit"),
            )

    def test_a_failed_measurement_is_transient(self):
        with mock.patch.object(document_worker, "_memory_bytes", side_effect=OSError):
            self.assertEqual(
                self.refusal(SLEEPING),
                (503, "video decoder memory measurement failed", "video_unavailable"),
            )

    def test_the_status_the_decoder_ends_with(self):
        for script, status, message in (
            (UNDECODABLE, 400, "video could not be decoded: the file is not a video"),
            (
                "import sys; sys.exit(3)",
                400,
                "video processing failed or exceeded its resource limit",
            ),
            # Its output ends before the track's line does.
            ("pass", 500, "video decoder returned an invalid result"),
        ):
            with self.subTest(message=message):
                self.assertEqual(self.refusal(script)[:2], (status, message))

    def test_a_sandbox_that_cannot_start_is_unavailable(self):
        refusing = [
            document_worker.SANDBOX_EXEC,
            "-p",
            "(version 1)(deny default)",
            "--",
        ]
        with mock.patch.object(video_worker, "_sandbox", return_value=refusing):
            with self.assertRaises(APIError) as caught:
                decode()
        self.assertEqual(
            (caught.exception.status, caught.exception.message, caught.exception.code),
            (503, "video decoder could not start", "video_unavailable"),
        )
        self.assertFalse(document_worker._workers)

    def test_spawn_failure_is_transient_and_leaves_no_worker(self):
        with mock.patch.object(video_worker.subprocess, "Popen", side_effect=OSError):
            with self.assertRaises(APIError) as caught:
                decode()
        self.assertEqual(
            (caught.exception.status, caught.exception.message, caught.exception.code),
            (503, "video decoder could not start", "video_unavailable"),
        )
        self.assertFalse(document_worker._workers)

    def test_a_disk_that_cannot_hold_its_files_refuses_the_video_for_now(self):
        # The video's copy, or the decoder's messages. FillingDisk takes part of a
        # write: the rest must be written again.
        copies, made = [], []

        def copy(**options):
            return FillingDisk.opened(copies, **options)

        def named(**options):
            made.append(tempfile.NamedTemporaryFile(**options))
            return made[-1]

        for what, files in (
            (
                "video",
                types.SimpleNamespace(
                    NamedTemporaryFile=copy, TemporaryFile=tempfile.TemporaryFile
                ),
            ),
            (
                "video decoder's error output",
                types.SimpleNamespace(NamedTemporaryFile=named, TemporaryFile=no_space),
            ),
        ):
            with self.subTest(what=what):
                with (
                    mock.patch.object(video_worker, "tempfile", files),
                    mock.patch.object(video_worker.subprocess, "Popen") as spawn,
                    self.assertRaises(APIError) as caught,
                ):
                    decode()
                error = caught.exception
                self.assertEqual(
                    (error.status, error.message, error.code),
                    (
                        503,
                        f"{what} could not be held on disk: {NO_SPACE}",
                        "video_unavailable",
                    ),
                )
                spawn.assert_not_called()
                self.assertFalse(document_worker._workers)
        self.assertEqual(len(copies), 1)
        self.assertEqual(copies[0].offered, [b"video", b"o"])
        self.assertTrue(copies[0].closed)
        self.assertEqual(len(made), 1)
        self.assertTrue(made[0].closed)
        self.assertFalse(os.path.exists(made[0].name))


if __name__ == "__main__":
    unittest.main()
