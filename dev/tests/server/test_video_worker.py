"""The worker that decodes a video or a sound (server/video_worker.py) under the
supervision it shares with the document worker (document_worker.Worker): its
deadlines, memory budget and sandbox, the statuses a decoder ends with and a
disk that cannot hold its files, run with a stand-in for the engine binary's
decoder, which test_muse_glimmer_videos and test_references run where the binary
is built. FillingDisk
and no_space stand in for a full disk here, in test_document_worker and in
test_muse_glimmer_videos."""

import errno
import io
import math
import os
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
    """The raw file (FileIO) of a temporary file on a disk that fills as it
    is written: its first write takes all it is offered but the last byte,
    as one to a filling disk may, and each later one fails with ENOSPC. It
    keeps what each write was offered."""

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
        """A temporary file on a new one, kept in `files`, as tempfile opens
        one: the raw file itself where `buffering` is 0, else buffered
        (io.BufferedRandom), which reports a write whole until it flushes,
        and fails again as it closes where a flush failed."""
        files.append(cls())
        return files[-1] if buffering == 0 else io.BufferedRandom(files[-1])


def no_space(**options):
    """A temporary file a full disk cannot make."""
    raise OSError(errno.ENOSPC, NO_SPACE)


# The engine binary's decoder, as video_frames reads it: a track of three
# frames at 10 a second, then each frame asked for at 2 x 1 pixels, each of
# its bytes its index.
DECODER = r"""
import struct, sys
sys.stdout.buffer.write(b'{"frames": 3, "fps": 10}\n')
sys.stdout.buffer.flush()
for index in map(int, sys.stdin.readline().split()):
    sys.stdout.buffer.write(struct.pack("<II", 2, 1) + bytes([index]) * 6)
sys.stdout.buffer.flush()
"""
# One of a user's file, as file_frames reads it: the times of 15 seconds at 600
# frames a second, and then none of its frames. It ends where nothing comes back.
TIMED = r"""
import json, signal, sys
signal.alarm(10)
times = [index / 600 for index in range(9000)]
print(json.dumps({"frames": 9000, "fps": 600, "times": times}), flush=True)
sys.stdin.readline()
"""
# One of a sound, as file_sound reads it: five samples of which two are wanted.
SOUND = r"""
import sys
sys.stdout.buffer.write(b'{"samples": 5}\n' + bytes(range(16)))
"""
# A decoder that never writes, and one that ends its output but not itself.
SLEEPING = "import time; time.sleep(10)"
CLOSED = "import os, time; os.close(1); time.sleep(10)"
# One whose line is longer than any is read, and which waits for indices.
OVERLONG = (
    f"import sys; print(' ' * {video_worker.MAX_LINE_BYTES + 1}, flush=True); "
    "sys.stdin.readline()"
)
# One that refuses the file as a video and says why, as the binary's does.
UNDECODABLE = (
    "import sys; sys.stderr.write('error: the file is not a video\\n'); "
    f"sys.exit({video_worker.NOT_A_VIDEO})"
)
# One that writes without an end.
ENDLESS = "import os\nwhile True: os.write(1, bytes(1 << 16))"


def decode(remaining=60.0):
    """The tracks video_frames chose from, the indices it returned and the
    frames it took, choosing a track's first frame and its last twice."""
    tracks, taken = [], []

    def choose(frames, fps):
        tracks.append((frames, fps))
        return [0, frames - 1, frames - 1]

    def take(position, height, width, rgb):
        taken.append((position, height, width, bytes(rgb)))

    indices = video_worker.video_frames(
        sys.executable, b"video", ".mp4", choose, take, remaining
    )
    return tracks, indices, taken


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
            tracks, indices, taken = decode()
        self.assertEqual(tracks, [(3, 10)])
        self.assertEqual(indices, [0, 2, 2])
        self.assertEqual(
            taken,
            [
                (0, 1, 2, bytes([0]) * 6),
                (1, 1, 2, bytes([2]) * 6),
                (2, 1, 2, bytes([2]) * 6),
            ],
        )
        self.assertIsNotNone(children[0].poll())
        self.assertFalse(document_worker._workers)

    def test_a_file_may_be_of_a_high_frame_rate_and_a_large_size(self):
        tracks = []

        def choose(*track):
            tracks.append(track)
            return []

        # It may take more memory than a request's, as one of 8K does.
        with (
            self.decoder(TIMED, []),
            mock.patch.object(
                document_worker,
                "_memory_bytes",
                return_value=video_worker.MAX_MEMORY_BYTES + 1,
            ),
        ):
            video_worker.file_frames(sys.executable, "a.mov", 15, choose, None)
        self.assertEqual(tracks, [(9000, 600, [index / 600 for index in range(9000)])])

    def test_a_sound_comes_as_the_decoder_writes_it(self):
        def sound():
            return video_worker.file_sound(sys.executable, "a.m4a", 32_000, 2, True)

        with self.decoder(SOUND, []):
            self.assertEqual(sound(), (5, bytes(range(16))))
        for script, status, message in (
            (UNDECODABLE, 400, "sound could not be decoded: the file is not a video"),
            (ENDLESS, 400, "sound processing failed or exceeded its resource limit"),
            ("print(1)", 500, "sound decoder returned an invalid result"),
        ):
            children = []
            with self.subTest(message=message), self.decoder(script, children):
                with self.assertRaises(APIError) as caught:
                    sound()
                error = caught.exception
                self.assertEqual((error.status, error.message), (status, message))
                self.assertIsNotNone(children[0].poll())
        self.assertFalse(document_worker._workers)

    def test_the_request_s_deadline_times_it_out(self):
        # Whether the decoder writes nothing or ends its output and hangs,
        # which its failure waits for under the same supervision; the
        # deadline leaves the stand-in time to start and end its output.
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
            (OVERLONG, 500, "video decoder returned an invalid result"),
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
        # The video's copy, which the decoder opens by its path, and the file
        # the decoder says why it refuses a video in: a disk that cannot hold
        # either refuses the video with the 503 of one the server cannot take
        # now, as a decoder that cannot start does, before any decoder
        # starts. The copy is written unbuffered, the rest of it again where
        # the disk filled (FillingDisk), which a buffered copy, or a write
        # that left the rest unwritten, would not; each file is closed.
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
