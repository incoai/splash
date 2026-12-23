"""The pictures and videos a server makes (`splash serve --generation`): one at a
time, in the order they were asked for.

Each is a `splash generate` of its own. So what it makes, refuses and says is
the command's; the server neither decodes files nor waits for the GPU in the process that answers
for its chat model; and a stop or a failure ends that one program.
"""

import contextlib
import json
import mmap
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from install import paths

from .diagnostics import log_unexpected, print_status
from .errors import APIError, held_on_disk
from .supervision import THRESHOLDS

# The most that wait for the one that runs.
MAX_WAITING = 16
# How many videos that ended stay, the last ones.
MAX_KEPT = 32
# The percent done as each of these stages begins and ends. Of the 128 seconds
# that 5 seconds of video at 832x480 take, the decoder has the last 21.
STAGES = {"denoise": (0, 85), "decode": (85, 99)}
# The command, without its arguments.
COMMAND = (sys.executable, "-P", "-m", "server.generate")
# macOS tells the format of a sound or a video by its file's suffix.
SUFFIX = re.compile(r"\.[A-Za-z0-9]{1,8}")


class Job:
    """A generation asked for, in a folder of its own. adapters is the folder of
    the LoRAs it may name, or None."""

    def __init__(self, folder, adapters):
        self.id = folder.name
        self.folder, self.adapters = folder, adapters
        # The command's, as text, and as it reads them (generate.add_arguments).
        self.arguments, self.args = [], None
        # queued, in_progress, completed or failed, as OpenAI's Videos API says it.
        self.status = "queued"
        self.progress = 0
        # What its program does (generate.Report.STAGES), and of those steps that
        # denoise the one it is at, from 1; None before, and of a step also where
        # the model's file alone says how many there are.
        self.stage = self.step = None
        self.created_at, self.completed_at = time.time(), None
        # How many seconds it took to make, without the wait for its turn.
        self.made_in = None
        # Set once it is made, has failed or is taken off; the APIError it then has
        # unless it is made.
        self.ended, self.error = threading.Event(), None
        self.process = None
        # The bytes of what it made (keep).
        self.made = None

    def write(self, name, suffix, data):
        """The path of a file given with it."""
        path = self.folder / (name + (suffix if SUFFIX.fullmatch(suffix) else ""))
        path.write_bytes(data)
        return path

    def told(self, message):
        """A message of the command's for a client, who knows files by their names
        and not by where this Mac has them, and options as a request's fields."""
        for folder in filter(None, (self.folder, self.adapters)):
            message = message.replace(f"{folder}/", "")
        return re.sub(
            r"(?<!\S)--([a-z][a-z-]*)", lambda name: name[1].replace("-", "_"), message
        )

    def follow(self, stage, done, total):
        """Take in how far its program is."""
        self.stage, self.step = stage, None
        if stage in STAGES:
            start, end = STAGES[stage]
            self.progress = start + (end - start) * done // total
        if stage == "denoise" and self.args.steps:
            # In parts of a step.
            self.step = min(done * self.args.steps // total + 1, self.args.steps)

    def check(self):
        """Raise the error it has ended with, unless it is made."""
        if self.error is not None:
            raise self.error

    def keep(self):
        """Map what it made: macOS deletes a temporary file that nobody read for
        three days, and the bytes of one that is mapped stay."""
        with self.args.output.open("rb") as file:
            self.made = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)

    def clear(self):
        """Delete its files. Who reads what it made meanwhile holds that."""
        self.made = None
        shutil.rmtree(self.folder, ignore_errors=True)

    def clear_given(self):
        """Delete all but what it made."""
        for path in [*self.folder.glob("*")]:
            if path != self.args.output:
                path.unlink(missing_ok=True)


class GenerationJobs:
    """A server's jobs and the thread that makes them. make_room is called ahead
    of each, to free memory for it, and may raise an APIError where it cannot.
    adapters is the folder of the LoRAs that a request may name, or None."""

    def __init__(self, make_room, adapters=None):
        self._make_room = make_room
        self._adapters = adapters
        self._root = tempfile.TemporaryDirectory(prefix="splash-generation-")
        # By its own path, as the engine names what it cannot write (Job.told):
        # $TMPDIR leads through a link.
        self._folder = Path(self._root.name).resolve()
        # By ID, in the order they were asked for.
        self._jobs = {}
        self._closed = False
        self._changed = threading.Condition()
        self._thread = threading.Thread(
            target=self._run, name="splash-generation", daemon=True
        )
        self._thread.start()

    def of_kind(self, kind):
        """The jobs of a kind (new) that wait, run or stay, the oldest first."""
        with self._changed:
            return [job for job in self._jobs.values() if job.id.startswith(f"{kind}_")]

    def _kept(self):
        return [job for job in self.of_kind("video") if job.ended.is_set()]

    def stats(self):
        with self._changed:
            states = [job.status for job in self._jobs.values()]
            kept = len(self._kept())
        return {
            "running": states.count("in_progress"),
            "waiting": states.count("queued"),
            "waiting_capacity": MAX_WAITING,
            "kept": kept,
            "kept_capacity": MAX_KEPT,
        }

    @contextlib.contextmanager
    def new(self, kind):
        """A new job of a kind, "image" or "video", to give its files and arguments;
        with those it waits for its turn."""
        job = Job(self._folder / f"{kind}_{secrets.token_hex(12)}", self._adapters)
        try:
            with held_on_disk("the request's files", "generation_unavailable"):
                job.folder.mkdir()
                yield job
            self._enqueue(job)
        except BaseException:
            job.clear()
            raise

    def _enqueue(self, job):
        with self._changed:
            if self._closed:
                raise _shutdown()
            if self.stats()["waiting"] >= MAX_WAITING:
                raise APIError(
                    503,
                    f"{MAX_WAITING} generations wait already; retry once one has begun",
                    "generation_overloaded",
                )
            self._jobs[job.id] = job
            self._changed.notify_all()

    def remove(self, job):
        """Take a job off, stopping it if it runs, and delete its files."""
        with self._changed:
            if self._jobs.pop(job.id, None) is None:
                return
            if not job.ended.is_set():
                job.error = APIError(404, "the video was deleted", "not_found_error")
                job.ended.set()
            if not _stop(job):
                job.clear()

    def stop(self):
        """Take no more jobs, and fail those that wait or run."""
        with self._changed:
            self._closed = True
            self._changed.notify_all()
            for job in [*self._jobs.values()]:
                if not job.ended.is_set():
                    self._finish(job, _shutdown())
                    _stop(job)

    def close(self):
        """Stop, wait for the program that runs to end, and delete all files."""
        self.stop()
        self._thread.join()
        self._root.cleanup()

    def _run(self):
        while job := self._next():
            start = time.monotonic()
            try:
                error = self._make(job)
            except Exception as failure:
                log_unexpected(failure)
                error = APIError(500, "internal server error", "internal_server_error")
            with self._changed:
                if job.ended.is_set():
                    # Taken off or stopped meanwhile.
                    job.clear()
                    outcome, error = "stopped", None
                else:
                    job.clear_given()
                    if error is None:
                        job.made_in = round(time.monotonic() - start, 1)
                    self._finish(job, error)
                    outcome = f"failed: {error.message}" if error else "done"
            seconds = time.monotonic() - start
            print_status(
                f"Generation · {job.id} · {outcome} · {seconds:.1f} s",
                error=error is not None,
            )

    def _next(self):
        """The next job, once there is one; None once the server stops."""
        with self._changed:
            while not self._closed:
                for job in self._jobs.values():
                    if job.status == "queued":
                        job.status = "in_progress"
                        return job
                self._changed.wait()
        return None

    def _make(self, job):
        """Run a job's program, and return the error it fails with, if it does."""
        with contextlib.suppress(APIError):
            self._make_room()
        with self._changed:
            if job.ended.is_set():
                return None
            job.process = _start(job)
        print_status(f"Generation · {job.id} · {job.args.model.name}")
        try:
            error = _follow(job)
            if error is None and not job.ended.is_set():
                job.keep()
            return error
        finally:
            job.process = None

    def _finish(self, job, error=None):
        """Have a job end as made, or as failed with an error."""
        with self._changed:
            if error is None:
                job.status, job.progress = "completed", 100
            else:
                job.status, job.error = "failed", error
                # By the job's line, or the one of the server's stop.
                error.logged = True
            job.stage = job.step = None
            job.completed_at = time.time()
            job.ended.set()
            for old in self._kept()[:-MAX_KEPT]:
                self.remove(old)


def _shutdown():
    return APIError(503, "server is shutting down", "server_shutdown")


def _start(job):
    """The command for a job, in a process group of its own: a Ctrl+C in the
    server's terminal reaches it through the server alone. Offline, so that no
    request has a model downloaded."""
    environment = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONPATH=str(paths.ROOT))
    with (job.folder / "log").open("wb") as log:
        return subprocess.Popen(
            [*COMMAND, *job.arguments],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=log,
            env=environment,
            process_group=0,
        )


def _stop(job):
    """Whether a job's program runs, which is then to end."""
    # Read once: it is None as soon as the program has ended.
    process = job.process
    if process is None:
        return False
    end(process)
    return True


def end(process):
    """Have a program, which leads a process group of its own, end as on Ctrl+C, and
    kill it where that takes longer than an engine may."""
    process.terminate()

    def kill():
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)

    timer = threading.Timer(THRESHOLDS.stop_grace, kill)
    timer.daemon = True
    timer.start()


def _follow(job):
    """Read a job's events until its program ends, and return the error it fails
    with, if it does and was not stopped."""
    failure = None
    with job.process as process:
        for line in process.stdout:
            event = json.loads(line)
            if event["event"] == "error":
                failure = event
            elif event["event"] == "progress":
                job.follow(event["stage"], event["done"], event["total"])
    if process.returncode == 0 or job.ended.is_set():
        return None
    if failure is None:
        said = (job.folder / "log").read_text(errors="replace")
        print_status(f"Generation · {job.id} · {said[-1000:].strip()}", error=True)
        failure = {"message": "the generation ended unexpectedly", "fault": "engine"}
    # Clients ask again after a 5xx: for what is refused that would fail again.
    status = 500 if failure.get("fault") == "engine" else 400
    return APIError(status, job.told(failure["message"]), "generation_failed")
