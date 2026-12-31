"""Run PDFium in a disposable, sandboxed process within memory and time budgets."""

import atexit
import ctypes
import json
import math
import os
import resource
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

from .errors import APIError, held_on_disk, write_all

MAX_SECONDS = 30.0
MAX_MEMORY_BYTES = 1024 * 1024 * 1024
MAX_OUTPUT_BYTES = 64 * 1024 * 1024
POLL_SECONDS = 0.01
# The folder that holds the server package, which the worker's -m imports.
ROOT = Path(__file__).resolve().parents[1]
SANDBOX_EXEC = "/usr/bin/sandbox-exec"
# sandbox-exec's EX_OSERR: it could not apply the profile or start the interpreter.
SANDBOX_FAILED = 71
# (deny default) leaves kern.procargs2 of other processes open, so process-info is
# denied by name; PDFium stops (SIGTRAP) unless it may query itself.
PROFILE = """(version 1)
(deny default)
(allow sysctl-read
  (sysctl-name "hw.machine")
  (sysctl-name "kern.hostname")
  (sysctl-name "kern.osrelease")
  (sysctl-name "kern.ostype")
  (sysctl-name "kern.version"))
(allow file-read*
  (literal "/") ; the interpreter aborts as it starts without it
  (subpath "/System")
  (subpath "/usr/lib")
  (subpath "/Library/Fonts")
  (literal (param "ROOT"))
  (subpath (param "SERVER")))
(deny process-info*)
(allow process-info* (target self))
"""
# The kernel's MAXSYMLINKS.
MAX_LINKS = 32
_workers = set()
_workers_lock = threading.Lock()


class _RusageInfo(ctypes.Structure):
    # Darwin's rusage_info_v2 layout.
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64)
        for name in (
            "user_time",
            "system_time",
            "pkg_idle_wkups",
            "interrupt_wkups",
            "pageins",
            "wired_size",
            "resident_size",
            "phys_footprint",
            "proc_start_abstime",
            "proc_exit_abstime",
            "child_user_time",
            "child_system_time",
            "child_pkg_idle_wkups",
            "child_interrupt_wkups",
            "child_pageins",
            "child_elapsed_abstime",
            "diskio_bytesread",
            "diskio_byteswritten",
        )
    ]


_libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
_libproc.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
_libproc.proc_pid_rusage.restype = ctypes.c_int

_libproc._dyld_get_image_header.argtypes = [ctypes.c_uint32]
_libproc._dyld_get_image_header.restype = ctypes.c_void_p
# mach_header_64, and the load commands that name a library: LC_LOAD_DYLIB,
# LC_LOAD_WEAK_DYLIB and LC_REEXPORT_DYLIB.
_MACH_HEADER = struct.Struct("<8I")
_LOAD_LIBRARY = frozenset({0xC, 0x80000018, 0x8000001F})


def _memory_bytes(pid):
    usage = _RusageInfo()
    if _libproc.proc_pid_rusage(pid, 2, ctypes.byref(usage)):
        raise OSError(ctypes.get_errno(), "cannot inspect worker")
    return max(usage.resident_size, usage.phys_footprint)


def _stop(process):
    if process.poll() is None:
        process.kill()
    process.wait()


@atexit.register
def _close_workers():
    with _workers_lock:
        workers = tuple(_workers)
    for process in workers:
        _stop(process)


class Worker:
    """A supervised process, stopped when the context is left."""

    def __init__(self, *, name, work, code, max_seconds, max_memory_bytes, remaining):
        self.name = name
        self.work = work
        self.code = code
        self.max_seconds = max_seconds
        self.max_memory_bytes = max_memory_bytes
        self.remaining = remaining
        self.duration = min(max_seconds, remaining)
        self.deadline = time.monotonic() + self.duration
        self.process = None

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        process = self.process
        if process is None:
            return
        _stop(process)
        for pipe in (process.stdin, process.stdout, process.stderr):
            if pipe is not None:
                pipe.close()
        with _workers_lock:
            _workers.discard(process)

    def start(self, spawn, *arguments, **options):
        try:
            self.process = spawn(*arguments, **options)
        except OSError:
            raise self._unavailable() from None
        with _workers_lock:
            _workers.add(self.process)
        return self.process

    def check(self):
        """Raise once the worker is past its deadline or over its memory budget."""
        if time.monotonic() >= self.deadline:
            if self.remaining <= self.max_seconds:
                raise APIError(504, "request timed out", "request_timeout")
            raise APIError(400, f"{self.work} exceeded the time limit")
        try:
            memory = _memory_bytes(self.process.pid)
        except OSError:
            if self.process.poll() is not None:
                return
            raise APIError(
                503, f"{self.name} memory measurement failed", self.code
            ) from None
        if memory > self.max_memory_bytes:
            raise APIError(400, f"{self.work} exceeded the memory limit")

    def wait(self):
        """The worker's exit status once it ends."""
        while self.process.poll() is None:
            self.check()
            try:
                self.process.wait(timeout=POLL_SECONDS)
            except subprocess.TimeoutExpired:
                pass
        if self.process.returncode == SANDBOX_FAILED:
            raise self._unavailable()
        return self.process.returncode

    def failed(self):
        return APIError(400, f"{self.work} failed or exceeded its resource limit")

    def _unavailable(self):
        return APIError(503, f"{self.name} could not start", self.code)


def _links(path):
    """The symbolic links that resolving the absolute `path` follows."""
    links = []
    resolved = Path("/")
    pending = list(Path(path).parts[1:])
    while pending and len(links) < MAX_LINKS:
        part = pending.pop(0)
        if part == "..":
            resolved = resolved.parent
            continue
        candidate = resolved / part
        if not candidate.is_symlink():
            resolved = candidate
            continue
        links.append(candidate)
        target = Path(os.readlink(candidate))
        if target.is_absolute():
            resolved = Path("/")
            pending[:0] = target.parts[1:]
        else:
            pending[:0] = target.parts
    return links


def _libraries():
    """The libraries this process's images link by absolute path, but for the system's:
    a Python that pyenv built links Homebrew's, and does not start without them."""
    libraries = set()
    for index in range(_libproc._dyld_image_count()):
        header = _libproc._dyld_get_image_header(index)
        if not header:
            continue
        *_, count, size, _, _ = _MACH_HEADER.unpack(
            ctypes.string_at(header, _MACH_HEADER.size)
        )
        commands = ctypes.string_at(header + _MACH_HEADER.size, size)
        start = 0
        for _ in range(count):
            command, length, name = struct.unpack_from("<3I", commands, start)
            if command in _LOAD_LIBRARY:
                path = commands[start + name : start + length].rstrip(b"\0")
                if path.startswith(b"/") and not path.startswith(
                    (b"/usr/lib/", b"/System/")
                ):
                    libraries.add(os.fsdecode(path))
            start += length
    return sorted(libraries)


def _sandbox():
    """The sandbox-exec command that runs the interpreter under PROFILE."""
    prefixes = (sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix)
    # By the names they are linked by, which an upgrade repoints.
    libraries = _libraries()
    links = [
        link
        for path in (sys.executable, *prefixes, *libraries)
        for link in _links(path)
    ]
    app = Path(sys.base_prefix, "Resources/Python.app/Contents/MacOS/Python")
    # The kernel checks real paths, and each symbolic link on the way as a read of it.
    # A framework build's interpreter is a launcher that starts its Python.app.
    interpreters = [
        os.path.realpath(path) for path in (sys.executable, app) if Path(path).is_file()
    ]
    folders = {
        str(folder)
        for path in (sys.executable, os.path.realpath(sys.executable))
        for parent in Path(path).parents
        for real in [Path(os.path.realpath(parent))]
        for folder in (real, *real.parents)
    }
    parameters = {
        "ROOT": str(ROOT),
        "SERVER": str(ROOT / "server"),
    }

    def allow(operation, kind, name, paths):
        """The rule for `paths`; none for no paths, as a bare allow allows all."""
        filters = []
        for index, path in enumerate(dict.fromkeys(paths)):
            parameters[f"{name}{index}"] = path
            filters.append(f'\n  ({kind} (param "{name}{index}"))')
        return f"(allow {operation}{''.join(filters)})\n" if filters else ""

    profile = (
        PROFILE
        + allow("process-exec", "literal", "PYTHON", interpreters)
        + allow("file-read*", "subpath", "PREFIX", map(os.path.realpath, prefixes))
        + allow("file-read*", "literal", "LIBRARY", map(os.path.realpath, libraries))
        + allow("file-read-metadata", "literal", "LINK", map(str, links))
        + allow("file-read-metadata", "literal", "FOLDER", sorted(folders))
    )
    return [
        SANDBOX_EXEC,
        *(f"-D{name}={value}" for name, value in parameters.items()),
        "-p",
        profile,
        "--",
    ]


def _start(arguments, source, output):
    """Start the sandboxed interpreter, without the environment's secrets."""
    return subprocess.Popen(
        [*_sandbox(), sys.executable, "-B", *arguments],
        stdin=source,
        stdout=output,
        stderr=subprocess.DEVNULL,
        cwd=ROOT,
        env={},
    )


def render(payload, budget):
    """Render a PDF in a worker within what is left of its request's `budget`."""
    worker = Worker(
        name="document worker",
        work="PDF processing",
        code="document_unavailable",
        max_seconds=MAX_SECONDS,
        max_memory_bytes=MAX_MEMORY_BYTES,
        remaining=budget.remaining_time(),
    )
    # A file lets the child enforce its output limit without blocking on a pipe reader.
    # Left in this order, the worker's process stops before its files close.
    with ExitStack() as files, worker:
        with held_on_disk("PDF", worker.code):
            source = files.enter_context(tempfile.TemporaryFile(buffering=0))
            write_all(source, payload)
            source.seek(0)
        with held_on_disk("rendered PDF", worker.code):
            output = files.enter_context(tempfile.TemporaryFile())
        limits = worker.duration, budget.remaining_bytes, budget.remaining_pages
        worker.start(
            _start, ["-m", "server.document_worker", *map(str, limits)], source, output
        )
        if worker.wait() != 0:
            raise worker.failed()
        output.seek(0)
        encoded = output.read(MAX_OUTPUT_BYTES + 1)
        if len(encoded) > MAX_OUTPUT_BYTES:
            raise APIError(400, "rendered PDF exceeds the size limit")
        try:
            result = json.loads(encoded)
        except (ValueError, UnicodeError):
            raise APIError(
                500,
                "document worker returned an invalid result",
                "document_worker_failed",
            ) from None
        if "error" in result:
            error = result["error"]
            raise APIError(error["status"], error["message"], error["code"])
        return result["pages"]


def main():
    from .documents import PNG_THREADS, DocumentBudget, render_pages

    duration = float(sys.argv[1])
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_OUTPUT_BYTES, MAX_OUTPUT_BYTES))
    # The time of all threads counts together.
    cpu_seconds = max(1, math.ceil(duration)) * (1 + PNG_THREADS)
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
    # The parent stops the worker at `duration`; this ends it where the parent is gone.
    signal.setitimer(signal.ITIMER_REAL, duration + 1)
    # macOS does not enforce RLIMIT_AS, so the parent measures the footprint instead.
    budget = DocumentBudget(time.monotonic() + duration, *map(int, sys.argv[2:]))
    try:
        pages = render_pages(sys.stdin.buffer.read(), budget)
        result = {"pages": [asdict(page) for page in pages]}
    except APIError as error:
        result = {
            "error": {
                "status": error.status,
                "message": error.message,
                "code": error.code,
            }
        }
    json.dump(result, sys.stdout, ensure_ascii=False, separators=(",", ":"))


if __name__ == "__main__":
    main()
