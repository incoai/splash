"""Concise console diagnostics without request-body logging."""

import atexit
import collections
import io
import itertools
import os
import select
import signal
import sys
import threading
import time
import traceback
from pathlib import Path

_PACKAGE = Path(__file__).resolve().parent

# One thread writes every console line, so a stalled stdout or stderr blocks it
# alone. A line that finds this many waiting is dropped and counted.
CONSOLE_LINES = 1024
# The longest a wait for console lines may hold the process or the log up.
LAST_LINES_SECONDS = 1.0


class _Console:
    def __init__(self):
        # Lines to write, and those held behind a failed engine's (hold), each
        # (when taken, stream, text).
        self._waiting = collections.deque()
        self._held = collections.deque()
        self._changed = threading.Condition()
        self._taken = 0
        self._dropped = 0
        self._unsaid = 0
        self._writing = None
        # The engines' relays still reading, and when held lines go out at the
        # latest.
        self._relays = set()
        self._holds = {}
        writer = threading.Thread(
            target=self._write, name="splash-console", daemon=True
        )
        # Stop signals stay blocked here so that one sent while the launcher blocks
        # its own stays pending for the program it starts (launcher.STOP_SIGNALS).
        mask = signal.pthread_sigmask(signal.SIG_BLOCK, (signal.SIGINT, signal.SIGTERM))
        try:
            writer.start()
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, mask)

    def put(self, line, *, error, relay=None):
        stream = sys.stderr if error else sys.stdout
        with self._changed:
            if len(self._waiting) + len(self._held) >= CONSOLE_LINES:
                self._dropped += 1
                self._unsaid += 1
                return
            self._append(stream, f"{line}\n", relay)

    def _append(self, stream, line, relay):
        self._taken += 1
        entry = (self._taken, stream, line)
        if self._holds and relay not in self._holds:
            self._held.append(entry)
        else:
            self._waiting.append(entry)
        self._changed.notify_all()

    def _written_up_to(self, last):
        # A failed engine's lines pass the held ones, so lines are not written in
        # the order taken.
        return (self._writing is None or self._writing > last) and all(
            taken > last for taken, _, _ in itertools.chain(self._waiting, self._held)
        )

    def flush(self, timeout):
        with self._changed:
            # The warning about dropped lines takes a place too (_write).
            last = self._taken + (1 if self._unsaid else 0)
            return self._changed.wait_for(lambda: self._written_up_to(last), timeout)

    def stats(self):
        with self._changed:
            return {"dropped_lines": self._dropped}

    def relay(self, stream):
        def forward():
            try:
                with io.BufferedReader(stream) as lines:
                    for line in lines:
                        text = line.decode("utf-8", "replace").removesuffix("\n")
                        self.put(text, error=True, relay=thread)
            finally:
                with self._changed:
                    self._relays.discard(thread)
                    self._release(thread)
                    self._changed.notify_all()

        thread = threading.Thread(
            target=forward, name="splash-engine-console", daemon=True
        )
        # Listed before it starts: it may end at once.
        with self._changed:
            self._relays.add(thread)
        try:
            thread.start()
        except BaseException:
            with self._changed:
                self._relays.discard(thread)
            raise
        return thread

    def hold(self, relay):
        with self._changed:
            if relay in self._relays:
                self._holds[relay] = time.monotonic() + LAST_LINES_SECONDS
                self._changed.notify_all()

    def _release(self, relay):
        if self._holds.pop(relay, None) is not None and not self._holds:
            self._waiting.extend(self._held)
            self._held.clear()

    def finish(self, timeout):
        # An engine stopped before the exit may still have last lines on the way.
        with self._changed:
            self._changed.wait_for(
                lambda: (
                    not self._relays
                    and not self._unsaid
                    and self._written_up_to(self._taken)
                ),
                timeout,
            )

    def _write(self):
        while True:
            with self._changed:
                while True:
                    now = time.monotonic()
                    for relay, due in list(self._holds.items()):
                        if due <= now:
                            self._release(relay)
                    if self._waiting:
                        break
                    due = min(self._holds.values(), default=None)
                    self._changed.wait(None if due is None else due - now)
                self._writing, stream, line = self._waiting.popleft()
                if self._unsaid:
                    self._append(sys.stderr, _dropped_warning(self._unsaid), None)
                    self._unsaid = 0
            _write_line(stream, line)
            with self._changed:
                self._writing = None
                self._changed.notify_all()


def _dated(message):
    return f"{time.strftime('%F %T')} {message}"


def _dropped_warning(count):
    lines = "line" if count == 1 else "lines"
    return _dated(
        f"Warning · {count:,} console {lines} "
        "dropped while the output stopped draining\n"
    )


def _write_line(stream, line):
    # Straight to the descriptor: a write blocked on a stalled pipe must not hold
    # the lock of Python's buffered stdio, which the interpreter's exit takes.
    try:
        try:
            descriptor = stream.fileno()
        except io.UnsupportedOperation:
            stream.write(line)
            stream.flush()
            return
        data = memoryview(line.encode(stream.encoding, "backslashreplace"))
        while data:
            try:
                data = data[os.write(descriptor, data) :]
            except BlockingIOError:
                # Another program can leave a shared terminal nonblocking.
                select.select((), (descriptor,), ())
    except Exception:
        pass


_console = _Console()
atexit.register(_console.finish, LAST_LINES_SECONDS)


def flush_console(timeout):
    """Whether the lines printed so far were written within `timeout` seconds."""
    return _console.flush(timeout)


def console_stats():
    """The console lines dropped since the server started (/status)."""
    return _console.stats()


def relay_engine_lines(stream):
    """The thread that prints an engine's stderr lines until it closes."""
    return _console.relay(stream)


def hold_behind_engine(relay):
    """Hold lines printed from now on behind those `relay`'s engine still writes."""
    _console.hold(relay)


def _print_uncaught(kind, error, trace, heading=""):
    """sys.excepthook through the console: a stalled stderr never delays the exit."""
    lines = traceback.format_exception(kind, error, trace)
    print_line(heading + "".join(lines).rstrip("\n"), error=True)


def _print_uncaught_in_thread(uncaught):
    """threading.excepthook; nothing for SystemExit, as threading's own."""
    if uncaught.exc_type is SystemExit:
        return
    thread = uncaught.thread
    name = thread.name if thread is not None else threading.get_ident()
    _print_uncaught(
        uncaught.exc_type,
        uncaught.exc_value,
        uncaught.exc_traceback,
        f"Exception in thread {name}:\n",
    )


sys.excepthook = _print_uncaught
threading.excepthook = _print_uncaught_in_thread


def log_unexpected(error):
    """Print an error's type and place, never its message: it may carry request data."""
    try:
        location = ""
        for frame, line in traceback.walk_tb(error.__traceback__):
            path = Path(frame.f_code.co_filename).resolve()
            if path.is_relative_to(_PACKAGE):
                location = f" · {path.relative_to(_PACKAGE.parent)}:{line}"
        print_status(
            f"Error · internal_server_error · {type(error).__name__}{location}",
            error=True,
        )
    except Exception:
        pass


def print_line(line, *, error=False):
    """Print `line` whole on stdout, or on stderr for an error."""
    _console.put(line, error=error)


def print_status(message, *, error=False):
    print_line(_dated(message), error=error)


def _reasoning_parts(reasoning):
    """The effort sent and the one rendered, and whether the request thinks."""
    sent, effort = reasoning["sent_effort"], reasoning["effort"]
    if (template := reasoning.get("template_effort")) is not None:
        rendered = f"{template} (chat_template_kwargs)"
        parts = [
            f"effort {rendered}"
            if sent in (None, template)
            else f"effort {sent} → {rendered}"
        ]
    else:
        parts = [f"effort {'absent' if sent is None else sent}"]
        if effort not in (None, sent):
            parts[0] += f" → {effort}"
    if reasoning["enable_thinking"] is not None:
        parts.append(f"enable_thinking {str(reasoning['enable_thinking']).lower()}")
    if reasoning["thinking"] is not None:
        parts.append("thinking on" if reasoning["thinking"] else "thinking off")
    return parts


def _reuse_end(end, tokens):
    """Where a start's reuse stopped (backend.REUSE_ENDS)."""
    if end == "prefix_end":
        return f"reuse ended: prompt parts from the cache at {tokens:,}"
    if end == "kv_without_state":
        return f"reuse ended: KV matched {tokens:,} tokens past the last state"
    if end == "disk_read_failed":
        return f"reuse ended: an SSD read to {tokens:,} failed"
    return "reuse ended: nothing matched"


def _request(record):
    """The request's id, as the engine's own lines and `/status` give it."""
    if record.get("request_id") is None:
        return []
    return [f"request {record['request_id']}"]


def print_request(record):
    outcome = record["outcome"]
    if outcome == "error":
        parts = ["Error", *_request(record), record["error_code"]]
        # The engine's own wording, never the request's error message, which may
        # quote it.
        if record.get("engine_reason"):
            parts.append(record["engine_reason"])
        if record.get("remedy"):
            parts.append(record["remedy"])
        print_status(" · ".join(parts), error=True)
        return
    if outcome == "retry":
        # The restarted engine runs the request again under another id.
        print_status(
            " · ".join(["Retry", *_request(record), "after the engine restart"])
        )
        return
    if outcome == "started":
        parts = [
            "Started",
            *_request(record),
            f"input {record['prompt_tokens']:,}",
            f"cached {record['cached_tokens']:,}",
        ]
        if record.get("reuse_end"):
            parts.append(_reuse_end(record["reuse_end"], record["reuse_end_tokens"]))
        if "reasoning" in record:
            parts.extend(_reasoning_parts(record["reasoning"]))
        print_status(" · ".join(parts))
        return
    metrics = record.get("metrics", {})
    latency = metrics.get("request_latency", {})
    cache = metrics.get("cache", {})
    parts = [
        "Cancelled" if outcome == "cancelled" else "Done",
        *_request(record),
        f"input {record['prompt_tokens']:,}",
        f"cached {cache.get('matched_tokens', 0):,}",
    ]
    # Read from cached blocks another request computed, past its cached prefix.
    if cache.get("deduplicated_tokens"):
        parts.append(f"deduplicated {cache['deduplicated_tokens']:,}")
    parts.append(f"output {record.get('completion_tokens', 0):,}")
    tools = record.get("tools")
    if isinstance(tools, dict) and tools.get("count"):
        parts.append(f"tools {tools['count']}·{tools.get('signature', '')}")
    ttft = latency.get("ttft_ms")
    speed = latency.get("stream_tokens_per_second")
    if ttft is not None:
        parts.append(f"TTFT {ttft / 1000:.1f}s")
    if speed is not None:
        parts.append(f"{speed:.1f} tok/s")
    engine = metrics.get("engine")
    if engine is not None:
        parts.append(f"prefill {engine['prefill_wall_ms'] / 1000:.1f}s")
        parts.append(f"decode {engine['decode_wall_ms'] / 1000:.1f}s")
    speculation = metrics.get("speculation", {})
    if speculation.get("cycles"):
        # Each verified draft yields the tokens it accepted and one more.
        per_cycle = 1 + speculation["accepted_draft_tokens"] / speculation["cycles"]
        parts.append(f"{per_cycle:.1f} tok/cycle")
    if record.get("strict_thinking"):
        parts.append("strict thinking")
    print_status(" · ".join(parts))
