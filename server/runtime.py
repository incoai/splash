"""Client of the native engine; callbacks run on its reader thread and must be quick."""

from __future__ import annotations

import contextlib
import itertools
import math
import os
import selectors
import signal
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import BinaryIO, Callable, Protocol, Sequence, TypeAlias

from . import diagnostics, supervision
from . import protocol as wire
from .crash_trace import CrashTraceRing


class ProcessLike(Protocol):
    stdin: BinaryIO
    stdout: BinaryIO
    pid: int

    def poll(self) -> int | None: ...

    def terminate(self) -> None: ...

    def kill(self) -> None: ...

    def wait(self, timeout: float | None = None) -> int: ...


class EngineRuntimeError(RuntimeError):
    def restate(self) -> EngineRuntimeError:
        """A fresh copy to raise: a shared one's traceback would retain requests."""
        return type(self)(*self.args)


class RuntimeClosed(EngineRuntimeError):
    pass


class PendingLimitExceeded(EngineRuntimeError):
    pass


class RequestFailed(EngineRuntimeError):
    def __init__(
        self,
        request_id: int,
        code: bytes,
        message: bytes,
        *,
        retryable: bool = False,
        retry_after_seconds: int = 0,
        capacity_limit: wire.CapacityLimit = wire.CapacityLimit.NONE,
        fits_tokens: int = 0,
    ):
        self.request_id = request_id
        self.code = code
        self.message_bytes = message
        self.retryable = retryable
        # In seconds; 0 for at once.
        self.retry_after_seconds = retry_after_seconds
        # What a request too large even alone lacked, and the tokens that fit.
        self.capacity_limit = capacity_limit
        self.fits_tokens = fits_tokens
        text = message.decode("utf-8", errors="replace")
        machine_code = code.decode("ascii", errors="replace")
        super().__init__(f"request {request_id} failed [{machine_code}]: {text}")

    def restate(self) -> RequestFailed:
        return RequestFailed(
            self.request_id,
            self.code,
            self.message_bytes,
            retryable=self.retryable,
            retry_after_seconds=self.retry_after_seconds,
            capacity_limit=self.capacity_limit,
            fits_tokens=self.fits_tokens,
        )


class EngineUnhealthy(EngineRuntimeError):
    """The engine failed; `code` is its ErrorEvent's, or engine_unhealthy."""

    def __init__(self, message: str, *, code: str = "engine_unhealthy"):
        super().__init__(message)
        self.code = code

    def restate(self) -> EngineUnhealthy:
        return EngineUnhealthy(str(self), code=self.code)


class EngineStartFailed(EngineUnhealthy):
    """The engine's StartFailedEvent, in place of its Ready."""

    def __init__(self, event: wire.StartFailedEvent):
        super().__init__(
            event.message.decode("utf-8", errors="replace"), code="start_failed"
        )
        self.event = event

    def restate(self) -> EngineStartFailed:
        return EngineStartFailed(self.event)


class EngineLaunchFailed(EngineUnhealthy):
    def __init__(self, message: str):
        super().__init__(message, code="launch_failed")

    def restate(self) -> EngineLaunchFailed:
        return EngineLaunchFailed(str(self))


class ProtocolFatal(EngineRuntimeError):
    code = "protocol_fatal"


class MaskComputationFailed(EngineRuntimeError):
    """A token mask was not delivered; `retryable` if the server is at fault."""

    def __init__(self, message: str, *, retryable: bool = False):
        self.retryable = retryable
        super().__init__(message)

    def restate(self) -> MaskComputationFailed:
        return MaskComputationFailed(*self.args, retryable=self.retryable)


def _without_frames(error: BaseException) -> BaseException:
    """Drops the traceback and chained exception, which would retain a request."""
    error.__traceback__ = None
    error.__context__ = None
    error.__cause__ = None
    return error


class PixelsUnavailable(EngineRuntimeError):
    """The image provider failed with `cause`, which the request ends with."""

    def __init__(self, cause: BaseException):
        super().__init__(str(cause))
        self.cause = _without_frames(cause)

    def restate(self) -> PixelsUnavailable:
        return PixelsUnavailable(self.cause)


# The masks and the forced tokens (wire.MaskResponseFrame).
MaskProvider: TypeAlias = Callable[
    [wire.MaskRequestEvent], tuple[bytes, tuple[int, ...]]
]
# The pixels of an image, by its index in the request.
PixelProvider: TypeAlias = Callable[[int], bytes]
EventCallback: TypeAlias = Callable[["RuntimeCall", wire.EngineEvent], None]
CompletionCallback: TypeAlias = Callable[["RuntimeCall"], None]
# The failure, the seconds served, the started requests' fingerprints, and a call that
# waits for the exit status, None if the engine still runs.
FailureListener: TypeAlias = Callable[
    [EngineRuntimeError, float, frozenset[bytes], Callable[[], int | None]], None
]

_READ_CHUNK_BYTES = 64 * 1024
# An engine's output can end just before its exit status is there to read.
_EXIT_STATUS_WAIT_SECONDS = 0.25
_MAX_U64 = (1 << 64) - 1


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("native operation timed out")
    return remaining


def _wire_deadline(deadline: float) -> tuple[int, int]:
    """(absolute unix µs, remaining µs) for a deadline on the monotonic clock."""
    # The wall clock first, so that the absolute deadline is never the later one.
    wall = time.time_ns() // 1000
    remaining = _remaining(deadline)
    limit = _MAX_U64 - wall
    micros = (
        limit if remaining >= limit / 1_000_000 else max(1, int(remaining * 1_000_000))
    )
    return wall + micros, micros


@dataclass(slots=True, frozen=True)
class GenerationRequest:
    """One native request: its wire frame, and what stays in Python."""

    # submit fills in request_id and both deadline fields, 0 here.
    frame: wire.RequestFrame
    # time.monotonic() deadline; math.inf for none.
    deadline: float
    mask_provider: MaskProvider | None
    # Identifies its content across retries (protocol.request_fingerprint).
    fingerprint: bytes
    pixel_provider: PixelProvider | None = None

    def __post_init__(self):
        if (self.frame.constraint is wire.ConstraintMode.TOKEN_MASK) != (
            self.mask_provider is not None
        ):
            raise ValueError("a token-mask request needs exactly one mask provider")
        if bool(self.frame.image_spans) != (self.pixel_provider is not None):
            raise ValueError("an image request needs exactly one pixel provider")


class RuntimeCall:
    """Future-like handle for one directly admitted native request."""

    def __init__(
        self,
        client: MultiplexedRuntime,
        request_id: int,
        generation: int,
        request: GenerationRequest,
        on_event: EventCallback | None,
        on_complete: CompletionCallback | None,
    ):
        self._client = client
        self.request_id = request_id
        self.generation = generation
        # The counts, not the request, whose prompt need not outlive the written frame.
        frame = request.frame
        self._prompt_tokens = len(frame.prompt_tokens)
        self._logical_max = frame.logical_max_output_tokens
        self._score_tokens = len(frame.score_tokens)
        self._image_spans = len(frame.image_spans)
        self._return_progress = bool(frame.flags & wire.RequestFlag.RETURN_PROGRESS)
        self.fingerprint = request.fingerprint
        self.mask_provider = request.mask_provider
        self.pixel_provider = request.pixel_provider
        self._on_event = on_event
        self._on_complete = on_complete
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._result: wire.DoneEvent | None = None
        self._error: EngineRuntimeError | None = None
        self._start: wire.StartEvent | None = None
        self._progress: wire.PromptProgressEvent | None = None
        self._next_token_offset = 0
        # Why a mask or pixels were not sent: the call ends with it.
        self._provider_error: MaskComputationFailed | PixelsUnavailable | None = None
        self._callback_error: BaseException | None = None
        self._end_requested = False
        # When a cancel or stop must be acknowledged; under the runtime's state lock.
        self._end_deadline = math.inf

    @property
    def done(self) -> bool:
        return self._event.is_set()

    @property
    def end_requested(self) -> bool:
        with self._lock:
            return self._end_requested

    @property
    def started(self) -> bool:
        with self._lock:
            return self._start is not None

    @property
    def callback_error(self) -> BaseException | None:
        with self._lock:
            return self._callback_error

    def result(self, timeout: float | None = None) -> wire.DoneEvent:
        if not self._event.wait(timeout):
            raise TimeoutError(f"request {self.request_id} did not finish in time")
        with self._lock:
            if self._error:
                raise self._error.restate()
            assert self._result is not None
            return self._result

    def cancel(self) -> bool:
        """Abandon this request; False once done or already asked to end."""
        return self._request_end(wire.CancelFrame(self.request_id))

    def stop(self) -> bool:
        """End this request as complete; False once done or already asked to end."""
        return self._request_end(wire.StopFrame(self.request_id))

    def _request_end(self, frame: wire.CancelFrame | wire.StopFrame) -> bool:
        with self._lock:
            if self._event.is_set() or self._end_requested:
                return False
            self._end_requested = True
        self._client._end_call(self, frame)
        return True

    def _emit(self, message: wire.EngineEvent) -> None:
        with self._lock:
            callback = self._on_event
        if callback is None:
            return
        try:
            callback(self, message)
        except BaseException as error:
            # A request whose consumer failed cannot be delivered; stop it.
            self._record_callback_error(error)
            self.cancel()

    def _record_callback_error(self, error: BaseException) -> None:
        _without_frames(error)
        with self._lock:
            # Output past the event that failed would follow a gap.
            self._on_event = None
            if self._callback_error is None:
                self._callback_error = error

    def _record_start(self, event: wire.StartEvent) -> bool:
        with self._lock:
            if self._event.is_set() or self._start is not None:
                return False
            self._start = event
        self._emit(event)
        return True

    def _record_progress(self, event: wire.PromptProgressEvent) -> str | None:
        with self._lock:
            if not self._return_progress:
                return "unsolicited prompt progress"
            if self._event.is_set() or self._start is None or self._next_token_offset:
                return "prompt progress outside prefill"
            if (
                not self._start.matched_prompt_tokens
                <= event.processed_tokens
                <= self._prompt_tokens
            ):
                return "prompt progress is outside the request's token range"
            if self._progress is not None and (
                event.processed_tokens <= self._progress.processed_tokens
                or event.elapsed_micros < self._progress.elapsed_micros
            ):
                return "prompt progress moved backwards or repeated"
            self._progress = event
        self._emit(event)
        return None

    def _record_tokens(self, event: wire.TokensEvent) -> str | None:
        with self._lock:
            if self._event.is_set():
                return "TokensEvent arrived after the request became terminal"
            if self._start is None:
                return "TokensEvent arrived before StartEvent"
            if event.sequence_offset != self._next_token_offset:
                relation = (
                    "overlaps or duplicates prior tokens"
                    if event.sequence_offset < self._next_token_offset
                    else "leaves a gap in the token stream"
                )
                return (
                    f"TokensEvent offset {event.sequence_offset} {relation}; "
                    f"expected {self._next_token_offset}"
                )
            next_offset = self._next_token_offset + len(event.tokens)
            if next_offset > self._logical_max:
                return (
                    f"TokensEvent stream length {next_offset} exceeds logical "
                    f"maximum {self._logical_max}"
                )
            self._next_token_offset = next_offset
        self._emit(event)
        return None

    def _record_provider_error(
        self, error: MaskComputationFailed | PixelsUnavailable
    ) -> None:
        with self._lock:
            if not self._event.is_set() and self._provider_error is None:
                self._provider_error = error

    def _check_done(self, done: wire.DoneEvent) -> wire.DoneEvent:
        with self._lock:
            prompt_tokens = self._prompt_tokens
            logical_max = self._logical_max
            completion_tokens = self._next_token_offset
            if done.prompt_tokens != prompt_tokens:
                raise ProtocolFatal(
                    f"DoneEvent prompt count {done.prompt_tokens} does not match "
                    f"request count {prompt_tokens}"
                )
            if done.completion_tokens > logical_max:
                raise ProtocolFatal(
                    f"DoneEvent completion count {done.completion_tokens} exceeds "
                    f"logical maximum {logical_max}"
                )
            if done.completion_tokens != completion_tokens:
                raise ProtocolFatal(
                    f"DoneEvent completion count {done.completion_tokens} does not "
                    f"match streamed count {completion_tokens}"
                )
            if self._start is None and not (
                self._end_requested
                and done.reason is wire.FinishReason.CANCELLED
                and not completion_tokens
            ):
                raise ProtocolFatal("DoneEvent arrived before StartEvent")
            # Only a bound of the engine's own ends a request short of its maximum.
            if done.reason is wire.FinishReason.LENGTH and (
                completion_tokens >= logical_max
                if done.bounded
                else completion_tokens != logical_max
            ):
                raise ProtocolFatal(
                    f"length-finished DoneEvent has {completion_tokens} tokens; "
                    f"expected {'fewer than ' if done.bounded else ''}logical "
                    f"maximum {logical_max}"
                )
            expected_scores = self._score_tokens
            if expected_scores:
                if done.decode_micros:
                    raise ProtocolFatal(
                        "score DoneEvent reported autoregressive decoding"
                    )
                if done.reason not in (
                    wire.FinishReason.STOP,
                    wire.FinishReason.CANCELLED,
                ):
                    raise ProtocolFatal("score DoneEvent has an invalid finish reason")
                if done.reason is wire.FinishReason.STOP:
                    if len(done.option_logits) != expected_scores:
                        raise ProtocolFatal(
                            f"score DoneEvent returned {len(done.option_logits)} "
                            f"option logits; expected {expected_scores}"
                        )
                elif done.option_logits:
                    raise ProtocolFatal(
                        "unfinished score DoneEvent returned option logits"
                    )
            elif done.option_logits:
                raise ProtocolFatal(
                    "DoneEvent returned option logits for a generation request"
                )
            return done

    def _terminal_provider_error(
        self,
    ) -> MaskComputationFailed | PixelsUnavailable | None:
        with self._lock:
            return self._provider_error

    def _set_terminal(
        self,
        *,
        result: wire.DoneEvent | None = None,
        error: EngineRuntimeError | None = None,
    ) -> bool:
        with self._lock:
            if self._event.is_set():
                return False
            self._result = result
            self._error = error
            self._on_event = None
            # Queued workers must let go of the images and job these can hold.
            self.pixel_provider = None
            self.mask_provider = None
            callback, self._on_complete = self._on_complete, None
            self._event.set()
        if callback is not None:
            try:
                callback(self)
            except BaseException as error:
                self._record_callback_error(error)
        return True


@dataclass(slots=True)
class _StatusWaiter:
    capture_status: bool = True
    event: threading.Event = field(default_factory=threading.Event)
    result: wire.StatusJsonEvent | None = None
    error: EngineRuntimeError | None = None


@dataclass(slots=True)
class _StartupAttempt:
    deadline: float
    event: threading.Event = field(default_factory=threading.Event)
    generation: int | None = None
    error: EngineRuntimeError | None = None
    stopping: ProcessLike | None = None
    # When it spawned its engine (time.monotonic()).
    spawned: float | None = None


class _ProviderPool:
    """A pool that drops work it rejects, which ThreadPoolExecutor keeps queued."""

    def __init__(self, name, workers=None):
        self._executor = ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix=name
        )
        self._lock = threading.Lock()

    def submit(self, task):
        def run():
            # A running worker can take the work before submit returns.
            with self._lock:
                accepted = task
            if accepted is not None:
                return accepted()

        with self._lock:
            try:
                return self._executor.submit(run)
            except RuntimeError:
                task = None
                raise

    def close(self):
        self._executor.shutdown(wait=True, cancel_futures=True)


class MultiplexedRuntime:
    """One-reader, direct-admission client for the native protocol."""

    def __init__(
        self,
        command: Sequence[str] | None = None,
        *,
        # The command of every engine after the first Ready; None repeats `command`.
        relaunch_command: Callable[[wire.ReadyEvent], Sequence[str]] | None = None,
        process_factory: Callable[[], ProcessLike] | None = None,
        startup_timeout: float = supervision.START_TIMEOUT_SECONDS,
        pending_limit: int = 64,
        eager_start: bool = False,
        mask_workers: int | None = None,
    ):
        if process_factory is None and not command:
            raise ValueError("command or process_factory is required")
        if not math.isfinite(startup_timeout) or startup_timeout <= 0:
            raise ValueError("startup_timeout must be positive")
        if pending_limit <= 0:
            raise ValueError("pending_limit must be positive")

        self._command = tuple(command) if command else None
        self._thresholds = supervision.THRESHOLDS
        self._relaunch_command = relaunch_command
        self._process_factory = process_factory
        self._startup_timeout = startup_timeout
        self._pending_limit = pending_limit
        self._admission_slots = threading.BoundedSemaphore(pending_limit)
        # A cancelled request frees its slot before its mask or decode ends: the workers
        # bound those, and a job still queued then does nothing. A decode holds a whole
        # image, so no more run at once than requests are admitted.
        self._mask_executor = _ProviderPool("splash-mask", mask_workers)
        self._pixel_executor = _ProviderPool(
            "splash-image-pixels", min(pending_limit, os.cpu_count() or 1)
        )

        self._state_lock = threading.RLock()
        self._write_lock = threading.Lock()
        # Held from the stop of the engine before to the new one's publication.
        self._launch_lock = threading.Lock()
        # The attempt whose launch holds it, perhaps past its own end.
        self._launching: _StartupAttempt | None = None
        self._closed = False
        self._process: ProcessLike | None = None
        self._reader_thread: threading.Thread | None = None
        self._stderr_relay: threading.Thread | None = None
        self._generation = 0
        self._startup_attempt: _StartupAttempt | None = None
        # The attempt start() began, until the first wait takes it, ended or not.
        self._started: _StartupAttempt | None = None
        self._ready_message: wire.ReadyEvent | None = None
        self._ready_at: float | None = None
        self._first_ready: wire.ReadyEvent | None = None
        self._gpu_share: int | None = None
        # Kept while a failed engine is relaunched.
        self._latest_ready: wire.ReadyEvent | None = None
        self._last_start_seconds: float | None = None
        self._terminal_error: EngineRuntimeError | None = None
        self._exit_deadline: float | None = None
        # Set with the generation's terminal error, replaced with each generation.
        self._generation_failed = threading.Event()
        self._pending: dict[int, RuntimeCall] = {}
        self._status_waiters: dict[int, _StatusWaiter] = {}
        self._probing = False
        self._last_status_id = 0
        self._last_status: wire.StatusJsonEvent | None = None
        self._request_ids = itertools.count(1)
        self._status_ids = itertools.count(1)
        self._crash_trace = CrashTraceRing(
            self._command, enabled=os.environ.get("SPLASH_CRASH_TRACE") == "1"
        )
        # Called when an engine fails after Ready, before its calls end: without locks,
        # on the thread that saw the failure. It must not block.
        self.on_engine_failure: FailureListener | None = None
        # Called for the first engine only, on the reader thread. It must not block.
        self.on_warming: Callable[[wire.WarmingEvent], None] | None = None

        if eager_start:
            self._ensure_process()

    def _launch_command(self) -> tuple[str, ...] | None:
        with self._state_lock:
            first = self._first_ready
        if self._command is None or first is None or self._relaunch_command is None:
            return self._command
        return tuple(self._relaunch_command(first))

    @staticmethod
    def _spawn(command: Sequence[str]) -> ProcessLike:
        # In the server's process group, so that a stop of the group takes it too.
        return subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            env=dict(os.environ, SPLASH_ENGINE_STOPPED_BY_PARENT="1"),
        )

    @property
    def pending_limit(self) -> int:
        return self._pending_limit

    @property
    def pending_count(self) -> int:
        with self._state_lock:
            return len(self._pending)

    @property
    def restart_count(self) -> int:
        with self._state_lock:
            return max(0, self._generation - 1)

    @property
    def capabilities(self) -> wire.ReadyEvent | None:
        """The latest engine's Ready, kept while a failed one is relaunched."""
        with self._state_lock:
            return self._latest_ready

    def wait_for_failed_exit(self) -> bool:
        """Wait out a launch under way, then the failed engine's stop budget."""
        with self._state_lock:
            launch_deadline = self._launch_exit_deadline_locked()
        if launch_deadline is not None:
            if not self._launch_lock.acquire(
                timeout=max(0.0, launch_deadline - time.monotonic())
            ):
                return False
            self._launch_lock.release()
        with self._state_lock:
            process, deadline = self._process, self._exit_deadline
        return process is None or deadline is None or self._wait_exit(process, deadline)

    @property
    def exit_overdue(self) -> bool:
        """Whether a failed engine holds up its replacement past both stop graces."""
        with self._state_lock:
            now = time.monotonic()
            launch_deadline = self._launch_exit_deadline_locked()
            return (launch_deadline is not None and now >= launch_deadline) or (
                self._exit_deadline is not None
                and now >= self._exit_deadline
                and self._process is not None
                and self._process.poll() is None
            )

    def _launch_exit_deadline_locked(self) -> float | None:
        """The stop budget from the deadline of a launch under way; None without one."""
        launching = self._launching
        if launching is None:
            return None
        return launching.deadline + 2 * self._thresholds.stop_grace

    @property
    def ready(self) -> bool:
        with self._state_lock:
            process = self._process
            return (
                not self._closed
                and process is not None
                and process.poll() is None
                and self._ready_message is not None
                and self._terminal_error is None
            )

    @contextlib.contextmanager
    def serving_held(self):
        """Whether the engine serves; no failure fences it while this is held."""
        with self._state_lock:
            yield self.ready

    @property
    def last_start_seconds(self) -> float | None:
        with self._state_lock:
            return self._last_start_seconds

    @property
    def spawned_at(self) -> float | None:
        """When the starting engine was spawned (time.monotonic()), or None."""
        with self._state_lock:
            attempt = self._startup_attempt
            return None if attempt.event.is_set() else attempt.spawned

    @property
    def last_crash_trace(self) -> str | None:
        path = self._crash_trace.last_dump
        return str(path) if path is not None else None

    def start(self) -> None:
        """Start an engine unless one runs; wait_ready() raises its failure."""
        self._ensure_process(wait=False)

    def wait_ready(self, timeout: float | None = None) -> bool:
        """Start an engine unless one serves, and wait; whether it still serves."""
        self._ensure_process(timeout=timeout)
        return self.ready

    def submit(
        self,
        request: GenerationRequest,
        *,
        on_event: EventCallback | None = None,
        on_complete: CompletionCallback | None = None,
    ) -> RuntimeCall:
        """Admit and write one request at once; refuse while not ready."""

        deadline = request.deadline
        request_id = next(self._request_ids)
        if not self._admission_slots.acquire(blocking=False):
            raise PendingLimitExceeded(
                f"pending request limit {self._pending_limit} is full"
            )

        call: RuntimeCall | None = None
        try:
            # Admission must precede serialization, which copies image payloads.
            absolute, remaining = _wire_deadline(deadline)
            frame = replace(
                request.frame,
                request_id=request_id,
                absolute_deadline_unix_micros=absolute,
                remaining_deadline_micros=remaining,
            )
            try:
                encoded = wire.serialize_message(frame)
            except wire.ProtocolError as error:
                raise self._request_protocol_error(request_id, error.issue) from error
            with self._state_lock:
                if self._closed:
                    raise RuntimeClosed("runtime is closed")
                if not self.ready:
                    raise EngineUnhealthy("native process is not ready")
                generation = self._generation
                self._arm_liveness_probe_locked(generation)
                # Under the lock: a call exists only while _pending owns its slot.
                call = RuntimeCall(
                    self,
                    request_id,
                    generation,
                    request,
                    on_event,
                    on_complete,
                )
                self._pending[request_id] = call
            self._write_bytes(encoded, generation, call=call, deadline=deadline)
            return call
        except BaseException:
            if call is not None:
                removed = False
                with self._state_lock:
                    removed = self._pending.pop(request_id, None) is call
                if removed:
                    self._admission_slots.release()
            else:
                self._admission_slots.release()
            raise

    def status(
        self, timeout: float = 5.0, *, fail_unanswered: bool = False
    ) -> wire.StatusJsonEvent:
        """The engine's status JSON; fail_unanswered fails a silent engine."""
        return self._status(timeout, None, fail_unanswered)

    def adapter_command(
        self,
        operation: wire.AdapterCommandKind,
        name: str = "",
        path: str = "",
        timeout: float = 5.0,
        *,
        lease: int = 0,
        expiry_unix_micros: int = 0,
        generation: int | None = None,
    ) -> wire.StatusJsonEvent:
        deadline = time.monotonic() + timeout
        return self._status(
            timeout,
            generation,
            False,
            lambda correlation_id: wire.AdapterCommandFrame(
                correlation_id,
                operation,
                name,
                path,
                lease,
                expiry_unix_micros,
                0
                if operation == wire.AdapterCommandKind.LIST
                else _wire_deadline(deadline)[0],
            ),
            capture_status=False,
            deadline=deadline,
        )

    def release_adapter(
        self, lease: int, generation: int, timeout: float = 5.0
    ) -> None:
        """Write cleanup to the pin's engine, or stop when that generation ends."""
        with self._state_lock:
            self._require_generation_ready_locked(generation)
            correlation_id = next(self._status_ids)
            self._last_status_id = correlation_id
        deadline = time.monotonic() + timeout
        encoded = wire.serialize_message(
            wire.AdapterCommandFrame(
                correlation_id,
                wire.AdapterCommandKind.RELEASE,
                "",
                "",
                lease,
                0,
                _MAX_U64,
            )
        )
        while True:
            try:
                self._write_bytes(encoded, generation, deadline=deadline)
                return
            except TimeoutError:
                # Only a zero-byte timeout can be retried. A written release needs no response.
                if time.monotonic() >= deadline:
                    self._fail_generation(
                        generation,
                        EngineUnhealthy("native adapter release write timed out"),
                    )
                    return
                with self._state_lock:
                    self._require_generation_ready_locked(generation)

    def release_weights(self, timeout: float = 5.0) -> wire.StatusJsonEvent:
        """Ask an idle engine to give its weights back until the next request."""
        return self._status(timeout, None, False, wire.ReleaseRequestFrame)

    def set_gpu_share(
        self, percent: int, timeout: float = 5.0
    ) -> wire.StatusJsonEvent | None:
        """Set the GPU share in percent, in force once written; None if unanswered."""
        written = False

        def take() -> None:
            nonlocal written
            written = True
            with self._state_lock:
                self._gpu_share = percent

        try:
            return self._status(
                timeout,
                None,
                False,
                lambda correlation_id: wire.GpuShareFrame(correlation_id, percent),
                take,
            )
        except TimeoutError:
            if written:
                return None
            raise

    @property
    def gpu_share(self) -> int | None:
        with self._state_lock:
            return self._gpu_share

    def _status(
        self,
        timeout: float,
        generation: int | None,
        fail_unanswered: bool,
        frame: Callable[[int], wire.ClientMessage] = wire.StatusRequestFrame,
        written: Callable[[], None] | None = None,
        *,
        capture_status: bool = True,
        deadline: float | None = None,
    ) -> wire.StatusJsonEvent:
        """Send a frame to `generation`, or the current one, for its status JSON."""
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("status timeout must be positive")
        if deadline is None:
            deadline = time.monotonic() + timeout
        with self._state_lock:
            if self._closed:
                raise RuntimeClosed("runtime is closed")
            if generation is None:
                generation = self._generation
            self._require_generation_ready_locked(generation)
            correlation_id = next(self._status_ids)
            self._last_status_id = correlation_id
            waiter = _StatusWaiter(capture_status=capture_status)
            self._status_waiters[correlation_id] = waiter
        try:
            encoded = wire.serialize_message(frame(correlation_id))
            self._write_bytes(
                encoded, generation, deadline=deadline, on_written=written
            )
        except BaseException:
            with self._state_lock:
                self._status_waiters.pop(correlation_id, None)
            raise
        if not waiter.event.wait(max(0.0, deadline - time.monotonic())):
            expired = False
            with self._state_lock:
                if self._status_waiters.pop(correlation_id, None) is waiter:
                    expired = True
            if expired:
                if fail_unanswered:
                    self._fail_generation(
                        generation,
                        EngineUnhealthy(
                            f"native loop did not answer status within {timeout:g} s"
                        ),
                    )
                raise TimeoutError("native status response timed out")
        if waiter.error:
            raise waiter.error.restate()
        assert waiter.result is not None
        return waiter.result

    def close(self) -> None:
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            generation = self._generation
            process = self._process
            reader = self._reader_thread
            attempt = self._startup_attempt
            if attempt is not None and not attempt.event.is_set():
                attempt.error = RuntimeClosed("runtime is closed")
                attempt.event.set()
        if process is not None:
            self._fail_generation(generation, RuntimeClosed("runtime is closed"))
            self._stop_process(process, reader)
        with self._state_lock:
            self._process = None
            self._reader_thread = None
            self._stderr_relay = None
            self._ready_message = None
        self._mask_executor.close()
        self._pixel_executor.close()

    def kill(self) -> None:
        """SIGKILL the engine now; safe in a signal handler."""
        process = self._process
        if process is not None:
            try:
                process.kill()
            except OSError:
                pass

    def _request_protocol_error(
        self, request_id: int, issue: wire.ProtocolIssue
    ) -> EngineRuntimeError:
        if issue.failure_class is wire.FailureClass.REQUEST_ERROR:
            return RequestFailed(
                request_id,
                wire.issue_code_name(issue.code).encode(),
                issue.message.encode(),
            )
        if issue.failure_class is wire.FailureClass.ENGINE_UNHEALTHY:
            return EngineUnhealthy(issue.describe())
        return ProtocolFatal(issue.describe())

    def _ensure_process(self, timeout: float | None = None, wait: bool = True) -> None:
        if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
            raise ValueError("ready timeout must be positive")
        caller_deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            stale_generation: int | None = None
            owner = False
            with self._state_lock:
                if self._closed:
                    raise RuntimeClosed("runtime is closed")
                started = self._started
                if wait:
                    self._started = None
                if self.ready:
                    return
                attempt = self._startup_attempt
                if attempt is not None and (
                    attempt is started or not attempt.event.is_set()
                ):
                    pass
                elif self._process is not None and self._terminal_error is None:
                    stale_generation = self._generation
                else:
                    attempt = _StartupAttempt(time.monotonic() + self._startup_timeout)
                    self._startup_attempt = attempt
                    owner = True
                    if not wait:
                        self._started = attempt

            if stale_generation is not None:
                # No startup ownership here: a callback may re-enter submit().
                self._fail_generation(
                    stale_generation,
                    EngineUnhealthy("native process is no longer ready"),
                )
                continue

            assert attempt is not None
            if owner:
                try:
                    threading.Thread(
                        target=self._run_startup_attempt,
                        args=(attempt,),
                        name="splash-native-startup",
                        daemon=True,
                    ).start()
                except RuntimeError as error:
                    self._complete_startup_attempt(attempt, EngineUnhealthy(str(error)))
            if not wait:
                return
            deadline = min(attempt.deadline, caller_deadline or attempt.deadline)
            if not attempt.event.wait(max(0.0, deadline - time.monotonic())):
                if time.monotonic() < attempt.deadline:
                    raise TimeoutError("native ready wait timed out")
                self._expire_startup_attempt(attempt)
                # Another thread may still be delivering the engine's failure.
                attempt.event.wait()
            with self._state_lock:
                if attempt.error is not None:
                    raise attempt.error.restate()
                if self._closed:
                    raise RuntimeClosed("runtime is closed")
            return

    def _run_startup_attempt(self, attempt) -> None:
        # A spawn may outlive its deadline: the next attempt waits for it to publish.
        if self._launch_lock.acquire(
            timeout=max(0.0, attempt.deadline - time.monotonic())
        ):
            with self._state_lock:
                self._launching = attempt
            try:
                self._launch_startup_attempt(attempt)
            finally:
                with self._state_lock:
                    self._launching = None
                self._launch_lock.release()
        if not attempt.event.wait(max(0.0, attempt.deadline - time.monotonic())):
            self._expire_startup_attempt(attempt)

    def _expire_startup_attempt(self, attempt: _StartupAttempt) -> None:
        error = EngineUnhealthy("native ReadyEvent timed out")
        with self._state_lock:
            if self._startup_attempt is not attempt or attempt.event.is_set():
                return
            generation = attempt.generation
            if generation is None:
                # It may still wait for the engine before to exit or launch.
                stopping = attempt.stopping
                launching = self._launching
                if stopping is not None or (
                    launching is not None and launching is not attempt
                ):
                    pid = "" if stopping is None else f" (pid {stopping.pid})"
                    error = EngineUnhealthy(
                        f"previous native engine{pid} has not exited; not "
                        "launching a second engine beside it"
                    )
                attempt.error = error
                attempt.event.set()
                return
        self._fail_generation(generation, error)

    def _complete_startup_attempt(
        self,
        attempt: _StartupAttempt,
        error: EngineRuntimeError,
    ) -> None:
        with self._state_lock:
            if self._startup_attempt is attempt and not attempt.event.is_set():
                attempt.error = error
                attempt.event.set()

    def _launch_startup_attempt(self, attempt: _StartupAttempt) -> None:
        with self._state_lock:
            if self._closed or attempt.event.is_set():
                return
            old_process = attempt.stopping = self._process
            old_reader = self._reader_thread
        if old_process is not None:
            # Two engines hold two models: spawn once the old one has exited.
            if not self._stop_process(old_process, old_reader, attempt.deadline):
                return
            with self._state_lock:
                attempt.stopping = None
        # The last writer can still be recording a GPU share. Never hold the write lock
        # across a relaunch callback or a process spawn.
        if not self._write_lock.acquire(
            timeout=max(0.0, attempt.deadline - time.monotonic())
        ):
            return
        self._write_lock.release()
        with self._state_lock:
            # close(), a newer attempt or the deadline may have won meanwhile.
            if (
                self._closed
                or self._startup_attempt is not attempt
                or attempt.event.is_set()
                or time.monotonic() >= attempt.deadline
            ):
                return
            attempt.spawned = time.monotonic()

        try:
            command = self._launch_command()
            process = (
                self._spawn(command)
                if self._process_factory is None
                else self._process_factory()
            )
        except BaseException as error:
            # A missing executable stays missing; ENOMEM may not.
            failure = (
                EngineLaunchFailed(
                    "native engine executable is missing; the installation may "
                    "have been upgraded or removed. Start Splash again from the "
                    "current installation"
                )
                if isinstance(error, FileNotFoundError)
                else EngineUnhealthy(f"could not launch native engine: {error}")
            )
            self._complete_startup_attempt(attempt, failure)
            return
        # Own the process before its pipes and threads: a late one must be stopped.
        with self._state_lock:
            closed = self._closed
            if not closed:
                self._generation += 1
                generation = attempt.generation = self._generation
                self._process = process
                self._reader_thread = self._stderr_relay = None
                self._terminal_error = None
                self._exit_deadline = None
                self._generation_failed = threading.Event()
                self._ready_message = None
                self._last_status = None
        if closed:
            self._stop_process(process, None)
            return
        if attempt.event.is_set() or time.monotonic() >= attempt.deadline:
            self._fail_generation(
                generation, EngineUnhealthy("native ReadyEvent timed out")
            )
            return
        try:
            relay = (
                diagnostics.relay_engine_lines(process.stderr)
                if self._process_factory is None
                else None
            )
            if process.stdin is None or process.stdout is None:
                raise EngineUnhealthy(
                    "native process did not expose binary stdin/stdout"
                )
            os.set_blocking(process.stdin.fileno(), False)
            with self._state_lock:
                if self._closed or self._terminal_error is not None:
                    return
                self._stderr_relay = relay
                self._crash_trace.start_generation(generation, process.pid, command)
                reader = threading.Thread(
                    target=self._reader_loop,
                    args=(process, generation),
                    name=f"splash-native-reader-{generation}",
                    daemon=True,
                )
                reader.start()
                self._reader_thread = reader
        except BaseException as error:
            self._fail_generation(
                generation, EngineUnhealthy(f"could not launch native engine: {error}")
            )

    def _require_generation_ready_locked(self, generation: int) -> None:
        if self._closed:
            raise RuntimeClosed("runtime is closed")
        if generation != self._generation or self._process is None:
            raise EngineUnhealthy("native process generation is unavailable")
        if self._terminal_error:
            raise self._terminal_error.restate()
        if self._ready_message is None or self._process.poll() is not None:
            raise EngineUnhealthy("native process is not ready")

    def _write_bytes(
        self,
        encoded: bytes | bytearray,
        generation: int,
        *,
        call: RuntimeCall | None = None,
        deadline: float | None = None,
        on_written: Callable[[], None] | None = None,
    ) -> None:
        # `deadline` bounds only the start of a frame, then only the I/O timeout does.
        # `on_written` runs under the write lock, in wire order.
        limit = time.monotonic() + self._thresholds.write_progress
        if deadline is not None:
            limit = min(deadline, limit)
        if not self._write_lock.acquire(timeout=_remaining(limit)):
            raise TimeoutError("native write lock timed out")
        failure: BaseException | None = None
        finish_failure = None
        reader_fails: threading.Event | None = None
        offset = 0
        try:
            try:
                with self._state_lock:
                    self._require_generation_ready_locked(generation)
                    if (
                        call is not None
                        and self._pending.get(call.request_id) is not call
                    ):
                        return
                    assert self._process is not None
                    stream = self._process.stdin
                _remaining(limit)
                # Under the lock that defines the wire order, for a replay.
                view = memoryview(encoded)
                while offset < len(view):
                    _remaining(limit)
                    written = stream.write(view[offset:])
                    if not written:
                        # stdin is a nonblocking pipe: None means EAGAIN.
                        with selectors.DefaultSelector() as selector:
                            selector.register(stream, selectors.EVENT_WRITE)
                            # close() drops the event of a wait under way: look again.
                            selector.select(min(1.0, _remaining(limit)))
                        continue
                    offset += written
                    limit = time.monotonic() + self._thresholds.write_progress
                self._crash_trace.record_bytes(generation, "client_to_engine", encoded)
                if on_written is not None:
                    on_written()
            except TimeoutError:
                if offset == 0:
                    raise
                # Abandoning part of a frame would corrupt every later write.
                failure = EngineUnhealthy(
                    f"native frame write timed out after {offset} bytes"
                )
            except BaseException as error:
                with self._state_lock:
                    current = generation == self._generation
                    terminal = self._terminal_error if current else None
                    process = self._process if current else None
                    gone = process is not None and (
                        isinstance(error, BrokenPipeError) or process.poll() is not None
                    )
                    if (
                        gone
                        and terminal is None
                        and threading.current_thread() is not self._reader_thread
                    ):
                        reader_fails = self._generation_failed
                if terminal is not None:
                    failure = terminal.restate()
                elif isinstance(error, EngineRuntimeError):
                    failure = error
                else:
                    failure = EngineUnhealthy(f"native protocol write failed: {error}")
            if failure and reader_fails is None:
                # Fence before another writer enters. Callbacks may submit again, so
                # they run after the write lock is released.
                finish_failure = self._begin_generation_failure(generation, failure)
        finally:
            self._write_lock.release()
        if reader_fails is not None:
            # The reader may still have output to read: it fails the generation with
            # every started request (supervision.Quarantine). Wait for it, unfenced.
            grace = time.monotonic() + self._thresholds.stop_grace
            until = grace if deadline is None else min(deadline, grace)
            reader_fails.wait(max(0.0, until - time.monotonic()))
            with self._state_lock:
                terminal = (
                    self._terminal_error if generation == self._generation else None
                )
            if terminal is not None:
                failure = terminal.restate()
            elif until == grace:
                finish_failure = self._begin_generation_failure(generation, failure)
        if finish_failure:
            finish_failure()
        if failure:
            raise failure

    def _end_call(
        self, call: RuntimeCall, frame: wire.CancelFrame | wire.StopFrame
    ) -> None:
        try:
            encoded = wire.serialize_message(frame)
            self._write_bytes(encoded, call.generation, call=call)
            with self._state_lock:
                # The liveness probe fails an engine that has not acknowledged by then.
                call._end_deadline = (
                    time.monotonic() + self._thresholds.end_acknowledgement
                )
        except TimeoutError:
            # A cancel or stop cannot be dropped while the engine goes on with the work.
            self._fail_generation(
                call.generation, EngineUnhealthy("native end write timed out")
            )
        except EngineRuntimeError:
            return

    def _end_unacknowledged(self, call):
        with self._state_lock:
            if self._pending.get(call.request_id) is not call or call.done:
                return
            finish = self._begin_generation_failure(
                call.generation,
                EngineUnhealthy("native did not acknowledge the request's end"),
            )
        if finish:
            finish()

    def _arm_liveness_probe_locked(self, generation: int) -> None:
        if self._probing:
            return
        try:
            threading.Thread(
                target=self._probe_liveness,
                args=(generation, self._generation_failed),
                name="splash-native-liveness",
                daemon=True,
            ).start()
        except RuntimeError as error:
            raise EngineUnhealthy("could not monitor native engine") from error
        self._probing = True

    def _probe_liveness(self, generation: int, failed: threading.Event) -> None:
        """A stuck engine still drains stdin: only an answer proves its loop runs."""
        while not failed.wait(self._liveness_wait()):
            with self._state_lock:
                if failed.is_set():
                    return
                # Under the lock submit uses to decide whether to start a probe.
                if not self._pending:
                    self._probing = False
                    return
                now = time.monotonic()
                overdue = next(
                    (c for c in self._pending.values() if c._end_deadline <= now), None
                )
            if overdue is not None:
                self._end_unacknowledged(overdue)
                continue
            try:
                self._status(
                    self._thresholds.status_answer, generation, fail_unanswered=True
                )
            except (EngineRuntimeError, TimeoutError):
                # The generation has failed, or _write_bytes fences the write.
                pass
            except Exception as error:
                self._fail_generation(
                    generation,
                    EngineUnhealthy(f"native liveness probe failed: {error}"),
                )
                return

    def _liveness_wait(self) -> float:
        """The interval, or less when an acknowledgement is due sooner."""
        with self._state_lock:
            due = min(
                (call._end_deadline for call in self._pending.values()),
                default=math.inf,
            )
        return max(
            0.0, min(supervision.LIVENESS_INTERVAL_SECONDS, due - time.monotonic())
        )

    def _reader_loop(self, process: ProcessLike, generation: int) -> None:
        parser = wire.FrameParser()
        try:
            stream = process.stdout
            read = getattr(stream, "read1", stream.read)
            while True:
                chunk = read(_READ_CHUNK_BYTES)
                if not chunk:
                    if issue := parser.finish():
                        raise self._issue_error(issue)
                    raise EngineUnhealthy(self._output_end(process))
                offset = 0
                while offset < len(chunk):
                    step = parser.consume(memoryview(chunk)[offset:])
                    offset += step.consumed_bytes
                    if step.issue:
                        raise self._issue_error(step.issue)
                    if not step.consumed_bytes:
                        raise ProtocolFatal("native parser made no progress")
                    if step.frame:
                        self._crash_trace.record_frame(
                            generation, "engine_to_client", step.frame
                        )
                        try:
                            message = wire.decode_frame(step.frame)
                        except wire.ProtocolError as error:
                            raise self._issue_error(error.issue) from error
                        self._dispatch_message(generation, message)
        except BaseException as error:
            if not isinstance(error, EngineRuntimeError):
                error = EngineUnhealthy(f"native reader failed: {error}")
            self._fail_generation(generation, error)

    @classmethod
    def _output_end(cls, process: ProcessLike) -> str:
        """How the engine exited, or only that its output ended if it still runs."""
        deadline = time.monotonic() + _EXIT_STATUS_WAIT_SECONDS
        if not cls._wait_exit(process, deadline):
            return "native protocol reached EOF"
        status = process.poll()
        if status >= 0:
            return f"the engine exited with status {status}"
        if status == -signal.SIGKILL:
            return "the engine was killed by SIGKILL, likely because memory ran out"
        return f"the engine crashed with {signal.Signals(-status).name}"

    def _issue_error(self, issue: wire.ProtocolIssue) -> EngineRuntimeError:
        if issue.failure_class is wire.FailureClass.ENGINE_UNHEALTHY:
            return EngineUnhealthy(issue.describe())
        return ProtocolFatal(issue.describe())

    def _dispatch_message(self, generation: int, message: wire.EngineEvent) -> None:
        if isinstance(message, wire.WarmingEvent):
            with self._state_lock:
                if generation != self._generation or self._terminal_error is not None:
                    return
                if self._ready_message is not None:
                    raise ProtocolFatal("native warming arrived after ReadyEvent")
                listener = self.on_warming if self._first_ready is None else None
            if listener is not None:
                listener(message)
            return
        if isinstance(message, wire.ReadyEvent):
            with self._state_lock:
                if generation != self._generation or self._terminal_error is not None:
                    return
                if self._ready_message is not None:
                    raise ProtocolFatal("native sent more than one ReadyEvent")
                assert self._process is not None
                attempt = self._startup_attempt
                if attempt is None or attempt.generation != generation:
                    raise ProtocolFatal(
                        "native ReadyEvent has no matching startup attempt"
                    )
                if attempt.error is not None:
                    raise attempt.error.restate()
                if time.monotonic() >= attempt.deadline:
                    raise EngineUnhealthy("native ReadyEvent timed out")
                if self._first_ready is None:
                    self._first_ready = message
                self._latest_ready = message
                self._ready_message = message
                self._ready_at = time.monotonic()
                self._last_start_seconds = self._ready_at - attempt.spawned
                attempt.event.set()
            return

        with self._state_lock:
            if generation != self._generation or self._terminal_error is not None:
                return
            # Before Ready an engine sends its warming, then only why its start failed.
            if (self._ready_message is None) != isinstance(
                message, wire.StartFailedEvent
            ):
                raise ProtocolFatal(
                    "native start failure arrived after ReadyEvent"
                    if self._ready_message is not None
                    else "native event arrived before ReadyEvent"
                )

        if isinstance(message, wire.StartFailedEvent):
            raise EngineStartFailed(message)
        if isinstance(message, wire.StatusJsonEvent):
            self._dispatch_status(message)
            return
        if isinstance(message, wire.ErrorEvent):
            self._dispatch_error(generation, message)
            return
        if isinstance(message, wire.StartEvent):
            call = self._require_call(generation, message.request_id)
            if not call._record_start(message):
                raise ProtocolFatal("duplicate or late StartEvent")
            return
        if isinstance(message, wire.PromptProgressEvent):
            call = self._require_call(generation, message.request_id)
            if issue := call._record_progress(message):
                raise ProtocolFatal(issue)
            return
        if isinstance(message, wire.TokensEvent):
            call = self._require_call(generation, message.request_id)
            if issue := call._record_tokens(message):
                raise ProtocolFatal(issue)
            return
        if isinstance(message, wire.MaskRequestEvent):
            call = self._require_call(generation, message.request_id)
            if call.mask_provider is None:
                raise ProtocolFatal(
                    "native requested a token mask for an unconstrained request"
                )
            self._submit_mask(call, message)
            return
        if isinstance(message, wire.PixelsRequestEvent):
            call = self._require_call(generation, message.request_id)
            if call.pixel_provider is None or message.spans[-1] >= call._image_spans:
                raise ProtocolFatal(
                    "native requested pixels of an image the request does not have"
                )
            self._submit_pixels(call, message)
            return
        if isinstance(message, wire.DoneEvent):
            call = self._require_call(generation, message.request_id)
            result = call._check_done(message)
            if error := call._terminal_provider_error():
                self._finish_call(call, error=error)
            else:
                self._finish_call(call, result=result)
            return
        raise ProtocolFatal(
            f"native sent client-direction frame {type(message).__name__}"
        )

    def _require_call(self, generation: int, request_id: int) -> RuntimeCall:
        with self._state_lock:
            call = self._pending.get(request_id)
            if call is None or call.generation != generation:
                raise ProtocolFatal(
                    f"native event references unknown request {request_id}"
                )
            return call

    def _dispatch_error(self, generation: int, event: wire.ErrorEvent) -> None:
        if event.failure_class is wire.FailureClass.REQUEST_ERROR:
            call = self._require_call(generation, event.request_id)
            self._finish_call(
                call,
                error=RequestFailed(
                    event.request_id,
                    event.code,
                    event.message,
                    retryable=event.retryable,
                    retry_after_seconds=event.retry_after_seconds,
                    capacity_limit=event.capacity_limit,
                    fits_tokens=event.fits_tokens,
                ),
            )
            return
        if event.failure_class is wire.FailureClass.ENGINE_UNHEALTHY:
            raise EngineUnhealthy(
                event.message.decode("utf-8", errors="replace"),
                code=event.code.decode("ascii", errors="replace"),
            )
        raise ProtocolFatal(event.message.decode("utf-8", errors="replace"))

    def _dispatch_status(self, event: wire.StatusJsonEvent) -> None:
        with self._state_lock:
            waiter = self._status_waiters.pop(event.correlation_id, None)
            if waiter is None:
                if 0 < event.correlation_id <= self._last_status_id:
                    return
                raise ProtocolFatal(
                    f"native status references unknown correlation "
                    f"{event.correlation_id}"
                )
            if waiter.capture_status:
                self._last_status = event
            waiter.result = event
            waiter.event.set()

    def _submit_mask(self, call: RuntimeCall, event: wire.MaskRequestEvent) -> None:
        if call.end_requested or call.done:
            return

        def compute():
            provider = call.mask_provider
            if provider is None or call.end_requested or call.done:
                return b"", ()
            return provider(event)

        try:
            future = self._mask_executor.submit(compute)
        except RuntimeError as error:
            self._mask_failed(call, MaskComputationFailed(str(error), retryable=True))
            return

        def complete(completed) -> None:
            try:
                if call.end_requested or call.done:
                    return
                masks, forced = completed.result()
                expected = 4 * event.words_per_mask * event.mask_rows
                if not isinstance(masks, bytes):
                    raise ValueError(
                        f"mask provider returned {type(masks).__name__}; "
                        f"expected {expected} bytes"
                    )
                if len(masks) != expected:
                    raise ValueError(
                        f"mask provider returned {len(masks)} bytes; "
                        f"expected {expected}"
                    )
                response = wire.MaskResponseFrame(
                    call.request_id, event.mask_request_id, masks, forced
                )
                encoded = wire.serialize_message(response)
                if call.end_requested or call.done:
                    return
                self._write_bytes(encoded, call.generation, call=call)
            except BaseException as error:
                if isinstance(error, (EngineRuntimeError, TimeoutError)):
                    failure = MaskComputationFailed(str(error), retryable=True)
                elif isinstance(error, wire.ProtocolError):
                    failure = MaskComputationFailed(error.issue.describe())
                else:
                    failure = MaskComputationFailed(f"mask computation failed: {error}")
                self._mask_failed(call, failure)

        future.add_done_callback(complete)

    def _mask_failed(self, call: RuntimeCall, error: MaskComputationFailed) -> None:
        call._record_provider_error(error)
        call.cancel()

    def _submit_pixels(self, call: RuntimeCall, event: wire.PixelsRequestEvent) -> None:
        def send():
            # Cancellation clears the provider before a queued worker gets here.
            provider = call.pixel_provider
            if provider is None:
                return
            try:
                for span in event.spans:
                    if call.end_requested or call.done:
                        return
                    frame = wire.ImagePixelsFrame(call.request_id, span, provider(span))
                    encoded = wire.serialize_message(frame)
                    del frame
                    if call.end_requested or call.done:
                        return
                    self._write_bytes(encoded, call.generation, call=call)
                    del encoded
            except BaseException as error:
                call._record_provider_error(PixelsUnavailable(error))
                call.cancel()

        try:
            self._pixel_executor.submit(send)
        except RuntimeError as error:
            call._record_provider_error(PixelsUnavailable(error))
            call.cancel()

    def _finish_call(
        self,
        call: RuntimeCall,
        *,
        result: wire.DoneEvent | None = None,
        error: EngineRuntimeError | None = None,
    ) -> None:
        with self._state_lock:
            removed = self._pending.pop(call.request_id, None) is call
        if not removed:
            return
        self._admission_slots.release()
        call._set_terminal(result=result, error=error)

    def _fail_generation(self, generation: int, error: EngineRuntimeError) -> None:
        finish = self._begin_generation_failure(generation, error)
        if finish:
            finish()

    def _begin_generation_failure(
        self, generation: int, error: EngineRuntimeError
    ) -> Callable[[], None] | None:
        with self._state_lock:
            if generation != self._generation or self._terminal_error is not None:
                return
            # Only its facts: its frames must not outlive the requests they ran for.
            failure = error.restate()
            self._terminal_error = failure
            # A grace each for TERM and KILL, which a relaunch retry must not restart.
            self._exit_deadline = time.monotonic() + 2 * self._thresholds.stop_grace
            self._generation_failed.set()
            served_seconds = (
                None if self._ready_at is None else time.monotonic() - self._ready_at
            )
            self._ready_message = None
            self._ready_at = None
            attempt = self._startup_attempt
            process = self._process
            relay = self._stderr_relay
            calls = tuple(self._pending.values())
            self._pending.clear()
            # Only a started one may have caused the failure (supervision.Quarantine).
            started = frozenset(call.fingerprint for call in calls if call.started)
            self._probing = False
            waiters = tuple(self._status_waiters.values())
            self._status_waiters.clear()
            for waiter in waiters:
                waiter.error = failure
                waiter.event.set()
            last_status = self._last_status.json if self._last_status else None
            returncode = process.poll() if process is not None else None

        def exit_status() -> int | None:
            # finish() has asked the engine to stop, and kills it past the stop grace.
            if process is None:
                return None
            self._wait_exit(process, time.monotonic() + self._thresholds.stop_grace)
            return process.poll()

        def finish() -> None:
            if relay is not None and not isinstance(failure, RuntimeClosed):
                # Its stderr says why it failed: print that before the report.
                diagnostics.hold_behind_engine(relay)
            if process is not None and process.poll() is None:
                try:
                    process.terminate()
                except OSError:
                    pass
                self._arm_kill_fallback(process)
            if served_seconds is not None and not isinstance(failure, RuntimeClosed):
                # A failed start's empty trace would push a crash's out of the ring.
                try:
                    self._crash_trace.dump(
                        generation,
                        failure,
                        process_returncode=returncode,
                        last_status=last_status,
                    )
                except Exception:
                    # A diagnostic must not hold back the failure.
                    pass
                listener = self.on_engine_failure
                if listener:
                    # Before the calls end, so they can follow what it decided.
                    try:
                        listener(failure, served_seconds, started, exit_status)
                    except Exception:
                        pass
            if attempt is not None and attempt.generation == generation:
                self._complete_startup_attempt(attempt, failure)
            for call in calls:
                self._admission_slots.release()
                call._set_terminal(error=failure)

        return finish

    def _arm_kill_fallback(self, process: ProcessLike) -> None:
        """SIGKILL an engine past the shutdown grace, without blocking the caller."""

        def kill_if_alive() -> None:
            if process.poll() is None:
                try:
                    process.kill()
                except OSError:
                    pass

        try:
            timer = threading.Timer(self._thresholds.stop_grace, kill_if_alive)
            timer.daemon = True
            timer.start()
        except RuntimeError:
            # Without a timer, kill now: the failure must reach every call.
            kill_if_alive()

    def _stop_process(
        self,
        process: ProcessLike,
        reader: threading.Thread | None,
        deadline: float | None = None,
    ) -> bool:
        """Whether `process` exits by `deadline`, killed past the stop grace."""
        try:
            if process.stdin is not None:
                process.stdin.close()
        except (OSError, ValueError):
            pass
        if process.poll() is None:
            try:
                process.terminate()
            except OSError:
                pass
        grace = time.monotonic() + self._thresholds.stop_grace
        exited = self._wait_exit(
            process, grace if deadline is None else min(grace, deadline)
        )
        if not exited:
            try:
                process.kill()
            except OSError:
                pass
            exited = self._wait_exit(
                process,
                time.monotonic() + self._thresholds.stop_grace
                if deadline is None
                else deadline,
            )
        if reader and reader is not threading.current_thread():
            reader.join(timeout=1.0)
        return exited

    @staticmethod
    def _wait_exit(process: ProcessLike, deadline: float) -> bool:
        while True:
            try:
                process.wait(timeout=max(0.0, deadline - time.monotonic()))
                return True
            except (subprocess.TimeoutExpired, TimeoutError):
                if time.monotonic() >= deadline:
                    return False
            except OSError:
                # Reaped already: nothing is left to wait for.
                return True
