"""When the server fails, stops, relaunches the engine or quarantines a request."""

import math
import signal
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from . import protocol as wire

# From the engine's spawn to Ready.
START_TIMEOUT_SECONDS = 600.0
# How often the engine's loop is asked for its status while requests are pending.
LIVENESS_INTERVAL_SECONDS = 10.0
# How long /status waits for a live answer before it reports the last one as stale.
STATUS_PROBE_SECONDS = 0.05
# The second relaunch in a row waits this long, each later one twice the one before.
BACKOFF_BASE_SECONDS = 5.0
# The OpenAI and Anthropic JavaScript SDKs follow only a Retry-After under a minute.
RETRY_AFTER_LIMIT_SECONDS = 59


@dataclass(frozen=True, slots=True)
class Thresholds:
    # The loop takes input between steps, and a step may last the loop-stall budget.
    status_answer: float
    # How long a frame write may wait for the lock, or stall once started.
    write_progress: float
    # The command in flight may run its watchdog out before the engine acknowledges.
    end_acknowledgement: float
    # From SIGTERM to SIGKILL, and then for the exit.
    stop_grace: float
    # An engine that fails sooner after Ready counts toward the backoff.
    short_lived: float
    backoff_cap: float
    # How much longer than usual a relaunch may take while it waits for refused memory.
    start_retry_window: float

    @classmethod
    def of(cls, budgets: wire.Supervision) -> "Thresholds":
        loop = budgets.loop_stall_ms / 1000
        return cls(
            status_answer=loop,
            write_progress=loop,
            end_acknowledgement=budgets.command_timeout_ms / 1000 + loop,
            stop_grace=budgets.stop_ms / 1000,
            short_lived=budgets.probation_ms / 1000,
            backoff_cap=budgets.probation_ms / 1000,
            start_retry_window=budgets.start_retry_window_ms / 1000,
        )


THRESHOLDS = Thresholds.of(wire.SUPERVISION)

# COMMAND_MEMORY is here because a retry would only starve another process.
PERMANENT_START_FAILURES = frozenset(
    {
        wire.StartFailureKind.CONFIGURATION,
        wire.StartFailureKind.DEVICE,
        wire.StartFailureKind.MODEL,
        wire.StartFailureKind.COMMAND_MEMORY,
    }
)

# Waited for as long as it is refused; says nothing about the engine.
MEMORY_START_FAILURES = frozenset(
    {
        wire.StartFailureKind.HOST_MEMORY,
        wire.StartFailureKind.DRIVER_ALLOCATION,
        wire.StartFailureKind.MEMORY_BUDGET,
        wire.StartFailureKind.CONTEXT_BUDGET,
    }
)

BACKOFF_DOUBLINGS = math.ceil(math.log2(THRESHOLDS.backoff_cap / BACKOFF_BASE_SECONDS))
# The short-lived failure in a row whose backoff would reach the cap.
CRASH_LOOP_FAILURES = 2 + BACKOFF_DOUBLINGS

# For an engine that exited on its own; a kill never counts.
REQUEST_FAILURE_CODES = frozenset(
    {"engine_execution_failed", "metal_execution_failed", "protocol_fatal"}
)
FAULT_SIGNALS = frozenset(
    {
        signal.SIGSEGV,
        signal.SIGBUS,
        signal.SIGILL,
        signal.SIGABRT,
        signal.SIGFPE,
        signal.SIGTRAP,
    }
)


@dataclass(frozen=True, slots=True)
class EngineFailure:
    # The engine's ErrorEvent code, or the server's own word for the failure.
    code: str
    message: str
    # 0 for a start that failed.
    served_seconds: float
    start: wire.StartFailedEvent | None = None
    # The engine's executable is missing.
    launch: bool = False
    # Fingerprints of the requests the engine had started when it failed.
    started: frozenset[bytes] = frozenset()
    # For an engine that failed after Ready; None until it has exited.
    exit_status: Callable[[], int | None] | None = None


def request_caused(code: str, returncode: int | None) -> bool:
    """Whether a request may have caused the failure; a kill never counts."""
    if returncode is None:
        return False
    if returncode < 0:
        return -returncode in FAULT_SIGNALS
    return code in REQUEST_FAILURE_CODES


def permanent(failure: EngineFailure) -> bool:
    """Whether every relaunch would meet `failure` again."""
    return failure.launch or (
        failure.start is not None and failure.start.kind in PERMANENT_START_FAILURES
    )


class RestartPolicy:
    """When to relaunch: after a doubling backoff, never after a permanent failure."""

    def __init__(self):
        self.thresholds = THRESHOLDS
        # Failures in a row since a full probation of service.
        self.streak = 0
        # Of those, the short-lived ones not caused by a want of memory.
        self.short_lived_failures = 0

    def after(self, failure: EngineFailure) -> float | None:
        """Seconds until the relaunch `failure` owes; None for none."""
        if permanent(failure):
            return None
        if failure.served_seconds >= self.thresholds.short_lived:
            self.streak = 0
            self.short_lived_failures = 0
        elif failure.start is None or failure.start.kind not in MEMORY_START_FAILURES:
            self.short_lived_failures += 1
            if self.short_lived_failures == CRASH_LOOP_FAILURES:
                return None
        self.streak += 1
        if self.streak == 1:
            return 0.0
        # Capped doubling: the power would overflow a float from the 1026th failure on.
        return min(
            self.thresholds.backoff_cap,
            BACKOFF_BASE_SECONDS * 2 ** min(self.streak - 2, BACKOFF_DOUBLINGS),
        )


# In awake time; bounded, as it can refuse a request that only ran beside the cause.
QUARANTINE_SECONDS = 3600.0


class Quarantine:
    """Refuses a request that was running at each of the last two engine failures."""

    def __init__(self):
        self._lock = threading.Lock()
        self._suspects: frozenset[bytes] = frozenset()
        # Fingerprint to its release (time.monotonic); replaced whole, for unlocked reads.
        self._refused: dict[bytes, float] = {}

    def refuses(self, fingerprint: bytes) -> bool:
        return time.monotonic() < self._refused.get(fingerprint, -math.inf)

    def after(self, started: frozenset[bytes]) -> frozenset[bytes]:
        """Counts such a failure and returns the fingerprints it newly refuses."""
        with self._lock:
            now = time.monotonic()
            refused = {
                fingerprint: until
                for fingerprint, until in self._refused.items()
                if now < until
            }
            newly = (self._suspects & started) - refused.keys()
            refused.update(dict.fromkeys(newly, now + QUARANTINE_SECONDS))
            self._refused = refused
            self._suspects = started
            return frozenset(newly)
