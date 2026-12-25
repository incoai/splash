"""Cooperative, idle-only reservation for an exclusively owned Splash session.

This is an in-process admission controller, not an engine patch or an OS
memory reservation. Cooperating callers must enter through this controller.
It does not interrupt inference, control unrelated services or run workloads.
"""

import math
import time
from dataclasses import dataclass
from threading import Lock

GIB = 1024**3


class ReservationUnavailable(RuntimeError):
    """The cooperative admission condition does not permit the operation."""


@dataclass(frozen=True, eq=False)
class Reservation:
    deadline: float
    footprint_bytes: int
    reclaimed_bytes: int
    settlement_seconds: float
    released_now: bool = True


class ReservationController:
    """Serialize cooperative inference and idle release on one owned session.

    Callbacks are provided by the owning local reference application. The
    owner controls the actual runtime lifecycle, including final cleanup.
    Expiry closes admission until the owner actually finishes the work or
    closes the controller. An expired window is not permission to wake weights.
    """

    def __init__(
        self,
        *,
        infer,
        release,
        snapshot,
        maximum_footprint_bytes=4 * GIB,
        minimum_reclaim_bytes=0,
        clock=time.monotonic,
    ):
        if (
            isinstance(maximum_footprint_bytes, bool)
            or not isinstance(maximum_footprint_bytes, int)
            or maximum_footprint_bytes <= 0
        ):
            raise ValueError("Positive model footprint limit required")
        if type(minimum_reclaim_bytes) is not int or minimum_reclaim_bytes < 0:
            raise ValueError("Nonnegative minimum reclaim required")
        self._minimum_reclaim = minimum_reclaim_bytes
        self._infer = infer
        self._release = release
        self._snapshot = snapshot
        self._limit = maximum_footprint_bytes
        self._clock = clock
        self._lock = Lock()
        self._state = "open"
        self._active = None

    def _expire_locked(self):
        if self._state == "held" and self._clock() >= self._active.deadline:
            self._state = "expired"

    def status(self):
        with self._lock:
            self._expire_locked()
            return {
                "state": self._state,
                "deadline": self._active.deadline if self._active else None,
            }

    def _require_open_locked(self):
        self._expire_locked()
        if self._state != "open":
            raise ReservationUnavailable(self._state)

    def _verify_snapshot(self, snapshot):
        weights = snapshot.get("weights") or {}
        footprint = snapshot.get("footprint_bytes")
        if (
            weights.get("released") is not True
            or weights.get("restoring") is not False
            or type(footprint) is not int
            or footprint <= 0
            or footprint > self._limit
            or (snapshot.get("host") or {}).get("pressure") != 1
        ):
            raise ReservationUnavailable("release_not_verified")
        return footprint

    def request(self, *args, **kwargs):
        with self._lock:
            self._require_open_locked()
            self._state = "inference"
        try:
            answer = self._infer(*args, **kwargs)
        except BaseException:
            with self._lock:
                if self._state != "closed":
                    self._state = "faulted"
            raise
        with self._lock:
            if self._state == "closed":
                raise ReservationUnavailable("closed")
            self._state = "open"
        return answer

    def begin(self, duration_seconds):
        """Acquire after verified native release; never interrupt active inference."""
        if (
            isinstance(duration_seconds, bool)
            or not isinstance(duration_seconds, (int, float))
            or not math.isfinite(duration_seconds)
            or not 0 < duration_seconds <= 60
        ):
            raise ValueError("Reservation duration must be in (0, 60] seconds")
        with self._lock:
            self._require_open_locked()
            self._state = "acquiring"
        started = self._clock()
        try:
            before = self._snapshot()
            weights = before.get("weights") or {}
            if (
                weights.get("restoring") is not False
                or type(weights.get("released")) is not bool
                or (before.get("host") or {}).get("pressure") != 1
            ):
                raise ReservationUnavailable("native_not_ready")
            if weights["released"]:
                observed = self._verify_snapshot(before)
                reclaimed = 0
                released_now = False
            else:
                initial = before.get("footprint_bytes")
                if type(initial) is not int or initial <= 0:
                    raise ReservationUnavailable("invalid_initial_footprint")
                self._release()
                observed = self._verify_snapshot(self._snapshot())
                reclaimed = initial - observed
                if reclaimed < self._minimum_reclaim:
                    raise ReservationUnavailable("insufficient_observed_reclaim")
                released_now = True
            now = self._clock()
            handle = Reservation(
                now + duration_seconds, observed, reclaimed, now - started, released_now
            )

        except BaseException:
            with self._lock:
                if self._state != "closed":
                    self._state = "faulted"
            raise
        with self._lock:
            if self._state == "closed":
                raise ReservationUnavailable("closed")
            self._active = handle
            self._state = "held"
        return handle

    def verify_held(self, reservation):
        """Measure native state and physical footprint while admission is closed."""
        with self._lock:
            self._expire_locked()
            if self._active is not reservation or self._state not in (
                "held",
                "expired",
            ):
                raise ReservationUnavailable("not_current_reservation")
            try:
                observed = self._verify_snapshot(self._snapshot())
            except BaseException:
                self._state = "faulted"
                raise
            self._expire_locked()
            return {"state": self._state, "footprint_bytes": observed}

    def finish(self, reservation):
        """Owner acknowledges foreground completion; never restore by itself."""
        with self._lock:
            self._expire_locked()
            if self._active is not reservation or self._state not in (
                "held",
                "expired",
            ):
                raise ReservationUnavailable("not_current_reservation")
            self._active = None
            self._state = "open"

    def close(self):
        """Close cooperative admission. Owned runtime cleanup remains external."""
        with self._lock:
            self._active = None
            self._state = "closed"
