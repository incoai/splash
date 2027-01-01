"""The live page's data: one shared status snapshot, plus the lanes and phase changes
the server dates itself between snapshots."""

import collections
import dataclasses
import threading
import time

from . import live_status
from .live_status import Role, Tokens

# Viewers within this many seconds share one status, so the engine is asked at most
# four times a second however many pages are open.
_INTERVAL_S = 0.25
# The timeline, GPU row and rates cover the last 60 s: long enough to see a
# request through, short enough to keep a few hundred segments at most.
_WINDOW_S = 60.0
_RATE_COUNTERS = (
    "gpu_prefill",
    "gpu_decode",
    "ane",
    "computed",
    "generated",
    "reused",
    "drafted",
    "accepted",
    "lane_passes",
)
# Milliseconds of work: their rates are a share of the time.
_MILLISECOND_COUNTERS = frozenset({"gpu_prefill", "gpu_decode", "ane"})
# The Finished column lists the last 8; its header counts them all.
_FINISHED_SHOWN = 8
# Below a second, a speed mostly measures the snapshots' timing.
_SHORTEST_SPEED_S = 1.0
# One rate sample a second: 60 points over the window, enough for its charts.
_SAMPLE_SPACING_S = 1.0


class LiveView:
    """Shares one status snapshot among the live page's viewers."""

    def __init__(self, status, *, clock=time.monotonic):
        self._status = status
        # The server sets this after it reads the model's folder, which comes after
        # it builds this view; None until then, and with no adapter.
        self.adapter = None
        self._clock = clock
        self._lock = threading.Lock()
        self._payload = None
        self._taken_at = None
        self._lanes = _Lanes()
        self._rates = _Rates()
        self._gpu_track = _GpuTrack()
        self._speeds = _DecodeSpeeds()

    def snapshot(self):
        """The page's data, at most _INTERVAL_S old."""
        with self._lock:
            now = self._clock()
            if self._payload is not None and now - self._taken_at < _INTERVAL_S:
                return self._payload
            status = self._status()
            now = self._clock()
            self._payload = self._build(status, now)
            self._taken_at = now
            return self._payload

    def _build(self, status, now):
        requests = live_status.active_requests(status)
        counters = live_status.counters(status)
        lane_count = live_status.lane_count(status)
        rates, widths = self._rates.measure(
            counters, live_status.passes_by_width(status), now
        )
        self._gpu_track.update(counters, requests, now)
        self._lanes.update(requests, lane_count, now)
        self._speeds.forget_all_but({request.id for request in requests})
        block_tokens = live_status.block_tokens(status)
        return {
            "now": now,
            "window_s": _WINDOW_S,
            "ready": status.get("ready") is True,
            "model": live_status.model_name(status),
            "memory_pressure": status.get("memory_pressure"),
            "thermal_state": status.get("thermal_state"),
            "lanes": lane_count,
            "requests": [
                self._describe(request, block_tokens, now) for request in requests
            ],
            "finished": list(self._lanes.finished),
            "timeline": [segment.payload() for segment in self._lanes.segments],
            "gpu_track": [gpu_slice.payload() for gpu_slice in self._gpu_track.slices],
            "scheduler": live_status.scheduler(status),
            "admission": live_status.admission(status),
            "metrics": live_status.performance(status),
            "batch_widths": widths,
            "ane": live_status.ane(status),
            "rates": rates,
            "adapter": self.adapter,
            "memory": live_status.memory(status),
            "kv": live_status.kv(status),
            "ssd": live_status.ssd(status),
            "reuse_ends": live_status.reuse_ends(status),
            "health": live_status.health(status),
            "governor": live_status.governor(status),
        }

    def _describe(self, request, block_tokens, now):
        # Without a page size, which comes with the engine's status, nothing to estimate.
        held, needed = (
            (request.pages_held(block_tokens), request.pages_needed(block_tokens))
            if block_tokens
            else (None, None)
        )
        return {
            **dataclasses.asdict(request),
            "role": request.role.value,
            "decoding": request.decoding,
            "lane": self._lanes.lane_of(request.id),
            **self._speeds.measure(request, now),
            "pages_estimate": held,
            "pages_needed_estimate": needed,
        }


@dataclasses.dataclass
class _Segment:
    """One stretch of a request in a lane in one role."""

    id: object
    lane: int
    role: Role
    start: float
    end: float
    tokens_from: Tokens
    tokens_to: Tokens

    def payload(self):
        return {
            "id": self.id,
            "lane": self.lane,
            "role": self.role.value,
            "start": self.start,
            "end": self.end,
            "prompt_from": self.tokens_from.prompt,
            "generated_from": self.tokens_from.generated,
            "prompt_to": self.tokens_to.prompt,
            "generated_to": self.tokens_to.generated,
        }


class _Lanes:
    """Gives admitted requests lanes and dates each lane's segments."""

    def __init__(self):
        self._last_at = None
        self._lane_of = {}
        self._holders = []
        self._last_seen = {}
        self._open_segments = {}
        self.segments = collections.deque()
        self.finished = collections.deque(maxlen=_FINISHED_SHOWN)

    def lane_of(self, request_id):
        return self._lane_of.get(request_id)

    def update(self, requests, lane_count, now):
        self._resize(lane_count)
        previous_at = self._last_at
        # A lane freed between snapshots counts as free from the earlier one.
        freed_at = previous_at if previous_at is not None else now
        present = {request.id for request in requests}
        for request in _pop_absent(self._last_seen, present):
            self._free(request.id, freed_at)
            self.finished.appendleft({**request.totals(), "ended_at": now})
        for request in requests:
            if request.role is Role.AWAITING:
                self._free(request.id, freed_at)
            else:
                lane = self._take(request.id)
                if lane is not None:
                    self._extend(request, lane, now)
            self._last_seen[request.id] = request
        _drop_before(self.segments, now - _WINDOW_S)
        self._last_at = now

    def _resize(self, lane_count):
        if len(self._holders) == lane_count:
            return
        self._holders = (self._holders + [None] * lane_count)[:lane_count]
        self._lane_of = {
            request_id: lane
            for request_id, lane in self._lane_of.items()
            if lane < lane_count
        }

    def _take(self, request_id):
        """The lane it holds, else the first free one, else None."""
        lane = self._lane_of.get(request_id)
        if lane is None and None in self._holders:
            lane = self._holders.index(None)
            self._holders[lane] = request_id
            self._lane_of[request_id] = lane
        return lane

    def _extend(self, request, lane, now):
        previous_at = self._last_at
        segment = self._open_segments.get(request.id)
        if (
            segment is not None
            and segment.role is request.role
            and segment.lane == lane
        ):
            segment.end = now
            segment.tokens_to = request.tokens
            return
        before = self._last_seen.get(request.id)
        if segment is None and before is None:
            # New: its age dates its arrival, but not before the last snapshot.
            start = now - request.age_ms / 1000.0
            if previous_at is not None:
                start = max(start, previous_at)
        else:
            start = previous_at if previous_at is not None else now
            if segment is not None:
                segment.end = start
        segment = _Segment(
            id=request.id,
            lane=lane,
            role=request.role,
            start=start,
            end=now,
            # What it had at the last snapshot, or nothing when it arrived since.
            tokens_from=before.tokens if before else Tokens(),
            tokens_to=request.tokens,
        )
        self._open_segments[request.id] = segment
        self.segments.append(segment)

    def _free(self, request_id, at):
        lane = self._lane_of.pop(request_id, None)
        if lane is not None and self._holders[lane] == request_id:
            self._holders[lane] = None
        segment = self._open_segments.pop(request_id, None)
        if segment is not None:
            segment.end = max(segment.start, at)


class _DecodeSpeeds:
    """Each decoding request's tokens a second since it was first seen decoding."""

    def __init__(self):
        self._decoding_since = {}

    def measure(self, request, now):
        if not request.decoding:
            self._decoding_since.pop(request.id, None)
            return {}
        since, made_before = self._decoding_since.setdefault(
            request.id, (now, request.generated_tokens)
        )
        seconds = now - since
        made = request.generated_tokens - made_before
        if seconds < _SHORTEST_SPEED_S or made <= 0:
            return {}
        speed = made / seconds
        left = max(0.0, request.max_new_tokens - request.generated_tokens)
        return {
            "tokens_per_second": speed,
            "limit_in_s": left / speed if request.max_new_tokens else None,
        }

    def forget_all_but(self, present):
        _pop_absent(self._decoding_since, present)


@dataclasses.dataclass(frozen=True)
class _Sample:
    at: float
    counters: dict
    # Decode passes by width since the engine started.
    widths: dict


class _Rates:
    """The engine's running totals, sampled over the window."""

    def __init__(self):
        self._samples = collections.deque()

    def measure(self, counters, widths, now):
        """The counters' growth per sample and over the window, and the decode passes
        by width over the window."""
        counters = {name: counters[name] for name in _RATE_COUNTERS}
        samples = self._samples
        if samples and _engine_restarted(samples[-1].counters, counters):
            samples.clear()
        if not samples or now - samples[-1].at >= _SAMPLE_SPACING_S:
            samples.append(_Sample(now, counters, widths))
        # Keeps one sample before the window, where the first interval starts.
        while len(samples) > 2 and samples[1].at <= now - _WINDOW_S:
            samples.popleft()
        series = [
            _growth(before, after)
            for before, after in zip(samples, list(samples)[1:])
            if after.at > before.at
        ]
        if len(samples) < 2:
            return {"series": series, "totals": {}}, {}
        first, last = samples[0], samples[-1]
        totals = {name: last.counters[name] - first.counters[name] for name in counters}
        totals["seconds"] = last.at - first.at
        passes = {
            name: count - first.widths.get(name, 0)
            for name, count in last.widths.items()
        }
        return {"series": series, "totals": totals}, passes


def _growth(before, after):
    seconds = after.at - before.at
    point = {"start": before.at, "end": after.at}
    for name, value in after.counters.items():
        per_second = (value - before.counters[name]) / seconds
        point[name] = (
            per_second / 1000.0 if name in _MILLISECOND_COUNTERS else per_second
        )
    return point


@dataclasses.dataclass(frozen=True)
class _GpuSlice:
    """What the GPU did between two snapshots."""

    start: float
    end: float
    # The requests whose prompt chunks ran.
    prompts: list
    prompt_ms: float
    decode_ms: float
    chunks: int
    steps: int

    def payload(self):
        return dataclasses.asdict(self)


class _GpuTrack:
    """What the GPU did between two snapshots, one slice each, over the window."""

    def __init__(self):
        self._last = None
        self._prompt_processed = {}
        self.slices = collections.deque()

    def update(self, counters, requests, now):
        work = {
            name: counters[name]
            for name in ("gpu_prefill", "gpu_decode", "prefill_units", "decode_batches")
        }
        previous, self._last = self._last, (now, work)
        # The chunks served the requests whose processed prompt grew.
        prompts = [
            request.id
            for request in requests
            if request.prompt_processed > self._prompt_processed.get(request.id, 0)
        ]
        self._prompt_processed = {
            request.id: request.prompt_processed for request in requests
        }
        if previous is None:
            return
        start, before = previous
        if _engine_restarted(before, work):
            self.slices.clear()
            return
        grown = {name: work[name] - before[name] for name in work}
        self.slices.append(
            _GpuSlice(
                start=start,
                end=now,
                prompts=prompts,
                prompt_ms=grown["gpu_prefill"],
                decode_ms=grown["gpu_decode"],
                chunks=grown["prefill_units"],
                steps=grown["decode_batches"],
            )
        )
        _drop_before(self.slices, now - _WINDOW_S)


def _engine_restarted(before, after):
    """A running total falls only when the engine restarts."""
    return any(after[name] < before[name] for name in after)


def _drop_before(items, horizon):
    """Drops the oldest items of a deque, by age, that ended before horizon."""
    while items and items[0].end < horizon:
        items.popleft()


def _pop_absent(by_id, present):
    """Removes and returns the values whose ids are not in present."""
    return [by_id.pop(key) for key in [key for key in by_id if key not in present]]
