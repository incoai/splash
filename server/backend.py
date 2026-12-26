"""Native request submission, cancellation, recovery and completion ownership."""

import collections
import copy
import functools
import math
import queue
import threading
import time
from array import array
from collections.abc import Callable
from dataclasses import dataclass, field, replace

from tokenizers.decoders import DecodeStream

from . import json_codec, supervision
from . import protocol as wire
from . import runtime as engine_runtime
from .chat_format import THINK_END, ChatFormat
from .constraints import TokenConstraint
from .diagnostics import log_unexpected, print_status
from .errors import APIError, CapacityError, ConstraintError, ContextLengthError
from .latency import RequestLatency
from .metrics import metrics_dict
from .output import Counts, StopSearch, TagMarker
from .tool_schema import ToolPolicy, offers_calls

# Engine errors whose message holds nothing of the request, so it may reach the console and the client.
_ENGINE_RESOURCE_CODES = frozenset(
    {"capacity_exhausted", "kv_disk_quota", "kv_write_budget", "resource_timeout"}
)


class ThinkingEndError(ValueError):
    """The model's tokenizer cannot end thinking with this text."""


def thinking_end_tokens(tokenizer, text, chat_format):
    """The tokens that end thinking past its budget, or None; </think> in `text` stands for the model's own close."""
    if text is None:
        return None
    written = text
    if text.endswith(THINK_END):
        written = text.removesuffix(THINK_END) + chat_format.think_close
    tokens = tuple(tokenizer.encode(written, add_special_tokens=False))
    if (
        not tokens
        or tokens[-1] != chat_format.think_end_id
        or not tokenizer.added_tokens_decoder.keys().isdisjoint(tokens[:-1])
    ):
        raise ThinkingEndError(
            f"the thinking end {text!r} must end with {THINK_END} and hold no "
            "other special token"
        )
    if len(tokens) > wire.MAX_THINKING_END_TOKENS:
        raise ThinkingEndError(
            f"the thinking end {text!r} takes {len(tokens)} tokens; the most is "
            f"{wire.MAX_THINKING_END_TOKENS}"
        )
    return tokens


def _begun(tokens, opening):
    """The length of the longest proper prefix of `opening` that `tokens` ends with."""
    return max(
        (
            length
            for length in range(len(opening))
            if tuple(tokens[len(tokens) - length :]) == tuple(opening[:length])
        ),
        default=0,
    )


# The names usage gives them.
_STATE_SOURCES = {
    wire.StateSource.NONE: None,
    wire.StateSource.MEMORY: "memory",
    wire.StateSource.DISK: "disk",
}
# The names usage, the log and /status give them.
REUSE_ENDS = {
    wire.ReuseEnd.NOTHING_MATCHED: "nothing_matched",
    wire.ReuseEnd.PREFIX_END: "prefix_end",
    wire.ReuseEnd.KV_WITHOUT_STATE: "kv_without_state",
    wire.ReuseEnd.DISK_READ_FAILED: "disk_read_failed",
}


@dataclass(frozen=True)
class CacheInfo:
    status: str = "unknown"
    matched_tokens: int = 0
    lane: int = -1
    # Tokens past the cached prefix read from blocks another request computed; known once the request is done.
    deduplicated_tokens: int = 0
    # How far the prompt's KV matched, and why reuse stopped; what reuse_end_tokens counts depends on reuse_end.
    prefix_tokens: int = 0
    state_source: str | None = None
    lost_state: bool = False
    reuse_end: str | None = None
    reuse_end_tokens: int = 0

    def reuse(self):
        """The usage fields that say what the request reused."""
        return {
            "prefix_tokens": self.prefix_tokens,
            "state_source": self.state_source,
            "lost_state": self.lost_state,
            "reuse_end": self.reuse_end,
            "reuse_end_tokens": self.reuse_end_tokens,
        }


@dataclass(frozen=True)
class ReasoningRequest:
    """How a chat request asked to reason: the effort it sent, the effort its template rendered with, and what its
    chat_template_kwargs set. None: not set, or replaced by the server's own setting."""

    sent: str | None
    effort: str | None
    enable_thinking: bool | None
    template: str | None = None


@dataclass
class NativeResult:
    reason: str
    prompt_tokens: int
    completion_tokens: int
    start_to_first_token_ms: float
    first_token_to_done_ms: float
    request_wall_ms: float
    prefill_tokens: int = 0
    cache: CacheInfo = field(default_factory=CacheInfo)
    stop_sequence: str | None = None
    first_token_batch_tokens: int = 0
    # Raw logits for score-only jobs, in the order the tokens were requested.
    option_logits: tuple = ()
    drafted_tokens: int = 0
    accepted_draft_tokens: int = 0
    draft_cycles: int = 0
    # The engine ended the response before max_new_tokens, as it could not hold more context.
    bounded: bool = False
    # Where each token's text starts in the output's text.
    text_starts: array | tuple = ()

    @functools.cached_property
    def metrics(self):
        return metrics_dict(self)


@dataclass
class Job:
    request_id: int
    # uint32 words, shared with the request frames: do not change them once the job is prepared.
    prompt_tokens: array
    max_new_tokens: int
    seed: int
    sampling: wire.SamplingParameters
    deadline: float
    priority: wire.RequestPriority = wire.RequestPriority.NORMAL
    stop_sequences: tuple[str, ...] = ()
    thinking: bool = False
    # The generation prompt opened the model's answer.
    answering: bool = False
    # The response leaves out the model's reasoning, so stop strings are not searched for in it.
    reasoning_withheld: bool = False
    # None for a request without a chat template, as is chat_format.
    reasoning: ReasoningRequest | None = None
    chat_format: ChatFormat | None = None
    # None for no cap.
    thinking_token_budget: int | None = None
    reasoning_tokens: int = 0
    events: queue.Queue = field(default_factory=queue.Queue)
    cancelled: threading.Event = field(default_factory=threading.Event)
    # The failure the server cancelled the job for.
    ended_by: APIError | None = None
    tool_policy: ToolPolicy | None = None
    response_validator: object | None = None
    response_format: dict | None = None
    constraint: TokenConstraint | None = None
    cache: CacheInfo = field(default_factory=CacheInfo)
    # The engine's own id for the request, which the console shows; None until the engine has taken it.
    engine_request_id: int | None = None
    # The provider gives a span's resized pixels by its index; it keeps the image sources alive and may raise APIError.
    image_spans: tuple = ()
    pixel_provider: Callable[[int], bytes] | None = None
    # The size of those sources, charged to the request body budget while they are held.
    image_source_bytes: int = 0
    # The part of image_source_bytes that retained_input holds too.
    retained_image_bytes: int = 0
    public_id: str = ""
    created_at: int = field(default_factory=lambda: int(time.time()))
    # (count, short hash) of the tool list: shows on the console when a client's tools change and break its prefix.
    tools_signature: tuple | None = None
    # Input an API keeps for its answer; charged to the request body budget until the job is released.
    retained_input: list | None = None
    # Token ids to score; empty for ordinary generation.
    score_tokens: tuple = ()
    # Trailing prompt tokens that are the template's generation prompt; zero when unknown.
    generation_prompt_tokens: int = 0
    # Where the system prompt and tools end; zero without them.
    head_tokens: int = 0
    # How a tool call opens, where the reply may hold one.
    call_opening: tuple = wire.call_opening()
    flags: wire.RequestFlag = wire.RequestFlag(0)
    # Called with the reply's tokens, for later prompts that contain it.
    keep_reply: Callable[[list], None] | None = None
    # The output limit the client named, before the context lowered it; None where it named none.
    requested_max_new_tokens: int | None = None
    # A 128-bit hash of the request's cache_salt; zero without one.
    cache_salt: int = 0
    adapter: str = ""
    adapter_lease: int = 0
    adapter_version: str = ""
    tokenizer: object | None = None
    latency: RequestLatency | None = None

    @property
    def may_call_tools(self):
        return offers_calls(self.tool_policy)

    @property
    def begun_header(self):
        """What the generation prompt wrote of the first message's header, which the output continues, or None."""
        chat_format = self.chat_format
        if (
            chat_format is None
            or chat_format.header_tag is None
            or not chat_format.prompt_opens
            or self.thinking
            or self.answering
        ):
            return None
        return chat_format.prompt_opens.removeprefix(chat_format.header_tag)

    @property
    def output_clamped_to_context(self):
        return (
            self.requested_max_new_tokens is not None
            and self.max_new_tokens < self.requested_max_new_tokens
        )


class CallbackStreamer:
    def __init__(
        self,
        tokenizer,
        callback,
        stop_sequences=(),
        on_stop=None,
        tags=(),
        header_tag=None,
        begun_header=None,
        withheld_header=None,
    ):
        self.tokenizer = tokenizer
        self.callback = callback
        self.stops = StopSearch(stop_sequences) if stop_sequences else None
        self.on_stop = on_stop
        self.backend = tokenizer.backend_tokenizer
        # A message's header is the text between header_tag and the next tag. Clients never receive it, so stop
        # sequences are not searched for in it, nor in a message whose header is withheld_header.
        self.header_id = (
            None if header_tag is None else self.backend.token_to_id(header_tag)
        )
        self.header = begun_header is not None and self.header_id is not None
        self.header_text = begun_header or ""
        self.withheld_header = withheld_header
        self.withheld = False
        # The chat format's single-token tags, by id: sent as text, they split the output into runs decoded separately.
        self.visible = {}
        for tag in tags:
            if (token_id := self.backend.token_to_id(tag)) is not None:
                self.visible[token_id] = tag
        self.marker = TagMarker(tag for tag in tags if tag in self.visible.values())
        # Lists, as += on a string attribute copies it each time.
        self.run = []
        self.run_text = []
        self.decode_stream = DecodeStream(skip_special_tokens=True)
        self.token_ids = []
        # Where each token's text starts in the output's text.
        self.text_starts = array("I")
        self.text_length = 0
        # Text sent, and pieces held back as a stop may begin in them, each with whether it is a tag's.
        self.emitted = []
        self.pending = collections.deque()
        self.pending_length = 0
        self.stop_sequence = None

    def _send(self, text, tag=False):
        if not text:
            return
        self.emitted.append(text)
        if text := self.marker.put(text, tag):
            self.callback(text)

    def _flush(self):
        if text := self.marker.flush():
            self.callback(text)

    def _send_pending(self, length, stop=False):
        """Send the first `length` characters held back. At a stop inside a tag, the text ends before that tag."""
        while length > 0 and self.pending:
            text, tag = self.pending[0]
            if len(text) > length and tag and stop:
                text = text[: self._whole_tags(text, length)]
                self.pending.clear()
                self.pending_length = 0
                self._send(text, tag)
                return
            if len(text) > length:
                self.pending[0] = (text[length:], tag)
                text = text[:length]
            else:
                self.pending.popleft()
            self.pending_length -= len(text)
            self._send(text, tag)
            length -= len(text)

    def _whole_tags(self, text, length):
        """The length of the whole tags at the start of `text`, a run of tags, within `length` characters."""
        at = 0
        while at < length:
            tag = next(
                (tag for tag in self.visible.values() if text.startswith(tag, at)), None
            )
            if tag is None or at + len(tag) > length:
                break
            at += len(tag)
        return at

    def _emit(self, text, tag=False):
        if not text or self.stop_sequence is not None:
            return
        self.text_length += len(text)
        if self.stops is None:
            self._send(text, tag)
            return
        # Merge pieces of the same kind, so that text held for a long stop stays one piece.
        if self.pending and self.pending[-1][1] == tag:
            self.pending[-1] = (self.pending[-1][0] + text, tag)
        else:
            self.pending.append((text, tag))
        self.pending_length += len(text)
        if (self.header or self.withheld) and not tag:
            # Never searched for stops. The header is read only as far as needed to recognise withheld_header.
            if self.header and self.withheld_header is not None:
                if len(self.header_text) <= len(self.withheld_header):
                    self.header_text += text
            self.stops.reset()
            self._send_pending(self.pending_length)
            return
        found = self.stops.search(text)
        if found is not None:
            self.stop_sequence, back = found
            self._send_pending(self.pending_length - back, stop=True)
            self.pending.clear()
            self.pending_length = 0
            self._flush()
            if self.on_stop is not None:
                self.on_stop()
            return
        self._send_pending(self.pending_length - self.stops.held)

    def put_tokens(self, token_ids):
        if self.stop_sequence is not None:
            return
        for token_id in token_ids:
            token_id = int(token_id)
            tag_text = self.visible.get(token_id)
            if tag_text is not None:
                # The run before the tag may still hold back text, which must come first.
                self._end_run()
            self.token_ids.append(token_id)
            self.text_starts.append(self.text_length)
            if tag_text is not None:
                self._emit(tag_text, tag=True)
                self.withheld = self.header and self.header_text == self.withheld_header
                self.header = token_id == self.header_id
                self.header_text = ""
                if self.stop_sequence is not None:
                    break
                continue
            if self.visible:
                self.run.append(token_id)
            if self.decode_stream is None:
                continue
            try:
                text = self.decode_stream.step(self.backend, token_id)
            except Exception as error:
                # tokenizers has no type for this error, only its message; the whole output is then decoded at the end.
                if not str(error).startswith("Invalid prefix encountered"):
                    raise
                self.decode_stream = None
                continue
            if text:
                if self.visible:
                    self.run_text.append(text)
                self._emit(text)
                if self.stop_sequence is not None:
                    break

    def _end_run(self):
        decoded = self._decode_run(self.run)
        sent = "".join(self.run_text)
        if not decoded.startswith(sent):
            raise RuntimeError("incremental tokenizer output diverged")
        self._emit(decoded[len(sent) :])
        self.run, self.run_text = [], []
        self.decode_stream = DecodeStream(skip_special_tokens=True)

    def end(self):
        if self.stop_sequence is not None:
            return
        decoded = self._decode(self.token_ids)
        handled = "".join([*self.emitted, *(text for text, _ in self.pending)])
        if not decoded.startswith(handled):
            raise RuntimeError("incremental tokenizer output diverged")
        # An unfinished multi-byte character at the end decodes to U+FFFD; drop it.
        self._emit(decoded[len(handled) :].rstrip("\ufffd"))
        if self.stop_sequence is None:
            self._send_pending(self.pending_length)
            self._flush()

    def _decode(self, token_ids):
        """The text of token_ids, with visible tags as text and without other special tokens."""
        if not self.visible:
            return self._decode_run(token_ids)
        text, run = [], []
        for token_id in token_ids:
            if token_id in self.visible:
                text += [self._decode_run(run), self.visible[token_id]]
                run = []
            else:
                run.append(token_id)
        return "".join([*text, self._decode_run(run)])

    def _decode_run(self, token_ids):
        return self.tokenizer.decode(
            token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )


@dataclass
class _JobState:
    job: Job
    streamer: CallbackStreamer
    call: object | None = None
    terminal_enqueued: bool = False
    detached: bool = False
    shutdown_requested: bool = False
    first_token_batch_tokens: int = 0
    # The current engine has started it. A drain lets such a request finish; a re-run counts as not started again.
    started: bool = False
    # The client has had its start event, which a re-run must not repeat.
    start_sent: bool = False
    # A request is re-run at most once.
    retried: bool = False
    # A re-run forwards progress only once it passes this.
    progress_forwarded: int = 0
    # The engine sent it tokens, so it must not be re-run. Set by the reader thread before the grammar or the streamer
    # can fail or wait.
    output_began: bool = False

    def detach(self):
        self.detached = True
        self.call = None
        self.streamer.on_stop = None
        # Lets go of the images' sources.
        self.job.pixel_provider = None


def _failure_code(error):
    if isinstance(
        error, (engine_runtime.EngineUnhealthy, engine_runtime.ProtocolFatal)
    ):
        return error.code
    return "engine_unhealthy"


def _fit_to_context(job, context):
    """Fit a job to a relaunched engine's context; returns the error if its prompt is now too long, else None."""
    prompt = len(job.prompt_tokens)
    # A scoring job generates nothing, so it needs no room past its prompt.
    most = context if job.score_tokens else context - 1
    if prompt > most:
        return ContextLengthError(prompt, most)
    job.max_new_tokens = min(job.max_new_tokens, context - prompt)
    return None


class NativeBackend:
    """Submits requests to the engine, recovers from engine failures, and owns each request's completion."""

    _FINISH_NAMES = {
        wire.FinishReason.STOP: "stop",
        wire.FinishReason.LENGTH: "length",
        wire.FinishReason.CANCELLED: "cancelled",
    }

    def __init__(self, runtime, tokenizer, request_logger, thinking_end=None):
        self.runtime = runtime
        self.tokenizer = tokenizer
        self.request_logger = request_logger
        # None: only the chat format's own close of thinking.
        self.thinking_end = thinking_end
        self.active = {}
        # Requests waiting for the relaunched engine, by request id, still in self.active. Guarded by self.lock.
        self.parked = {}
        # Requests of this generation or older may no longer be parked for a re-run.
        self.last_abandoned_generation = -1
        self.closing = False
        # Set by drain(): nothing new is admitted. `drained` is notified whenever `active` empties.
        self.draining = False
        self.lock = threading.RLock()
        self.drained = threading.Condition(self.lock)
        self.status_snapshot = None
        self.status_snapshot_at = None
        # Since when status probes have gone unanswered.
        self.status_unanswered_since = None
        # Recovery state, guarded by self.lock; restart_due is a time.monotonic() value.
        self.recovery = None
        self.restart_due = None
        self.refresh_due = False
        self.policy = supervision.RestartPolicy()
        self.stop_reason = None
        self.quarantine = supervision.Quarantine()
        self.failure_to_count = None
        # Set by close() to cut a relaunch's backoff short.
        self.wakeup = threading.Event()
        # Called without the lock once relaunching has stopped for good, with the reason.
        self.on_stopped: Callable[[str], None] | None = None
        # `telling` serialises calls to the follower, so that the last one tells the latest state.
        self.follower: Callable[[bool], None] | None = None
        self.told_recovering = False
        self.telling = threading.Lock()
        # Why the engine cannot serve; None while it does.
        self.engine_error = None
        # The requests with strict thinking, and those of any kind that the output limit ended inside their thinking.
        self.thinking_counts = Counts(("requests", "thinking_open_at_length"))
        self.terminals = queue.Queue()
        self.finalizer = threading.Thread(
            target=self._finalize_loop,
            name="splash-http-finalizer",
            daemon=True,
        )
        self.finalizer.start()
        runtime.on_engine_failure = self._engine_failed

    def _engine_failed(self, error, served_seconds, started, exit_status):
        """Called by the runtime when an engine that had become ready fails."""
        self._failed(
            "Engine failed",
            supervision.EngineFailure(
                _failure_code(error),
                str(error),
                served_seconds,
                started=started,
                exit_status=exit_status,
            ),
        )

    def _failed(self, event, failure):
        # Every refusal shows the client this reason until a status succeeds.
        with self.lock:
            if self.closing or self.stop_reason is not None:
                return
            self.engine_error = failure.message
            if self.status_snapshot is not None:
                self.status_snapshot["ready"] = False
            stranded = []
            if self._served_only_reruns_locked():
                # Re-runs happen once each, so this cannot loop: relaunch at once, without counting the failure.
                self.restart_due = time.monotonic()
            else:
                if failure.exit_status is not None:
                    self.failure_to_count = failure
                delay = self.policy.after(failure)
                if delay is None:
                    stranded = self._stop_restarting_locked(self._stop_message(failure))
                else:
                    self.restart_due = time.monotonic() + delay
            stopped = self.stop_reason
            self._ensure_recovery_locked()
        self._tell()
        print_status(f"{event} · {failure.message}", error=True)
        if stopped is not None:
            print_status(f"Engine stopped · {stopped}", error=True)
            self._end_parked(stranded, APIError(500, stopped, "engine_failed"))
            if self.on_stopped is not None:
                self.on_stopped(stopped)

    def _closed_error_locked(self):
        if self.stop_reason is not None:
            return APIError(500, self.stop_reason, "engine_failed")
        return APIError(503, "server is shutting down", "server_shutdown")

    def _stop_message(self, failure):
        """Why relaunching stopped, and what the user can do."""
        kind = failure.start.kind if failure.start is not None else None
        if kind is wire.StartFailureKind.COMMAND_MEMORY:
            return (
                "the engine's start ran out of GPU memory another process holds "
                "(another Splash server?); Splash stopped restarting it. Quit that "
                "process, then start the Splash server again."
            )
        if kind is wire.StartFailureKind.MODEL:
            return (
                f"the model's files can no longer be served ({failure.message}); "
                "Splash stopped restarting the engine. Restore or reinstall the "
                "model, then start the Splash server again."
            )
        if failure.launch:
            # The executable is missing, so neither a crash trace nor a restart would help.
            return f"Splash stopped restarting the engine: {failure.message}."
        cause = (
            failure.message
            if supervision.permanent(failure)
            else f"it failed {supervision.CRASH_LOOP_FAILURES} times in a row, each "
            f"within {self.policy.thresholds.short_lived:.0f} s of starting "
            f"({failure.message})"
        )
        # A failed start writes no trace, so this one is of the last engine that served.
        trace = self.runtime.last_crash_trace
        return (
            f"Splash stopped restarting the engine: {cause}. "
            + (
                f"Crash trace: {trace}. "
                if trace
                else "Set SPLASH_CRASH_TRACE=1 to record a crash trace. "
            )
            + "Start the Splash server again after fixing the cause."
        )

    def _served_only_reruns_locked(self):
        """Whether the failed engine was running requests and all of them were re-runs."""
        serving = False
        for state in self.active.values():
            if state.terminal_enqueued:
                continue
            if not state.retried:
                return False
            serving = True
        return serving

    def follow(self, follower):
        """Tell `follower` True when the engine fails and False once a relaunched one serves, starting now.
        It is called without the lock, perhaps on the engine's reader thread, so it must not block."""
        with self.telling:
            self.follower = follower
        self._tell()

    def _tell(self):
        # Failure and relaunch tell from different threads: the last word must be the latest state.
        with self.telling:
            with self.lock:
                if self.closing or self.stop_reason is not None:
                    return
                recovering = self.restart_due is not None
            if self.follower is None or recovering == self.told_recovering:
                return
            self.told_recovering = recovering
            self.follower(recovering)

    def _stop_restarting_locked(self, message):
        """Stop relaunching for good; the caller must end the parked requests returned, without the lock."""
        self.restart_due = None
        self.stop_reason = message
        self.engine_error = message
        return self._drain_parked_locked()

    def _drain_parked_locked(self):
        parked = list(self.parked.values())
        self.parked.clear()
        for state in parked:
            self._detach_locked(state)
        return parked

    def _end_parked(self, states, error):
        """Log and end requests whose re-run never happens, without an error as cancelled. Call without the lock."""
        for state in states:
            job = state.job
            result = None
            if error is None:
                result = NativeResult(
                    "cancelled",
                    len(job.prompt_tokens),
                    0,
                    math.nan,
                    math.nan,
                    math.nan,
                    cache=job.cache,
                )
            # The id of its failed run, so that the log line ends that run and does not read as a refusal.
            self._record(
                job, result=result, error=error, request_id=job.engine_request_id
            )
            job.events.put(("error", error) if result is None else ("done", result))

    def _ensure_recovery_locked(self):
        """Start the recovery worker if work is owed and none runs; safe to call at any time."""
        if (
            self.closing
            or self.draining
            or self.stop_reason is not None
            or (self.restart_due is None and not self.refresh_due)
            or (self.recovery is not None and self.recovery.is_alive())
        ):
            return
        try:
            worker = threading.Thread(
                target=self._recover,
                name="splash-engine-recovery",
                daemon=True,
            )
            worker.start()
        except RuntimeError:
            # A later call retries. Until then nothing would relaunch the engine, so no request may wait for it.
            if self.restart_due is not None:
                self.last_abandoned_generation = self.runtime.restart_count
        else:
            self.recovery = worker

    def _recover(self):
        """Do owed relaunches first, then owed status refreshes, until nothing is owed."""
        while True:
            with self.lock:
                if self.closing or self.draining or self.stop_reason is not None:
                    self.recovery = None
                    return
                due = self.restart_due
                refresh = due is None and self.refresh_due
                if refresh:
                    self.refresh_due = False
                elif due is None:
                    self.recovery = None
                    return
            if due is not None:
                # The failing thread tells the follower too, but maybe only after this relaunch has begun.
                self._tell()
                self._relaunch(due)
                continue
            try:
                restarts = self.runtime.restart_count
                event = self.runtime.status(
                    timeout=self.policy.thresholds.status_answer,
                    fail_unanswered=True,
                )
                self._cache_status(self._decode_status_event(event), restarts)
            except Exception as error:
                # Only a timeout leaves a status request unanswered; the engine has then been failed.
                if not isinstance(error, TimeoutError):
                    with self.lock:
                        self.status_unanswered_since = None

    def _count_failure(self):
        """Count the last failure toward the quarantine, by its exit status and before requests are admitted."""
        with self.lock:
            failure = self.failure_to_count
            self.failure_to_count = None
        if failure is None or not supervision.request_caused(
            failure.code, failure.exit_status()
        ):
            return
        refused = self.quarantine.after(failure.started)
        if refused:
            print_status(
                f"Quarantine · {len(refused)} request"
                f"{'' if len(refused) == 1 else 's'} in flight at two engine "
                "failures in a row refused for an hour",
                error=True,
            )

    def _relaunch(self, due):
        self._count_failure()
        try:
            # Waiting for the old engine is not a failed start: it must not use up restart attempts.
            while not self.runtime.wait_for_failed_exit():
                with self.lock:
                    self.last_abandoned_generation = self.runtime.restart_count
                    stranded = self._drain_parked_locked()
                    error = self._recovery_error_locked(admitted=True)
                print_status(
                    "Engine recovery blocked · previous engine has not exited; "
                    "waiting before launching its replacement. If it stays, only a "
                    "restart of the Mac frees it",
                    error=True,
                )
                self._end_parked(stranded, error)
                while self.runtime.exit_overdue:
                    if self.wakeup.wait(1.0):
                        return
            # Backoff delays the next start, never the previous stop.
            if self.wakeup.wait(max(0.0, due - time.monotonic())):
                return
            # A failure after this point, or even before it returns, is reported by the runtime's listener.
            self.runtime.wait_ready()
        except Exception as error:
            self._failed(
                "Engine restart failed",
                supervision.EngineFailure(
                    _failure_code(error),
                    str(error),
                    0.0,
                    start=error.event
                    if isinstance(error, engine_runtime.EngineStartFailed)
                    else None,
                    launch=isinstance(error, engine_runtime.EngineLaunchFailed),
                ),
            )
            return
        with self.lock, self.runtime.serving_held() as serving:
            # If the engine failed already, they stay parked for the next relaunch.
            claim = self.restart_due == due and serving
            if self.restart_due == due:
                self.restart_due = None
            reruns, unfit = self._claim_parked_locked() if claim else ([], [])
            self.refresh_due = True
        # Before the re-runs are written, as a write may wait on the engine.
        self._tell()
        self._rerun(reruns, unfit)

    def _claim_parked_locked(self):
        """Take the parked requests: those to re-run, and those too long for the new engine's context, with errors."""
        context = self.runtime.capabilities.max_context_tokens
        reruns = []
        unfit = []
        for state in self.parked.values():
            state.retried = True
            error = _fit_to_context(state.job, context)
            if error is None:
                reruns.append(state)
            else:
                self._detach_locked(state)
                unfit.append((state, error))
        self.parked.clear()
        return reruns, unfit

    def _rerun(self, reruns, unfit):
        """Call without the lock: a write may wait on the engine."""
        for state, error in unfit:
            self._end_parked([state], error)
        for state in reruns:
            self._admit(state, self._generation_request(state.job))

    def _recovery_retry_after_locked(self):
        """In seconds, until the next expected or allowed point of the engine's start that is still ahead."""
        # Compute with differences only: now + x - now can round up past x, and the ceiling would add a second.
        now = time.monotonic()
        start = self.runtime.last_start_seconds
        spawned = self.runtime.spawned_at
        if spawned is None:
            late = 0.0 if self.restart_due is None else self.restart_due - now
            wait = max(late, 0.0) + start
        else:
            since = now - spawned
            waits = (
                start - since,
                start + self.policy.thresholds.start_retry_window - since,
                supervision.START_TIMEOUT_SECONDS - since,
            )
            wait = next((each for each in waits if each > 0), 0.0)
        return min(max(math.ceil(wait), 1), supervision.RETRY_AFTER_LIMIT_SECONDS)

    def refusal(self):
        """The error a new request gets now; None while the engine serves."""
        with self.lock:
            if self.closing or self.draining or self.stop_reason is not None:
                return self._closed_error_locked()
            self._ensure_recovery_locked()
            if self.runtime.ready:
                return None
            return self._recovery_error_locked(admitted=False)

    def _recovery_error_locked(self, *, admitted):
        code = "runtime_unavailable" if admitted else "engine_recovering"
        if self.runtime.exit_overdue:
            message = (
                "engine recovery is blocked because the previous engine has not "
                "exited. Check /health and retry when /ready returns 200"
            )
        elif admitted:
            message = "the inference engine stopped unexpectedly. Retry the request"
        else:
            message = "engine is recovering; retry shortly"
            if self.engine_error:
                message += f" (last failure: {self.engine_error})"
        return APIError(503, message, code, self._recovery_retry_after_locked())

    def is_ready(self):
        # The engine's own ready covers memory pressure and Metal health.
        with self.lock:
            if self.draining or self.closing:
                return False
        return self.status()["ready"] is True

    @staticmethod
    def _decode_status_event(event):
        snapshot = json_codec.loads(event.json)
        if (
            not isinstance(snapshot, dict)
            or snapshot.get("schema_version") != wire.STATUS_SCHEMA_VERSION
        ):
            raise ValueError("native status does not match the current schema")
        return snapshot

    def _cache_status(self, snapshot, restarts):
        """Cache `snapshot` unless the engine that answered has failed or been replaced since `restarts` was read."""
        with self.lock:
            # Check ready first: only then does an unchanged count mean that the same engine answered.
            if (
                self.closing
                or not self.runtime.ready
                or self.runtime.restart_count != restarts
            ):
                return False
            self.status_snapshot = copy.deepcopy(snapshot)
            self.status_snapshot_at = time.monotonic()
            self.status_unanswered_since = None
            restarted = self.engine_error is not None
            self.engine_error = None
        if restarted:
            print_status("Engine restarted")
        return True

    def status(self, timeout=supervision.STATUS_PROBE_SECONDS):
        stale_error = None
        stale_age_ms = None
        with self.lock:
            # The recovery worker is refreshing the status; another probe would only queue behind it.
            refresh_pending = (
                self.recovery is not None
                and self.restart_due is None
                and self.status_snapshot is not None
            )
        try:
            if refresh_pending:
                raise TimeoutError("native status refresh is pending")
            restarts = self.runtime.restart_count
            event = self.runtime.status(timeout=timeout)
            snapshot = self._decode_status_event(event)
        except Exception as error:
            stale_error = error
            busy = isinstance(error, TimeoutError)
            now = time.monotonic()
            with self.lock:
                snapshot = copy.deepcopy(self.status_snapshot)
                captured_at = self.status_snapshot_at
                transport_ready = not self.closing and self.runtime.ready
                # A probe skipped for the pending refresh asked nothing.
                if busy and not refresh_pending:
                    if self.status_unanswered_since is None:
                        self.status_unanswered_since = now
                    # The refresh waits longer, and fails an engine that never answers.
                    if transport_ready:
                        self.refresh_due = True
                unanswered = self.status_unanswered_since
                self._ensure_recovery_locked()
            if snapshot is None or captured_at is None:
                snapshot = {
                    "schema_version": wire.STATUS_SCHEMA_VERSION,
                    "ready": False,
                }
            else:
                stale_age_ms = max(0.0, (now - captured_at) * 1000.0)
                # A busy engine counts as ready until it leaves a probe unanswered for as long as a refresh waits.
                snapshot["ready"] = (
                    busy
                    and snapshot.get("ready") is True
                    and (
                        unanswered is None
                        or now - unanswered < self.policy.thresholds.status_answer
                    )
                )
        else:
            if not self._cache_status(snapshot, restarts):
                snapshot["ready"] = False
        with self.lock:
            transport_ready = not self.closing and self.runtime.ready
            engine_error = self.engine_error
            stopped = self.stop_reason is not None
        snapshot["transport"] = {
            "ready": transport_ready,
            "recovering": not self.closing and not stopped and not transport_ready,
            "stopped": stopped,
            "pending": self.runtime.pending_count,
            "pending_limit": self.runtime.pending_limit,
            "restarts": self.runtime.restart_count,
            "last_crash_trace": self.runtime.last_crash_trace,
            "status_stale": stale_error is not None,
            "status_age_ms": (
                0.0 if stale_error is None or stale_age_ms is None else stale_age_ms
            ),
        }
        if stale_error is not None:
            snapshot["transport"]["error"] = engine_error or str(stale_error)
        if not transport_ready:
            snapshot["ready"] = False
        return snapshot

    @staticmethod
    def _mask_provider(job):
        if job.constraint is None:
            return None

        def provide(event):
            # event holds the tokens to simulate, as a tree by parent index; none for the first mask.
            return job.constraint.masks(event.simulation_tokens, event.parents)

        return provide

    def _generation_request(self, job):
        constraint = (
            wire.ConstraintMode.TOKEN_MASK
            if job.constraint is not None
            else wire.ConstraintMode.NONE
        )
        budget = self._thinking_budget(job)
        flags = job.flags
        if budget is not None and job.chat_format.reasoning_returns:
            flags |= wire.RequestFlag.THINKING_RETURNS
        if budget is not None and job.chat_format.think_header_ids:
            flags |= wire.RequestFlag.THINKING_HEADER
        frame = wire.RequestFrame(
            request_id=0,
            priority=job.priority,
            absolute_deadline_unix_micros=0,
            remaining_deadline_micros=0,
            logical_max_output_tokens=job.max_new_tokens,
            prompt_tokens=job.prompt_tokens,
            sampling=job.sampling,
            seed=job.seed,
            constraint=constraint,
            image_spans=job.image_spans,
            score_tokens=job.score_tokens,
            generation_prompt_tokens=job.generation_prompt_tokens,
            flags=flags,
            cache_salt=job.cache_salt,
            adapter=job.adapter,
            adapter_lease=job.adapter_lease,
            thinking_budget=budget,
            head_tokens=job.head_tokens,
            call_opening=job.call_opening,
        )
        return engine_runtime.GenerationRequest(
            frame,
            job.deadline,
            self._mask_provider(job),
            wire.request_fingerprint(frame, adapter_version=job.adapter_version),
            job.pixel_provider,
        )

    def _thinking_budget(self, job):
        """The engine's limit on the job's thinking, read as the frame is written: a relaunch may lower the output's."""
        budget, max_new = job.thinking_token_budget, job.max_new_tokens
        requested = job.requested_max_new_tokens
        if budget is not None and requested is not None:
            # Scale the budget to the output the context leaves, so that the answer keeps its share.
            budget = budget * max_new // min(requested, budget + max_new)
        # A model that opens its reasoning itself spends the opening's tokens first, less those the prompt wrote.
        # A budget past the output limit closes nothing, but strict thinking still needs one.
        chat_format = job.chat_format
        opening = 0
        if budget is not None and not job.thinking:
            opening = len(chat_format.budget_start_ids)
            if chat_format.prompt_opens:
                opening -= _begun(job.prompt_tokens, chat_format.budget_start_ids)
        if budget is None or budget + opening >= max_new:
            if not job.flags & wire.RequestFlag.STRICT_THINKING:
                return None
            budget = max_new
        return wire.ThinkingBudget(
            budget,
            self.thinking_end or (chat_format.think_end_id,),
            chat_format.call_open_id
            if job.may_call_tools and chat_format.calls_in_reasoning
            else chat_format.think_end_id,
            chat_format.budget_start_ids,
        )

    def release_weights(self, timeout=5.0):
        """Ask the engine for its weights, which it gives only when idle; the status's `weights` says whether it did."""
        return self._ask_engine(self.runtime.release_weights, timeout)

    def set_gpu_share(self, percent, timeout=5.0):
        """Set the GPU share in percent, also for later engines. None if unanswered: it holds once the command ends."""
        return self._ask_engine(
            lambda timeout: self.runtime.set_gpu_share(percent, timeout=timeout),
            timeout,
        )

    def adapter_command(
        self,
        operation,
        name="",
        path="",
        timeout=5.0,
        *,
        lease=0,
        expiry_unix_micros=0,
        request_deadline=None,
        generation=None,
    ):
        if operation == wire.AdapterCommandKind.RELEASE:
            try:
                self.runtime.release_adapter(lease, generation, timeout)
            except (
                engine_runtime.EngineUnhealthy,
                engine_runtime.ProtocolFatal,
                engine_runtime.RuntimeClosed,
            ):
                pass
            return {}

        def ask(timeout):
            try:
                return self.runtime.adapter_command(
                    operation,
                    name,
                    path,
                    timeout=timeout,
                    lease=lease,
                    expiry_unix_micros=expiry_unix_micros,
                    generation=generation,
                )
            except TimeoutError:
                if (
                    operation == wire.AdapterCommandKind.PIN
                    and request_deadline is not None
                    and time.monotonic() >= request_deadline
                ):
                    raise APIError(
                        504, "request timed out", "request_timeout"
                    ) from None
                if operation in (
                    wire.AdapterCommandKind.REGISTER,
                    wire.AdapterCommandKind.UNLOAD,
                    wire.AdapterCommandKind.COMMIT,
                    wire.AdapterCommandKind.ABORT,
                ):
                    # A management mutation can commit before its reply is lost.
                    raise APIError(
                        503,
                        "adapter command outcome is unknown; inspect the adapter list before retrying",
                        "adapter_outcome_unknown",
                        retry_after=None,
                    ) from None
                raise

        return self._ask_engine(ask, timeout, status=False)

    def _ask_engine(self, ask, timeout, *, status=True):
        """Asks the engine through `ask`, a runtime call that takes the
        timeout, and returns the status it answers with (None where `ask`
        returns None); a 503 where it does not answer in time."""
        if refusal := self.refusal():
            raise refusal
        restarts = self.runtime.restart_count
        try:
            event = ask(timeout=timeout)
        except TimeoutError:
            # The engine answers only between commands, and a command can be long.
            raise APIError(
                503,
                f"the engine did not answer within {timeout:g} s; retry shortly",
                "engine_busy",
            ) from None
        except (
            engine_runtime.EngineUnhealthy,
            engine_runtime.ProtocolFatal,
            engine_runtime.RuntimeClosed,
        ) as error:
            raise self.refusal() or self._api_error(error) from None
        if event is None:
            return None
        if not status:
            result = json_codec.loads(event.json)
            if not isinstance(result, dict):
                raise ValueError("native adapter response must be an object")
            return result
        snapshot = self._decode_status_event(event)
        self._cache_status(snapshot, restarts)
        return snapshot

    def submit(self, job):
        state = None

        def stop_matched():
            call = None
            with self.lock:
                call = state.call
            if call is not None:
                call.stop()

        def emit(text):
            job.events.put(("text", text))

        chat_format = job.chat_format
        streamer = CallbackStreamer(
            job.tokenizer if job.tokenizer is not None else self.tokenizer,
            emit,
            job.stop_sequences,
            stop_matched,
            () if chat_format is None else chat_format.tags,
            None if chat_format is None else chat_format.header_tag,
            job.begun_header,
            chat_format.reasoning_header if job.reasoning_withheld else None,
        )
        state = _JobState(job, streamer)
        request = self._generation_request(job)
        self._admit(state, request)

    def _admit(self, state, request):
        """Write `request` to the engine, for a new request or a re-run; a refusal ends the request."""
        job = state.job
        with self.lock:
            if self.closing or self.draining:
                # A re-run is still in `active`.
                self._detach_locked(state)
                refusal = self._closed_error_locked()
            elif self.quarantine.refuses(request.fingerprint):
                self._detach_locked(state)
                trace = self.runtime.last_crash_trace
                refusal = APIError(
                    400,
                    "this request was in flight at two engine failures in a "
                    "row; Splash refuses it for an hour after the second failure"
                    + (f" (crash trace: {trace})" if trace else ""),
                    "request_quarantined",
                )
            else:
                refusal = None
                state.terminal_enqueued = False
                state.started = False
                state.call = None
                self.active[job.request_id] = state
        if refusal is not None:
            self._refuse(state, refusal)
            return
        rerun = state.retried
        try:
            call = self.runtime.submit(
                request,
                # Bound to this run, so that late events of a failed run can be told from its re-run's.
                on_event=functools.partial(self._call_event, state, rerun),
                on_complete=functools.partial(self._call_completed, state),
            )
            with self.lock:
                # Leave a re-run admitted before submit() returned its own call and id.
                current = rerun == state.retried
                if current or job.engine_request_id is None:
                    job.engine_request_id = call.request_id
                if current and not state.detached:
                    state.call = call
                cancel = state.detached or self.closing or job.cancelled.is_set()
            if cancel:
                call.cancel()
        except Exception as error:
            with self.lock:
                # A failed run's submit must not end its re-run.
                deliver = (
                    rerun == state.retried
                    and not state.detached
                    and not state.terminal_enqueued
                )
                if deliver:
                    self._detach_locked(state)
            if deliver:
                refusal = None
                if isinstance(
                    error,
                    (
                        engine_runtime.EngineUnhealthy,
                        engine_runtime.ProtocolFatal,
                        engine_runtime.RuntimeClosed,
                    ),
                ):
                    refusal = self.refusal()
                self._refuse(state, refusal or self._api_error(error))

    def _refuse(self, state, error):
        """End a request that was not admitted; a re-run was admitted once, so its end is logged too."""
        if state.retried:
            self._end_parked([state], error)
            return
        state.job.events.put(("error", error))

    def _call_event(self, state, rerun, call, event):
        """Handles an event on the reader thread; `rerun` says whether the call is the request's re-run. Events of a
        failed run are dropped once the request is parked: the lock orders its first tokens against parking."""
        try:
            with self.lock:
                if (
                    state.detached
                    or rerun != state.retried
                    or state.job.request_id in self.parked
                ):
                    return
                if isinstance(event, wire.TokensEvent):
                    state.output_began = True
                if state.call is None:
                    state.call = call
                cancel = state.job.cancelled.is_set() or self.closing
                # Published under the lock, so that a failed run's start cannot reach the client after its re-run's.
                published = isinstance(
                    event, (wire.StartEvent, wire.PromptProgressEvent)
                )
                if published:
                    self._on_event(state, event)
            if not published:
                self._on_event(state, event)
        except BaseException as error:
            # The runtime cancels the call and drops the traceback, by which the console names the place.
            raise self._api_error(error) from None
        if cancel:
            call.cancel()

    def _call_completed(self, state, call):
        with self.lock:
            if state.detached or state.terminal_enqueued:
                return
            if state.call is None:
                state.call = call
            state.terminal_enqueued = True
            self.terminals.put((state, call))

    def _detach_locked(self, state):
        state.detach()
        if self.active.get(state.job.request_id) is state:
            del self.active[state.job.request_id]
            if not self.active:
                self.drained.notify_all()

    def _on_event(self, state, event):
        job = state.job
        if isinstance(event, wire.StartEvent):
            state.started = True
            cache = CacheInfo(
                "hit" if event.matched_prompt_tokens else "miss",
                event.matched_prompt_tokens,
                event.lane,
                prefix_tokens=event.prefix_tokens,
                state_source=_STATE_SOURCES[event.state_source],
                lost_state=event.lost_state,
                reuse_end=REUSE_ENDS[event.reuse_end],
                reuse_end_tokens=event.reuse_end_tokens,
            )
            with self.lock:
                job.cache = cache
            record = {
                "outcome": "started",
                "request_id": event.request_id,
                "prompt_tokens": len(job.prompt_tokens),
                "cached_tokens": cache.matched_tokens,
                "reuse_end": cache.reuse_end,
                "reuse_end_tokens": cache.reuse_end_tokens,
            }
            if job.reasoning is not None:
                record["reasoning"] = {
                    "sent_effort": job.reasoning.sent,
                    "effort": job.reasoning.effort,
                    "enable_thinking": job.reasoning.enable_thinking,
                    "template_effort": job.reasoning.template,
                    # None where the model opens its reasoning itself.
                    "thinking": (
                        job.thinking
                        if job.chat_format.prompt_switches_reasoning
                        else None
                    ),
                }
            self._log(record)
            if not state.start_sent:
                state.start_sent = True
                job.events.put(("start", None))
        elif isinstance(event, wire.PromptProgressEvent):
            # A re-run's prefill starts over, but its client's progress must not go back.
            if state.retried and event.processed_tokens <= state.progress_forwarded:
                return
            state.progress_forwarded = event.processed_tokens
            job.events.put(
                (
                    "progress",
                    {
                        "total": len(job.prompt_tokens),
                        "cache": job.cache.matched_tokens,
                        "processed": event.processed_tokens,
                        "time_ms": event.elapsed_micros / 1000.0,
                    },
                )
            )
        elif isinstance(event, wire.TokensEvent):
            if job.latency is not None and event.tokens:
                job.latency.tokens()
            if event.sequence_offset == 0:
                state.first_token_batch_tokens = len(event.tokens)
            if job.constraint is not None:
                job.constraint.commit(event.tokens)
            state.streamer.put_tokens(event.tokens)

    def cancel(self, job, error=None):
        """Cancel job; with `error`, it ends with that failure instead of as cancelled."""
        call = None
        with self.lock:
            if error is not None and not job.cancelled.is_set():
                job.ended_by = error
            job.cancelled.set()
            # A parked request has no call to cancel.
            parked = self.parked.pop(job.request_id, None)
            if parked is not None:
                self._detach_locked(parked)
            elif (state := self.active.get(job.request_id)) is not None:
                call = state.call
        if parked is not None:
            self._end_parked([parked], error)
        if call is not None:
            call.cancel()

    def _finalize_loop(self):
        while True:
            item = self.terminals.get()
            if item is None:
                return
            state, call = item
            self._finalize(state, call)
            # Do not keep the finished request alive while waiting for the next one.
            del item, state, call

    def _finalize(self, state, call):
        job = state.job
        error = None
        result = None
        parked = False
        reruns, unfit = [], []
        try:
            done = call.result(0)
            if call.callback_error is not None:
                raise self._api_error(call.callback_error)
            if (
                job.constraint is not None
                and done.reason != wire.FinishReason.CANCELLED
                and state.streamer.stop_sequence is None
            ):
                # A request that was cancelled or stopped needs no check, and its last mask may still be computing.
                job.constraint.finish()
            state.streamer.end()
            stop_sequence = state.streamer.stop_sequence
            result = NativeResult(
                reason=(
                    "stop"
                    if stop_sequence is not None
                    else self._FINISH_NAMES[done.reason]
                ),
                prompt_tokens=done.prompt_tokens,
                completion_tokens=(
                    len(state.streamer.token_ids)
                    if stop_sequence is not None
                    else done.completion_tokens
                ),
                option_logits=done.option_logits,
                start_to_first_token_ms=done.prefill_micros / 1000.0,
                first_token_to_done_ms=done.decode_micros / 1000.0,
                request_wall_ms=done.wall_micros / 1000.0,
                prefill_tokens=max(0, done.prompt_tokens - job.cache.matched_tokens),
                cache=replace(job.cache, deduplicated_tokens=done.deduplicated_tokens),
                stop_sequence=stop_sequence,
                first_token_batch_tokens=state.first_token_batch_tokens,
                drafted_tokens=done.drafted_tokens,
                accepted_draft_tokens=done.accepted_draft_tokens,
                draft_cycles=done.draft_cycles,
                bounded=done.bounded,
                text_starts=state.streamer.text_starts,
            )
            if job.keep_reply is not None and stop_sequence is None:
                job.keep_reply(state.streamer.token_ids)
            if job.latency is not None:
                latency = result.metrics["request_latency"]
                queued = latency.get("queue_to_start_ms")
                if queued is not None:
                    job.latency.metrics.observe("native_queue", queued / 1000.0)
        except (engine_runtime.EngineUnhealthy, engine_runtime.ProtocolFatal):
            # The engine failed. A request without output waits for the relaunched one.
            with self.lock:
                parked = self.stop_reason is None and self._park_locked(state, call)
                if parked and job.engine_request_id is None:
                    # Its submit has not returned yet, but the log needs this run's id.
                    job.engine_request_id = call.request_id
                if parked and self.restart_due is None:
                    # The relaunch took the parked requests before this one came.
                    with self.runtime.serving_held() as serving:
                        if serving:
                            reruns, unfit = self._claim_parked_locked()
                if self.stop_reason is not None:
                    error = APIError(500, self.stop_reason, "engine_failed")
                elif not parked:
                    error = self._recovery_error_locked(admitted=True)
        except engine_runtime.RequestFailed as failure:
            # A request too large even alone is answered like a prompt over the context.
            error = (
                CapacityError(len(job.prompt_tokens), failure)
                if failure.capacity_limit
                else self._api_error(failure)
            )
        except BaseException as unexpected:
            error = self._api_error(unexpected)
        finally:
            if not parked:
                with self.lock:
                    # If the engine stopped for good, that ended the request, not the shutdown.
                    shutdown_requested = (
                        state.shutdown_requested and self.stop_reason is None
                    )
                    self._detach_locked(state)
        if parked:
            # Ends the failed run in the log; the re-run gets an id of its own.
            self._log({"outcome": "retry", "request_id": call.request_id})
            self._rerun(reruns, unfit)
            return
        if result is not None and result.reason == "cancelled" and job.ended_by:
            result, error = None, job.ended_by
        if shutdown_requested:
            # close() claimed the request, so it always ends this way, however the native cancellation races with it.
            result = None
            error = APIError(503, "server is shutting down", "server_shutdown")
        self._record(job, result=result, error=error, request_id=call.request_id)
        job.events.put(("error", error) if error else ("done", result))

    def _park_locked(self, state, call):
        """Park `state` for one re-run on the relaunched engine; False if it must end instead."""
        # Read from the call, as a relaunch may come while the frame is written; restart_count starts at 0.
        generation = call.generation - 1
        if (
            self.closing
            or self.draining
            or (self.restart_due is None and self.runtime.restart_count == generation)
            or generation <= self.last_abandoned_generation
            or state.retried
            or state.output_began
            or state.job.cancelled.is_set()
        ):
            return False
        self.parked[state.job.request_id] = state
        return True

    @staticmethod
    def _api_error(error):
        if isinstance(error, APIError):
            return APIError(error.status, error.message, error.code)
        if isinstance(error, ConstraintError):
            return APIError(400, str(error), "constraint_error")
        if isinstance(error, engine_runtime.RequestFailed):
            code = error.code.decode("ascii", "replace")
            message = error.message_bytes.decode("utf-8", "replace")
            # Worded like a timeout the server detects itself.
            if code == "deadline_exceeded":
                return APIError(504, "request timed out", "request_timeout")
            request_codes = {
                "invalid_constraint",
                "invalid_count",
                "invalid_deadline",
                "invalid_enum_value",
                "invalid_request",
                "invalid_sampling",
                "limit_exceeded",
            }
            status = 503 if error.retryable else 400 if code in request_codes else 500
            # The engine names a delay only where a retry cannot succeed at once.
            return APIError(status, message, code, error.retry_after_seconds or 1)
        if isinstance(error, engine_runtime.PixelsUnavailable):
            return NativeBackend._api_error(error.cause)
        if isinstance(error, engine_runtime.MaskComputationFailed):
            if error.retryable:
                return APIError(503, str(error), "runtime_busy")
            return APIError(400, str(error), "constraint_error")
        if isinstance(error, engine_runtime.PendingLimitExceeded):
            # Reached only in a race with the request gate, which has the same limit, so it gets the gate's answer.
            return APIError(503, "request queue is full", "frontend_overloaded")
        if isinstance(
            error,
            (
                engine_runtime.EngineUnhealthy,
                engine_runtime.ProtocolFatal,
                engine_runtime.RuntimeClosed,
            ),
        ):
            return APIError(503, str(error), "runtime_unavailable")
        if isinstance(error, TimeoutError):
            return APIError(504, "request timed out", "request_timeout")
        log_unexpected(error)
        return APIError(500, "internal server error", "internal_server_error")

    def _record(self, job, result=None, error=None, request_id=None):
        record = {
            "outcome": result.reason if result else "error",
            "prompt_tokens": len(job.prompt_tokens),
        }
        if request_id is not None:
            record["request_id"] = request_id
        if result:
            record["completion_tokens"] = result.completion_tokens
            record["metrics"] = result.metrics
        if job.tools_signature:
            record["tools"] = {
                "count": job.tools_signature[0],
                "signature": job.tools_signature[1],
            }
        if job.flags & wire.RequestFlag.STRICT_THINKING:
            record["strict_thinking"] = True
            self.thinking_counts.add(("requests",))
        if error:
            record["error_code"] = error.code
            if isinstance(error, CapacityError):
                record["error_code"] = error.engine_code
                record["engine_reason"] = error.engine_reason
                record["remedy"] = error.remedy
            elif error.code in _ENGINE_RESOURCE_CODES:
                record["engine_reason"] = error.message
            error.logged = True
        self._log(record)

    def _log(self, record):
        try:
            self.request_logger(record)
        except Exception:
            pass

    def drain(self, seconds):
        """Admit nothing more, end the requests not started and wait up to `seconds`; returns how many still run."""
        error = APIError(503, "server is shutting down", "server_shutdown")
        deadline = time.monotonic() + seconds
        with self.lock:
            if self.closing or self.stop_reason is not None:
                return len(self.active)
            self.draining = True
            self.wakeup.set()
            # No engine will run a parked request again.
            waiting = [
                state
                for state in self.active.values()
                if not state.started or state.job.request_id in self.parked
            ]
        for state in waiting:
            self.cancel(state.job, error)
        with self.lock:
            while self.active and (remaining := deadline - time.monotonic()) > 0:
                self.drained.wait(remaining)
            return len(self.active)

    def close(self):
        with self.lock:
            if self.closing:
                return
            self.closing = True
            for state in self.active.values():
                state.shutdown_requested = True
            # Their failed calls are complete, so the pass over stranded requests below skips them.
            parked = self._drain_parked_locked()
            parked_error = self._closed_error_locked()
        self._end_parked(parked, parked_error)
        # Wait for a call to the follower to end; none follows it.
        with self.telling:
            pass
        self.wakeup.set()
        try:
            # Do not cancel each call first: a cancel can wait for a frame that is being written.
            self.runtime.close()
        finally:
            with self.lock:
                recovery = self.recovery
            if recovery is not None and recovery is not threading.current_thread():
                recovery.join(timeout=1.0)
            with self.lock:
                stranded = []
                for state in list(self.active.values()):
                    if state.terminal_enqueued:
                        continue
                    self._detach_locked(state)
                    stranded.append((state, self._closed_error_locked()))
            for state, error in stranded:
                # The failed run's id for a re-run that was not admitted yet.
                self._record(
                    state.job,
                    error=error,
                    request_id=(
                        state.call.request_id
                        if state.call
                        else state.job.engine_request_id
                    ),
                )
                state.job.events.put(("error", error))
            self.terminals.put(None)
            self.finalizer.join()
