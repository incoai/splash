"""The serving benchmark's clients: what they send, what they record.

Eight scenarios drive a running server over HTTP, stdlib only, so that they
measure every tree the same way (1.5.0, main and the candidate serve the same
OpenAI API but different /status documents):

- churn: three workers, each sending a long-output request whose prompt grows
  every round and every fourth round resending its previous conversation, the
  first requests in a fixed arrival order (churn_ord.py of the 1.6.0 work,
  whose request bodies these are byte for byte). /status every 2 s.
- ttft: N conversations cache an ~8K-token prefix one at a time, then send it
  with distinct ~300-token suffixes at the same instant, ROUNDS times
  (ttft.py, whose prompts these are). /status every 0.5 s.
- serve1: one request at a time, cold prompts of about 300, 2K and 14K tokens:
  time to first token and decode milliseconds per token.
- warm: a cached long prefix per depth, then short suffixes after it: the
  server's prompt time of each (the prefill-splits measurement's protocol).
  serve1 and warm record the /status each request waited idle for, and the
  one after the last.
- agent: N conversations, each a coding agent's tool loop that only grows:
  every turn all of them send, at the same instant, their conversation so
  far with the model's own last reply (its reasoning and its tool call, as
  an OpenAI client sends them back) and the tool's result after it.
- edit: N chats built turn by turn, one request at a time, then branched
  from the middle: an earlier turn regenerated, the same turn edited, the
  edited branch followed, and the original conversation taken up again.
  agent and edit measure what the SSD cache writes for the prefixes requests
  reuse: the /status at each turn's send is their sample, each turn reports
  its counters' changes, and the summary the bytes written a turn and per
  1,000 prompt tokens by cause, the prefix reuse rate and the time to first
  token of each kind of turn.
- drift: one chat of hundreds of turns, each restoring the cached state the
  turn before saved and saving the next, its greedy replies compared at
  intervals with those of a fresh prefill of the same history: whether
  rounding cached states turn after turn builds up. /status as agent's.
- load: N clients of mixed traffic for a fixed time, their first requests
  spread over a ramp and each next one after a random wait: agent sessions
  that grow turn by turn toward long histories (agent's), short chats and
  long cold prompts, or in its decode mix long replies after a prefix the
  cache holds, a few requests given up mid-stream. Each request records its
  queueing, its first token and every output chunk's arrival; the summary
  gives time to first token, time per output token, decode gaps and
  inter-token latency at p50, p95 and p99, output tokens a second, errors
  and refusals by kind, memory, lanes, spill and cache over the run, and how
  the server came back to idle.
  /status every 5 s.

Every request timestamps the chunks of its stream, a churn request's record
those that carry content and a load request's those that carry output of any
kind, reasoning and tool calls too, so a request's gaps, the waits between
its token events (token_events), are measured by the client whatever the
tree reports.
"""

from __future__ import annotations

import bisect
import collections
import hashlib
import http.client
import itertools
import json
import math
import os
import random
import statistics
import sys
import threading
import time

API_KEY = "splash-local"
HEADERS = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
# Gaps of at least this long are listed one by one in a request's record.
LONG_GAP_SECONDS = 1.0
# A record's chunks closer than this are one token event's (token_events):
# the server sends each token of an event as its own chunk, back to back, and
# a lane's next event comes a decode command later, the shortest measured
# being 17.3 ms. Half of that is the split farthest from both.
TOKEN_EVENT_MS = 17.3 / 2
# Log2 buckets of gap milliseconds: [0, 2), [2, 4), ..., [2^20, inf).
GAP_BUCKETS = 21
# How long a request may take from its send before it is one the server did
# not answer in time: twice the longest request measured, 1068.4 s on the M5
# Pro at --max-memory 18G, so that a slow Mac is not mistaken for a hang.
DEADLINE_FACTOR = 2
REQUEST_SECONDS = DEADLINE_FACTOR * 1068.4


class RequestFailed(RuntimeError):
    """A request the server answered with an error, or without a token,
    that ends a scenario: the server's own failure (G8)."""


class Deadline(TimeoutError):
    """A request the server did not end within its time, though it kept the
    stream alive (server.py writes a keepalive every 2 s while a request
    runs, so no socket timeout fires): the server's own failure."""


class Unanswered(Exception):
    """A churn request the client got no whole answer to, recorded as such
    (run_churn): it stops its worker, as the server no longer answers it."""


class ClientError(RuntimeError):
    """A client's own failure, not the server's, such as an exception in
    recording a request the server answered: the run measured nothing."""


def dig(document, path: str):
    """The value at a dotted path of nested dicts, or None."""
    for key in path.split("."):
        document = document.get(key) if isinstance(document, dict) else None
    return document


def token_count(value) -> int | None:
    """Keep missing or malformed usage distinct from a known zero."""
    return value if type(value) is int and value >= 0 else None


def get_json(
    port: int,
    path: str,
    timeout: float = 60,
    method: str = "GET",
    body: str | None = None,
):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        connection.request(method, path, body=body, headers=HEADERS)
        response = connection.getresponse()
        answer = response.read()
    finally:
        connection.close()
    if response.status != 200:
        raise RuntimeError(f"{method} {path}: {response.status} {answer[:200]!r}")
    return json.loads(answer)


def served_model(port: int) -> str:
    return get_json(port, "/v1/models")["data"][0]["id"]


def error_code(text: str):
    """The `error.code` of an error response's JSON body, or None."""
    try:
        return dig(json.loads(text), "error.code")
    except ValueError:
        return None


def nearest_rank(point: float, count: int) -> int:
    """The rank, from 1, of the `point` percentile of `count` values by
    nearest rank: the first at or below which `point` % of them lie."""
    return max(1, math.ceil(point * count / 100))


def percentile(ordered: list[float], point: float) -> float:
    """The `point` percentile of the sorted values by nearest rank."""
    return ordered[nearest_rank(point, len(ordered)) - 1]


def gap_summary(chunks: list[float], run_start: float) -> dict:
    """A request's gaps from the clock times of its content chunks: count,
    max, p99, log2 histogram in milliseconds and every gap of at least
    LONG_GAP_SECONDS as [seconds into the run at its end, length]."""
    gaps = [later - earlier for earlier, later in zip(chunks, chunks[1:])]
    histogram = [0] * GAP_BUCKETS
    for gap in gaps:
        milliseconds = gap * 1000
        bucket = 0 if milliseconds < 2 else int(math.log2(milliseconds))
        histogram[min(bucket, GAP_BUCKETS - 1)] += 1
    ordered = sorted(gaps)
    return {
        "n": len(gaps),
        "max_s": round(ordered[-1], 3) if gaps else 0,
        "p99_s": round(percentile(ordered, 99), 3) if gaps else 0,
        "hist_ms_log2": histogram,
        "long": [
            [round(end - run_start, 2), round(end - start, 3)]
            for start, end in zip(chunks, chunks[1:])
            if end - start >= LONG_GAP_SECONDS
        ],
    }


class Stream:
    """One streamed chat completion: its HTTP status, content chunk times
    (appended to `chunks` as they arrive), the times of every chunk that
    carried output of any kind (`arrivals`, likewise; the first is when the
    reply `began`), text, reasoning and tool calls, usage and the server's
    own metrics, and why the server failed it: the body of an HTTP error, or
    the error event of a stream it had begun, which keeps status 200 (the
    server sends it, then [DONE], when the request fails after its first
    event), with its error code, and the seconds an HTTP error's Retry-After
    asks the client to wait. With a barrier the request is sent once every
    sender has connected, and its clock starts after the connection; without
    one, before it. A request still streaming `timeout` seconds after its
    send raises Deadline; the socket's own timeout, as long, ends one the
    server went silent on. A stream that ends before its `data: [DONE]`
    without an error event raises ConnectionError, as http.client does for a
    connection the server closed before its response. With `cut`, the client
    closes the connection once that many chunks carried output, at the
    stream's first line for 0, as a client that gives up does, and the
    stream is `cut`."""

    def __init__(
        self,
        port: int,
        body: str,
        timeout: float = REQUEST_SECONDS,
        barrier=None,
        chunks=None,
        arrivals=None,
        cut: int | None = None,
    ):
        self.chunks: list[float] = [] if chunks is None else chunks
        self.arrivals: list[float] = [] if arrivals is None else arrivals
        self.text: list[str] = []
        self.reasoning: list[str] = []
        self.calls: list[dict] = []
        self.usage: dict = {}
        self.metrics: dict = {}
        self.error_body = ""
        self.error_code = None
        self.retry_after = 0.0
        self.cut = False
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        try:
            if barrier is None:
                self.sent = time.time()
                connection.connect()
            else:
                connection.connect()
                barrier.wait()
                self.sent = time.time()
            connection.request("POST", "/v1/chat/completions", body, HEADERS)
            response = connection.getresponse()
            self.status = response.status
            if response.status != 200:
                text = response.read().decode(errors="replace")
                self.error_body, self.error_code = text[:200], error_code(text)
                self.retry_after = float(response.getheader("Retry-After") or 0)
                return
            finished = False
            for line in response:
                if time.time() - self.sent > timeout:
                    raise Deadline(
                        f"a request still streaming {timeout:g} s after its send"
                    )
                if cut is not None and len(self.arrivals) >= cut:
                    self.cut = True
                    response.close()
                    return
                finished = finished or line.startswith(b"data: [DONE]")
                if not line.startswith(b"data: {"):
                    continue
                event = json.loads(line[6:])
                if "error" in event:
                    self.error_body = json.dumps(event["error"])[:200]
                    self.error_code = event["error"].get("code")
                self.usage = event.get("usage") or self.usage
                self.metrics = event.get("metrics") or self.metrics
                for choice in event.get("choices", []):
                    delta = choice.get("delta") or {}
                    piece, thought = (
                        delta.get("content"),
                        delta.get("reasoning_content"),
                    )
                    calls = delta.get("tool_calls") or []
                    # One reading of the clock per delta, so that a reply
                    # whose first delta is content began when that chunk came.
                    now = time.time()
                    if piece or thought or calls:
                        self.arrivals.append(now)
                    if piece:
                        self.chunks.append(now)
                        self.text.append(piece)
                    if thought:
                        self.reasoning.append(thought)
                    for call in calls:
                        self.call_delta(call)
            if not finished and not self.error_body:
                raise ConnectionError("the stream ended before its data: [DONE]")
        finally:
            connection.close()
            self.ended = time.time()

    def call_delta(self, delta: dict) -> None:
        """Adds a tool call's delta to its call: the first names it, the
        later ones carry its arguments' JSON text piece by piece."""
        while len(self.calls) <= delta.get("index", 0):
            self.calls.append(
                {"type": "function", "function": {"name": "", "arguments": ""}}
            )
        call, function = self.calls[delta.get("index", 0)], delta.get("function") or {}
        if delta.get("id"):
            call["id"] = delta["id"]
        call["function"]["name"] += function.get("name") or ""
        call["function"]["arguments"] += function.get("arguments") or ""

    @property
    def ok(self) -> bool:
        """Whether the server served the request: status 200 and no error."""
        return self.status == 200 and not self.error_body

    @property
    def first(self) -> float | None:
        return self.chunks[0] if self.chunks else None

    @property
    def began(self) -> float | None:
        return self.arrivals[0] if self.arrivals else None

    def message(self) -> dict:
        """The reply as an OpenAI client sends it back in the conversation:
        its content, its reasoning, and its tool calls with their arguments
        as the JSON text the server streamed."""
        message = {"role": "assistant", "content": "".join(self.text)}
        if self.reasoning:
            message["reasoning_content"] = "".join(self.reasoning)
        if self.calls:
            message["tool_calls"] = self.calls
        return message


class Recorder:
    """A run's events (LABEL.events.jsonl) and /status samples
    (LABEL.status.jsonl), each line stamped with seconds since the run began."""

    def __init__(self, directory: str, label: str, status_name: str = "status"):
        self.start = time.time()
        self.lock = threading.Lock()
        self.events = open(os.path.join(directory, f"{label}.events.jsonl"), "w")
        self.status = open(os.path.join(directory, f"{label}.{status_name}.jsonl"), "w")

    def seconds(self, at: float | None = None) -> float:
        return round((time.time() if at is None else at) - self.start, 2)

    def emit(self, kind: str, **fields) -> dict:
        """Records an event and returns it as recorded, with when (`t`)."""
        with self.lock:
            record = {"t": self.seconds(), "kind": kind, **fields}
            self.events.write(json.dumps(record) + "\n")
            self.events.flush()
        return record

    def sample(self, status: dict, **fields) -> None:
        with self.lock:
            self.status.write(
                json.dumps({"t": self.seconds(), **fields, "status": status}) + "\n"
            )
            self.status.flush()

    def close(self) -> None:
        self.events.close()
        self.status.close()


def poll_status(
    port: int, recorder: Recorder, until, period: float, observe=None
) -> None:
    """Records /status every `period` seconds until until() is true; with
    `observe`, also hands it each sample."""
    while not until():
        try:
            status = get_json(port, "/status", timeout=30)
            recorder.sample(status)
            if observe is not None:
                observe(status)
        except Exception as error:  # recorded: a run with gaps in its samples says so
            recorder.emit("status_error", error=str(error)[:200])
        time.sleep(period)


# ---------------------------------------------------------------- churn


CHURN_WORDS = ("amber", "cobalt", "jade", "ruby", "slate")
CHURN_DEFAULT_BASE, CHURN_DEFAULT_STEP = 1100, 900
CHURN_OUTPUT_TOKENS = 1500
# The first requests arrive in the order's sequence, this far apart.
CHURN_STAGGER_SECONDS = 0.6
CHURN_WORKERS = 3


def churn_doc(seed: int, words: int) -> str:
    rng = random.Random(seed)
    return " ".join(
        f"{rng.choice(CHURN_WORDS)}-{rng.randrange(10**6)}" for _ in range(words)
    )


def churn_messages(worker: int, round_number: int, base: int, step: int) -> list[dict]:
    """A worker's request of one round, base + step x round words: its
    first, round 1, about 16.2K tokens at the default base and step (2,000
    words; DOC_TOKENS_PER_WORD), then 7.3K more each round."""
    words = base + step * round_number
    log = churn_doc(worker * 1000 + round_number, words)
    return [
        {
            "role": "user",
            "content": f"Log {worker}-{round_number}:\n{log}\nIgnore the log. Write the numbers "
            f"from 1 to {CHURN_OUTPUT_TOKENS}, one per line, nothing else.",
        }
    ]


def churn_resend(messages: list[dict], answer: str) -> list[dict]:
    """The conversation a worker resends every fourth round."""
    return messages + [
        {"role": "assistant", "content": answer},
        {"role": "user", "content": "Again, the same numbers."},
    ]


def churn_body(model: str, messages: list[dict]) -> str:
    return json.dumps(
        {
            "model": model,
            "messages": messages,
            "max_tokens": CHURN_OUTPUT_TOKENS,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        }
    )


def churn_status_event(status: dict) -> dict:
    """The few /status values each churn sample also logs as an event."""
    experts = status.get("streamed_experts") or {}
    return {
        "chunks": experts.get("chunks"),
        "cap_chunks": experts.get("cap_chunks"),
        "shrinks": experts.get("shrinks"),
        "regrows": experts.get("regrows"),
        "arena": experts.get("arena_bytes"),
        "hit": dig(experts, "decode.hit_rate"),
        "pressure": status.get("memory_pressure"),
        "req": status.get("requests"),
        "metal_ok": dig(status, "metal.healthy"),
    }


def run_churn(
    port: int,
    directory: str,
    label: str,
    minutes: float,
    order: list[int],
    base: int = CHURN_DEFAULT_BASE,
    step: int = CHURN_DEFAULT_STEP,
    poll_seconds: float = 2.0,
    timeout: float = REQUEST_SECONDS,
) -> None:
    """A churn run. Workers send requests until `minutes` have passed and
    finish the one they have in flight; the run ends 4 s after the last.
    Each request ends in one record: done, http_error (the server answered
    it with an error) or unanswered (chat), which also stops its worker.
    Any other exception is the client's own: it ends its worker with a
    traceback and, once the others finish, the run with ClientError. Each
    /status sample also logs churn_status_event's values as an event."""
    model = served_model(port)
    recorder = Recorder(directory, label)
    end = recorder.start + minutes * 60

    def chat(messages, tag):
        """Sends one request and records how it ended: done, returning the
        answer; http_error, the server's error, returning None; or
        unanswered, when the client got no whole answer: its deadline
        passed (Deadline), or its connection failed or closed before the
        stream's end. That record keeps its chunk times, as a done record
        does for its gaps, and why, and chat raises Unanswered: the server
        no longer answers it. Only the stream's own failures are
        unanswered."""
        body = churn_body(model, messages)
        chunks: list[float] = []
        sent = time.time()
        try:
            stream = Stream(port, body, timeout, chunks=chunks)
        except Exception as error:
            recorder.emit(
                "unanswered",
                tag=tag,
                start=round(sent - recorder.start, 1),
                chunks_ms=[round((t - sent) * 1000) for t in chunks],
                error=f"{type(error).__name__}: {error}",
            )
            raise Unanswered(tag) from error
        if not stream.ok:
            # Code 200 for an error event in a stream the server had begun.
            recorder.emit(
                "http_error", tag=tag, code=stream.status, body=stream.error_body
            )
            return None
        out = token_count(stream.usage.get("completion_tokens"))
        first = stream.first or stream.ended
        recorder.emit(
            "done",
            tag=tag,
            prompt=stream.usage.get("prompt_tokens"),
            cached=dig(stream.usage, "prompt_tokens_details.cached_tokens"),
            out=out,
            ttft=round(first - stream.sent, 2),
            decode_tps=round((out - 1) / max(1e-3, stream.ended - first), 1)
            if out is not None and out > 1
            else None,
            start=round(stream.sent - recorder.start, 1),
            gap=gap_summary(stream.chunks, recorder.start),
            chunks_ms=[round((t - stream.sent) * 1000) for t in stream.chunks],
        )
        return "".join(stream.text)

    def worker(index):
        time.sleep(CHURN_STAGGER_SECONDS * order.index(index))
        round_number, previous = 0, None
        while time.time() < end:
            round_number += 1
            resend = previous is not None and round_number % 4 == 0
            if resend:
                messages, tag = previous, f"w{index}-resend{round_number}"
            else:
                messages = churn_messages(index, round_number, base, step)
                tag = f"w{index}-r{round_number}"
            try:
                answer = chat(messages, tag)
            except Unanswered:
                return
            if answer is not None and not resend:
                previous = churn_resend(messages, answer)

    # The exceptions of the clients' own that ended their workers.
    failures: list[Exception] = []

    def client(index):
        try:
            worker(index)
        except Exception as error:
            failures.append(error)
            raise  # threading prints its traceback

    def observe(status):
        recorder.emit("status", **churn_status_event(status))

    done = threading.Event()
    poller = threading.Thread(
        target=poll_status,
        args=(port, recorder, done.is_set, poll_seconds, observe),
        daemon=True,
    )
    poller.start()
    workers = [
        threading.Thread(target=client, args=(w,), daemon=True)
        for w in range(CHURN_WORKERS)
    ]
    for thread in workers:
        thread.start()
    for thread in workers:
        thread.join()
    time.sleep(4)
    recorder.emit("end")
    done.set()
    poller.join(timeout=poll_seconds + 35)
    recorder.close()
    if failures:
        error = failures[0]
        raise ClientError(
            f"a churn client failed: {type(error).__name__}: {error}"
        ) from error


# ----------------------------------------------------------------- ttft


TTFT_FILES = (
    "argparse.py",
    "typing.py",
    "inspect.py",
    "tarfile.py",
    "pydoc.py",
    "_pydecimal.py",
    "subprocess.py",
    "difflib.py",
    "threading.py",
    "dataclasses.py",
    "configparser.py",
    "statistics.py",
)
# Prefix slots before the suffixes; suffix slots per conversation.
TTFT_PREFIX_SLOTS, TTFT_ROUND_SLOTS = 16, 8
TTFT_PREFIX_CHARS = 36500  # about 8K tokens of Python source
TTFT_SUFFIX_CHARS = 1100  # about 300 tokens
TTFT_MAX_TOKENS = 16
# /status counters whose change a round reports, and gauges read after it.
TTFT_COUNTERS = (
    "scheduler.prefill_batches",
    "scheduler.prefill_rows",
    "scheduler.decode_batches",
    "model_timing.prefill.total_gpu_ms",
    "model_timing.decode.total_gpu_ms",
    "streamed_experts.prefill.loads",
    "streamed_experts.prefill.routed",
    "streamed_experts.prefill.read",
    "streamed_experts.prefill.read_bytes",
    "streamed_experts.shrinks",
    "streamed_experts.regrows",
    "streamed_table.prefill.unique_rows",
    "streamed_table.prefill.read_rows",
    "cache.hits",
    "cache.cold_misses",
    "cache.kv_hit_tokens",
    "cache.kv_disk_hit_tokens",
    "state.disk_hits",
    "disk.kv_restores",
    "disk.read_bytes",
    "memory_governor.denied_reservations",
)
TTFT_GAUGES = (
    "memory_pressure",
    "streamed_experts.chunks",
    "streamed_experts.slots",
    "state.entries",
    "kv.pages_cache",
)
# memory_governor.claims' fields a round reports at their largest over the
# /status samples taken while it ran: a round whose starts waited for
# memory measured the wait, not the concurrent prefill.
TTFT_CLAIMS = ("waiting", "bytes", "oldest_ms")


def ttft_corpus() -> str:
    """Slices of this interpreter's stdlib sources: the same prompts on every
    run with the same interpreter, whose digest each summary records."""
    root = os.path.dirname(os.__file__)
    parts = []
    for name in TTFT_FILES:
        with open(os.path.join(root, name), encoding="utf-8") as source:
            parts.append(source.read())
    return "\n".join(parts)


def excerpt(text: str, start: int, chars: int) -> str:
    """`chars` characters of `text` from `start`, widened to whole lines."""
    begin = text.find("\n", start) + 1
    end = text.rfind("\n", begin, begin + chars)
    if begin <= 0 or end <= begin:
        raise ValueError("corpus too short for these slices")
    return text[begin:end]


def ttft_conversation(
    text: str, n: int, conversation: int, prefix_chars: int = TTFT_PREFIX_CHARS
):
    """The warm-up of conversation `conversation` at concurrency `n`, and its
    slot, distinct for every (N, conversation)."""
    slot = n * (n - 1) // 2 + conversation
    prefix = excerpt(text, slot * prefix_chars, prefix_chars)
    content = f"Conversation {n}.{conversation}. A source excerpt follows.\n\n{prefix}\n\nReply with OK."
    return [{"role": "user", "content": content}], slot


def ttft_follow_up(
    text: str,
    warm: list[dict],
    slot: int,
    round_number: int,
    prefix_chars: int = TTFT_PREFIX_CHARS,
    suffix_chars: int = TTFT_SUFFIX_CHARS,
):
    start = (
        TTFT_PREFIX_SLOTS * prefix_chars
        + (slot * TTFT_ROUND_SLOTS + round_number) * suffix_chars
    )
    suffix = excerpt(text, start, suffix_chars)
    return warm + [
        {"role": "assistant", "content": "OK."},
        {
            "role": "user",
            "content": f"Round {round_number}. Another excerpt:\n\n{suffix}\n\n"
            "In one sentence, what does it do?",
        },
    ]


def ttft_body(model: str, messages: list[dict], max_tokens: int) -> str:
    return json.dumps(
        {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        }
    )


def busy(status: dict) -> bool:
    """Whether the server still has work: a request, a queued, prefilling,
    decoding or waiting lane, an admission wait, or (schema 7) memory owed to
    a transfer. Restore points waiting for a copy (disk.write_behind.waiting)
    are not work: nothing needs them yet."""
    scheduler, requests = status.get("scheduler") or {}, status.get("requests") or {}
    return bool(
        status.get("active_requests")
        or scheduler.get("queued")
        or scheduler.get("prefilling")
        or scheduler.get("decoding")
        or scheduler.get("waiting_resources")
        or scheduler.get("waiting_prefix")
        or scheduler.get("waiting_mask")
        or dig(status, "admission.waiting")
        or dig(status, "memory_governor.owed.transfers")
        or requests.get("submitted", 0)
        != requests.get("completed", 0)
        + requests.get("cancelled", 0)
        + requests.get("timed_out", 0)
        + requests.get("failed", 0)
    )


def wait_idle(port: int, settle: float, timeout: float = 600) -> dict:
    """/status once the server has had no work for `settle` seconds."""
    deadline = time.time() + timeout
    while True:
        status = get_json(port, "/status")
        if not busy(status):
            if settle <= 0:
                return status
            time.sleep(settle)
            settle = 0
            continue
        if time.time() > deadline:
            raise RuntimeError("server did not go idle")
        time.sleep(0.25)


def quiet_writes(port: int, status: dict) -> dict:
    """/status once the cache has written nothing (disk.written_bytes) for
    TAIL_QUIET_SECONDS since `status`, a /status document, read every
    TAIL_POLL_SECONDS, or once TAIL_LIMIT_SECONDS have passed."""
    started = quiet = time.time()
    while (
        time.time() - quiet < TAIL_QUIET_SECONDS
        and time.time() - started < TAIL_LIMIT_SECONDS
    ):
        time.sleep(TAIL_POLL_SECONDS)
        latest = get_json(port, "/status")
        if dig(latest, "disk.written_bytes") != dig(status, "disk.written_bytes"):
            quiet = time.time()
        status = latest
    return status


def counter_deltas(
    before: dict, after: dict, counters=TTFT_COUNTERS, gauges=TTFT_GAUGES
) -> dict:
    """How much each of `counters` rose between two /status documents,
    those both report, and each of `gauges` in the later one."""
    out = {}
    for path in counters:
        a, b = dig(before, path), dig(after, path)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            out[path] = round(b - a, 3)
    routed, read = (
        out.get("streamed_experts.prefill.routed"),
        out.get("streamed_experts.prefill.read"),
    )
    if routed:
        out["expert_prefill_hit_rate"] = round(1 - read / routed, 4)
    for path in gauges:
        out[path] = dig(after, path)
    return out


def send_together(port: int, bodies: list[str], timeout: float) -> list:
    """Sends the requests at the same instant, each on a connection of its
    own (Stream's barrier), and returns each one's Stream, or the exception
    that ended it."""
    barrier, streams = threading.Barrier(len(bodies)), [None] * len(bodies)

    def send(i):
        try:
            streams[i] = Stream(port, bodies[i], timeout, barrier=barrier)
        except Exception as error:  # its caller fails the requests and says why
            # A sender that failed before the barrier releases the others
            # waiting there.
            barrier.abort()
            streams[i] = error

    threads = [threading.Thread(target=send, args=(i,)) for i in range(len(bodies))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return streams


def largest_claims(claims: list) -> dict | None:
    """Each TTFT_CLAIMS field at its largest over these
    memory_governor.claims, None where no sample had any (a tree before
    schema 7)."""
    claims = [c for c in claims if c]
    if not claims:
        return None
    return {field: max(c.get(field, 0) for c in claims) for field in TTFT_CLAIMS}


def ttft_request_record(stream: Stream, recorder: Recorder) -> dict:
    lat = stream.metrics.get("request_latency") or {}
    first = stream.first or stream.ended
    return {
        "sent_s": recorder.seconds(stream.sent),
        "first_s": recorder.seconds(first),
        "ttft_ms": round((first - stream.sent) * 1000, 1),
        "total_ms": round((stream.ended - stream.sent) * 1000, 1),
        "prompt": stream.usage.get("prompt_tokens"),
        "cached": dig(stream.usage, "prompt_tokens_details.cached_tokens"),
        "out": stream.usage.get("completion_tokens"),
        "prefilled": dig(stream.metrics, "prefill.tokens"),
        "cache_status": dig(stream.metrics, "cache.status"),
        "server_ttft_ms": lat.get("ttft_ms"),
        "queue_ms": lat.get("queue_to_start_ms"),
        "start_to_first_ms": lat.get("start_to_first_token_ms"),
        "gap": gap_summary(stream.chunks, recorder.start),
    }


def run_ttft(
    port: int,
    directory: str,
    label: str,
    n: int,
    rounds: int = 3,
    settle: float = 3.0,
    poll_seconds: float = 0.5,
    text: str | None = None,
    timeout: float = REQUEST_SECONDS,
) -> dict:
    """One concurrency level of the TTFT scenario against a fresh server:
    records LABEL.events.jsonl (start, warm-ups, requests, rounds, summary) and
    LABEL.status.jsonl (/status every `poll_seconds`), and returns the
    summary. Each request may take `timeout` seconds (Stream)."""
    if rounds > TTFT_ROUND_SLOTS:
        raise ValueError(f"at most {TTFT_ROUND_SLOTS} rounds")
    text = ttft_corpus() if text is None else text
    model = served_model(port)
    recorder = Recorder(directory, label)
    done = threading.Event()
    # The memory claims of the samples since the round began.
    claims: list = []

    def observe(status):
        claims.append(dig(status, "memory_governor.claims"))

    poller = threading.Thread(
        target=poll_status,
        args=(port, recorder, done.is_set, poll_seconds, observe),
        daemon=True,
    )
    poller.start()
    try:
        recorder.emit(
            "start", n=n, rounds=rounds, model=model, python=sys.version.split()[0]
        )
        wait_idle(port, 0)
        conversations, digest = [], hashlib.sha256()
        for c in range(n):
            warm, slot = ttft_conversation(text, n, c)
            stream = Stream(port, ttft_body(model, warm, 1), timeout)
            if not stream.ok:
                raise RequestFailed(f"warm-up {c}: {stream.status} {stream.error_body}")
            recorder.emit(
                "warmup", n=n, conv=c, **ttft_request_record(stream, recorder)
            )
            conversations.append((warm, slot))
            digest.update(json.dumps(warm).encode())
        records = []
        for r in range(rounds):
            requests = [
                ttft_follow_up(text, warm, slot, r) for warm, slot in conversations
            ]
            for messages in requests:
                digest.update(json.dumps(messages).encode())
            before = wait_idle(port, settle)
            claims.clear()
            streams = send_together(
                port,
                [ttft_body(model, messages, TTFT_MAX_TOKENS) for messages in requests],
                timeout,
            )
            after = wait_idle(port, 0)
            failures = [
                str(s)[:300]
                if isinstance(s, Exception)
                else f"{s.status} {s.error_body}"
                for s in streams
                if isinstance(s, Exception) or not s.ok
            ]
            if failures:
                recorder.emit("round_failed", n=n, round=r, failures=failures)
                continue
            results = [ttft_request_record(s, recorder) for s in streams]
            for i, result in enumerate(results):
                recorder.emit("request", n=n, round=r, conv=i, **result)
            ranked = sorted(results, key=lambda x: x["ttft_ms"])
            record = {
                "n": n,
                "round": r,
                "window_s": [
                    min(x["sent_s"] for x in results),
                    max(x["first_s"] for x in results),
                ],
                "wall_ms": round(
                    (max(s.ended for s in streams) - min(s.sent for s in streams))
                    * 1000,
                    1,
                ),
                "ttft_ms": [x["ttft_ms"] for x in ranked],
                "queue_ms": [round(x["queue_ms"] or 0) for x in ranked],
                "cached": [x["cached"] for x in ranked],
                "prompt": [x["prompt"] for x in ranked],
                "prefilled": [x["prefilled"] for x in ranked],
                **counter_deltas(before, after),
                "memory_governor.claims": largest_claims(
                    [*claims, dig(after, "memory_governor.claims")]
                ),
            }
            recorder.emit("round", **record)
            records.append(record)
        summary = {
            "n": n,
            "rounds": len(records),
            "prompts_sha256": digest.hexdigest()[:16],
        }
        if records:
            every = [t for record in records for t in record["ttft_ms"]]
            summary.update(
                ttft_median_ms=round(statistics.median(every), 1),
                ttft_max_ms=max(every),
                round_worst_ms=[max(record["ttft_ms"]) for record in records],
                cached_min=min(c for record in records for c in record["cached"]),
            )
        recorder.emit("summary", **summary)
        return summary
    finally:
        done.set()
        poller.join(timeout=poll_seconds + 35)
        recorder.close()


# --------------------------------------------------------------- serve1


# Prompt sizes, in tokens, of the one-request-at-a-time scenario.
SERVE1_SIZES = (300, 2048, 14336)
SERVE1_OUTPUT_TOKENS = 256
# A prompt of churn_doc words ("amber-123456") takes DOC_FRAME_TOKENS +
# DOC_TOKENS_PER_WORD x words tokens under the Qwen tokenizers, which split
# digits one by one: fitted to the prompt_tokens the servers recorded, 75
# words -> 662 and 512 -> 4,190 (serve1, smoke-s-serve1-pass-1-132500 and
# smoke-a-mini-serve1-cand-1-201707), 2,000 -> 16,205-16,259 and 7,300 ->
# 59,043-59,144 (churn first rounds, smoke-a-fn-churn-A1 and
# smoke-a-s-fn-churn-18g-cand-A1-193918). The frame is the chat template
# and the prompt's own text around the words.
DOC_TOKENS_PER_WORD = 8.09
DOC_FRAME_TOKENS = 50


def doc_words(tokens: int) -> int:
    """The churn_doc words of a prompt of about `tokens` tokens, at most
    that many."""
    return max(1, int((tokens - DOC_FRAME_TOKENS) / DOC_TOKENS_PER_WORD))


def serve1_messages(size: int, sample: int) -> list[dict]:
    log = churn_doc(10**6 + size * 100 + sample, doc_words(size))
    return [
        {
            "role": "user",
            "content": f"Log s{size}-{sample}:\n{log}\nIgnore the log. Write the numbers "
            f"from 1 to {CHURN_OUTPUT_TOKENS}, one per line, nothing else.",
        }
    ]


def run_serve1(
    port: int,
    directory: str,
    label: str,
    samples: int = 3,
    settle: float = 2.0,
    sizes=SERVE1_SIZES,
    timeout: float = REQUEST_SECONDS,
) -> None:
    """Each size's cold prompt `samples` times, one request at a time on an
    idle server: time to first token and decode milliseconds per token. The
    /status each request waited idle for, and the one after the last, are
    the run's samples. Each request may take `timeout` seconds (Stream)."""
    model = served_model(port)
    recorder = Recorder(directory, label)
    try:
        for sample in range(samples):
            for size in sizes:
                recorder.sample(wait_idle(port, settle))
                body = json.dumps(
                    {
                        "model": model,
                        "messages": serve1_messages(size, sample),
                        "max_tokens": SERVE1_OUTPUT_TOKENS,
                        "temperature": 0,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                        "chat_template_kwargs": {"enable_thinking": False},
                    }
                )
                stream = Stream(port, body, timeout)
                if not stream.ok or not stream.chunks:
                    raise RequestFailed(
                        f"serve1 {size}: {stream.status} {stream.error_body}"
                    )
                out = token_count(stream.usage.get("completion_tokens"))
                decode = (
                    (stream.chunks[-1] - stream.chunks[0]) * 1000 / (out - 1)
                    if out is not None and out > 1
                    else None
                )
                recorder.emit(
                    "request",
                    size=size,
                    sample=sample,
                    ttft_ms=round((stream.chunks[0] - stream.sent) * 1000, 1),
                    decode_ms_per_token=round(decode, 3) if decode else None,
                    prompt=stream.usage.get("prompt_tokens"),
                    cached=dig(stream.usage, "prompt_tokens_details.cached_tokens"),
                    out=out,
                )
        recorder.sample(wait_idle(port, 0))
        recorder.emit("end")
    finally:
        recorder.close()


# ----------------------------------------------------------------- warm


# The warm-suffix protocol: per trial a fresh cold
# prefix, cached by one request, then suffixes of about 300 tokens after it,
# the first WARM_DISCARDED of them discarded; each suffix's prompt time is the
# server's start-to-first-token time (timings.prompt_ms).
WARM_DISCARDED = 2
WARM_SUFFIXES = 8
WARM_SUFFIX_TOKENS = 300


def warm_prefix(depth: int, trial: int) -> list[dict]:
    log = churn_doc(2 * 10**6 + depth + trial, doc_words(depth))
    return [
        {"role": "user", "content": f"Archive {depth}-{trial}:\n{log}\nReply with OK."}
    ]


def warm_suffix(prefix: list[dict], depth: int, trial: int, index: int) -> list[dict]:
    log = churn_doc(
        3 * 10**6 + depth * 100 + trial * 10 + index, doc_words(WARM_SUFFIX_TOKENS)
    )
    return prefix + [
        {"role": "assistant", "content": "OK."},
        {
            "role": "user",
            "content": f"Note {index}:\n{log}\nIn one sentence, what is it?",
        },
    ]


def run_warm(
    port: int,
    directory: str,
    label: str,
    depths,
    trial: int,
    settle: float = 2.0,
    timeout: float = REQUEST_SECONDS,
) -> None:
    """The warm-suffix trial `trial` at each cached depth: the same texts for
    every tree, so trees compare trial by trial. The /status each request
    waited idle for, and the one after the last, are the run's samples.
    Each request may take `timeout` seconds (Stream)."""
    model = served_model(port)
    recorder = Recorder(directory, label)
    try:
        for depth in depths:
            prefix = warm_prefix(depth, trial)
            recorder.sample(wait_idle(port, settle))
            cached = Stream(port, ttft_body(model, prefix, 1), timeout)
            if not cached.ok:
                raise RequestFailed(
                    f"warm {depth}: {cached.status} {cached.error_body}"
                )
            for index in range(WARM_DISCARDED + WARM_SUFFIXES):
                recorder.sample(wait_idle(port, settle))
                stream = Stream(
                    port,
                    ttft_body(model, warm_suffix(prefix, depth, trial, index), 1),
                    timeout,
                )
                if not stream.ok:
                    raise RequestFailed(
                        f"warm {depth} suffix {index}: {stream.status} {stream.error_body}"
                    )
                recorder.emit(
                    "warm",
                    depth=depth,
                    trial=trial,
                    index=index,
                    discarded=index < WARM_DISCARDED,
                    prompt_ms=dig(
                        stream.metrics, "request_latency.start_to_first_token_ms"
                    ),
                    prompt=stream.usage.get("prompt_tokens"),
                    cached=dig(stream.usage, "prompt_tokens_details.cached_tokens"),
                )
        recorder.sample(wait_idle(port, 0))
        recorder.emit("end")
    finally:
        recorder.close()


# ------------------------------------------------------- agent and edit


# Characters of ttft_corpus per token: Python 3.12.13's sources, 1,198,901
# characters, are 293,626 tokens under the Qwen3.8 tokenizer.
SOURCE_CHARS_PER_TOKEN = 4.08
# What each turn adds to a conversation, a tool's result or a user's message,
# in tokens: a coding-agent deployment whose requests found 98 % of their
# 41K-token prompts cached computed about 820 new tokens a turn.
TURN_TOKENS = 1000
# Seconds from an agent turn's last reply to the next turn's send: a tool
# that returns at once. A persistent cache copies a conversation's points a
# stride (2,048 tokens) apart whatever the gap; a temporary one copies a point
# 10 s after its publication unless its conversation went on first, so there
# a gap past that delay, such as 15 s, measures the copies.
AGENT_GAP_SECONDS = 0.5
# The same of an edit turn: a user reading the reply, past the delay, so
# that every point is copied, as a chat's are (21 of 21 in a chat of 12
# turns).
EDIT_GAP_SECONDS = 8.0
# The reported deployment's concurrency, which is also the engine's batch
# width.
AGENT_CONVERSATIONS = 4
AGENT_TURNS = 12
# An agent reply: a short reasoning, a sentence and one tool call.
AGENT_THINKING_TOKENS = 128
AGENT_OUTPUT_TOKENS = 384
AGENT_SYSTEM = (
    "You are a coding agent reviewing a Python code base. Read the module you "
    "are given with the read_file tool, one part per call, and after every "
    "part call the tool again for the next one until you are told to stop. "
    "Before each call, say in one sentence what the part you just read does."
)
AGENT_TOOL = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read one part of the module under review.",
        "parameters": {
            "type": "object",
            "properties": {
                "part": {
                    "type": "integer",
                    "description": "The part to read, counting from 0.",
                }
            },
            "required": ["part"],
        },
    },
}
EDIT_CONVERSATIONS = 2
EDIT_TURNS = 8
EDIT_OUTPUT_TOKENS = 128
# /status counters whose change each turn reports, and gauges read after it:
# what the SSD cache wrote and read, the counts that tell its writes apart,
# and what the requests reused.
WRITE_COUNTERS = (
    "disk.written_bytes",
    "disk.read_bytes",
    "disk.kv_demotions",
    "disk.kv_demotions_refused",
    "disk.kv_copies",
    "disk.kv_restores",
    "disk.write_behind.durable",
    "disk.write_behind.unneeded",
    "disk.write_behind.refused",
    "kv_spill.write_through.bytes",
    "state.publications",
    "state.offloads",
    "state.offload_failures",
    "state.evictions",
    "state.checkpoint_evictions",
    "state.disk_hits",
    "state.disk_promotions",
    "cache.hits",
    "cache.cold_misses",
    "cache.kv_hit_tokens",
    "cache.kv_disk_hit_tokens",
    "cache.reused_tokens",
    "cache.deduplicated_kv_tokens",
    "cache.lost_state_misses",
    "cache.lazy_junctions",
    "cache.disk_state_publications",
)
WRITE_GAUGES = (
    "memory_pressure",
    "disk.used_bytes",
    "disk.written_last_hour_bytes",
    "disk.write_behind.waiting",
    "disk.kv_blocks",
    "state.entries",
    "state.bytes",
    "state.disk_bytes",
    "kv.pages_cache",
)
# After its last turn a run goes on reading /status until the cache has
# written nothing for TAIL_QUIET_SECONDS, at most TAIL_LIMIT_SECONDS
# (quiet_writes), as a load level does before its bursts: copies ahead may
# still be landing after the last turn, and a temporary cache copies a point
# 10 s after its publication at the earliest (WriteBehind's delay).
TAIL_QUIET_SECONDS = 15.0
TAIL_LIMIT_SECONDS = 120.0
TAIL_POLL_SECONDS = 1.0


def material(text: str, slot: int, tokens: int) -> str:
    """About `tokens` tokens of the corpus: slot after slot takes it in
    order, and starts over at its end."""
    chars = int(tokens * SOURCE_CHARS_PER_TOKEN)
    return excerpt(text, slot * chars % max(1, len(text) - 2 * chars), chars)


def written_by_cause(deltas: dict, page_bytes: int) -> dict:
    """The bytes the cache wrote in a window, by what wrote them as far as
    /status counts it: the KV pages reclaims demoted, those copied ahead for
    restore points and those Spill requests wrote through, each a page of
    `page_bytes`, and the rest, the states (/status disk.written_by splits
    the bytes by class too, as their slots count them)."""
    causes = {
        "kv_demotions": deltas.get("disk.kv_demotions", 0) * page_bytes,
        "kv_copies": deltas.get("disk.kv_copies", 0) * page_bytes,
        "kv_spill": deltas.get("kv_spill.write_through.bytes", 0),
    }
    # A page's write counts in the bytes as it is written and in its counter
    # once it has landed, so a window may count a page it did not finish.
    states = deltas.get("disk.written_bytes", 0) - sum(causes.values())
    return {"states": max(0, states), **causes}


# A drift run's turn that sends a turn's request again under a cache_salt of
# its own, for a prefill the cache serves none of (run_drift): its request
# counts in a summary's writes and first tokens, and in none of its reuse.
FRESH_TURN = "fresh"


def write_summary(
    requests: list[dict],
    turns: list[dict],
    tail: dict,
    page_bytes: int,
) -> dict:
    """What a conversation scenario measured, from its request records, its
    turns' counter changes and those after the last turn (the tail): the
    bytes the cache wrote during the turns, per request (one turn of one
    conversation) and per 1,000 prompt tokens, by cause, and after them; of
    the requests the cache could serve, all but a fresh prefill's
    (FRESH_TURN), their prompts' tokens, those the cache held and their share
    (the reuse rate); and each kind of turn's time to first token. A rate
    whose denominator is zero is None. `kv_page_bytes` is what the causes
    count a KV page at."""

    def total(records, key):
        return sum(record.get(key) or 0 for record in records)

    during = {path: total(turns, path) for path in WRITE_COUNTERS}
    prompt, written = total(requests, "prompt"), during["disk.written_bytes"]
    reusable = [r for r in requests if r["turn_kind"] != FRESH_TURN]
    asked, held = total(reusable, "prompt"), total(reusable, "cached")
    first_tokens: dict[str, list[float]] = {}
    for record in requests:
        first_tokens.setdefault(record["turn_kind"], []).append(record["ttft_ms"])
    return {
        "turns": len(turns),
        "requests": len(requests),
        "prompt_tokens": asked,
        "cached_tokens": held,
        "deduplicated_tokens": total(reusable, "deduplicated"),
        "reuse_rate": round(held / asked, 4) if asked else None,
        "written_bytes": written,
        "written_bytes_per_request": round(written / len(requests))
        if requests
        else None,
        "written_bytes_per_1k_prompt_tokens": round(written * 1000 / prompt)
        if prompt
        else None,
        "written_by_cause": written_by_cause(during, page_bytes),
        "kv_page_bytes": page_bytes,
        "tail_written_bytes": tail.get("disk.written_bytes", 0),
        "tail_written_by_cause": written_by_cause(tail, page_bytes),
        "counters": during,
        "tail_counters": {path: tail.get(path, 0) for path in WRITE_COUNTERS},
        "ttft_ms": {
            kind: {
                "n": len(samples),
                "median": round(statistics.median(samples), 1),
                "max": max(samples),
            }
            for kind, samples in first_tokens.items()
        },
    }


# The turns of a conversation scenario whose conversations grow: each request
# sends its conversation's previous one and more (run_agent, run_edit's build,
# run_drift).
GROWING_TURNS = ("first", "loop", "build")


def prompt_tokens(port: int, body: str) -> list[int]:
    """A chat request's prompt as the server prefills it: the text its chat
    template renders (/apply-template), tokenized (/tokenize). The server
    encodes a message's text that spells an added token as plain text, which
    /tokenize reads as the added token: a reply that spells one takes more
    tokens in the server's prompt than here once it is sent back. Turns
    records the count beside the request's own, and check.py counts the
    tokens two prompts share as the server does where the two counts show
    how (check.shared_tokens), and takes a run where they do not as
    invalid."""
    text = get_json(port, "/apply-template", method="POST", body=body)["prompt"]
    tokenize = json.dumps({"content": text})
    return get_json(port, "/tokenize", method="POST", body=tokenize)["tokens"]


def shared_prefix(earlier: list[int], later: list[int]) -> int:
    """How many tokens two prompts share from their start."""
    for index, (left, right) in enumerate(zip(earlier, later)):
        if left != right:
            return index
    return min(len(earlier), len(later))


class Turns:
    """A conversation scenario's turns. Each sends its requests at the same
    instant and lasts until `gap` seconds after the last of them was
    answered; the /status read then ends it and begins the next. A growing
    turn first asks the server for its prompts' tokens, so its requests go
    out `gap` seconds after the previous turn's answers and what that asking
    takes, which grows with the conversations and their prompts. Records
    LABEL.events.jsonl (start, each request, each turn with its counters'
    changes, the tail, the summary, end) and LABEL.status.jsonl (the /status
    at each turn's start and after the tail). Each request may take `timeout`
    seconds (Stream). A growing turn's request records the tokens of its
    prompt (prompt_tokens: `tokenized`) and how many of them it shares with
    its conversation's previous growing request's (`shared`, None for its
    first): a chat template may render an earlier turn otherwise once later
    ones follow it, so that a prompt need not extend the previous one."""

    def __init__(
        self,
        port: int,
        directory: str,
        label: str,
        scenario: str,
        gap: float,
        timeout: float,
        **parameters,
    ):
        self.port, self.gap, self.timeout = port, gap, timeout
        self.model = served_model(port)
        self.recorder = Recorder(directory, label)
        self.requests: list[dict] = []
        self.turns: list[dict] = []
        # Each conversation's last growing request's prompt tokens.
        self.grown: dict[int, list[int]] = {}
        self.digest = hashlib.sha256()
        self.recorder.emit(
            "start",
            scenario=scenario,
            model=self.model,
            python=sys.version.split()[0],
            gap=gap,
            **parameters,
        )
        self.status = wait_idle(port, 0)
        self.page_bytes = dig(self.status, "memory_plan.model.kv_page_bytes") or 0
        self.recorder.sample(self.status, turn=0)

    def material(self, text: str, slot: int, tokens: int) -> str:
        """material(), counted in the digest of what the scenario itself
        sends: the model's replies, which it sends back, differ from run to
        run."""
        piece = material(text, slot, tokens)
        self.digest.update(piece.encode())
        return piece

    def turn(self, kind: str, requests: list[tuple[int, str]]) -> list[Stream]:
        """One turn of `kind`: the bodies of `requests`, each with its
        conversation, sent at the same instant. Returns their streams once
        the turn is recorded. A request the server failed, or answered
        without a token, raises RequestFailed; one whose stream failed
        raises what failed it."""
        index = len(self.turns)
        # A growing turn's prompts as /tokenize reads them, asked for before
        # the requests go out together: none waits on another's, and all go
        # out later by what the asking takes, past the previous turn's gap.
        prompts = [
            prompt_tokens(self.port, body) if kind in GROWING_TURNS else None
            for _, body in requests
        ]
        streams = send_together(self.port, [body for _, body in requests], self.timeout)
        for (conversation, _), stream in zip(requests, streams):
            if isinstance(stream, Exception):
                raise stream
            if not stream.ok or stream.began is None:
                raise RequestFailed(
                    f"{kind} turn {index}, conversation {conversation}: "
                    f"{stream.status} {stream.error_body}"
                )
        records = []
        for (conversation, _), stream, prompt in zip(requests, streams, prompts):
            record = {
                "turn": index,
                "turn_kind": kind,
                "conv": conversation,
                **turn_request_record(stream, self.recorder),
            }
            if prompt is not None:
                previous = self.grown.get(conversation)
                record["tokenized"] = len(prompt)
                record["shared"] = (
                    None if previous is None else shared_prefix(previous, prompt)
                )
                self.grown[conversation] = prompt
            records.append(record)
        for record in records:
            self.recorder.emit("request", **record)
        time.sleep(self.gap)
        status = get_json(self.port, "/status")
        self.recorder.sample(status, turn=index + 1)
        record = {
            "turn": index,
            "turn_kind": kind,
            "requests": len(records),
            "window_s": [
                min(r["sent_s"] for r in records),
                self.recorder.seconds(),
            ],
            "prompt": sum(r["prompt"] or 0 for r in records),
            "cached": sum(r["cached"] or 0 for r in records),
            **counter_deltas(self.status, status, WRITE_COUNTERS, WRITE_GAUGES),
        }
        self.recorder.emit("turn", **record)
        self.requests += records
        self.turns.append(record)
        self.status = status
        return streams

    def finish(self) -> dict:
        """Waits for the cache's writes after the last turn (the tail,
        quiet_writes), then records and returns the summary."""
        started = time.time()
        status = quiet_writes(self.port, self.status)
        tail = counter_deltas(self.status, status, WRITE_COUNTERS, WRITE_GAUGES)
        self.recorder.sample(status, tail=True)
        self.recorder.emit("tail", seconds=round(time.time() - started, 1), **tail)
        summary = {
            **write_summary(self.requests, self.turns, tail, self.page_bytes),
            "material_sha256": self.digest.hexdigest()[:16],
        }
        self.recorder.emit("summary", **summary)
        self.recorder.emit("end")
        return summary

    def close(self) -> None:
        self.recorder.close()


def turn_request_record(stream: Stream, recorder: Recorder) -> dict:
    """ttft_request_record's fields, the first token being the first output
    of any kind (an agent's turn may answer with reasoning and a tool call
    alone), and what else the server counted of the request: the tokens
    whose KV it read from cached blocks past its cached prefix, its
    reasoning tokens and its tool calls."""
    return {
        **ttft_request_record(stream, recorder),
        "first_s": recorder.seconds(stream.began),
        "ttft_ms": round((stream.began - stream.sent) * 1000, 1),
        "deduplicated": dig(stream.metrics, "cache.deduplicated_tokens"),
        "reasoning": dig(stream.usage, "completion_tokens_details.reasoning_tokens"),
        "calls": len(stream.calls),
    }


def agent_conversation(guide: str, conversation: int) -> list[dict]:
    """A conversation's start: the system prompt every conversation of the
    agent shares, with its guide, and the conversation's own task."""
    return [
        {
            "role": "system",
            "content": f"{AGENT_SYSTEM}\n\nThe code base's guide follows.\n\n{guide}",
        },
        {
            "role": "user",
            "content": f"Task {conversation}: review module {conversation}. "
            "Begin with part 0.",
        },
    ]


def agent_step(stream: Stream, conversation: int, turn: int, part: str) -> list[dict]:
    """What a turn adds to its conversation: the model's reply as the client
    sends it back, then the part it is to read next, as the result of each
    tool call it made or, after a reply that made none, as the user's next
    message, so that the conversation grows the same either way."""
    listing = f"# module {conversation}, part {turn}\n{part}"
    if not stream.calls:
        return [
            stream.message(),
            {"role": "user", "content": f"{listing}\n\nGo on with the next part."},
        ]
    return [
        stream.message(),
        *(
            {"role": "tool", "tool_call_id": call.get("id", ""), "content": listing}
            for call in stream.calls
        ),
    ]


def agent_body(model: str, messages: list[dict]) -> str:
    return json.dumps(
        {
            "model": model,
            "messages": messages,
            "tools": [AGENT_TOOL],
            "max_tokens": AGENT_OUTPUT_TOKENS,
            "temperature": 0,
            "reasoning_effort": "low",
            "thinking_token_budget": AGENT_THINKING_TOKENS,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    )


def run_agent(
    port: int,
    directory: str,
    label: str,
    conversations: int = AGENT_CONVERSATIONS,
    turns: int = AGENT_TURNS,
    turn_tokens: int = TURN_TOKENS,
    gap: float = AGENT_GAP_SECONDS,
    text: str | None = None,
    timeout: float = REQUEST_SECONDS,
) -> dict:
    """The agent scenario against a fresh server: `conversations` tool loops
    of `turns` turns, each turn adding the model's reply and a tool result
    of about `turn_tokens` tokens to every conversation. They share their
    system prompt, a guide of `turn_tokens` tokens in it, and their tool, as
    one agent's conversations do. Returns the summary (write_summary)."""
    text = ttft_corpus() if text is None else text
    run = Turns(
        port,
        directory,
        label,
        "agent",
        gap,
        timeout,
        conversations=conversations,
        turns=turns,
        turn_tokens=turn_tokens,
    )
    try:
        guide = run.material(text, 0, turn_tokens)
        chats = [agent_conversation(guide, c) for c in range(conversations)]
        for turn in range(turns):
            streams = run.turn(
                "first" if turn == 0 else "loop",
                [(c, agent_body(run.model, chat)) for c, chat in enumerate(chats)],
            )
            for c, (chat, stream) in enumerate(zip(chats, streams)):
                part = run.material(text, 1 + turn * conversations + c, turn_tokens)
                chat += agent_step(stream, c, turn, part)
        return run.finish()
    finally:
        run.close()


def edit_depths(turns: int) -> list[int]:
    """The earlier turns an edit run goes back to: those a quarter, half and
    three quarters into the conversation, past its first."""
    return sorted({turns * quarter // 4 for quarter in (1, 2, 3)} - {0})


def edit_user(conversation: int, turn: int, part: str, revised: bool) -> dict:
    return {
        "role": "user",
        "content": f"Chat {conversation}, part {turn}{', revised' if revised else ''}. "
        f"An excerpt:\n\n{part}\n\nIn one sentence, what does it do?",
    }


def run_edit(
    port: int,
    directory: str,
    label: str,
    conversations: int = EDIT_CONVERSATIONS,
    turns: int = EDIT_TURNS,
    turn_tokens: int = TURN_TOKENS,
    gap: float = EDIT_GAP_SECONDS,
    text: str | None = None,
    timeout: float = REQUEST_SECONDS,
) -> dict:
    """The edit scenario against a fresh server, one request at a time, each
    a turn of its own, the conversations taking turns. `conversations` chats
    are built over `turns` turns (build), each a user message of about
    `turn_tokens` tokens and the model's reply. Then, for each of
    edit_depths' turns: the conversation up to that turn's user message is
    sent again (regenerate); it is sent with another message in that one's
    place (edit); the edited branch goes on for a turn (follow); and the
    original conversation, whole, goes on for one (return). Returns the
    summary (write_summary)."""
    if not edit_depths(turns):
        raise ValueError("an edit run needs an earlier turn to go back to: 2 turns")
    text = ttft_corpus() if text is None else text
    run = Turns(
        port,
        directory,
        label,
        "edit",
        gap,
        timeout,
        conversations=conversations,
        turns=turns,
        turn_tokens=turn_tokens,
    )
    # The user messages each conversation has asked so far.
    asked = [0] * conversations

    def user(c, turn, revised=False):
        asked[c] += 1
        part = run.material(text, asked[c] * conversations + c, turn_tokens)
        return edit_user(c, turn, part, revised)

    def ask(kind, c, messages):
        (stream,) = run.turn(
            kind, [(c, ttft_body(run.model, messages, EDIT_OUTPUT_TOKENS))]
        )
        return stream.message()

    try:
        chats: list[list[dict]] = [[] for _ in range(conversations)]
        for turn in range(turns):
            for c, chat in enumerate(chats):
                chat.append(user(c, turn))
                chat.append(ask("build", c, chat))
        for depth in edit_depths(turns):
            for c, chat in enumerate(chats):
                ask("regenerate", c, chat[: 2 * depth + 1])
            branches = [
                chat[: 2 * depth] + [user(c, depth, revised=True)]
                for c, chat in enumerate(chats)
            ]
            for c, branch in enumerate(branches):
                branch.append(ask("edit", c, branch))
            for c, branch in enumerate(branches):
                ask("follow", c, branch + [user(c, depth + 1)])
            for c, chat in enumerate(chats):
                chat.append(user(c, len(chat) // 2))
                chat.append(ask("return", c, chat))
        return run.finish()
    finally:
        run.close()


# ---------------------------------------------------------------- drift


# One chat of DRIFT_TURNS turns, each a user message of about
# DRIFT_TURN_TOKENS tokens of source (edit's) and a greedy reply of at most
# DRIFT_OUTPUT_TOKENS: every turn restores the state the turn before cached,
# and its prompt's end caches the next, which int8 cached states round each
# time. From the second turn, every DRIFT_EVERY turns the turn's request is
# sent again under a cache_salt of its own, which keeps the cache from
# serving it: a prefill of the whole history, whose reply the turn's is
# compared with chunk by chunk, a token each. 300 turns hold about 55K
# tokens and 30 comparisons, ten to each third check.py averages: a
# comparison's share sits near 0 or 1, so in a third of fewer one moves the
# average by more than a tenth.
DRIFT_TURNS = 300
DRIFT_TURN_TOKENS = 128
DRIFT_OUTPUT_TOKENS = 32
DRIFT_EVERY = 10


def agreement(turn: int, served: Stream, fresh: Stream) -> dict:
    """How far turn `turn`'s reply, its history `served` from the cache,
    agrees with the reply of a `fresh` prefill of the same request: the
    leading content chunks both share, a token each, of each one's, and the
    prompt tokens each found cached."""
    pairs = zip(served.text, fresh.text)
    shared = itertools.takewhile(lambda pair: pair[0] == pair[1], pairs)
    return {
        "turn": turn,
        "prompt": served.usage.get("prompt_tokens"),
        "cached": [
            dig(stream.usage, "prompt_tokens_details.cached_tokens")
            for stream in (served, fresh)
        ],
        "tokens": [len(served.text), len(fresh.text)],
        "agreed": sum(1 for _ in shared),
    }


def run_drift(
    port: int,
    directory: str,
    label: str,
    turns: int = DRIFT_TURNS,
    turn_tokens: int = DRIFT_TURN_TOKENS,
    gap: float = AGENT_GAP_SECONDS,
    text: str | None = None,
    timeout: float = REQUEST_SECONDS,
) -> dict:
    """The drift scenario against a fresh server: one chat of `turns` turns
    (`first`, then `loop`), each adding a user message of about
    `turn_tokens` tokens and the model's reply, `gap` seconds apart; from
    the second, every DRIFT_EVERY turns the same request again under a
    cache_salt of its own (`fresh`), each pair's agreement recorded as a
    `drift` event. Returns the summary (write_summary)."""
    text = ttft_corpus() if text is None else text
    run = Turns(
        port,
        directory,
        label,
        "drift",
        gap,
        timeout,
        turns=turns,
        turn_tokens=turn_tokens,
    )
    try:
        chat: list[dict] = []
        for turn in range(turns):
            chat.append(
                edit_user(0, turn, run.material(text, turn, turn_tokens), False)
            )
            body = ttft_body(run.model, chat, DRIFT_OUTPUT_TOKENS)
            (served,) = run.turn("first" if turn == 0 else "loop", [(0, body)])
            if turn % DRIFT_EVERY == 1:
                salted = json.dumps({**json.loads(body), "cache_salt": f"drift {turn}"})
                (fresh,) = run.turn(FRESH_TURN, [(0, salted)])
                run.recorder.emit("drift", **agreement(turn, served, fresh))
            chat.append(served.message())
        return run.finish()
    finally:
        run.close()


# ----------------------------------------------------------------- load


# Each client's traffic, by its index, in each mix (--mix): in the mixed
# traffic of every five clients two run agent sessions, two chat and one sends
# long cold prompts; in the decode mix every client asks for long replies
# after a prefix the cache holds, so that decode takes the GPU's time and
# prefill little of it.
LOAD_MIXES = {
    "mixed": ("agent", "chat", "cold", "agent", "chat"),
    "decode": ("decode",),
}
# An agent session's turns before its client starts another (--turns): a
# history of some 40K tokens at TURN_TOKENS a turn.
LOAD_AGENT_TURNS = 32
# A chat's turns, each a user message of about LOAD_CHAT_TOKENS tokens of
# source and a reply of at most EDIT_OUTPUT_TOKENS.
LOAD_CHAT_TURNS = 4
LOAD_CHAT_TOKENS = 256
# A cold prompt's tokens: a document no request sent before (serve1's),
# answered with at most SERVE1_OUTPUT_TOKENS.
LOAD_COLD_TOKENS = 16384
# A decode request: the agents' guide, which every request shares and the
# cache holds after the first, then its tag and LOAD_DECODE_ASK, which a
# model answers at more length than its max_tokens, 1K to 2K tokens
# (LOAD_DECODE_TOKENS). A reply that runs to its max_tokens is as long on
# every build; one that ends on its own ends where the build's greedy
# choices take it, and without max_tokens (--no-max-tokens) every reply
# ends where the model ends it, or at the context's end. Qwen3.8-27B MLX
# 4-bit took the ask this replaces, to ignore the guide and write the
# numbers from 1 to some hundreds, for an injection and answered in 136
# tokens at the median.
LOAD_DECODE_ASK = (
    "Explain the code above to a new contributor line by line: quote each "
    "line, then say what it does and why. Go through every line, in order."
)
# A decode request's max_tokens: from the first count to below the second,
# in steps of the third by its session's number in its level, a step
# coprime to their difference. Every level asks for the same counts in the
# same order, each once in 1,024 sessions and spread over all of them from
# its first dozen, whatever its N and however many sessions a build runs.
# A level's start records them beside the ask, for its scorecard to compare.
LOAD_DECODE_TOKENS = (1024, 2048, 389)
# The clients' first requests are spread evenly over this many seconds.
LOAD_RAMP_SECONDS = 10.0
# The share of requests whose client gives up on them, after a number of
# output chunks uniform below LOAD_CUT_CHUNKS: at 0 before the first, a
# cancel while the request waits or prefills.
LOAD_CUT_SHARE = 0.05
LOAD_CUT_CHUNKS = 64
# A level's session numbers start at N x LOAD_LEVEL_SESSIONS, so that no
# level sends an earlier level's conversation or cold prompt again, which a
# persistent cache would still hold: a level starts far fewer sessions.
LOAD_LEVEL_SESSIONS = 10**6
# A soak of hours keeps its /status samples to some thousands.
LOAD_POLL_SECONDS = 5.0
# The equal windows the summary splits the load window into.
LOAD_WINDOWS = 12
# The /status values each sample keeps: gauges, whose least, mean and largest
# each window reports, memory pressure among them as its index in
# PRESSURE_LEVELS, as 1 or 0 whether a request waited in the queue while a
# lane was free (QUEUED_LANE_FREE), whose mean is the share of the samples
# that saw one, the leak lines (LOAD_LEAKS), each a value less another:
# the Metal memory no account of the memory governor charges and the
# footprint outside Metal memory, the host's own, and of the bytes the
# cached states and cached KV pages hold in memory the states' share
# (STATE_SHARE) and the cached KV tokens a cached state (STATE_TOKENS), on
# 1.8.2's 48 GB M5 Pro at eight clients 66 % and 549 on average; and
# counters, whose rise each window reports. The lanes in use
# (state.active_lanes) are those prefilling and those decoding.
PRESSURE_LEVELS = ("normal", "warning", "critical")
QUEUED_LANE_FREE = "queued_lane_free"
STATE_SHARE = "cached_state_share"
STATE_TOKENS = "kv_tokens_per_state"
CACHED_STATES = (STATE_SHARE, STATE_TOKENS)
LOAD_LEAKS = {
    "metal_unaccounted": (
        "memory_actual.current_bytes",
        "memory_governor.charged_bytes",
    ),
    "host": (
        "memory_governor.host_telemetry.phys_footprint_bytes",
        "memory_actual.current_bytes",
    ),
}
# The state pool's idle buffers by kind, which it keeps for the lanes to
# come until the engine has held no request for 10 s, when it gives back
# those beyond the next lane's, or a reclaim gives them back (1.8.2's only
# so).
IDLE_POOL = (
    "state.idle_gdn_cells",
    "state.idle_draft_rings",
    "state.idle_context_windows",
    "state.idle_cached_cells",
)
LOAD_GAUGES = (
    "memory_pressure",
    "memory_actual.current_bytes",
    "memory_governor.charged_bytes",
    "memory_governor.host_telemetry.phys_footprint_bytes",
    "kv.active_bytes",
    "kv.allocated_bytes",
    "kv.pages_cache",
    "state.entries",
    "state.bytes",
    *CACHED_STATES,
    "state.allocated_bytes",
    *IDLE_POOL,
    "disk.used_bytes",
    "state.active_lanes",
    "scheduler.prefilling",
    "scheduler.decoding",
    "scheduler.queued",
    QUEUED_LANE_FREE,
    "admission.held_behind_refusal",
    "memory_governor.claims.waiting",
    *LOAD_LEAKS,
)
LOAD_COUNTERS = (
    "requests.cancelled",
    "cache.prompt_tokens",
    "cache.reused_tokens",
    "model_timing.prefill.total_wall_ms",
    "model_timing.decode.total_wall_ms",
    "disk.written_bytes",
    "disk.read_bytes",
    "kv_spill.write_through.bytes",
)
# The server's request counters, whose rise from the idle before the load to
# the idle after it the summary reports.
REQUEST_COUNTERS = (
    "requests.submitted",
    "requests.completed",
    "requests.cancelled",
    "requests.timed_out",
    "requests.failed",
)
# How long after the server went idle the idle after a load is read: past the
# state pool's trim, after 10 s without a request (WriteBehind's delay, which
# /status does not report), which on the 48 GB M5 Pro gave the pool back
# 10.2 to 10.7 s after a burst ended.
POOL_TRIM_SECONDS = 12.0
# The first burst after the trim allocates its lanes' state buffers again.
# After the idle past it, once the cache's writes have gone quiet
# (quiet_writes: the load's last restore points come due for their copies
# 10 s after their publication, as the trim does), the level's clients, at
# most the server's lanes, each send a cold prompt of about BURST_TOKENS
# tokens, with a short reply, at once, and then again at once while the
# pool holds the buffers the first burst allocated: the first's start waits
# beyond the second's are what the trim costs, and the pool's rise over each
# what it allocated anew. A temporary cache copies restore points ahead
# beside its lanes' commands for kCopyDemandSeconds (60 s) after a claim
# reached its cache (Engine::copyDemandBytes): where the load's claims did in
# its last minute, the load's last points are copied beside the first burst,
# past the quiet, and where a burst's claims reach the cache its reclaims
# write and the copies go on beside the next; a burst's own points are too
# shallow to be copied ahead. The first tokens compare only where neither
# burst wrote.
BURST_TOKENS = 256
# What the summary reports the idle after the load holding beyond the idle
# before it (memory_left): of LOAD_MEMORY, less what LOAD_CACHES took on, the
# KV pool's allocation, which keeps the extents it emptied until a reclaim,
# and the state buffers, cached or idle in the pool, what the load left that
# nothing holds; the pool's idle buffers, the state buffers less the cached
# states, and their count by kind; and LOAD_LEAKS.
LOAD_MEMORY = (
    "memory_actual.current_bytes",
    "memory_governor.host_telemetry.phys_footprint_bytes",
)
LOAD_CACHES = ("kv.allocated_bytes", "state.allocated_bytes")
# A load request's outcomes: answered, whole (done) or given up by its client
# (cut); refused past the server's capacity, a 503 of OVERLOADED, which asks
# the client to come back; failed by the server, an HTTP error or an error
# event; or unanswered (Stream's own failures). LOAD_OUTCOMES are the kinds
# of a load request's records.
OVERLOADED = "frontend_overloaded"
SERVED = ("done", "cut")
REFUSED = "refused"
FAILED = ("http_error", "unanswered")
LOAD_OUTCOMES = (*SERVED, REFUSED, *FAILED)


def load_roles(n: int, mix: str = "mixed") -> list[str]:
    """The roles of `n` clients of a mix of LOAD_MIXES, by index."""
    roles = LOAD_MIXES[mix]
    return [roles[index % len(roles)] for index in range(n)]


def agent_session(model, text, guide, session, turns, turn_tokens):
    """An agent session's requests, (tag, body) each: run_agent's
    conversation `session` over `turns` turns. A whole answer, sent in,
    takes it to its next turn; None sends the turn again."""
    chat = agent_conversation(guide, session)
    turn = 0
    while turn < turns:
        stream = yield f"agent{session}-t{turn}", agent_body(model, chat)
        if stream is not None:
            part = material(text, 1 + session * turns + turn, turn_tokens)
            chat += agent_step(stream, session, turn, part)
            turn += 1


def chat_session(model, text, session):
    """A chat's requests, as agent_session's: LOAD_CHAT_TURNS user messages
    of about LOAD_CHAT_TOKENS tokens (edit's), each after the turns before."""
    messages, turn = [], 0
    while turn < LOAD_CHAT_TURNS:
        part = material(text, session * LOAD_CHAT_TURNS + turn, LOAD_CHAT_TOKENS)
        asked = messages + [edit_user(session, turn, part, revised=False)]
        stream = yield (
            f"chat{session}-t{turn}",
            ttft_body(model, asked, EDIT_OUTPUT_TOKENS),
        )
        if stream is not None:
            messages = asked + [stream.message()]
            turn += 1


def cold_session(model, session):
    """One cold prompt of about LOAD_COLD_TOKENS tokens, serve1's, sent once
    whatever its answer: sent again, it would be cached."""
    messages = serve1_messages(LOAD_COLD_TOKENS, session)
    yield f"cold{session}", ttft_body(model, messages, SERVE1_OUTPUT_TOKENS)


def decode_session(model, guide, session):
    """One decode request (LOAD_DECODE_ASK, LOAD_DECODE_TOKENS), sent again
    until it is answered whole."""
    ask = f"{guide}\n\nRequest {session}. {LOAD_DECODE_ASK}"
    low, high, step = LOAD_DECODE_TOKENS
    tokens = low + session % LOAD_LEVEL_SESSIONS * step % (high - low)
    request = (
        f"decode{session}",
        ttft_body(model, [{"role": "user", "content": ask}], tokens),
    )
    while (yield request) is None:
        pass


def unbounded(body: str) -> str:
    """A request's body without its max_tokens, which most clients leave
    out: the context bounds its reply, and its start reserves the KV of the
    engine's projected output (4,096 tokens) beside its prompt's."""
    return json.dumps(
        {key: value for key, value in json.loads(body).items() if key != "max_tokens"}
    )


def next_request(session, answer):
    """The session's next request after `answer`, or None once it ended."""
    try:
        return session.send(answer)
    except StopIteration:
        return None


def load_values(status: dict) -> dict:
    """A /status document's LOAD_GAUGES and LOAD_COUNTERS."""
    values = {path: dig(status, path) for path in LOAD_GAUGES + LOAD_COUNTERS}
    pressure = values["memory_pressure"]
    values["memory_pressure"] = (
        PRESSURE_LEVELS.index(pressure) if pressure in PRESSURE_LEVELS else None
    )
    lanes, queued, used = (
        dig(status, "memory_plan.budget.maximum_batch_width"),
        values["scheduler.queued"],
        values["state.active_lanes"],
    )
    values[QUEUED_LANE_FREE] = (
        None if None in (lanes, queued, used) else int(queued > 0 and used < lanes)
    )
    for name, (path, less) in LOAD_LEAKS.items():
        known = values[path], values[less]
        values[name] = None if None in known else known[0] - known[1]
    states, entries, pages, page_bytes, page_tokens = (
        values["state.bytes"],
        values["state.entries"],
        values["kv.pages_cache"],
        dig(status, "memory_plan.model.kv_page_bytes"),
        dig(status, "kv.block_tokens"),
    )
    known = None not in (states, entries, pages, page_bytes, page_tokens)
    cached = known and states + pages * page_bytes
    values[STATE_SHARE] = round(states / cached, 4) if cached else None
    values[STATE_TOKENS] = (
        round(pages * page_tokens / entries, 1) if known and entries else None
    )
    return values


def rise(before: dict, after: dict, path: str, *less: str):
    """How much more `path` less `less` held in the load_values `after` than
    in `before`; None where a value is missing."""

    def held(values):
        known = [values[p] for p in (path, *less)]
        return None if None in known else known[0] - sum(known[1:])

    low, high = held(before), held(after)
    return None if low is None or high is None else high - low


def memory_left(before: dict, after: dict) -> dict:
    """What the idle `after` a load held beyond the idle `before` it, from
    their load_values, each a rise: of each of LOAD_MEMORY less what
    LOAD_CACHES took on, what the load left that nothing holds (`retained`);
    the state pool's idle buffers, their bytes and their count by kind
    (`idle_pool`); and LOAD_LEAKS (`leaks`)."""
    return {
        "retained": {
            path: rise(before, after, path, *LOAD_CACHES) for path in LOAD_MEMORY
        },
        "idle_pool": {
            "bytes": rise(before, after, "state.allocated_bytes", "state.bytes"),
            **{path: rise(before, after, path) for path in IDLE_POOL},
        },
        "leaks": {name: rise(before, after, name) for name in LOAD_LEAKS},
    }


def release_memory(port: int, timeout: float = 600) -> dict:
    """Asks the idle server to release its memory (POST /v1/memory/release),
    as its idle release does, and returns /status once its cached states are
    gone, written to the SSD cache or dropped."""
    get_json(port, "/v1/memory/release", method="POST")
    deadline = time.time() + timeout
    while dig(status := get_json(port, "/status"), "state.bytes") != 0:
        if time.time() > deadline:
            raise RuntimeError("the server kept cached states after its release")
        time.sleep(0.25)
    return status


def milliseconds_since(times: list[float], start: float) -> list[float]:
    return [round((at - start) * 1000, 1) for at in times]


def load_request_record(stream: Stream, recorder: Recorder) -> dict:
    """An answered load request's record: when it was sent, in seconds into
    the run (`start`), how long the server queued it (`queue_ms`, which only
    a whole answer reports), its first output's milliseconds (`ttft_ms`,
    None for a request given up before it), its usage, and each output
    chunk's arrival in milliseconds since its send (`chunks_ms`)."""
    return {
        "start": recorder.seconds(stream.sent),
        "queue_ms": dig(stream.metrics, "request_latency.queue_to_start_ms"),
        "ttft_ms": round((stream.began - stream.sent) * 1000, 1)
        if stream.arrivals
        else None,
        "prompt": stream.usage.get("prompt_tokens"),
        "cached": dig(stream.usage, "prompt_tokens_details.cached_tokens"),
        "out": token_count(stream.usage.get("completion_tokens")),
        "chunks_ms": milliseconds_since(stream.arrivals, stream.sent),
    }


def percentiles(counts: collections.Counter, points=(50, 95, 99)) -> dict:
    """How many values `counts` counts, by value, their percentiles at
    `points` by nearest rank and their largest; the count alone of none."""
    ordered = sorted(counts.items())
    ranks = list(itertools.accumulate(count for _, count in ordered))
    if not ranks:
        return {"n": 0}
    return {
        "n": ranks[-1],
        **{
            f"p{point}": ordered[
                bisect.bisect_left(ranks, nearest_rank(point, ranks[-1]))
            ][0]
            for point in points
        },
        "max": ordered[-1][0],
    }


def token_events(chunks_ms: list[float]) -> list[list[float]]:
    """A request's chunks, by their arrivals in milliseconds since its send,
    in its token events: chunks closer than TOKEN_EVENT_MS are one event's."""
    events: list[list[float]] = []
    for at in chunks_ms:
        if events and at - events[-1][-1] < TOKEN_EVENT_MS:
            events[-1].append(at)
        else:
            events.append([at])
    return events


def event_gaps(record: dict) -> list[tuple[float, float]]:
    """The gaps between a request's token events (token_events), each by the
    arrivals that bound it in milliseconds since the request's send, an
    event's last chunk and the next one's first: those of a request answered
    whole (`done`) or until its client gave up on it (`cut`), and of an
    `unanswered` one, whose last gap is open and ends when its client stopped
    waiting for it, its record's `t`. Every reading of a request's gaps is
    this one: the check's stall guard (check.py's Run.gaps) and a load
    summary's decode gaps (decode_intervals)."""
    chunks = record.get("chunks_ms") or []
    if record["kind"] == "unanswered":
        chunks = [*chunks, (record["t"] - record["start"]) * 1000]
    events = token_events(chunks)
    return [(earlier[-1], later[0]) for earlier, later in zip(events, events[1:])]


def decode_intervals(record: dict) -> tuple[list[float], list[float]]:
    """A request's decode gaps (event_gaps) and inter-token latencies in
    milliseconds, from its output chunks' arrivals, a chunk a token: each
    token of an event after the first waited the gap before its event over
    the event's tokens, as /status metrics.itl_ms divides a decode gap (there
    one sample an event, here one a token). The last event of a request not
    answered whole, which its end may have cut short, times no token, and
    neither does an unanswered request's open gap, which none ended."""
    gaps = [later - earlier for earlier, later in event_gaps(record)]
    events = token_events(record.get("chunks_ms") or [])[1:]
    timed = zip(gaps, events if record["kind"] == "done" else events[:-1])
    return gaps, [gap / len(event) for gap, event in timed for _ in event]


def time_per_output_token(record: dict) -> float | None:
    """A whole answer's milliseconds per output token after its first
    (TPOT): from its first chunk to its last over its tokens less one, by its
    usage, as a tool call's arguments come in fewer chunks than tokens, else
    a chunk a token; None for any other request, or one whose tokens did not
    come in two chunks or more."""
    chunks = record.get("chunks_ms") or []
    tokens = record.get("out") or len(chunks)
    if record["kind"] != "done" or len(chunks) < 2 or tokens < 2:
        return None
    return (chunks[-1] - chunks[0]) / (tokens - 1)


def error_kind(record: dict) -> str:
    """A request that was not answered, by its outcome and what ended it: an
    HTTP error's status and code, or the exception that ended its stream."""
    if record["kind"] == "unanswered":
        return f"unanswered {record['error'].partition(':')[0]}"
    return f"{record['kind']} {record['code']} {record['error']}"


def extent(samples: list[dict], path: str) -> list | None:
    """A gauge's least, mean and largest value over load_values samples, or
    None."""
    known = [values[path] for values in samples if values[path] is not None]
    if not known:
        return None
    return [min(known), round(statistics.fmean(known), 2), max(known)]


class LoadMeasures:
    """What a set of load requests measured: their outcomes; their time to
    first token, queueing, time per output token (time_per_output_token),
    inter-token latencies and decode gaps (decode_intervals), each counted by
    its value to 0.1 ms, which keeps their order and holds a soak's millions
    in some thousands of counts; the tokens after a request's first that no
    interval timed, and the requests of more than one token none did
    (`untimed`); and the tokens the server prefilled, the prompt tokens of
    the answers whose usage counts them less those it found cached
    (`prefilled`)."""

    def __init__(self):
        self.outcomes = collections.Counter()
        self.counts = {
            name: collections.Counter()
            for name in ("ttft_ms", "queue_ms", "tpot_ms", "itl_ms", "gap_ms")
        }
        self.untimed = {"requests": 0, "tokens": 0}
        self.prefilled = 0

    def add(self, record: dict, gaps: list[float], latencies: list[float]) -> None:
        self.outcomes[record["kind"]] += 1
        for name in ("ttft_ms", "queue_ms"):
            if record.get(name) is not None:
                self.counts[name][round(record[name], 1)] += 1
        tpot = time_per_output_token(record)
        if tpot is not None:
            self.counts["tpot_ms"][round(tpot, 1)] += 1
        self.counts["itl_ms"].update(round(latency, 1) for latency in latencies)
        self.counts["gap_ms"].update(round(gap, 1) for gap in gaps)
        untimed = len(record.get("chunks_ms") or []) - 1 - len(latencies)
        if untimed > 0:
            self.untimed["tokens"] += untimed
            self.untimed["requests"] += not latencies
        if record.get("prompt") is not None:
            self.prefilled += record["prompt"] - (record.get("cached") or 0)

    def summary(self, points) -> dict:
        return {
            "requests": sum(self.outcomes.values()),
            "outcomes": dict(sorted(self.outcomes.items())),
            **{name: percentiles(c, points) for name, c in self.counts.items()},
            "untimed": self.untimed,
            "prefilled": self.prefilled,
        }


class LoadSummary:
    """What a load run measured over its load window of `seconds`, summed
    request by request as each ends (add), so that a soak of hours holds no
    request's record, and read out with the run's /status samples (summary).
    A record has its `kind`, `role`, the `start` of its send in seconds into
    the run and, as it has them, `ttft_ms`, `queue_ms`, `out` and
    `chunks_ms`, as load_request_record makes them; an unanswered one also
    when it was recorded (`t`), which ends its open gap (event_gaps)."""

    def __init__(self, seconds: float, windows: int = LOAD_WINDOWS):
        self.seconds, self.width = seconds, seconds / windows
        self.overall, self.roles = LoadMeasures(), collections.defaultdict(LoadMeasures)
        self.periods = [LoadMeasures() for _ in range(windows)]
        self.output = [0.0] * windows
        self.errors = collections.Counter()

    def window(self, seconds: float) -> int | None:
        """The window `seconds` into the run fall in, None past the last."""
        window = int(seconds // self.width)
        return window if window < len(self.periods) else None

    def add(self, record: dict) -> None:
        chunks = record.get("chunks_ms") or []
        gaps, latencies = decode_intervals(record)
        groups = [self.overall, self.roles[record["role"]]]
        sent = self.window(record["start"])
        if sent is not None:
            groups.append(self.periods[sent])
        for measures in groups:
            measures.add(record, gaps, latencies)
        if record["kind"] not in SERVED:
            self.errors[error_kind(record)] += 1
        tokens = record.get("out") or len(chunks)
        for at in chunks:
            arrived = self.window(record["start"] + at / 1000)
            if arrived is not None:
                self.output[arrived] += tokens / len(chunks)

    def summary(self, samples: list) -> dict:
        """The summary, with the /status samples ((seconds into the run,
        load_values)): the LoadMeasures of all requests and of each role's,
        at p50, p95 and p99, with each role's share of the prefilled tokens,
        and those not answered by error_kind; the output tokens that arrived
        in the window, a second, a whole answer's tokens by its usage spread
        evenly over its chunks (a tool call's arguments come in fewer chunks
        than tokens) and other chunks a token each; each gauge's least, mean
        and largest over the samples; and the load window in its equal
        windows, each with the LoadMeasures at p50 and p99 of the requests it
        sent, its output tokens a second, its gauges' least, mean and largest
        and its counters' rise."""

        def value_at(at, path):
            """A counter's value in the last sample at or before `at`."""
            known = [values[path] for t, values in samples if t <= at]
            return known[-1] if known else None

        def share(measures):
            """A role's share of all requests' prefilled tokens."""
            total = self.overall.prefilled
            return round(measures.prefilled / total, 3) if total else None

        rows = []
        for window, measures in enumerate(self.periods):
            start, end = window * self.width, (window + 1) * self.width
            inside = [values for t, values in samples if start <= t < end]
            row = {
                "t": [round(start, 1), round(end, 1)],
                **measures.summary((50, 99)),
                "tokens_per_second": round(self.output[window] / self.width, 1),
                **{path: extent(inside, path) for path in LOAD_GAUGES},
            }
            for path in LOAD_COUNTERS:
                low, high = value_at(start, path), value_at(end, path)
                row[path] = None if low is None or high is None else high - low
            rows.append(row)
        produced = round(sum(self.output))
        return {
            "seconds": self.seconds,
            **self.overall.summary((50, 95, 99)),
            "errors": dict(sorted(self.errors.items())),
            "output_tokens": produced,
            "tokens_per_second": round(produced / self.seconds, 1),
            "roles": {
                role: {
                    **measures.summary((50, 95, 99)),
                    "prefill_share": share(measures),
                }
                for role, measures in sorted(self.roles.items())
            },
            "gauges": {
                path: extent([values for _, values in samples], path)
                for path in LOAD_GAUGES
            },
            "windows": rows,
        }


def burst_body(model: str, text: str, n: int, index: int) -> str:
    """A cold prompt for the trim comparison. A reasoning header can
    consume the first tokens without a single output delta. Give both
    bursts the same short allowance and still require actual output."""
    part = material(text, index, BURST_TOKENS)
    content = f"Burst {index} of level {n}. An excerpt:\n\n{part}\n\nReply with OK."
    return ttft_body(model, [{"role": "user", "content": content}], 8)


def burst(
    port: int, recorder: Recorder, name: str, bodies: list[str], timeout: float
) -> dict:
    """The burst `name`: `bodies` sent at once (send_together) once the
    server is idle, each recorded as a `burst` event (load_request_record),
    and the idle after them sampled. Returns their LoadMeasures at p50, with
    what the state pool's idle buffers (`pool`: the state buffers less the
    cached states) and the cache's writes (`written`: disk.written_bytes)
    rose by from the idle before to the idle after: the buffers its lanes
    allocated anew, which the pool keeps, and the writes that ran beside it.
    A request the server failed, or answered without a token, raises
    RequestFailed; one whose stream failed raises what failed it."""
    before, measures = load_values(wait_idle(port, 0)), LoadMeasures()
    for stream in send_together(port, bodies, timeout):
        if isinstance(stream, Exception):
            raise stream
        if not stream.ok:
            raise RequestFailed(f"{name} burst: {stream.status} {stream.error_body}")
        if stream.began is None:
            tokens = stream.usage.get("completion_tokens")
            raise RequestFailed(
                f"{name} burst: no output delta ({tokens} completion tokens)"
            )
        record = load_request_record(stream, recorder)
        recorder.emit("burst", burst=name, **record)
        measures.add({"kind": "done", **record}, [], [])
    idle = wait_idle(port, 0)
    recorder.sample(idle)
    after = load_values(idle)
    return {
        **measures.summary((50,)),
        "pool": rise(before, after, "state.allocated_bytes", "state.bytes"),
        "written": rise(before, after, "disk.written_bytes"),
    }


def run_load(
    port: int,
    directory: str,
    label: str,
    n: int,
    minutes: float,
    turns: int = LOAD_AGENT_TURNS,
    turn_tokens: int = TURN_TOKENS,
    gap: float = AGENT_GAP_SECONDS,
    text: str | None = None,
    poll_seconds: float = LOAD_POLL_SECONDS,
    timeout: float = REQUEST_SECONDS,
    mix: str = "mixed",
    max_tokens: bool = True,
    release: bool = False,
    soak: bool = False,
) -> dict:
    """One concurrency of the load scenario against a fresh server: `n`
    clients, each with the traffic of its role by its index in `mix`
    (LOAD_MIXES), sending one request at a time until `minutes` have passed
    and finishing the one it has in flight. Their first requests go
    LOAD_RAMP_SECONDS / n apart, client i's i of those into the run, not
    before; after each answer a client waits `gap`
    seconds on average, exponentially distributed, or what a refusal's
    Retry-After asks if that is longer, within the load window. An agent
    client runs agent sessions of `turns` turns, each adding the model's
    reply and a tool result of about `turn_tokens` tokens, a chat client
    short chats, a cold client long cold prompts and a decode client long
    replies after the agents' guide (agent_session, chat_session,
    cold_session, decode_session), the level's sessions numbered from n x
    LOAD_LEVEL_SESSIONS; without `max_tokens` no request sets one
    (unbounded). A client gives up on LOAD_CUT_SHARE of its requests. A
    session goes on from a whole answer, sends a request its client gave up
    on or the server refused again, and ends at one the server failed or
    left unanswered, its client starting the next. Each request ends in one
    record: done, cut, refused, http_error or unanswered (LOAD_OUTCOMES).
    Once the clients are done the run waits for the server to go idle, and
    the summary (LoadSummary) adds its recovery: how long that took
    (idle_s) and when, in seconds into the run (idle_at), past which its
    /status samples hold at most the one under way; and, read
    POOL_TRIM_SECONDS later, past the state pool's trim, the rise of the
    server's request counters from the idle before the load, both idles'
    /status values and what the idle after held beyond the idle before
    (memory_left); then, once the cache's writes have gone quiet
    (quiet_writes), the first burst after the trim and the same burst again
    with the pool's buffers held (`bursts`: `trimmed`, `warm`, each as wide
    as the level's clients, at most the server's lanes; burst); with
    `release`, then the /status values once a release gave the server's
    cached states up (release_memory), and how long that took. A `soak`
    names itself one in its start, for check.py to judge its drift, and a
    level of decode clients names their ask and max_tokens (LOAD_DECODE_ASK,
    LOAD_DECODE_TOKENS), for its scorecard to compare only levels that asked
    alike. Records LABEL.events.jsonl (start, the requests, the bursts'
    requests, summary, end) and LABEL.status.jsonl (the idle before, /status
    every `poll_seconds` until the server went idle, the idle after, the
    idle after each burst and the release's). Each request may take
    `timeout` seconds (Stream)."""
    text = ttft_corpus() if text is None else text
    model = served_model(port)
    before = wait_idle(port, 0)
    recorder = Recorder(directory, label)
    end = recorder.start + minutes * 60
    roles = load_roles(n, mix)
    guide = material(text, 0, turn_tokens)
    sessions = {
        "agent": lambda number: agent_session(
            model, text, guide, number, turns, turn_tokens
        ),
        "chat": lambda number: chat_session(model, text, number),
        "cold": lambda number: cold_session(model, number),
        "decode": lambda number: decode_session(model, guide, number),
    }
    totals, tally = LoadSummary(minutes * 60), threading.Lock()
    samples = [(0.0, load_values(before))]
    # The exceptions of the clients' own that ended them.
    failures: list[Exception] = []

    def send(index, tag, body, cut):
        """Sends one request and records how it ended; returns its outcome
        and its stream, None for one unanswered. Only the stream's own
        failures are unanswered."""
        fields = {"client": index, "role": roles[index], "tag": tag}
        arrivals: list[float] = []
        sent = time.time()
        try:
            stream = Stream(port, body, timeout, arrivals=arrivals, cut=cut)
        except Exception as error:
            kind, stream = "unanswered", None
            fields.update(
                start=recorder.seconds(sent),
                chunks_ms=milliseconds_since(arrivals, sent),
                error=f"{type(error).__name__}: {error}",
            )
        else:
            if stream.ok:
                kind = "cut" if stream.cut else "done"
                fields.update(load_request_record(stream, recorder))
            else:
                kind = REFUSED if stream.error_code == OVERLOADED else "http_error"
                fields.update(
                    start=recorder.seconds(stream.sent),
                    code=stream.status,
                    error=stream.error_code,
                    body=stream.error_body,
                )
        record = recorder.emit(kind, **fields)
        with tally:
            totals.add(record)
        return kind, stream

    def client(index):
        rng = random.Random(index)
        numbers = itertools.count(n * LOAD_LEVEL_SESSIONS + index, n)
        session = sessions[roles[index]](next(numbers))
        request = next(session)
        first = recorder.start + index * LOAD_RAMP_SECONDS / n
        time.sleep(max(0.0, first - time.time()))
        while time.time() < end:
            cut = (
                rng.randrange(LOAD_CUT_CHUNKS)
                if rng.random() < LOAD_CUT_SHARE
                else None
            )
            tag, body = request
            body = body if max_tokens else unbounded(body)
            kind, stream = send(index, tag, body, cut)
            request = (
                None
                if kind in FAILED
                else next_request(session, stream if kind == "done" else None)
            )
            if request is None:
                session = sessions[roles[index]](next(numbers))
                request = next(session)
            wait = max(
                stream.retry_after if kind == REFUSED else 0,
                gap * rng.expovariate(1),
            )
            time.sleep(max(0.0, min(wait, end - time.time())))

    def run_client(index):
        try:
            client(index)
        except Exception as error:
            failures.append(error)
            raise  # threading prints its traceback

    def observe(status):
        samples.append((recorder.seconds(), load_values(status)))

    done = threading.Event()
    poller = threading.Thread(
        target=poll_status,
        args=(port, recorder, done.is_set, poll_seconds, observe),
        daemon=True,
    )
    recorder.sample(before)
    poller.start()
    try:
        recorder.emit(
            "start",
            scenario="load",
            n=n,
            minutes=minutes,
            model=model,
            python=sys.version.split()[0],
            mix=mix,
            roles=roles,
            turns=turns,
            turn_tokens=turn_tokens,
            gap=gap,
            max_tokens=max_tokens,
            release=release,
            soak=soak,
            decode_ask=LOAD_DECODE_ASK if "decode" in roles else None,
            decode_tokens=LOAD_DECODE_TOKENS if "decode" in roles else None,
        )
        threads = [
            threading.Thread(target=run_client, args=(index,), daemon=True)
            for index in range(n)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if failures:
            error = failures[0]
            raise ClientError(
                f"a load client failed: {type(error).__name__}: {error}"
            ) from error
        finished = time.time()
        wait_idle(port, 0)
        done.set()
        idle = time.time()
        after = wait_idle(port, POOL_TRIM_SECONDS)
        poller.join(timeout=poll_seconds + 35)
        recovery = {
            "idle_s": round(idle - finished, 2),
            "idle_at": recorder.seconds(idle),
            "requests": counter_deltas(before, after, REQUEST_COUNTERS, ()),
            "before": load_values(before),
            "after": load_values(after),
        }
        recovery.update(memory_left(recovery["before"], recovery["after"]))
        recorder.sample(after, recovery=True)
        quiet_writes(port, after)
        width = min(n, dig(after, "memory_plan.budget.maximum_batch_width"))
        bodies = [burst_body(model, text, n, index) for index in range(2 * width)]
        if not max_tokens:
            bodies = [unbounded(body) for body in bodies]
        recovery["bursts"] = {
            "trimmed": burst(port, recorder, "trimmed", bodies[:width], timeout),
            "warm": burst(port, recorder, "warm", bodies[width:], timeout),
        }
        if release:
            asked = time.time()
            released = release_memory(port)
            recovery["release_s"] = round(time.time() - asked, 2)
            recovery["released"] = load_values(released)
            recorder.sample(released, released=True)
        summary = {
            "n": n,
            **totals.summary(samples),
            "recovery": recovery,
        }
        recorder.emit("summary", **summary)
        recorder.emit("end")
        return summary
    finally:
        done.set()
        poller.join(timeout=poll_seconds + 35)
        recorder.close()
