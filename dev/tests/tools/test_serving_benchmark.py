import contextlib
import http.client
import http.server
import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import zlib
from pathlib import Path
from unittest import mock

from dev.benchmarks.serving import check, clients, run

MIB = 1 << 20


def synthetic_corpus() -> str:
    return "\n".join(
        f"line {i}: " + "abcdefghij"[i % 10] * (i % 53) for i in range(40000)
    )


def write_jsonl(path: Path, records) -> None:
    path.write_text("".join(json.dumps(record) + "\n" for record in records))


def nested(document, fields):
    """`document` with each of `fields` at its path, "__" for "."."""
    for path, value in fields.items():
        node = document
        *parents, last = path.split("__")
        for key in parents:
            node = node.setdefault(key, {})
        node[last] = value
    return document


def status(t, **fields):
    healthy = {
        "scheduler": {"prefill_rows": 0, "prefill_batches": 0},
        "metrics": {"decode_output_tokens": 0, "metal_failures": 0},
        "metal": {"healthy": True},
        "requests": {"failed": 0},
        "thermal_state": "nominal",
        "memory_pressure": "normal",
        "transport": {"restarts": 0},
    }
    return {"t": t, "status": nested(healthy, fields)}


class FilesCase(unittest.TestCase):
    """Runs whose files lie in a directory of the test's own."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def records(self, label, kind=None, stream="events"):
        lines = (self.directory / f"{label}.{stream}.jsonl").read_text().splitlines()
        records = map(json.loads, lines)
        return [each for each in records if kind is None or each["kind"] == kind]

    def complete(self, label, scenario, events=None, samples=(), **meta):
        """Run `label` with the files that end it, over `events` and `samples` if given."""
        if events is not None:
            write_jsonl(self.directory / f"{label}.events.jsonl", events)
            write_jsonl(self.directory / f"{label}.status.jsonl", samples)
        (self.directory / f"{label}.out").write_text("DONE\n")
        meta = {"scenario": scenario, "build_id": "b1", **meta}
        (self.directory / f"{label}.meta.json").write_text(json.dumps(meta))
        return check.Run(self.directory, label)

    def churned(self, label, done, samples, events=(), **meta):
        """A complete churn run: done records (tag, start, t) and `events`."""
        events = [{"kind": "done", "out": 100, **record} for record in done] + [
            *events,
            {"kind": "end", "t": 960},
        ]
        scenario = meta.pop("scenario", "churn")
        return self.complete(label, scenario, events, samples, **meta)


def level_parts(directory: Path, label: str) -> list[dict]:
    """The parts of a ttft or load run's meta, of its LABEL-nN files."""
    return [
        {"label": path.name.removesuffix(".events.jsonl"), "stop": check.CLEAN_STOP}
        for path in sorted(directory.glob(f"{label}-n[0-9]*.events.jsonl"))
    ]


class ClientRequestTests(FilesCase):
    def test_idle_is_no_request_and_no_owed_memory(self):
        # Restore points waiting for a copy are idle.
        idle = {
            "requests": {"submitted": 3, "completed": 2, "timed_out": 1},
            "disk": {"write_behind": {"waiting": 3}},
        }
        self.assertFalse(clients.busy(idle))
        for busy in (
            {"memory_governor": {"owed": {"transfers": 1}}},
            {"requests": {"submitted": 3, "completed": 2}},
        ):
            self.assertTrue(clients.busy({**idle, **busy}))

    def test_serve1_samples_its_idle_status_and_fails_on_an_error(self):
        # One /status before each request and one after the last: G8 sees a restart.
        statuses = iter({"n": i} for i in range(10))

        def stream(port, body, timeout):
            bad = "Log s2048" in body
            return mock.Mock(
                sent=0.0,
                began=0.5,
                arrivals=[0.5, 0.6, 0.7],
                error_body="",
                status=500 if bad else 200,
                ok=not bad,
                usage={"completion_tokens": 3, "prompt_tokens": 300},
            )

        def sampled(label):
            return [s["status"]["n"] for s in self.records(label, stream="status")]

        with mock.patch.multiple(
            clients,
            served_model=lambda port: "m",
            wait_idle=lambda port, settle: next(statuses),
            Stream=stream,
        ):
            clients.run_serve1(1, self.directory, "ok", samples=2, sizes=(300,))
            self.assertEqual(sampled("ok"), [0, 1, 2])
            with self.assertRaisesRegex(clients.RequestFailed, "serve1 2048: 500"):
                clients.run_serve1(
                    1, self.directory, "bad", samples=1, sizes=(300, 2048)
                )
            self.assertEqual(sampled("bad"), [3, 4])


# A request that fails after its stream began, as server/dialects/openai.py writes it.
FAILED_EVENT = {
    "error": {
        "message": "internal server error",
        "type": "server_error",
        "code": "internal_server_error",
    }
}
KEEPALIVE = object()
# The server closes the connection there, before the stream's end.
CLOSE = object()


def content_event(text):
    return {"choices": [{"index": 0, "delta": {"content": text}}]}


def reasoning_event(text):
    return {"choices": [{"index": 0, "delta": {"reasoning_content": text}}]}


def call_events(call_id, name, arguments):
    """A tool call as server.py streams it, its arguments in two pieces."""

    def delta(call):
        return {
            "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, **call}]}}]
        }

    half = len(arguments) // 2
    return [
        delta({"id": call_id, "type": "function", "function": {"name": name}}),
        delta({"function": {"arguments": arguments[:half]}}),
        delta({"function": {"arguments": arguments[half:]}}),
    ]


def usage_event(prompt, cached, out=20, deduplicated=0):
    return {
        "choices": [],
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": out,
            "prompt_tokens_details": {"cached_tokens": cached},
            "completion_tokens_details": {"reasoning_tokens": 5},
        },
        "metrics": {
            "cache": {"status": "hit", "deduplicated_tokens": deduplicated},
            "prefill": {"tokens": prompt - cached},
        },
    }


def keepalives_forever():
    while True:
        yield KEEPALIVE


def finished(target, seconds=30):
    """target()'s outcome: "returned", "raised" or "running", and its value."""
    outcome = ["running", None]

    def call():
        try:
            outcome[:] = ["returned", target()]
        except Exception as error:
            outcome[:] = ["raised", error]

    thread = threading.Thread(target=call, daemon=True)
    thread.start()
    thread.join(seconds)
    return tuple(outcome)


class FakeTemplate:
    """A line a message, `tokens` of its hash but in the first `free` lines."""

    def __init__(self, tokens=1, free=0):
        self.tokens, self.free = tokens, free

    def render(self, text):
        messages = json.loads(text)["messages"]
        lines = []
        for index, message in enumerate(messages):
            if message["role"] == "assistant" and any(
                later["role"] == "user" for later in messages[index + 1 :]
            ):
                message = {k: v for k, v in message.items() if k != "reasoning_content"}
            lines.append(json.dumps(message, sort_keys=True))
        return "\n".join(lines)

    def tokenize(self, text):
        lines = text.split("\n")[self.free :]
        return [zlib.crc32(line.encode()) for line in lines for _ in range(self.tokens)]


class StreamingServer:
    """Streams answer(body)'s events as server.py does, or `dropped` or `refused`."""

    def __init__(
        self,
        answer,
        status=dict,
        dropped=lambda body: False,
        refused=lambda body: None,
        release=dict,
        template=None,
    ):
        template = template or FakeTemplate()

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def close(self):
                self.connection.shutdown(socket.SHUT_RDWR)
                self.close_connection = True

            def send_json(self, document):
                data = json.dumps(document).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                models = {"data": [{"id": "m"}]}
                self.send_json(models if self.path == "/v1/models" else status())

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"])).decode()
                if self.path == "/v1/memory/release":
                    self.send_json(release())
                    return
                if self.path == "/apply-template":
                    self.send_json({"prompt": template.render(body)})
                    return
                if self.path == "/tokenize":
                    content = json.loads(body)["content"]
                    self.send_json({"tokens": template.tokenize(content)})
                    return
                if dropped(body):
                    self.close()
                    return
                code = refused(body)
                if code:
                    error = {"message": code, "type": "server_error", "code": code}
                    data = json.dumps({"error": error}).encode()
                    self.send_response(503)
                    self.send_header("Retry-After", "1")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                role = {"choices": [{"index": 0, "delta": {"role": "assistant"}}]}
                try:
                    self.wfile.write(f"data: {json.dumps(role)}\n\n".encode())
                    for event in answer(body):
                        if event is CLOSE:
                            self.close()
                            return
                        if event is KEEPALIVE:
                            time.sleep(0.05)
                            self.wfile.write(b": splash-keepalive\n\n")
                        else:
                            self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass  # the client ended the request

        class Server(http.server.ThreadingHTTPServer):
            # macOS resets a connection past the queue, which is 5 by default.
            request_queue_size = 64

        self.server = Server(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


class FakeCachingServer:
    """Answers with reasoning, a sentence and, where calls(number) holds, a call."""

    def __init__(self, requests=0, late=0, calls=lambda number: True):
        self.lock = threading.Lock()
        self.bodies: list[dict] = []
        self.requests, self.late, self.calls = requests, late, calls
        self.reads_after = 0
        self.template = FakeTemplate(tokens=1000, free=1)

    def answer(self, text):
        body = json.loads(text)
        with self.lock:
            self.bodies.append(body)
            number = len(self.bodies)
        prompt = 1000 * (len(body["messages"]) - 1)
        call = call_events(f"call_{number}", "read_file", '{"part": %d}' % number)
        return [
            reasoning_event(f"Thought {number}."),
            content_event(f"Reply {number}."),
            *(call if self.calls(number) else []),
            usage_event(prompt, prompt - 1000, deduplicated=32),
        ]

    def status(self):
        with self.lock:
            answered = len(self.bodies)
            if self.requests and answered == self.requests:
                self.reads_after += 1
            late = min(self.late, max(0, self.reads_after - 1))
        return {
            "requests": {"submitted": answered, "completed": answered},
            "disk": {
                "written_bytes": (10 * answered + late) * MIB,
                "written_by": {
                    "states": (8 * answered + late) * MIB,
                    "kv_copies": 2 * answered * MIB,
                },
                "kv_copies": 2 * answered,
                "write_behind": {"waiting": 0, "durable": answered, "unneeded": 0},
            },
            "state": {"offloads": answered + late, "disk_hits": answered // 2},
            "cache": {"lost_state_misses": 0},
        }

    def of(self, conversation, marker="Task"):
        """The messages of each request of one conversation, in order."""
        return [
            body["messages"]
            for body in self.bodies
            if any(
                f"{marker} {conversation}" in message["content"][:40]
                for message in body["messages"]
                if message["role"] == "user"
            )
        ]


class ServedCase(FilesCase):
    """Scenarios run against a StreamingServer."""

    def churn(self, label, answer, dropped=lambda body: False, timeout=30):
        """The outcome of a churn run of 0.01 min on four lanes, cut short."""
        lanes, sleep = (
            nested({}, {"memory_plan__budget__maximum_batch_width": 4}),
            time.sleep,
        )
        with (
            StreamingServer(answer, status=lambda: lanes, dropped=dropped) as fake,
            mock.patch.object(clients, "CHURN_STAGGER_SECONDS", 0),
            mock.patch.object(time, "sleep", lambda seconds: sleep(min(seconds, 0.3))),
        ):
            return finished(
                lambda: clients.run_churn(
                    fake.port,
                    self.directory,
                    label,
                    0.01,
                    [0, 1, 2],
                    poll_seconds=0.05,
                    timeout=timeout,
                )
            )

    def ttft(self, answer, rounds=1, status=dict):
        """A ttft run of N=2: its outcome."""
        with StreamingServer(answer, status) as fake:
            return finished(
                lambda: clients.run_ttft(
                    fake.port,
                    self.directory,
                    "t-n2",
                    2,
                    rounds=rounds,
                    settle=0,
                    poll_seconds=0.02,
                    text=synthetic_corpus(),
                )
            )


class ErrorEventTests(ServedCase):
    """A 200 that ends with an error event is recorded as failed."""

    def test_churn_records_an_http_error(self):
        def failing(body):
            time.sleep(0.1)
            return [FAILED_EVENT]

        self.assertEqual(self.churn("c", failing), ("returned", None))
        self.assertFalse(self.records("c", "done"))
        errors = self.records("c", "http_error")
        self.assertGreaterEqual(len(errors), 3)
        self.assertEqual({e["code"] for e in errors}, {200})
        self.assertIn("internal_server_error", errors[0]["body"])
        self.assertEqual(len(check.Run(self.directory, "c").errors), len(errors))

    def test_ttft_fails_the_round(self):
        def answer(body):
            if "Round 0." in body and "Conversation 2.1." in body:
                return [FAILED_EVENT]
            return [content_event("OK"), usage_event(2000, 1900, out=1)]

        self.assertEqual(self.ttft(answer)[1]["rounds"], 0)
        (failed,) = self.records("t-n2", "round_failed")
        (failure,) = failed["failures"]
        self.assertRegex(failure, "^200 .*internal_server_error")

    def test_serve1_and_warm_end_on_it(self):
        with StreamingServer(lambda body: [content_event("1"), FAILED_EVENT]) as fake:
            with self.assertRaisesRegex(
                clients.RequestFailed, "serve1 300: 200 .*internal_server_error"
            ):
                clients.run_serve1(
                    fake.port, self.directory, "s", samples=1, settle=0, sizes=(300,)
                )

        def answer(body):
            return [FAILED_EVENT] if "Note 0:" in body else [content_event("OK")]

        with StreamingServer(answer) as fake:
            with self.assertRaisesRegex(
                clients.RequestFailed, "warm 300 suffix 0: 200 .*internal_server_error"
            ):
                clients.run_warm(fake.port, self.directory, "w", [300], 0, settle=0)


class TtftRoundTests(ServedCase):
    def test_a_reply_of_reasoning_alone_begins_with_it(self):
        # Flint and Inkling reason with thinking off too.
        def answer(body):
            yield reasoning_event("Hm")
            time.sleep(0.2)
            yield usage_event(100, 0)

        with StreamingServer(answer) as fake:
            stream = clients.Stream(fake.port, "{}")
        with contextlib.closing(clients.Recorder(self.directory, "r")) as recorder:
            record = clients.ttft_request_record(stream, recorder)
        self.assertLess(record["ttft_ms"], record["total_ms"] - 150)

    def test_each_round_records_the_largest_memory_claims_it_saw(self):
        # In round 0 the second start waits 0.3 s for memory.
        none = {"waiting": 0, "bytes": 0, "oldest_ms": 0}
        most = {"waiting": 1, "bytes": 3 << 30, "oldest_ms": 250}
        claims = dict(none)

        def answer(body):
            if "Round 0." in body and "Conversation 2.1." in body:
                claims.update(most)
                time.sleep(0.3)
                claims.update(none)
            return [content_event("OK"), usage_event(2000, 1900, out=1)]

        for served, expected in (
            (lambda: {"memory_governor": {"claims": dict(claims)}}, [most, none]),
            (dict, [None, None]),
        ):
            outcome, _ = self.ttft(answer, rounds=2, status=served)
            self.assertEqual(outcome, "returned")
            rounds = self.records("t-n2", "round")
            self.assertEqual([r["memory_governor.claims"] for r in rounds], expected)


class UnansweredTests(ServedCase):
    """Without a whole answer it is the server's failure (G8)."""

    def churned_answers(self, label, answer, dropped=lambda body: False, timeout=30):
        """The unanswered and the answered requests, by tag, and G8's failures."""
        outcome = self.churn(label, answer, dropped, timeout)
        self.assertEqual(outcome, ("returned", None))
        result = check.check_run(self.complete(label, "churn"))
        return (
            {e["tag"]: e for e in self.records(label, "unanswered")},
            {e["tag"] for e in self.records(label, "done")},
            "\n".join(f for f in result["failures"] if f.startswith("G8")),
        )

    def test_churn_records_requests_the_server_keeps_open(self):
        # Each record keeps its request's chunk times, for its gaps.
        def answer(body):
            if "Log 1-" in body:
                yield from keepalives_forever()
            if "Log 2-" in body:
                yield content_event("1")
                yield from keepalives_forever()
            time.sleep(0.2)
            yield from (content_event("1"), content_event("2"))
            yield usage_event(9000, 0, out=2)

        unanswered, done, g8 = self.churned_answers("c", answer, timeout=1)
        self.assertEqual(
            {tag: len(e["chunks_ms"]) for tag, e in unanswered.items()},
            {"w1-r1": 0, "w2-r1": 1},
        )
        self.assertLess(unanswered["w2-r1"]["chunks_ms"][0], 1000)
        self.assertEqual({tag.split("-")[0] for tag in done}, {"w0"})
        self.assertTrue(g8.startswith("G8: 2 requests unanswered at the client: "))
        for tag, record in unanswered.items():
            self.assertTrue(record["error"].startswith("Deadline: "))
            self.assertIn(f"{tag} (Deadline: ", g8)

    def test_churn_records_requests_whose_connection_closed(self):
        # w1's connection closes before any response, or after five tokens.
        tokens = [content_event(f"{i}\n") for i in range(30)]

        def answer(body):
            if "Log 1-2:" in body:
                return [*tokens[:5], CLOSE]
            return [*tokens, usage_event(100, 0, out=30)]

        for name, dropped, error in (
            ("no-response", lambda body: "Log 1-2:" in body, "RemoteDisconnected: "),
            (
                "cut",
                lambda body: False,
                "ConnectionError: the stream ended before its data: [DONE]",
            ),
        ):
            with self.subTest(name):
                unanswered, done, g8 = self.churned_answers(name, answer, dropped)
                self.assertEqual(set(unanswered), {"w1-r2"})
                self.assertTrue(unanswered["w1-r2"]["error"].startswith(error))
                self.assertLessEqual({"w1-r1", "w0-r2"}, done)
                self.assertIn(
                    f"G8: 1 requests unanswered at the client: w1-r2 ({error}", g8
                )

    def test_a_clients_own_exception_is_not_an_unanswered_request(self):
        # The worker ends with a traceback, and the run as the client's failure.
        def answer(body):
            return [content_event("1"), content_event("2"), usage_event(100, 0, out=2)]

        for patched in ("chat_body", "token_count"):
            with (
                self.subTest(patched),
                mock.patch.object(clients, patched, side_effect=ValueError("bug")),
                mock.patch.object(threading, "excepthook") as excepthook,
            ):
                outcome, error = self.churn(patched, answer)
                self.assertEqual(outcome, "raised")
                self.assertIsInstance(error, clients.ClientError)
                self.assertEqual(str(error), "a client failed: ValueError: bug")
                self.assertEqual(
                    [call.args[0].exc_type for call in excepthook.call_args_list],
                    [ValueError] * clients.CHURN_WORKERS,
                )
                kinds = {e["kind"] for e in self.records(patched)}
                self.assertFalse(kinds & {"done", "unanswered"}, kinds)

    def test_a_sender_that_cannot_connect_fails_alone(self):
        # At N=2 one sender of a round cannot connect, and the round says why.
        connect, lock = http.client.HTTPConnection.connect, threading.Lock()
        refused = []

        def refuse_one_sender(connection):
            with lock:
                sender = threading.current_thread().name.endswith("(send)")
                if sender and not refused:
                    refused.append(sender)
                    raise ConnectionRefusedError(61, "Connection refused")
            return connect(connection)

        with mock.patch.object(
            http.client.HTTPConnection, "connect", refuse_one_sender
        ):
            outcome, summary = self.ttft(
                lambda body: [content_event("OK"), usage_event(2000, 0, out=1)]
            )
        self.assertEqual((outcome, summary["rounds"]), ("returned", 0))
        (failed,) = self.records("t-n2", "round_failed")
        (failure,) = failed["failures"]
        self.assertIn("Connection refused", failure)


def store(t, size):
    """A sample whose only account, the experts', holds `size` bytes."""
    return status(
        t,
        memory_governor__accounts=[{"name": "experts", "current_bytes": size}],
        memory_governor__charged_bytes=size,
    )


class CheckTests(FilesCase):
    def served(self, label="r", gaps=(0.05,) * 20, samples=None, ttft=1.0, **files):
        """A churn run whose workers' token events came `gaps` seconds apart."""
        chunks = [0.0]
        for gap in gaps:
            chunks.append(chunks[-1] + gap * 1000)
        done = [
            {
                "tag": f"w{w}-r1",
                "start": 10.0,
                "t": 11.0 + chunks[-1] / 1000,
                "ttft": ttft,
                "decode_tps": 20.0,
                "chunks_ms": chunks,
            }
            for w in range(clients.CHURN_WORKERS)
        ]
        samples = samples or [status(t) for t in range(0, 961, 60)]
        return self.churned(label, done, samples, **files)

    def abba(self, name="round", scenario="churn", events=None, **served):
        """Four rounds of builds a and b, each of `events` if given."""
        runs = []
        for i, build in enumerate("abba"):
            run = self.served(f"{name}{i}", build_id=build, scenario=scenario, **served)
            if events is not None:
                run.done, run.events = [], [dict(event) for event in events]
            runs.append(run)
        return runs

    def failures(self, run, gate):
        return [f for f in check.check_run(run)["failures"] if f.startswith(gate)]

    def test_a_healthy_run_passes(self):
        result = check.check_run(self.served(), minutes=15, build="b1")
        self.assertEqual(result["invalid"] + result["failures"], [])

    def test_g4_fails_a_freeze_and_frequent_stalls(self):
        # A request the client stopped waiting for 11 s after its last token.
        gone = {
            "kind": "unanswered",
            "tag": "w0-r2",
            "start": 40.0,
            "t": 52.0,
            "chunks_ms": [0, 50, 1000],
            "error": "Deadline: a request still streaming",
        }
        for name, files in (
            ("freeze", dict(gaps=(0.05,) * 500 + (12,))),
            ("open", dict(gaps=(0.05,) * 500, events=[gone])),
            ("p99", dict(gaps=(0.05,) * 90 + (6,) * 10)),
            # Chunks of one token event do not dilute the p99 of the gaps.
            ("events", dict(gaps=(0.001,) * 2000 + (0.05,) * 90 + (6,) * 10)),
        ):
            with self.subTest(name):
                self.assertTrue(self.failures(self.served(name, **files), "G4"))
        stalled = check.check_run(self.served("stall", gaps=(0.05,) * 200 + (3,)))
        self.assertEqual(stalled["failures"], [])
        self.assertTrue(any("gap of 3.00 s" in note for note in stalled["notes"]))

    def test_a_servers_own_failures_fail_the_run(self):
        restarted = status(60, transport__restarts=1)
        for name, gate, samples in (
            ("restart", "G8", [status(0), restarted]),
            ("restart before first sample", "G8", [restarted, restarted]),
            ("failed", "G8", [status(0), status(60, requests__failed=1)]),
            ("metal", "G8", [status(0), status(60, metal__healthy=False)]),
            ("tick", "G8", [status(0), status(60, loop__max_tick_ms=6000)]),
            # 30 s into its resource wait limit: nothing ahead of it worked.
            (
                "starved",
                "G9",
                [
                    store(0, 8),
                    status(
                        60,
                        memory_governor__claims__oldest_ms=30_000,
                        admission__stalled_wait_ms=30_000,
                    ),
                ],
            ),
            (
                "unsummed",
                "G9",
                [
                    store(0, 8),
                    nested(store(60, 8), {"status__memory_governor__charged_bytes": 9}),
                ],
            ),
            (
                "owed",
                "G9",
                [store(0, 8), status(60, memory_governor__owed__bytes=4096)],
            ),
        ):
            with self.subTest(name):
                self.assertTrue(self.failures(self.served(name, samples=samples), gate))
        exited = self.served("exited", failure="server", error="exited")
        (self.directory / "exited.out").write_text("")
        result = check.check_run(exited)
        self.assertEqual(result["invalid"], [])
        self.assertIn("G8: exited", result["failures"])

    def test_g9_reports_a_wait_behind_progress_and_fails_nothing(self):
        # The limit restarts whenever a lane works.
        samples = [store(0, 8), status(90, admission__stalled_wait_ms=0)]
        samples[1:1] = [
            status(
                t,
                memory_governor__claims__oldest_ms=oldest,
                admission__stalled_wait_ms=stalled,
            )
            for t, oldest, stalled in ((30, 20_000, 1_500), (60, 45_000, 2_000))
        ]
        run = self.served("behind", samples=samples)
        self.assertFalse(self.failures(run, "G9"))
        self.assertIn(
            "G9: the longest wait for memory 45000 ms", check.check_run(run)["notes"]
        )

    def test_the_estimates_scheduler_is_the_engines(self):
        # first_token_waits models Scheduler.hpp and ExecutionGeometry.h.
        root = Path(__file__).resolve().parents[3]
        geometry = (root / "runtime/metal/abi/ExecutionGeometry.h").read_text()
        scheduler = (root / "runtime/engine/Scheduler.hpp").read_text()

        def value(pattern, source):
            (found,) = re.findall(pattern, source)
            return float(found.replace("'", ""))

        self.assertEqual(
            (
                value(r"#define SPLASH_PREFILL_TOKEN_BUDGET (\d+)u", geometry),
                value(r"#define SPLASH_DEFAULT_LANES (\d+)u", geometry),
                value(r"kOvertakeLanes = (\d+);", scheduler),
                value(r"kMostOvertakenMilliseconds = ([\d']+\.\d+);", scheduler) / 1000,
                value(r"double decodeShare = ([\d.]+);", scheduler),
                value(r"double longPromptShare = ([\d.]+);", scheduler),
            ),
            (
                check.CHUNK_TOKENS,
                check.DEFAULT_LANES,
                check.OVERTAKE_LANES,
                check.MOST_OVERTAKEN_S,
                check.DECODE_SHARE,
                check.LONG_PROMPT_SHARE,
            ),
        )

    def requested(self, name, records, lanes=4, **fields):
        """How long the work ahead of each of `records` takes, by check's estimate."""
        samples = [
            status(t, memory_plan__budget__maximum_batch_width=lanes, **fields)
            for t in range(0, 961, 60)
        ]
        names = ("tag", "start", "t", "ttft", "prompt", "cached")
        done = [dict(zip(names, record)) for record in records]
        run = self.churned(name, done, samples if lanes else [])
        waits = check.first_token_waits(run)
        return run, {record["tag"]: seconds for record, seconds in waits}

    def test_a_clients_own_last_request_is_not_in_flight(self):
        # Times round to 0.1 s; without lanes in /status the engine's four count.
        for name, lanes, fields, tokens, overtake in (
            ("long", 4, {}, 9000, 120),
            ("turn", 4, {}, 1000, 54),
            ("turn unsampled", None, {}, 1000, 54),
            ("turn eight", 8, {}, 1000, 120),
            ("cached", 4, {}, 20, 2.25),
            ("cached sixty-four", 64, {}, 20, 5.25),
            (
                "cached short",
                4,
                {"scheduler__decode_gap_target_ms": 250},
                20,
                3 * 20 / (9020 / 180.0),
            ),
        ):
            with self.subTest(name):
                run, waits = self.requested(
                    name,
                    [
                        ("w0-r1", 0.0, 90.04, 15.0, 9000, 0),
                        ("w0-r2", 90.0, 180.0, 15.0, 9000, 9000 - tokens),
                    ],
                    lanes,
                    **fields,
                )
                rate = (9000 + tokens) / 180.0
                self.assertAlmostEqual(waits["w0-r2"], tokens / rate + overtake)

    def test_a_starved_first_token_fails(self):
        # What is in flight, its own tokens and what later arrivals may take.
        others = [
            (f"w{w}-r{r}", 90.0 * (r - 1), 90.0 * r, 15.0, 9000, 0)
            for w in (0, 1)
            for r in range(1, 11)
        ] + [("w2-r1", 0.0, 90.0, 15.0, 9000, 0)]
        for name, ttft, prompt, cached, ratio, seconds in (
            ("slow", 209.0, 3000, 0, 1.49, 141),
            ("starved", 212.0, 3000, 0, 1.51, 141),
            ("cache hit", 160.0, 18000, 17000, 1.54, 104),
        ):
            with self.subTest(name):
                last = ("w2-r2", 90.0, 150.0 + ttft, ttft, prompt, cached)
                run, _ = self.requested(name, [*others, last])
                result = check.check_run(run, minutes=15, build="b1")
                self.assertIn(
                    f"first token: the longest wait {ratio:.2f} x the prefill time "
                    f"of the work ahead of it (w2-r2, {ttft:g} s, {seconds} s)",
                    result["notes"],
                )
                failed = (
                    f"first token: w2-r2 waited {ttft:g} s, past 1.5 x {seconds} s, "
                    "the prefill time of the work ahead of it at the run's rate"
                )
                self.assertEqual(
                    self.failures(run, "first token"),
                    [] if name == "slow" else [failed],
                )

    def test_the_longest_wait_is_the_one_furthest_past_its_work(self):
        waits = [
            ({"tag": "long", "ttft": 90.0}, 180),
            ({"tag": "short", "ttft": 6.0}, 5),
        ]
        run, _ = self.requested("waits", [("w0-r1", 0.0, 90.0, 15.0, 9000, 0)])
        with mock.patch.object(check, "first_token_waits", return_value=waits):
            notes = check.check_run(run, minutes=15, build="b1")["notes"]
        (note,) = [note for note in notes if note.startswith("first token")]
        self.assertIn("1.20 x the prefill time of the work ahead of it (short, ", note)

    def test_shorter_prompts_lead_a_long_one_within_the_share(self):
        # Later prompts count at most 1 / 0.35 - 1 times its tokens.
        for shorter, counted in ((4, 4000), (20, 9000 / 0.35 - 9000)):
            with self.subTest(shorter=shorter):
                _, waits = self.requested(
                    f"shorter{shorter}",
                    [
                        ("w0-r1", 0.0, 90.0, 15.0, 9000),
                        ("w0-r2", 90.0, 200.0, 60.0, 9000),
                        *(
                            (f"w1-r{r}", 90.0 + r, 90.5 + r, 0.1, 1000)
                            for r in (*range(1, shorter + 1), 70)
                        ),
                    ],
                )
                rate = (18000 + 1000 * (shorter + 1)) / 200.0
                self.assertAlmostEqual(waits["w0-r2"], (9000 + counted) / rate + 120)

    def test_a_store_that_oscillates_fails(self):
        sizes = {0: 8, 60: 10, 80: 8, 100: 10, 120: 8, 960: 8}
        run = self.served("osc", samples=[store(t, s) for t, s in sizes.items()])
        self.assertTrue(
            any(f.startswith("store") for f in check.check_run(run)["failures"])
        )
        # A take back long after the one before is counted, not failed.
        sizes = {0: 8, 60: 10, 80: 8, 400: 10, 420: 8, 960: 8}
        run = self.served("isolated", samples=[store(t, s) for t, s in sizes.items()])
        self.assertEqual(check.check_run(run)["failures"], [])

    def test_runs_that_measured_nothing_are_invalid(self):
        other = self.served("build", build_id="b2")
        self.assertTrue(check.check_run(other, build="b1")["invalid"])
        self.assertTrue(
            check.check_run(self.served("resident"), streamed=True)["invalid"]
        )
        self.served("cut")
        for incomplete in ("", "not DONE\n"):
            (self.directory / "cut.out").write_text(incomplete)
            cut = check.Run(self.directory, "cut")
            self.assertTrue(check.check_run(cut)["invalid"])

    def test_only_a_comparison_needs_a_quiet_machine(self):
        # A run's own check notes what made its machine loud, and passes.
        shown = [{"rows": [[410, 36.6, 0.2, "WindowServer", False]]}]
        busy = {"ok": False, "max_percent": 40, "waited_s": 600}
        powerd = "pid 351(powerd): PreventUserIdleSystemSleep named: display on"
        ours = "pid 7(python3): PreventUserIdleSystemSleep named: benchmark"
        hot = [status(0), status(60, thermal_state="serious")]
        for name, files, idle in (
            ("hot", {"samples": hot}, []),
            ("display", {"ps": shown}, []),
            ("busy", {"gpu_idle_check": busy}, []),
            ("touched", {}, [{"hid_idle_s": 3.0, "holders": [powerd]}]),
            ("held", {}, [{"hid_idle_s": 900.0, "holders": ["pid 8(Music): Prevent"]}]),
            ("quiet", {}, [{"hid_idle_s": 900.0, "holders": [powerd, ours]}]),
        ):
            with self.subTest(name):
                write_jsonl(self.directory / f"{name}.idle.jsonl", idle)
                run = self.served(name, pids=[7], **files)
                result = check.check_run(run, minutes=15, build="b1")
                self.assertEqual(result["invalid"] + result["failures"], [])
                noted = [n for n in result["notes"] if n.startswith("not quiet: ")]
                self.assertEqual(bool(noted), name != "quiet", result["notes"])
        *rounds, last = self.abba()
        last.meta["ps"] = shown
        self.assertEqual(
            check.compare([*rounds, last])[0],
            [
                f"{last.label}: a process this run did not start in the top five "
                "by CPU: WindowServer at 36.6 %"
            ],
        )

    def test_the_cli_exits_1_on_a_failed_run(self):
        experts = [status(t, streamed_experts__cap_bytes=1) for t in (0, 960)]
        self.served("good", samples=experts)
        self.served("bad", gaps=(12,))
        for label, code in (("good", 0), ("bad", 1)):
            with self.subTest(label), mock.patch("sys.stdout", io.StringIO()) as out:
                options = [label, "--minutes", "15", "--streamed"]
                self.assertEqual(
                    check.main(["run", str(self.directory), *options]),
                    code,
                    out.getvalue(),
                )

    def test_compare_judges_two_builds_in_abba_order(self):
        problems, lines = check.compare(self.abba())
        self.assertEqual(problems, [])
        self.assertTrue(lines)
        runs = self.abba()
        for slow in runs[1:3]:
            for record in slow.done:
                record["ttft"] *= 1.2
        self.assertIn("churn_ttft_s: fail", check.compare(runs)[0])
        for builds, problem in (("aaaa", "both builds"), ("abab", "A B B A")):
            runs = self.abba()
            for each, build in zip(runs, builds):
                each.build = build
            self.assertTrue(any(problem in p for p in check.compare(runs)[0]))
        # A ttft run's requests are its parts', a level each.
        for slower in (1.0, 1.2):
            runs = []
            for i, build in enumerate("abba"):
                factor = slower if build == "b" else 1.0
                requests = [
                    {"kind": "request", "n": 2, "round": r, "conv": c}
                    | {"ttft_ms": (900 + 10 * r + c) * factor}
                    for r in range(3)
                    for c in range(2)
                ]
                label = f"ttft{i}"
                write_jsonl(self.directory / f"{label}-n2.events.jsonl", requests)
                write_jsonl(self.directory / f"{label}-n2.status.jsonl", [status(0)])
                parts = level_parts(self.directory, label)
                runs.append(self.complete(label, "ttft", build_id=build, parts=parts))
            problems, lines = check.compare(runs)
            self.assertEqual(problems, [] if slower == 1 else ["ttft_n2_ttft_ms: fail"])
            self.assertTrue(any(line.startswith("ttft_n2_ttft_ms") for line in lines))

    def test_compare_requires_the_same_work_in_all_four_rounds(self):
        events = [
            dict(kind="request", n=n, round=0, conv=c, ttft_ms=120)
            for n in (1, 2)
            for c in range(n)
        ] + [dict(kind="summary", n=2, prompts_sha256="abc")]
        self.assertEqual(
            check.compare(self.abba(scenario="ttft", events=events))[0], []
        )
        for issue, change in (
            ("level", lambda run: run.events.__delitem__(slice(1, None))),
            ("duplicate", lambda run: run.events.__setitem__(2, run.events[1])),
            ("corpus", lambda run: run.events[-1].update(prompts_sha256="other")),
            ("metric", lambda run: run.events[2].update(ttft_ms=None)),
            ("nan", lambda run: run.events[2].update(ttft_ms=float("nan"))),
            ("machine", lambda run: run.meta.update(machine="studio")),
            ("build", lambda run: setattr(run, "build", None)),
        ):
            with self.subTest(issue=issue):
                runs = self.abba(scenario="ttft", events=events)
                change(runs[1])
                self.assertTrue(check.compare(runs)[0])

    def test_compare_allows_different_counts_for_a_timed_run(self):
        runs = self.abba()
        runs[1].done.append(dict(runs[1].done[-1], tag="w2-r2"))
        self.assertEqual(check.compare(runs)[0], [])
        runs[1].meta["minutes"] = 5
        self.assertTrue(check.compare(runs)[0])
        runs[1].meta["minutes"] = 30
        self.assertTrue(check.check_run(runs[1])["failures"])

    def test_compare_requires_decode_for_multi_token_answers(self):
        runs = self.abba()
        request = runs[1].done[0]
        invalid = "churn_decode_ms_per_token: invalid timing sample"
        for tps in (None, 0, True):
            request["decode_tps"] = tps
            self.assertIn(invalid, check.compare(runs)[0])
        for out in (0, 1):
            request.update(out=out, decode_tps=None)
            self.assertEqual(check.compare(runs)[0], [])
        # A timed run may have fewer samples, but no request can lose its count.
        for tps in (None, 20.0):
            for out in (None, False, True, 0.0, 1.0, -1, "2"):
                request.update(out=out, decode_tps=tps)
                self.assertTrue(check.compare(runs)[0], (tps, out))
        event = dict(kind="request", size=2048, sample=0, out=100, ttft_ms=120)
        for out, problems in (
            (100, ["serve1_2048_decode_ms_per_token: invalid timing sample"]),
            (1, []),
        ):
            runs = self.abba(scenario="serve1", events=[event | {"out": out}])
            self.assertEqual(check.compare(runs)[0], problems)

    def test_serve1_workload_leaves_out_how_long_replies_were(self):
        event = dict(kind="request", size=2048, out=100, ttft_ms=120)
        event["decode_ms_per_token"] = 20.0
        runs = self.abba(
            scenario="serve1", events=[event | {"sample": sample} for sample in (0, 1)]
        )
        # A one-token reply has no decode interval.
        runs[1].events[0].update(out=1, decode_ms_per_token=None)
        self.assertEqual(check.workload(runs[1]), check.workload(runs[0]))
        self.assertEqual(
            check.compare(runs)[0],
            [
                "serve1_2048_decode_ms_per_token: incomplete samples across "
                "rounds [2, 1, 2, 2]"
            ],
        )

    def test_serve1_records_unknown_usage_and_rejects_it_in_comparison(self):
        stream = mock.Mock(ok=True, sent=0.8, began=1.0, arrivals=[1.0, 1.1, 1.2])
        with mock.patch.multiple(
            clients,
            served_model=lambda port: "m",
            wait_idle=lambda port, settle: status(0)["status"],
            Stream=lambda *args: stream,
        ):
            for out in (0, 1, 32, None, False, -1, 1.0, "2"):
                stream.usage = {} if out is None else {"completion_tokens": out}
                runs = []
                for i, build in enumerate("abba"):
                    clients.run_serve1(
                        1, self.directory, f"round{i}", samples=1, sizes=(300,)
                    )
                    runs.append(self.complete(f"round{i}", "serve1", build_id=build))
                problems, lines = check.compare(runs)
                known = type(out) is int and out >= 0
                with self.subTest(out=out):
                    self.assertEqual(runs[0].events[0]["out"], out if known else None)
                    self.assertEqual(bool(problems), not known)
                    if known:
                        self.assertEqual(len(lines), 2 if out > 1 else 1)

    def test_compare_uses_actual_settings_and_distinct_runs(self):
        runs = self.abba()
        for i, each in enumerate(runs):
            each.meta["server_args"] = f"--persistent-cache --cache-dir /tmp/run{i}"
        runs[1].meta.update(
            server_args="--persistent-cache  --cache-dir='another cache'",
            env={"CHURN_BASE": clients.CHURN_DEFAULT_BASE},
        )
        self.assertEqual(check.compare(runs)[0], [])
        self.assertTrue(check.compare([runs[0], runs[1], runs[1], runs[0]])[0])
        runs[1].meta["server_args"] += " --max-memory 15G"
        self.assertTrue(check.compare(runs)[0])

    def test_missing_times_cannot_cancel_out_across_rounds(self):
        runs = self.abba(
            scenario="ttft",
            events=[dict(kind="request", n=2, round=0, conv=c) for c in range(2)],
        )
        for i, each in enumerate(runs):
            for event in each.events:
                event["ttft_ms"] = 5 if event["conv"] == i % 2 else None
        self.assertTrue(check.compare(runs)[0])


CLEAN = {"signals": ["SIGINT"], "exit": 0, "left_running": []}


def run_main(directory, scenario, client, *options, stop=CLEAN, poll=None, log=None):
    """run.main's exit code and client for `scenario`; `log` lists what happens."""
    log = [] if log is None else log
    shutil.rmtree(directory / "out", ignore_errors=True)
    (directory / "build").mkdir(parents=True, exist_ok=True)
    (directory / "build" / "splash").write_bytes(b"splash")

    class FakeServer:
        def __init__(self, tree, root, model, port, server_args, log):
            self.process = mock.Mock(pid=4242, returncode=-9, poll=lambda: poll)

        def wait_ready(self):
            log.append("ready")
            return 1.0

        def processes(self):
            return {4242, 4243}

        def stop(self):
            log.append("stop")
            return stop

    def snapshot(ours):
        log.append(frozenset(ours))
        return {"at": 0.0, "rows": [], "therm": ""}

    def identity(port, server, build_id):
        return {"pid": 4242, "build_id": build_id, "thermal_state": "nominal"}

    with (
        mock.patch.multiple(
            run,
            Server=FakeServer,
            ps_snapshot=snapshot,
            port_answers=lambda port: False,
            tree_build_id=lambda tree: "src-1",
            host_memory=lambda: {},
            check_identity=identity,
        ),
        mock.patch.object(run.clients, f"run_{scenario}", **client) as called,
    ):
        code = run.main(
            [
                *("--tree", str(directory), "--machine", "studio", "--model", "m"),
                *("--model-root", str(directory), "--scenario", scenario),
                *("--label", "s", "--out", str(directory / "out"), *options),
            ]
        )
    return code, called


class RunTests(FilesCase):
    def test_outputs_resolving_into_models_are_refused(self):
        root = self.directory
        models = root / "tree" / "install" / "models" / "blob"
        models.mkdir(parents=True)
        (root / "results").symlink_to(models)
        hub = root / "home" / ".cache" / "huggingface" / "hub"
        hub.mkdir(parents=True)
        (root / "cache").symlink_to(hub)
        with mock.patch.dict(os.environ, {"HOME": str(root / "home")}):
            with self.assertRaisesRegex(run.RunError, "huggingface"):
                run.refuse_protected(root / "cache")
            with self.assertRaisesRegex(run.RunError, "install/models"):
                run.main(
                    [
                        *("--tree", str(root), "--machine", "m6", "--model", "m"),
                        *("--scenario", "churn", "--label", "x"),
                        *("--out", str(root / "results")),
                    ]
                )
        self.assertEqual(
            run.refuse_protected(root / "elsewhere"),
            Path(os.path.realpath(root / "elsewhere")),
        )

    def test_snapshots_are_taken_while_the_server_serves(self):
        # None before the server is ready or after it stopped.
        log = []
        code, _ = run_main(self.directory, "serve1", {"return_value": None}, log=log)
        self.assertEqual(code, 0)
        ready, *snapshots, stop = log
        self.assertEqual((ready, stop, len(snapshots)), ("ready", "stop", 2))
        meta = json.loads((self.directory / "out" / "s.meta.json").read_text())
        for ours in (*snapshots, set(meta["pids"])):
            self.assertLessEqual({4242, 4243}, ours)

    def test_the_servers_own_failures_are_recorded_as_such(self):
        # But not a client's own failure; run.py's refusals have kinds of their own.
        refused = ConnectionRefusedError(61, "Connection refused")
        exited = "the server exited -9 during the scenario"
        for raised, poll, failure, error in (
            (clients.RequestFailed("500 x"), None, "request", "500 x"),
            (None, -9, "server", exited),
            (refused, -9, "server", f"{exited}: {refused}"),
            # Alive, it refuses, stalls or never goes idle.
            (
                refused,
                None,
                "server",
                "ConnectionRefusedError: [Errno 61] Connection refused",
            ),
            (TimeoutError("timed out"), None, "server", "TimeoutError: timed out"),
            (clients.Deadline("streaming"), None, "server", "Deadline: streaming"),
            (RuntimeError("not idle"), None, "server", "RuntimeError: not idle"),
            (clients.ClientError("a bug"), None, "client", "a bug"),
        ):
            with self.subTest(raised=raised, poll=poll):
                client = {"side_effect": raised, "return_value": None}
                code, _ = run_main(self.directory, "serve1", client, poll=poll)
                meta = json.loads((self.directory / "out" / "s.meta.json").read_text())
                self.assertEqual((code, meta["failure"]), (1, failure))
                self.assertEqual(meta["error"], error)

    def test_a_server_must_stop_on_sigint_with_exit_0_and_its_engine_gone(self):
        # G8 fails one that needs more than SIGINT, or leaves its engine running.
        engine = "engine = subprocess.Popen(['sleep', '600']); "
        children = {
            "clean": engine + "signal.signal(signal.SIGINT, lambda *_: "
            "(engine.terminate(), engine.wait(), sys.exit(0)))",
            "deaf": engine + "signal.signal(signal.SIGINT, signal.SIG_IGN)",
            "stray": engine + "signal.signal(signal.SIGINT, lambda *_: sys.exit(0))",
            "gone": "sys.exit(3)",
            # The server is killed, and its engine lives on.
            "killed": engine + "print(engine.pid, flush=True); "
            "os.kill(os.getpid(), signal.SIGKILL)",
        }
        stops, engines = {}, {}
        for name, setup in children.items():
            server = run.Server.__new__(run.Server)
            server.log = (self.directory / f"{name}.log").open("w")
            server.process = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    f"import os, signal, subprocess, sys, time; {setup}; "
                    "print(engine.pid, flush=True); time.sleep(600)",
                ],
                stdout=subprocess.PIPE,
                start_new_session=True,
            )
            # Its engine runs and its handler is installed, or it exited.
            started = server.process.stdout.readline()
            if started:
                engines[name] = int(started)
            if name in ("gone", "killed"):
                server.process.wait()
            server.process.stdout.close()
            with mock.patch.object(run, "STOP_GRACE_SECONDS", 1):
                stop = server.stop()
            stops[name] = (stop["signals"], stop["exit"], stop["left_running"])
        self.assertEqual(
            stops,
            {
                "clean": (["SIGINT"], 0, []),
                "deaf": (["SIGINT", "SIGTERM"], -15, [engines["deaf"]]),
                "stray": (["SIGINT"], 0, [engines["stray"]]),
                "gone": ([], 3, []),
                "killed": ([], -9, [engines["killed"]]),
            },
        )
        # The engines left running were killed.
        deadline = time.monotonic() + 10
        listed = ["ps", "-o", "pid=", "-p", ",".join(map(str, engines.values()))]
        while run.command_output(listed) and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertEqual(run.command_output(listed), "")
        for name, stop in stops.items():
            with self.subTest(name):
                stop = dict(zip(("signals", "exit", "left_running"), stop))
                code, _ = run_main(
                    self.directory, "serve1", {"return_value": None}, stop=stop
                )
                self.assertEqual(code, 0)
                result = check.check_run(check.Run(self.directory / "out", "s"))
                stopped = [f for f in result["failures"] if "did not stop" in f]
                self.assertEqual(bool(stopped), name != "clean", result)

    def test_gpu_utilization_reads_ioreg(self):
        line = (
            '  | "PerformanceStatistics" = {"In use system memory"=1,'
            '"Device Utilization %"=37,"Renderer Utilization %"=12}'
        )
        with mock.patch.object(run, "command_output", return_value=line):
            self.assertEqual(run.gpu_utilization(), 37)

    def test_a_persistent_cache_needs_a_directory_of_its_own(self):
        # Each option whole or by a prefix, as the server's parser takes it.
        required = ["--tree", ".", "--machine", "m5", "--model", "m", "--label", "l"]
        required += ["--out", "o", "--scenario", "load"]
        for refused in ("--max-memory 26G --persistent-cache", "--persistent"):
            with (
                mock.patch("sys.stderr", io.StringIO()) as error,
                self.assertRaises(SystemExit),
            ):
                run.parse_args([*required, f"--server-args={refused}"])
            self.assertIn("needs a --cache-dir of its own", error.getvalue())
        for allowed in (
            "--ple-memory 198M",
            "--cache-dir=/tmp/c --persistent-cache",
            "--persistent --cache-d /tmp/c",
        ):
            parsed = run.parse_args([*required, f"--server-args={allowed}"])
            self.assertEqual(parsed.server_args, allowed)

    def test_a_port_that_answers_is_refused(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            port = listener.getsockname()[1]
            self.assertTrue(run.port_answers(port))
            out = str(self.directory)
            code = run.main(
                [
                    *("--tree", out, "--machine", "m6", "--model", "m", "--out", out),
                    *("--scenario", "churn", "--label", "busy", "--port", str(port)),
                ]
            )
        self.assertEqual(code, 1)
        self.assertIn("already answers", (self.directory / "busy.out").read_text())
        meta = json.loads((self.directory / "busy.meta.json").read_text())
        self.assertEqual((meta["complete"], meta["failure"]), (False, "port"))
        self.assertFalse(run.port_answers(port))

    def test_a_run_passes_the_scenarios_options(self):
        # A load run takes each concurrency and its window, on a server each.
        for scenario, options, part, kwargs in (
            (
                "agent",
                "--conversations 3 --turns 5",
                "s",
                {"conversations": 3, "turns": 5},
            ),
            (
                "edit",
                "--turn-tokens 500 --gap 0.5",
                "s",
                {"turn_tokens": 500, "gap": 0.5},
            ),
            ("drift", "--turns 400", "s", {"turns": 400}),
            (
                "load",
                "--n 8 --minutes 3 --turns 6 --mix decode --no-max-tokens --release "
                "--soak",
                "s-n8",
                {"n": 8, "minutes": 3.0, "turns": 6, "mix": "decode"}
                | {"max_tokens": False, "release": True, "soak": True},
            ),
            (
                "churn",
                "--minutes 2 --order 1,0,2 --env CHURN_BASE=7",
                "s",
                {"minutes": 2.0, "order": [1, 0, 2], "base": 7},
            ),
            ("ttft", "--n 2 --rounds 5", "s-n2", {"n": 2, "rounds": 5}),
            ("serve1", "--samples 2 --sizes 300", "s", {"samples": 2, "sizes": [300]}),
            ("warm", "--sizes 300 --trial 4", "s", {"depths": [300], "trial": 4}),
        ):
            with self.subTest(scenario):
                tree = self.directory.resolve() / scenario
                code, client = run_main(
                    tree, scenario, {"return_value": {"requests": 6}}, *options.split()
                )
                self.assertEqual(code, 0)
                self.assertIn(
                    f'{part} summary {{"requests": 6}}',
                    (tree / "out/s.out").read_text(),
                )
                client.assert_called_once_with(
                    8594,
                    str(tree / "out"),
                    part,
                    timeout=clients.REQUEST_SECONDS,
                    **kwargs,
                )
        for scenario in ("drift", "load"):
            with (
                mock.patch("sys.stderr", io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                run.parse_args(
                    ["--tree", ".", "--machine", "m6", "--model", "m", "--label", "l"]
                    + ["--out", "o", "--scenario", scenario, "--conversations", "2"]
                )


def judged_turns(rows, conv=0, changes=None):
    """A growing conversation's requests by row, with `changes` by turn."""
    for turn, (prompt, tokenized, shared, cached) in enumerate(rows):
        yield {
            "kind": "request",
            "turn": turn,
            "turn_kind": "loop" if turn else "first",
            "conv": conv,
            "prompt": prompt,
            "tokenized": tokenized,
            "shared": shared,
            "cached": cached,
            "ttft_ms": 1000,
            **(changes or {}).get(turn, {}),
        }


PAGES = [{"t": 0, "status": {"kv": {"block_tokens": 32}}}]


class ConversationCheckTests(FilesCase):
    """What a run of growing conversations is judged by."""

    def judged(self, label, turns):
        result = check.check_run(
            self.complete(label, "agent", [*turns, {"kind": "end", "t": 100}], PAGES)
        )
        return result["invalid"], result["failures"]

    def test_a_conversation_that_lost_its_cache_fails(self):
        """Conversation 1 found nothing of its previous prompt cached at turn 2."""
        rows = [
            (4000 + 2000 * t,) * 2
            + ((2000 + 2000 * t, 3000 + 2000 * t) if t else (None, 0))
            for t in range(4)
        ]
        times = {turn: {"ttft_ms": 3000 + 1000 * turn} for turn in range(4)}
        whole = list(judged_turns(rows, 0, times))
        lost = times | {2: {"cached": 0, "ttft_ms": 60_000}}
        self.assertEqual(
            self.judged("whole", [*whole, *judged_turns(rows, 1, times)]), ([], [])
        )
        self.assertEqual(
            self.judged("lost", [*whole, *judged_turns(rows, 1, lost)]),
            (
                [],
                [
                    "conversation: turn 2, conversation 1 found 0 of the 6000 "
                    "tokens its prompt shares with its previous one of 6000 "
                    "cached, under 90%",
                    "conversation: turn 2's first tokens took 60.0 s, past "
                    "3 x 6.0 s, its 4000 new tokens at the run's median pace",
                ],
            ),
        )
        # A request answered without usage makes the run invalid.
        unmeasured = times | {1: {"prompt": None, "cached": None}}
        invalid, failures = self.judged("nousage", judged_turns(rows, 0, unmeasured))
        self.assertEqual(failures, [])
        self.assertTrue(any("usage" in reason for reason in invalid))

    def test_a_turn_is_judged_by_what_its_prompt_shares_with_the_previous(self):
        """By the whole KV pages of the shared tokens, not of the previous prompt."""
        found = (
            "conversation: turn {}, conversation 0 found {} of the {} tokens its "
            "prompt shares with its previous one of {} cached, under 90%"
        )
        # 128 of the first prompt's 143 tokens fill KV pages of 32.
        for cached, failures in ((128, []), (96, [found.format(1, 96, 143, 143)])):
            rows = ((143, 143, None, 0), (317, 317, 143, cached))
            self.assertEqual(
                self.judged(f"short{cached}", judged_turns(rows)), ([], failures)
            )
        rows = (
            (1300, 1300, None, 0),
            (2408, 2408, 1300, 1280),
            (11961, 11961, 1298, 1280),
            (13200, 13200, 11961, 10720),
        )
        self.assertEqual(
            self.judged("shared", judged_turns(rows)),
            ([], [found.format(3, 10720, 11961, 11961)]),
        )
        unshared = [
            {key: value for key, value in record.items() if key != "shared"}
            for record in judged_turns(rows)
        ]
        self.assertEqual(
            self.judged("unshared", unshared),
            (
                [
                    "conversation: growing requests without the tokens their "
                    "prompts share with their previous ones"
                ],
                [],
            ),
        )

    def test_a_tag_a_reply_spelled_counts_as_the_server_counted_it(self):
        """The server counts the spelled tag as 2 tokens more than the client."""
        rows = (
            (3025, 3025, None, 2976),
            (5808, 5806, 3025, 3008),
            (8985, 8983, 5806, 5792),
            (11935, 11933, 8983, 8960),
        )
        prompt = "conversation: turn {}, conversation 0's prompt"
        unknown = [
            f"{prompt.format(3)} does not hold all of its previous one, which "
            "tokenized to 8983 tokens, not the server's 8985: the tokens they "
            "share are unknown"
        ]
        lost = (
            "conversation: turn 2, conversation 0 found 2976 of the 5808 tokens its "
            "prompt shares with its previous one of 5808 cached, under 90%"
        )
        for label, changes, invalid, failures in (
            ("spelled", {}, [], []),
            ("lost", {2: {"cached": 2976}}, [], [lost]),
            ("more", {3: {"tokenized": 11936}}, [], []),
            (
                "first",
                {0: {"tokenized": 3023}},
                [f"{prompt.format(0)} tokenized to 3023 tokens, not the server's 3025"],
                [],
            ),
            (
                "apart",
                {1: {"shared": 1298}},
                [f"{prompt.format(1)} tokenized to 5806 tokens, not the server's 5808"],
                [],
            ),
            ("dropped", {3: {"tokenized": 11935, "shared": 1298}}, unknown, []),
            (
                "shorter",
                {3: {"prompt": 8984, "tokenized": 8984, "cached": 8960}},
                unknown,
                [],
            ),
        ):
            with self.subTest(label):
                self.assertEqual(
                    self.judged(label, judged_turns(rows, changes=changes)),
                    (invalid, failures),
                )
        judged = check.growing_turns(check.Run(self.directory, "spelled"))
        self.assertEqual(
            [
                (turn["requests"][0]["shared"], turn["new"])
                for _, turn in sorted(judged.items())
            ],
            [(3025, 2783), (5808, 3177), (8985, 2950)],
        )


class ConversationScenarioTests(FilesCase):
    """The agent, edit and drift scenarios: what they send and record."""

    def setUp(self):
        super().setUp()
        # The tail ends once the cache has written nothing for 0.2 s.
        quick = mock.patch.multiple(
            clients,
            TAIL_QUIET_SECONDS=0.2,
            TAIL_LIMIT_SECONDS=5.0,
            TAIL_POLL_SECONDS=0.02,
        )
        quick.start()
        self.addCleanup(quick.stop)

    def run_scenario(self, scenario, fake, label, answer=None, **options):
        with StreamingServer(
            answer or fake.answer, fake.status, template=fake.template
        ) as server:
            return scenario(
                server.port,
                self.directory,
                label,
                turn_tokens=200,
                gap=0,
                text=synthetic_corpus(),
                **options,
            )

    def test_a_stream_keeps_the_reply_as_a_client_sends_it_back(self):
        # A reply of a reasoning and a call alone began with its reasoning.
        events = [
            reasoning_event("Read "),
            reasoning_event("it."),
            *call_events("call_7", "read_file", '{"part": 3}'),
        ]
        end = {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}
        with StreamingServer(lambda body: [*events, end, usage_event(10, 0)]) as fake:
            stream = clients.Stream(fake.port, "{}")
        self.assertEqual(stream.finish_reason, "tool_calls")
        function = {"name": "read_file", "arguments": '{"part": 3}'}
        self.assertEqual(
            stream.message(),
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Read it.",
                "tool_calls": [
                    {"id": "call_7", "type": "function", "function": function}
                ],
            },
        )
        self.assertEqual(len(stream.arrivals), len(events))
        self.assertTrue(stream.sent <= stream.began <= stream.ended)

    def test_an_agent_turn_sends_the_reply_and_the_tools_result_after_it(self):
        # Reply 3 calls no tool: its part comes as the user's message.
        fake = FakeCachingServer(calls=lambda number: number != 3)
        self.run_scenario(clients.run_agent, fake, "a", conversations=2, turns=3)
        self.assertEqual(len(fake.bodies), 6)
        self.assertTrue(all(body["tools"] for body in fake.bodies))
        limits = {body["max_tokens"] for body in fake.bodies}
        self.assertEqual(limits, {clients.AGENT_OUTPUT_TOKENS})
        sent = [fake.of(0), fake.of(1)]
        # The conversations share their system prompt and differ from their tasks on.
        self.assertEqual(sent[0][0][0], sent[1][0][0])
        self.assertNotEqual(sent[0][0][1], sent[1][0][1])
        results = set()
        for conversation, requests in enumerate(sent):
            for turn, (before, after) in enumerate(zip(requests, requests[1:])):
                # Each turn only adds to the conversation.
                self.assertEqual(after[: len(before)], before)
                reply, result = after[len(before) :]
                asked = [body["messages"] for body in fake.bodies]
                number = asked.index(before) + 1
                self.assertEqual(reply["content"], f"Reply {number}.")
                self.assertEqual(reply["reasoning_content"], f"Thought {number}.")
                calls = [call["id"] for call in reply.get("tool_calls", ())]
                head = f"# module {conversation}, part {turn}\n"
                self.assertTrue(result["content"].startswith(head))
                results.add(result["content"])
                if number == 3:
                    self.assertEqual((calls, result["role"]), ([], "user"))
                    continue
                self.assertEqual(calls, [f"call_{number}"])
                self.assertEqual(result["tool_call_id"], f"call_{number}")
                # About 200 tokens of the corpus, whole lines of it.
                size = len(result["content"]) - len(head)
                self.assertTrue(600 <= size <= 200 * 4.08, size)
        self.assertEqual(len(results), 4)
        requests = self.records("a", "request")
        self.assertEqual(
            [(r["turn"], r["turn_kind"], r["conv"]) for r in requests],
            [(0, "first", 0), (0, "first", 1), (1, "loop", 0), (1, "loop", 1)]
            + [(2, "loop", 0), (2, "loop", 1)],
        )
        self.assertEqual(sorted(r["calls"] for r in requests), [0] + [1] * 5)
        self.assertEqual(
            {(r["reasoning"], r["deduplicated"]) for r in requests}, {(5, 32)}
        )
        self.assertEqual(
            [(r["prompt"], r["tokenized"]) for r in requests],
            [(p, p) for p in (1000, 1000, 3000, 3000, 5000, 5000)],
        )
        # Each prompt extends the previous one, but where the user spoke again.
        self.assertEqual([r["shared"] for r in requests[:4]], [None, None, 1000, 1000])
        self.assertEqual(sorted(r["shared"] for r in requests[4:]), [1000, 3000])

    def test_each_turn_reports_what_the_cache_wrote_and_the_summary_sums_it(self):
        # Two KV pages of each request's 10 MiB are copied ahead.
        fake = FakeCachingServer(requests=6, late=2)
        summary = self.run_scenario(
            clients.run_agent, fake, "a", conversations=2, turns=3
        )
        # Prompts of 1,000, 3,000 and 5,000 tokens, all but 1,000 cached.
        fields = ("requests", "disk.written_bytes", "disk.kv_copies", "state.offloads")
        self.assertEqual(
            [
                [turn[field] for field in (*fields, "prompt", "cached")]
                for turn in self.records("a", "turn")
            ],
            [
                [2, 20 * MIB, 4, 2, 2000, 0],
                [2, 20 * MIB, 4, 2, 6000, 4000],
                [2, 20 * MIB, 4, 2, 10000, 8000],
            ],
        )
        (tail,) = self.records("a", "tail")
        self.assertEqual(
            (tail["disk.written_bytes"], tail["state.offloads"]), (2 * MIB, 2)
        )
        (recorded,) = self.records("a", "summary")
        self.assertEqual({key: recorded[key] for key in summary}, summary)
        causes = dict.fromkeys(("states", "kv_demotions", "kv_copies", "kv_spill"), 0)
        expected = {
            "turns": 3,
            "requests": 6,
            "prompt_tokens": 18000,
            "cached_tokens": 12000,
            "deduplicated_tokens": 192,
            "reuse_rate": 0.6667,
            "written_bytes": 60 * MIB,
            "written_bytes_per_request": 10 * MIB,
            "written_bytes_per_1k_prompt_tokens": round(60 * MIB / 18),
            "written_by_cause": causes | {"states": 48 * MIB, "kv_copies": 12 * MIB},
            "tail_written_bytes": 2 * MIB,
            "tail_written_by_cause": causes | {"states": 2 * MIB},
        }
        self.assertEqual({key: summary[key] for key in expected}, expected)
        self.assertEqual(summary["counters"]["disk.write_behind.durable"], 6)
        self.assertEqual(
            {kind: times["n"] for kind, times in summary["ttft_ms"].items()},
            {"first": 2, "loop": 4},
        )
        # The /status at each turn's start, and the one after the tail.
        samples = self.records("a", stream="status")
        self.assertEqual([s.get("turn") for s in samples], [0, 1, 2, 3, None])
        # The check notes what the run measured.
        ran = self.complete("a", "agent")
        result = check.check_run(ran)
        self.assertEqual((result["invalid"], result["failures"]), ([], []))
        notes = result["notes"]
        for note in (
            "written: 60.0 MiB over 6 requests, 10.0 MiB a request, 3.3 MiB per "
            "1,000 prompt tokens: states 48.0 MiB in 6 writes, KV copied ahead "
            "12.0 MiB, KV demoted 0.0 MiB, KV spilled 0.0 MiB",
            "written after the last turn: 2.0 MiB: states 2.0 MiB in 2 writes, "
            "KV copied ahead 0.0 MiB, KV demoted 0.0 MiB, KV spilled 0.0 MiB",
            "reuse: 66.7% of 18000 prompt tokens cached, 192 more read from "
            "cached KV; 3 states and 0 KV pages from the SSD (0.0 MiB read), "
            "0 lookups past a lost state",
        ):
            self.assertIn(note, notes)
        self.assertEqual(sum(n.startswith("first token, ") for n in notes), 2, notes)
        self.assertEqual(
            {name: len(values) for name, values in check.metrics(ran).items()},
            {"agent_first_ttft_ms": 2, "agent_loop_ttft_ms": 4},
        )

    def test_an_edit_run_branches_from_the_middle_and_returns(self):
        fake = FakeCachingServer()
        self.run_scenario(clients.run_edit, fake, "e", conversations=2, turns=4)
        kinds = [r["turn_kind"] for r in self.records("e", "request")]
        after_build = ["regenerate", "edit", "follow", "return"]
        self.assertEqual(
            kinds,
            ["build"] * 8 + [kind for kind in after_build for _ in range(2)] * 3,
        )
        # One request at a time, each a turn of its own.
        self.assertEqual(
            [t["requests"] for t in self.records("e", "turn")], [1] * len(kinds)
        )
        self.assertTrue(all("tools" not in body for body in fake.bodies))

        def goes_on(before, after):
            """`after` is `before`, its reply and a message of the user's."""
            self.assertEqual(after[: len(before)], before)
            roles = [m["role"] for m in after[len(before) :]]
            self.assertEqual(roles, ["assistant", "user"])

        for conversation in (0, 1):
            requests = fake.of(conversation, marker="Chat")
            build, later = requests[:4], iter(requests[4:])
            for before, after in zip(build, build[1:]):
                goes_on(before, after)
            whole = build[-1]
            # At the turns a quarter, half and three quarters in.
            for depth, (again, edit, follow, back) in zip((1, 2, 3), zip(*[later] * 4)):
                self.assertEqual(again, build[depth])
                self.assertEqual(edit[:-1], build[depth][:-1])
                self.assertIn(f"part {depth}, revised", edit[-1]["content"])
                goes_on(edit, follow)
                # The original conversation, whole, goes on by one turn.
                goes_on(whole, back)
                whole = back
            # No message of the user's is sent in two places.
            asked = {m["content"] for r in requests for m in r if m["role"] == "user"}
            self.assertEqual(len(asked), 4 + 3 * 3)
        with self.assertRaisesRegex(clients.ClientError, "2 turns"):
            self.run_scenario(clients.run_edit, fake, "short", turns=1)

    def test_a_request_the_server_fails_ends_the_scenario(self):
        fake = FakeCachingServer()

        def answer(body):
            events = fake.answer(body)
            return [FAILED_EVENT] if len(fake.bodies) == 4 else events

        with self.assertRaisesRegex(
            clients.RequestFailed,
            "loop turn 1, conversation [01]: 200 .*internal_server_error",
        ):
            self.run_scenario(
                clients.run_agent, fake, "f", answer, conversations=2, turns=3
            )
        self.assertEqual(len(self.records("f", "turn")), 1)

    def test_a_drift_run_compares_turns_with_fresh_prefills(self):
        # Against the same request under a salt; the replies agree on a chunk alone.
        sent = []

        def answer(text):
            body = json.loads(text)
            sent.append(body)
            messages, salt = body["messages"], body.get("cache_salt")
            words = ["It", " reads", f" part {len(messages) // 2}", "."]
            if salt == "drift 4":
                words[1] = " says"
            prompt = 100 * len(messages)
            cached = 0 if salt else max(0, prompt - 200)
            return [*map(content_event, words), usage_event(prompt, cached)]

        fake = FakeCachingServer()
        fake.template = FakeTemplate(100)
        with mock.patch.object(clients, "DRIFT_EVERY", 3):
            self.run_scenario(clients.run_drift, fake, "d", answer, turns=7)
        self.assertEqual(
            [r["turn_kind"] for r in self.records("d", "request")],
            ["first", "loop", "fresh", "loop", "loop", "loop", "fresh", "loop", "loop"],
        )
        # Fresh prefills count in none of the run's reuse.
        (summary,) = self.records("d", "summary")
        totals = ("requests", "prompt_tokens", "cached_tokens", "reuse_rate")
        self.assertEqual([summary[key] for key in totals], [9, 4900, 3600, 0.7347])
        self.assertEqual(summary["ttft_ms"]["fresh"]["n"], 2)
        # The fresh prefill sends the turn's request under its salt.
        self.assertEqual(sent[2], {**sent[1], "cache_salt": "drift 1"})
        reply = {"role": "assistant", "content": "It reads part 1."}
        self.assertEqual(sent[3]["messages"][:-1], [*sent[1]["messages"], reply])
        fields = ("turn", "prompt", "cached", "tokens", "agreed")
        self.assertEqual(
            [[c[field] for field in fields] for c in self.records("d", "drift")],
            [[1, 300, [100, 0], [4, 4], 4], [4, 900, [700, 0], [4, 4], 1]],
        )
        result = check.check_run(self.complete("d", "drift"))
        self.assertEqual((result["invalid"], result["failures"]), ([], []))
        self.assertIn(
            "drift: tokens agreeing with a fresh prefill's, by turn: 1 4/4 at 300, "
            "4 1/4 at 900",
            result["notes"],
        )
        agreed = (
            "drift: agreeing on average 1.00 of the tokens over the first 1 "
            "comparisons, {} over the last 1"
        )
        self.assertIn(agreed.format("0.25"), result["notes"])
        path = self.directory / "d.events.jsonl"
        events = path.read_text()
        # A fresh prefill the cache served voids its comparison.
        path.write_text(events.replace('"cached": [700, 0]', '"cached": [700, 600]'))
        self.assertEqual(
            check.check_run(check.Run(self.directory, "d"))["invalid"],
            ["drift: turn 4's fresh prefill found 600 prompt tokens cached"],
        )
        # Two empty replies agree.
        path.write_text(
            events.replace(
                '"tokens": [4, 4], "agreed": 1', '"tokens": [0, 0], "agreed": 0'
            )
        )
        self.assertIn(
            agreed.format("1.00"),
            check.check_run(check.Run(self.directory, "d"))["notes"],
        )


def load_sample(t, pressure="normal", **values):
    """A load run's /status sample at `t`: `values` by path, "__" for "."."""
    return t, clients.load_values(nested({"memory_pressure": pressure}, values))


def level_summary(n, seconds, records, samples, after=None):
    """A load level's summary event, of `records` and `samples` over `seconds`."""
    totals = clients.LoadSummary(seconds)
    for record in records:
        totals.add(record)
    before, after = samples[0][1], samples[-1][1] if after is None else after
    return {
        "kind": "summary",
        "n": n,
        **totals.summary(samples),
        "recovery": {
            "idle_s": 0.0,
            "before": before,
            "after": after,
            **clients.memory_left(before, after),
        },
    }


class FakeReply:
    """A whole answer, as a session takes it: a reply without a tool call."""

    calls: list = []

    def message(self):
        return {"role": "assistant", "content": "Reply."}


class LoadCase(FilesCase):
    def setUp(self):
        super().setUp()
        quick = mock.patch.multiple(
            clients,
            LOAD_RAMP_SECONDS=0.5,
            POOL_TRIM_SECONDS=0.1,
            TAIL_QUIET_SECONDS=0.05,
            TAIL_POLL_SECONDS=0.01,
        )
        quick.start()
        self.addCleanup(quick.stop)

    def level(self, n, chunks_ms, middle=None, events=(), **last):
        """Concurrency `n` of load run l, with a request cut after `chunks_ms`."""
        cut = {
            "kind": "cut",
            "t": 30.0,
            "start": 1.0,
            "client": 0,
            "role": "agent",
            "tag": f"agent{n}-t0",
            "chunks_ms": chunks_ms,
        }
        write_jsonl(
            self.directory / f"l-n{n}.events.jsonl",
            [cut, *events, {"kind": "end", "t": 70.0}],
        )
        write_jsonl(
            self.directory / f"l-n{n}.status.jsonl",
            [
                status(0),
                *([status(35, **middle)] if middle else []),
                status(70, **last),
            ],
        )

    def judged(self):
        """Load run l's check, the run complete."""
        parts = level_parts(self.directory, "l")
        return check.check_run(self.complete("l", "load", parts=parts))

    def note(self, result, start):
        (line,) = [note for note in result["notes"] if note.startswith(start)]
        return line


class LoadScenarioTests(LoadCase):
    """The load scenario's traffic mix, and what a whole run measures."""

    def load(self, answer, seconds, n=5, options=None, status=dict, **server):
        """Load run l of `n` clients that never give up: requests, summary and check."""

        def served():
            return {"memory_plan": {"budget": {"maximum_batch_width": 2}}, **status()}

        with (
            StreamingServer(answer, status=served, **server) as fake,
            mock.patch.object(
                clients, "LOAD_CUT_SHARE", (options or {}).pop("cut_share", 0)
            ),
        ):
            outcome = finished(
                lambda: clients.run_load(
                    fake.port,
                    str(self.directory),
                    "l",
                    n,
                    seconds / 60,
                    turns=3,
                    turn_tokens=200,
                    gap=0.05,
                    text=synthetic_corpus(),
                    poll_seconds=0.1,
                    **(options or {}),
                )
            )
        self.assertEqual(outcome[0], "returned", outcome)
        events = self.records("l")
        requests = [e for e in events if e["kind"] in clients.LOAD_OUTCOMES]
        requests.sort(key=lambda e: e["client"])
        (summary,) = self.records("l", "summary")
        self.assertEqual(outcome[1]["outcomes"], summary["outcomes"])
        return requests, summary, check.check_run(self.complete("l", "load"))

    def test_of_five_clients_two_run_agents_two_chat_and_one_sends_cold_prompts(self):
        for n, shares in ((4, [2, 1, 1]), (16, [7, 6, 3]), (64, [26, 25, 13])):
            roles = clients.load_roles(n)
            self.assertEqual(
                [roles.count(role) for role in ("agent", "chat", "cold")], shares
            )

    def test_a_session_goes_on_from_a_whole_answer_only(self):
        text = synthetic_corpus()
        guide = clients.material(text, 0, 200)
        with mock.patch.object(clients, "LOAD_CHAT_TURNS", 2):
            for session, tag, start, asked in (
                (
                    clients.agent_session("m", text, guide, 7, 2, 200),
                    "agent7-t{}",
                    clients.agent_conversation(guide, 7),
                    "# module 7, part 0\n",
                ),
                (
                    clients.chat_session("m", text, 4),
                    "chat4-t{}",
                    None,
                    "Chat 4, part 1.",
                ),
            ):
                first = next(session)
                self.assertEqual(first[0], tag.format(0))
                before = json.loads(first[1])["messages"]
                if start:
                    self.assertEqual(before, start)
                # Given up on or refused, the turn is sent again.
                self.assertEqual(clients.next_request(session, None), first)
                again, body = clients.next_request(session, FakeReply())
                self.assertEqual(again, tag.format(1))
                *grown, last = json.loads(body)["messages"]
                self.assertEqual(grown, [*before, FakeReply().message()])
                self.assertIn(asked, last["content"])
                self.assertIsNone(clients.next_request(session, FakeReply()))
        # A cold prompt is sent once whatever its answer, and no two alike.
        cold = clients.cold_session("m", 3)
        tag, body = next(cold)
        self.assertEqual(tag, "cold3")
        self.assertIsNone(clients.next_request(cold, None))
        self.assertEqual(
            json.loads(body)["messages"],
            clients.serve1_messages(clients.LOAD_COLD_TOKENS, 3),
        )
        self.assertNotEqual(next(clients.cold_session("m", 8))[1], body)

    def test_the_decode_mix_asks_for_long_replies_after_a_cached_prefix(self):
        guide = clients.material(synthetic_corpus(), 0, 200)
        session = clients.decode_session("m", guide, 7)
        first = next(session)
        self.assertEqual(first[0], "decode7")
        (message,) = json.loads(first[1])["messages"]
        self.assertEqual(
            message["content"], f"{guide}\n\nRequest 7. {clients.LOAD_DECODE_ASK}"
        )
        # Given up on or refused, it is sent again; answered whole, it ends.
        self.assertEqual(clients.next_request(session, None), first)
        self.assertIsNone(clients.next_request(session, FakeReply()))

        def tokens(place):
            number = 8 * clients.LOAD_LEVEL_SESSIONS + place
            _, request = next(clients.decode_session("m", guide, number))
            return json.loads(request)["max_tokens"]

        # From 1,024 in steps of 389 below 2,048, each once in 1,024 sessions.
        self.assertEqual([tokens(p) for p in range(4)], [1024, 1413, 1802, 1167])
        self.assertEqual(sorted(map(tokens, range(1024))), list(range(1024, 2048)))

    def test_the_clients_send_the_mix_spread_and_give_some_requests_up(self):
        # Every answer has five chunks: a client that gives up always cuts it.
        with mock.patch.object(clients, "LOAD_CUT_CHUNKS", 3):
            requests, summary, result = self.load(
                FakeCachingServer().answer, 2.0, options={"cut_share": 0.3}
            )
        roles = clients.load_roles(5)
        self.assertEqual(
            {r["client"]: r["role"] for r in requests}, dict(enumerate(roles))
        )
        # Their sessions are numbered for N = 5, apart from other levels'.
        level = 5 * clients.LOAD_LEVEL_SESSIONS
        for c, role in enumerate(roles):
            mine = [r for r in requests if r["client"] == c]
            # Client c's first request went out not before c x 0.1 s into the ramp.
            self.assertGreaterEqual(min(r["start"] for r in mine), c * 0.1 - 0.01)
            self.assertEqual(
                mine[0]["tag"], f"{role}{level + c}" + ("-t0" if role != "cold" else "")
            )
            for record, following in zip(mine, mine[1:]):
                session, _, turn = record["tag"].partition("-t")
                if role == "cold":
                    self.assertNotEqual(following["tag"], record["tag"])
                elif record["kind"] == "cut":
                    self.assertEqual(following["tag"], record["tag"])
                elif int(turn) + 1 < (3 if role == "agent" else 4):
                    self.assertEqual(following["tag"], f"{session}-t{int(turn) + 1}")
                else:
                    number = int(session.removeprefix(role))
                    self.assertEqual(following["tag"], f"{role}{number + 5}-t0")
        cut = [r for r in requests if r["kind"] == "cut"]
        done = [r for r in requests if r["kind"] == "done"]
        self.assertTrue(cut)
        self.assertTrue(all(len(r["chunks_ms"]) < 3 for r in cut))
        self.assertTrue(all(r["ttft_ms"] is None for r in cut if not r["chunks_ms"]))
        self.assertEqual({len(r["chunks_ms"]) for r in done}, {5})
        self.assertEqual(summary["outcomes"], {"cut": len(cut), "done": len(done)})
        self.assertEqual((summary["n"], summary["errors"]), (5, {}))
        self.assertEqual(len(summary["windows"]), clients.LOAD_WINDOWS)
        self.assertEqual(
            sum(w["requests"] for w in summary["windows"]),
            sum(r["start"] < 2.0 for r in requests),
        )
        # A prompt of 1,000 tokens a message, all but the last cached.
        self.assertEqual(summary["prefilled"], 1000 * len(done))
        shares = [role["prefill_share"] for role in summary["roles"].values()]
        self.assertAlmostEqual(sum(shares), 1, places=2)
        # The /status the run waited idle for before its load and after it.
        samples = self.records("l", stream="status")
        self.assertEqual(samples[0]["t"], 0)
        self.assertEqual(sum(bool(s.get("recovery")) for s in samples), 1)
        self.assertGreater(len(samples), 10)
        self.assertEqual(result["invalid"] + result["failures"], [])
        note = self.note(result, "load n=5: first token p50 ")
        self.assertIn(f"requests {summary['outcomes']}, not answered none", note)

    def test_refused_requests_are_sent_again_and_failed_ones_end_their_session(self):
        # One past the capacity, one as its engine stopped; one is cut.
        fake, refused, level = FakeCachingServer(), [], 5 * clients.LOAD_LEVEL_SESSIONS

        def refuse(body):
            if "# module" in body and not refused:
                refused.append(body)
                return clients.OVERLOADED
            if f"Chat {level + 4}, part 0." in body:
                return "runtime_unavailable"
            return None

        def answer(body):
            if "Log s16384" in body:
                return [content_event("1"), FAILED_EVENT]
            if f"Chat {level + 1}, part 0." in body:
                return [content_event("1"), CLOSE]
            return fake.answer(body)

        requests, summary, result = self.load(answer, 3.0, refused=refuse)

        def following(record):
            after = requests[requests.index(record) + 1]
            self.assertEqual(after["client"], record["client"])
            return after

        (no,) = [r for r in requests if r["kind"] == "refused"]
        self.assertEqual((no["code"], no["error"]), (503, "frontend_overloaded"))
        again = following(no)
        self.assertEqual((again["tag"], again["kind"]), (no["tag"], "done"))
        self.assertGreaterEqual(round(again["start"] - no["start"], 3), 1.0)
        # Any other 503 is a failure, which ends its session.
        failed = [r for r in requests if r["kind"] == "http_error"]
        (stopped,) = [r for r in failed if r["code"] == 503]
        self.assertEqual(stopped["tag"], f"chat{level + 4}-t0")
        self.assertEqual(following(stopped)["tag"], f"chat{level + 9}-t0")
        cold = [r for r in failed if r["code"] == 200]
        self.assertEqual({r["role"] for r in cold}, {"cold"})
        self.assertEqual(len({r["tag"] for r in cold}), len(cold))
        (lost,) = [r for r in requests if r["kind"] == "unanswered"]
        self.assertEqual(lost["tag"], f"chat{level + 1}-t0")
        self.assertEqual(len(lost["chunks_ms"]), 1)
        self.assertEqual(following(lost)["tag"], f"chat{level + 6}-t0")
        self.assertEqual(
            summary["errors"],
            {
                "http_error 200 internal_server_error": len(cold),
                "http_error 503 runtime_unavailable": 1,
                "refused 503 frontend_overloaded": 1,
                "unanswered ConnectionError": 1,
            },
        )
        # A refusal past the server's capacity is the server's to make.
        self.assertIn(
            f"G8: 0 failed requests in /status, {len(failed)} at the client",
            result["failures"],
        )
        self.assertTrue(
            any(f.startswith("G8: 1 requests unanswered") for f in result["failures"])
        )

    def test_a_client_that_gives_up_closes_its_connection(self):
        stopped = []

        def answer(body):
            sent = 0
            try:
                for sent in range(50):
                    time.sleep(0.02)
                    yield content_event(f"{sent} ")
            finally:
                stopped.append(sent)

        with StreamingServer(answer) as fake:
            stream = clients.Stream(fake.port, "{}", cut=2)
            given_up = clients.Stream(fake.port, "{}", cut=0)
            deadline = time.time() + 5
            while len(stopped) < 2 and time.time() < deadline:
                time.sleep(0.02)
        self.assertEqual((stream.ok, stream.cut, len(stream.arrivals)), (True, True, 2))
        self.assertEqual((given_up.cut, given_up.arrivals), (True, []))
        self.assertEqual(len(stopped), 2)
        self.assertTrue(all(sent < 49 for sent in stopped), stopped)

    def test_the_idle_after_the_load_is_read_past_the_pools_trim(self):
        # The pool's idle bytes go back 0.3 s after the last answer.
        fake, ended = FakeCachingServer(), [0.0]

        def answer(body):
            yield from fake.answer(body)
            ended[0] = time.time()

        def status():
            pooled = 0 if time.time() - ended[0] > 0.3 else 2048
            state = {"bytes": 4096, "allocated_bytes": 4096 + pooled}
            return {"state": state | {"idle_gdn_cells": pooled // 1024}}

        with mock.patch.object(clients, "POOL_TRIM_SECONDS", 0.6):
            requests, summary, _ = self.load(answer, 1.0, status=status)
        recovery = summary["recovery"]
        pool = recovery["idle_pool"]
        self.assertEqual((pool["bytes"], pool["state.idle_gdn_cells"]), (0, 0))
        samples = self.records("l", stream="status")
        at = next(i for i, sample in enumerate(samples) if sample.get("recovery"))
        answered, idle = max(r["t"] for r in requests), recovery["idle_at"]
        # Times round to 0.01 s.
        self.assertGreaterEqual(samples[at]["t"], idle + 0.6 - 0.01)
        self.assertLessEqual(recovery["idle_s"], idle - answered + 0.02)
        self.assertLessEqual(sum(s["t"] > idle for s in samples[:at]), 1)

    def test_burst_requires_output_after_the_reasoning_header(self):
        body = clients.burst_body("model", synthetic_corpus(), 1, 0)
        self.assertEqual(json.loads(body)["max_tokens"], 8)

        def answer(request):
            # The first two tokens frame the reasoning without any text.
            limit = json.loads(request)["max_tokens"]
            if limit > 2:
                yield {"choices": [{"delta": {"reasoning_content": "The"}}]}
            yield {
                "choices": [],
                "usage": {"prompt_tokens": 300, "completion_tokens": min(3, limit)},
            }

        with StreamingServer(answer) as server:
            recorder = mock.Mock()
            recorder.seconds.return_value = 0
            clients.burst(server.port, recorder, "trimmed", [body], 10)
            self.assertIsNotNone(recorder.emit.call_args.kwargs["ttft_ms"])
            short = json.dumps({**json.loads(body), "max_tokens": 2})
            with self.assertRaisesRegex(clients.RequestFailed, "no output delta"):
                clients.burst(server.port, recorder, "warm", [short], 10)

    def test_the_first_burst_after_the_trim_is_measured_against_a_warm_one(self):
        # The second burst takes its state buffers from the pool.
        fake, ended, sent = FakeCachingServer(), [0.0], []
        cached, allocated = [], []
        together = threading.Barrier(2, timeout=5)

        def answer(body):
            found = re.search(r"Burst (\d+) of level 3\.", body)
            if found is None:
                yield from fake.answer(body)
                ended[0] = time.time()
                return
            together.wait()
            sent.append(json.loads(body))
            trimmed = int(found[1]) < 2
            cached.append(MIB // 2)
            if trimmed:
                allocated.append(MIB)
            yield content_event("OK")
            waited = {"queue_to_start_ms": 300.0 if trimmed else 4.0}
            usage = usage_event(300, 0, out=1)
            yield usage | {"metrics": {"request_latency": waited}}

        def status():
            states = MIB + sum(cached)
            return {
                "state": {"bytes": states, "allocated_bytes": states + sum(allocated)},
                "disk": {"written_bytes": int(1000 * min(time.time(), ended[0] + 0.3))},
            }

        requests, summary, result = self.load(
            answer, 1.0, n=3, options={"max_tokens": False}, status=status
        )
        # None counts in the load's.
        self.assertEqual(
            [r["burst"] for r in self.records("l", "burst")],
            ["trimmed"] * 2 + ["warm"] * 2,
        )
        self.assertEqual(len(sent), 4)
        self.assertFalse([body for body in sent if "max_tokens" in body])
        self.assertEqual(len(requests), sum(summary["outcomes"].values()))
        # The idle after the bursts, its pool holding what the first allocated.
        last = self.records("l", stream="status")[-1]["status"]["state"]
        self.assertEqual(last["allocated_bytes"], 5 * MIB)
        line = self.note(result, "load n=3 bursts")
        pattern = (
            r"load n=3 bursts after its idle: past the state pool's trim, 2 requests, "
            r"start waits p50 300\.0 ms, max 300\.0 ms, first tokens p50 .*, the pool "
            r"rising 2\.0 MiB, the cache writing 0\.0 MiB; again at once, the pool's "
            r"buffers held, 2 requests, start waits p50 4\.0 ms, max 4\.0 ms, .*, the "
            r"pool rising 0\.0 MiB, the cache writing 0\.0 MiB$"
        )
        self.assertRegex(line, pattern)

    def test_a_release_after_the_load_reports_what_it_gave_back(self):
        # The server holds its cached states until the second /status read after.
        released = []

        def status():
            if released:
                released[0] -= 1
            held = 0 if released and released[0] <= 0 else 4096
            return {"state": {"bytes": held, "allocated_bytes": held + 1024}}

        def release():
            released.append(2)
            return {"released": True}

        _, summary, result = self.load(
            FakeCachingServer().answer,
            1.0,
            options={"release": True},
            status=status,
            release=release,
        )
        self.assertEqual(len(released), 1)
        recovery = summary["recovery"]
        after, given = recovery["after"], recovery["released"]
        self.assertEqual((after["state.bytes"], given["state.bytes"]), (4096, 0))
        self.assertEqual(given["state.allocated_bytes"], 1024)
        self.assertGreaterEqual(recovery["release_s"], 0.25)
        # The release's /status is the run's last sample, after the idle's.
        samples = self.records("l", stream="status")
        marked = [(s.get("recovery"), s.get("released")) for s in samples]
        self.assertEqual(marked[-1], (None, True))
        self.assertLess(marked.index((True, None)), len(marked) - 2)
        self.assertEqual(result["invalid"] + result["failures"], [])
        self.assertIn(
            "s after a release: Metal unknown, state buffers 0.0 MiB (cached "
            "0.0 MiB), KV unknown",
            self.note(result, "load n=5 memory"),
        )

    def test_a_soak_of_the_decode_mix_without_max_tokens_names_itself(self):
        gibibyte = {"phys_footprint_bytes": 7 << 20}
        governor = {"charged_bytes": 2 << 20, "host_telemetry": gibibyte}
        memory = {
            "memory_actual": {"current_bytes": 3 << 20},
            "memory_governor": governor,
        }
        fake = FakeCachingServer(calls=lambda number: False)
        requests, summary, result = self.load(
            fake.answer,
            1.0,
            n=3,
            options={"mix": "decode", "max_tokens": False, "soak": True},
            status=lambda: memory,
        )
        self.assertEqual(set(summary["roles"]), {"decode"})
        (start,) = self.records("l", "start")
        self.assertEqual(start["scenario"], "load")
        self.assertEqual(
            (start["soak"], start["decode_ask"], start["decode_tokens"]),
            (True, clients.LOAD_DECODE_ASK, list(clients.LOAD_DECODE_TOKENS)),
        )
        # Each sample's leak lines, which each window reports.
        gauges = summary["gauges"]
        self.assertEqual(
            gauges["metal_unaccounted"], [1 << 20, float(1 << 20), 1 << 20]
        )
        self.assertEqual(gauges["host"], [4 << 20, float(4 << 20), 4 << 20])
        windows = [n for n in result["notes"] if n.startswith("l soak ")]
        self.assertEqual(len(windows), clients.LOAD_WINDOWS)
        tpot = summary["tpot_ms"]
        self.assertIn(
            f"; TPOT p50 {tpot['p50']} ms, p99 {tpot['p99']} ms; ",
            self.note(result, "load n=3:"),
        )
        self.assertTrue(fake.bodies)
        self.assertFalse(any("max_tokens" in body for body in fake.bodies))
        self.assertEqual({body["temperature"] for body in fake.bodies}, {0})
        # Each answered whole, a client starts its next session.
        level = 3 * clients.LOAD_LEVEL_SESSIONS
        self.assertEqual(
            [r["tag"] for r in requests if r["client"] == 0][:2],
            [f"decode{level}", f"decode{level + 3}"],
        )


class LoadSummaryTests(LoadCase):
    """What a load level's summary and check make of its requests and samples."""

    def test_the_summary_measures_the_load_window(self):
        records = [
            # Two token events after the first, of three chunks and one.
            {
                "kind": "done",
                "role": "agent",
                "start": 1.0,
                "ttft_ms": 100.0,
                "queue_ms": 10.0,
                "prompt": 1000,
                "cached": 800,
                "out": 9,
                "chunks_ms": [100.0, 150.0, 151.0, 152.0, 250.0],
            },
            {"kind": "cut", "role": "chat", "start": 5.0, "ttft_ms": None}
            | {"chunks_ms": []},
            {"kind": "refused", "role": "chat", "start": 6.0, "code": 503}
            | {"error": "frontend_overloaded"},
            # Its second chunk's event may have lost tokens to its end.
            {
                "kind": "unanswered",
                "t": 12.0,
                "role": "cold",
                "start": 7.0,
                "chunks_ms": [2000.0, 2100.0],
                "error": "Deadline: a request still streaming",
            },
            {
                "kind": "done",
                "role": "chat",
                "start": 31.0,
                "ttft_ms": 300.0,
                "queue_ms": 0.0,
                "prompt": 300,
                "cached": None,
                "chunks_ms": [300.0, 340.0, 380.0],
            },
        ]
        samples = [
            load_sample(t, pressure, kv__active_bytes=kv, disk__written_bytes=written)
            for t, pressure, kv, written in (
                (0, "normal", 0, 0),
                (10, "normal", 5, 100),
                (20, "warning", 7, 250),
                (35, "normal", 3, 400),
                (70, "normal", 0, 900),
            )
        ]
        totals = clients.LoadSummary(60, windows=2)
        for record in records:
            totals.add(record)
        summary = totals.summary(samples)

        def spread(n, *values):
            return {"n": n, **dict(zip(("p50", "p95", "p99", "max"), values))}

        expected = {
            "requests": 5,
            "outcomes": {"cut": 1, "done": 2, "refused": 1, "unanswered": 1},
            "errors": {"refused 503 frontend_overloaded": 1, "unanswered Deadline": 1},
            # Nearest rank: the lower of two.
            "ttft_ms": spread(2, 100.0, 300.0, 300.0, 300.0),
            "queue_ms": spread(2, 0.0, 10.0, 10.0, 10.0),
            "itl_ms": spread(6, 16.7, 98.0, 98.0, 98.0),
            # An unanswered request's gaps count too.
            "gap_ms": spread(6, 50.0, 2900.0, 2900.0, 2900.0),
            "tpot_ms": spread(2, 18.8, 40.0, 40.0, 40.0),
            "untimed": {"requests": 1, "tokens": 1},
            # By the usage's tokens, or a chunk a token without.
            "output_tokens": 14,
            "tokens_per_second": 0.2,
            "prefilled": 500,
        }
        self.assertEqual({key: summary[key] for key in expected}, expected)
        # The tokens prefilled of the answers whose usage counts them, by role.
        self.assertEqual(
            {
                role: (m["requests"], m["ttft_ms"]["n"], m["prefill_share"])
                for role, m in summary["roles"].items()
            },
            {"agent": (1, 1, 0.4), "chat": (3, 1, 0.6), "cold": (1, 0, 0.0)},
        )
        # Gauges at their least, mean and largest, counters by their rise.
        self.assertEqual(summary["gauges"]["kv.active_bytes"], [0, 3.0, 7])
        self.assertEqual(summary["gauges"]["memory_pressure"], [0, 0.2, 1])
        first = {
            "t": [0, 30.0],
            "outcomes": expected["outcomes"] | {"done": 1},
            "tokens_per_second": 0.4,
            "kv.active_bytes": [0, 4.0, 7],
            "memory_pressure": [0, 0.33, 1],
            "disk.written_bytes": 250,
            "kv_spill.write_through.bytes": None,
        }
        second = {
            "t": [30.0, 60],
            "outcomes": {"done": 1},
            "tokens_per_second": 0.1,
            "kv.active_bytes": [3, 3.0, 3],
            "memory_pressure": [0, 0.0, 0],
            "disk.written_bytes": 150,
        }
        for window, values in zip(summary["windows"], (first, second), strict=True):
            self.assertEqual({key: window[key] for key in values}, values)

        def intervals(kind, chunks_ms):
            return clients.decode_intervals({"kind": kind, "chunks_ms": chunks_ms})

        self.assertEqual(
            intervals("done", records[0]["chunks_ms"])[1], [50 / 3] * 3 + [98.0]
        )
        self.assertEqual(
            intervals("cut", [0.0, 20.0, 40.0, 41.0]), ([20.0, 20.0], [20.0])
        )
        # Chunks of one event time nothing.
        self.assertEqual(intervals("done", [0.0, 5.0, 8.0]), ([], []))

    def test_the_samples_tell_the_lanes_in_use_and_the_gpu_time(self):
        def lanes(used, queued, **values):
            return load_sample(
                0,
                memory_plan__budget__maximum_batch_width=8,
                state__active_lanes=used,
                scheduler__queued=queued,
                **values,
            )[1]

        # Whether a request waited in the queue while a lane was free.
        for values, free in (
            (lanes(5, 2), 1),
            (lanes(8, 2), 0),
            (lanes(5, 0), 0),
            (load_sample(0)[1], None),
        ):
            self.assertEqual(values[clients.QUEUED_LANE_FREE], free)
        samples = [
            (0, lanes(0, 0, model_timing__prefill__total_wall_ms=100.0)),
            (10, lanes(6, 3, admission__held_behind_refusal=1)),
            (20, lanes(8, 1)),
            (25, lanes(4, 1, model_timing__prefill__total_wall_ms=7600.0)),
        ]
        summary = clients.LoadSummary(30, windows=1).summary(samples)
        (window,) = summary["windows"]
        self.assertEqual(window["model_timing.prefill.total_wall_ms"], 7500.0)
        # The check reads them out on average and at most.
        self.level(8, [0.0, 100.0], events=[level_summary(8, 30, (), samples)])
        self.assertTrue(
            self.note(self.judged(), "load n=8 lanes").startswith(
                "load n=8 lanes: in use 4.5 (prefilling None, decoding None) on "
                "average and 8 (decoding None) at most; a request queued while a "
                "lane was free in 0.5 of the samples; 1.0 held behind a refusal on "
                "average"
            )
        )

    def test_the_samples_tell_the_cached_states_share_of_the_cache(self):
        def cache(states, entries, pages):
            return load_sample(
                0,
                state__bytes=states << 20,
                state__entries=entries,
                kv__pages_cache=pages,
                kv__block_tokens=32,
                memory_plan__model__kv_page_bytes=1 << 20,
            )[1]

        # Three quarters of the cache's bytes are states'; then half.
        held, empty = cache(300, 4, 100), cache(0, 0, 0)
        for values, known in ((held, (0.75, 800.0)), (empty, (None, None))):
            self.assertEqual(
                (values[clients.STATE_SHARE], values[clients.STATE_TOKENS]), known
            )
        samples = [(0, held), (10, cache(100, 2, 100))]
        self.level(8, [0.0, 100.0], events=[level_summary(8, 30, (), samples)])
        self.assertEqual(
            self.note(self.judged(), "load n=8 cache"),
            "load n=8 cache: 3.0 cached states on average, 62 % of the cache's "
            "bytes, 1,200 KV tokens each",
        )

    def test_the_recovery_reports_what_nothing_holds_the_pool_and_leaks(self):
        def values(memory, charged, footprint, kv, states, cached, cells):
            return load_sample(
                0,
                memory_actual__current_bytes=memory,
                memory_governor__charged_bytes=charged,
                memory_governor__host_telemetry__phys_footprint_bytes=footprint,
                kv__allocated_bytes=kv,
                state__allocated_bytes=states,
                state__bytes=cached,
                state__idle_gdn_cells=cells,
                state__idle_draft_rings=cells // 2,
                state__idle_context_windows=1,
            )[1]

        # Of 900 more bytes 100 are nobody's; the footprint grew 40 more.
        self.assertEqual(
            clients.memory_left(
                values(1000, 950, 1200, 100, 400, 300, 2),
                values(1900, 1790, 2140, 400, 900, 500, 6),
            ),
            {
                "retained": {
                    "memory_actual.current_bytes": 100,
                    "memory_governor.host_telemetry.phys_footprint_bytes": 140,
                },
                "idle_pool": {
                    "bytes": 300,
                    "state.idle_gdn_cells": 4,
                    "state.idle_draft_rings": 2,
                    "state.idle_context_windows": 0,
                    "state.idle_cached_cells": None,
                },
                "leaks": {"metal_unaccounted": 60, "host": 40},
            },
        )

    def test_a_load_run_is_judged_on_freezes_and_each_servers_end(self):
        # A request froze at N=8; at N=16 the server still owed bytes at its idle.
        open_gap = {
            "kind": "unanswered",
            "t": 13.0,
            "start": 1.0,
            "client": 0,
            "role": "agent",
            "tag": "agent8-t1",
            "chunks_ms": [100.0, 150.0],
            "error": "Deadline: a request still streaming",
        }
        self.level(8, [100.0, 150.0], events=[open_gap])
        self.assertIn(
            "G4: a client gap of 11.85 s, past 10 s", self.judged()["failures"]
        )
        events = check.Run(self.directory, "l").servers["l-n8"]["events"]
        self.assertEqual(check.summarized(events, 60, 1)["gap_ms"]["max"], 11850.0)
        self.level(8, [100.0, 150.0, 12150.0])
        self.level(16, [100.0, 150.0, 200.0], memory_governor__owed__bytes=4096)
        # Another run's level, whose label begins as this one's files do.
        write_jsonl(self.directory / "l-noane-n8.events.jsonl", [{"kind": "end"}])
        failures = self.judged()["failures"]
        self.assertEqual(
            list(check.Run(self.directory, "l").servers), ["l-n16", "l-n8"]
        )
        self.assertIn("G4: a client gap of 12.00 s, past 10 s", failures)
        self.assertIn("G9: 4096 bytes owed at the end of l-n16", failures)

    def test_metal_held_by_nothing_must_not_rise_over_a_level(self):
        def held(memory, charged, footprint, kv, states):
            return load_sample(
                0,
                memory_actual__current_bytes=memory << 20,
                memory_governor__charged_bytes=charged << 20,
                memory_governor__host_telemetry__phys_footprint_bytes=footprint << 20,
                kv__allocated_bytes=kv << 20,
                state__allocated_bytes=states << 20,
            )[1]

        # N=8's 2 MiB are in the governor's accounts alone.
        before = held(1000, 1100, 1500, 100, 200)
        for n, after in (
            (8, held(1002, 1102, 1502, 100, 200)),
            (16, held(1300, 1400, 1803, 200, 400)),
        ):
            summary = level_summary(n, 60, (), [(0, before)], after)
            self.level(n, [0.0, 100.0], events=[summary])
        result = self.judged()
        self.assertEqual(
            [f for f in result["failures"] if f.startswith("G9")],
            [
                "G9: l-n8's Metal memory held by nothing rose 2.0 MiB from the idle "
                "before its load to the idle after it"
            ],
        )
        for n, metal, footprint, host in ((8, 2, 2, 0), (16, 0, 3, 3)):
            self.assertRegex(
                self.note(result, f"load n={n} memory"),
                f"^load n={n} memory beyond the idle before the load: held by nothing, "
                rf"Metal {metal}\.0 MiB, footprint {footprint}\.0 MiB; .*Metal outside "
                rf"the accounts 0\.0 MiB; footprint outside Metal {host}\.0 MiB$",
            )

    def test_each_levels_gap_p99_is_noted_against_its_units_and_the_widths_cycle(
        self,
    ):
        # Only the stall guard fails a gap past 10 s.
        served = {
            "scheduler__decode_gap_target_ms": 500,
            "scheduler__decode_batches": 100,
            "metrics__decode_cycle_ms": 8000.0,
            "metrics__decode_gap_causes__prefill_unit__gaps": 2,
            "metrics__decode_gap_causes__prefill_unit__ms": 1200.0,
        }
        middle = {"scheduler__decode_batches": 50, "metrics__decode_cycle_ms": 2500.0}
        self.level(2, [0.0, 100.0, 700.0])
        self.level(
            4,
            [0.0, 100.0, 790.0],
            middle,
            scheduler__contended_prefill_ms__p99=560,
            **served,
        )
        self.level(
            8, [0.0, 100.0, 750.0], scheduler__contended_prefill_ms__p99=600, **served
        )
        self.level(16, [0.0, 100.0, 9100.0])
        result = self.judged()
        self.assertEqual(result["invalid"] + result["failures"], [])
        for note in (
            "client gaps: 8, max 9.00 s, p99 9.000 s",
            "l-n2: client gaps 2, p99 600.0 ms, max 600.0 ms, against 575 ms, "
            "1.15 G, and a decode cycle of 0.0 ms; contended prefill units' p99 "
            "unknown; past G by cause none",
            "l-n4: client gaps 2, p99 690.0 ms, max 690.0 ms, against 575 ms, "
            "1.15 G, and a decode cycle of 110.0 ms; contended prefill units' p99 "
            "560.0 ms; past G by cause {'prefill_unit': [2, 1.2]}",
            "l-n8: client gaps 2, p99 650.0 ms, max 650.0 ms, against 575 ms, "
            "1.15 G, and a decode cycle of 80.0 ms; contended prefill units' p99 "
            "600.0 ms; past G by cause {'prefill_unit': [2, 1.2]}",
            "l-n16: client gaps 2, p99 9000.0 ms, max 9000.0 ms, against 575 ms, "
            "1.15 G, and a decode cycle of 0.0 ms; contended prefill units' p99 "
            "unknown; past G by cause none",
        ):
            self.assertIn(note, result["notes"])
        # The cycle is the spans' p99, 110 ms, not their largest.
        cycles = [80.0] * 197 + [110.0, 110.0, 300.0]
        statuses = [
            status(
                commands,
                scheduler__decode_batches=commands,
                metrics__decode_cycle_ms=sum(cycles[:commands]),
            )["status"]
            for commands in range(len(cycles) + 1)
        ]
        self.assertEqual(check.gap_bound(statuses), (500, 110.0))

    def test_the_floors_units_set_the_units_target(self):
        # The split's floor where it takes 517 rows and more (N=8).
        def served(least, floor=900, rest=1100):
            return {
                "ane_ffn__minimum_rows": least,
                "scheduler__decode_gap_target_ms": 500,
                "scheduler__decode_batches": 100,
                "metrics__decode_cycle_ms": 8000.0,
                "scheduler__contended_prefill_ms__p99": 1050,
                "scheduler__prefill_unit_causes__floor__ms__p99": floor,
                "scheduler__prefill_unit_causes__rest__ms__p99": rest,
            }

        self.level(2, [0.0, 100.0, 700.0], **served(517, 500, 560))
        self.level(4, [0.0, 100.0, 1250.0], **served(0))
        self.level(8, [0.0, 100.0, 1250.0], **served(517))
        result = self.judged()
        self.assertEqual(result["invalid"] + result["failures"], [])
        for n, gap, target in (
            (2, 600, "575 ms, 1.15 G"),
            (4, 1150, "1100 ms, the floor's units at p99"),
            (8, 1150, "1100 ms, the split's 517-row floor's units at p99"),
        ):
            self.assertIn(
                f"l-n{n}: client gaps 2, p99 {gap:.1f} ms, max {gap:.1f} ms, "
                f"against {target}, and a decode cycle of 80.0 ms; contended "
                "prefill units' p99 1050.0 ms; past G by cause none",
                result["notes"],
            )


class SoakTests(LoadCase):
    def soaked(self, requests, footprints, events=()):
        """Load run l's check, its N=1 a soak of `requests` and `footprints`."""
        records = [
            {
                "kind": "done",
                "t": start + 1,
                "client": 0,
                "role": "chat",
                "tag": "chat0-t0",
                "start": start,
                "ttft_ms": ttft,
                "queue_ms": 0.0,
                "prompt": 10,
                "cached": 0,
                "out": tokens,
                "chunks_ms": [ttft, ttft + 50.0, ttft + 100.0],
            }
            for start, ttft, tokens in requests
        ]
        samples = [
            status(
                t,
                memory_actual__current_bytes=1000 << 20,
                memory_governor__charged_bytes=1200 << 20,
                memory_governor__host_telemetry__phys_footprint_bytes=footprint << 20,
                kv__allocated_bytes=100 << 20,
                state__allocated_bytes=300 << 20,
            )
            for t, footprint in footprints.items()
        ]
        values = [(s["t"], clients.load_values(s["status"])) for s in samples]
        write_jsonl(
            self.directory / "l-n1.events.jsonl",
            [
                {"kind": "start", "t": 0.0, "scenario": "load", "n": 1, "soak": True},
                *records,
                *events,
                level_summary(1, 60, records, values),
                {"kind": "end", "t": 61.0},
            ],
        )
        write_jsonl(self.directory / "l-n1.status.jsonl", samples)
        result = self.judged()
        failures = [f for f in result["failures"] if f.startswith("Soak")]
        return result["invalid"], failures, result["notes"]

    LEVEL = {0: 1400, 10: 1450, 30: 1500, 50: 1540}
    WORSE = (
        "Soak: l-n1's {} from its load window's second third to its last, more than 10 "
        "% worse"
    )

    def test_a_soak_reads_out_its_windows(self):
        # Its last third's first tokens took over 10 % longer than its second's.
        invalid, failures, notes = self.soaked(
            [(at, 100.0, 3) for at in (5.0, 25.0, 30.0)]
            + [(at, 130.0, 3) for at in (45.0, 50.0)],
            self.LEVEL,
        )
        self.assertEqual(invalid, [])
        self.assertEqual(
            failures,
            [
                self.WORSE.format(f"first token {p} went from 100.0 to 130.0 ms")
                for p in ("p50", "p99")
            ],
        )
        self.assertIn(
            "l-n1 soak, its load window's second third then its last: first token "
            "p50 100.0 then 130.0 ms; first token p99 100.0 then 130.0 ms; decode "
            "gap p99 50.0 then 50.0 ms; output 0.3 then 0.3 tokens/s; footprint "
            "outside Metal 500.0 then 540.0 MiB",
            notes,
        )
        # The first window sent no request.
        windows = [n for n in notes if n.startswith("l-n1 soak ")]
        self.assertEqual(len(windows), clients.LOAD_WINDOWS)
        memory = (
            "Metal 1,000.0 MiB, outside KV and states 600.0 MiB, outside the "
            "accounts -200.0 MiB, footprint outside Metal {} MiB, cached states "
            "unknown, unknown of the cache's bytes, unknown KV tokens each on "
            "average; pressure at most normal"
        )
        self.assertEqual(
            windows[0],
            "l-n1 soak 0-5 s: first token p50 unknown, p99 unknown; decode gaps p99 "
            "unknown; 0 tokens/s; requests {}; " + memory.format("400.0"),
        )
        self.assertEqual(
            windows[6],
            "l-n1 soak 30-35 s: first token p50 100.0 ms, p99 100.0 ms; decode "
            "gaps p99 50.0 ms; 0.6 tokens/s; requests {'done': 1}; "
            + memory.format("500.0"),
        )

    def test_a_soak_fails_output_that_fell_and_a_rise_by_a_measures_size(self):
        # Output's fall is worse; 10 % of a negative footprint would fail any small one.
        for last, footprints, worse in (
            (14, self.LEVEL, ["output went from 2.0 to 1.7 tokens/s"]),
            (18, self.LEVEL, []),
            (20, {0: 900, 30: 900, 50: 895}, []),
            (
                20,
                {0: 900, 30: 900, 50: 915},
                ["footprint outside Metal went from -100.0 to -85.0 MiB"],
            ),
        ):
            requests = [(at, 100.0, 20) for at in (25.0, 30.0, 45.0)]
            invalid, failures, _ = self.soaked(
                [*requests, (50.0, 100.0, last)], footprints
            )
            with self.subTest(last=last, footprints=footprints):
                self.assertEqual(invalid, [])
                self.assertEqual(failures, [self.WORSE.format(each) for each in worse])

    def test_a_soak_measure_a_third_did_not_sample_is_not_judged(self):
        requests = [(at, 100.0, 3) for at in (25.0, 30.0, 45.0, 50.0)]
        polls = [
            {"kind": "status_error", "t": t, "error": "timed out"} for t in (45.0, 50.0)
        ]
        for sent, footprints, events, measures, third in (
            # Its /status polls failed from 40 s on.
            (
                requests,
                {0: 1400, 10: 1450, 30: 1500},
                polls,
                ["footprint outside Metal"],
                "last third",
            ),
            (
                requests,
                {0: 1400, 10: 1450},
                (),
                ["footprint outside Metal"],
                "second third and last third",
            ),
            # No request of its last third had a first token.
            (
                requests[:2],
                self.LEVEL,
                (),
                ["first token p50", "first token p99", "decode gap p99"],
                "last third",
            ),
        ):
            with self.subTest(footprints=footprints):
                invalid, failures, notes = self.soaked(sent, footprints, events)
                self.assertEqual(
                    invalid,
                    [
                        f"soak: l-n1's {measure} has no sample in its load window's "
                        f"{third}"
                        for measure in measures
                    ],
                )
                if events:
                    self.assertIn(
                        "l-n1 soak: 2 /status polls failed, the first at 45 s: timed "
                        "out",
                        notes,
                    )
        self.assertEqual(
            failures, [self.WORSE.format("output went from 0.3 to 0.0 tokens/s")]
        )


class ScorecardTests(LoadCase):
    def scored(self, label, n, requests, meta=None, **start):
        """Load run `label`'s level `n` as it stands, an earlier harness's summary."""
        records = [
            {
                "kind": "done",
                "t": 2.0,
                "client": index,
                "role": role,
                "tag": f"{role}{index}",
                "start": 1.0,
                "ttft_ms": chunks[0],
                "queue_ms": 0.0,
                "prompt": 100,
                "cached": 0,
                "out": len(chunks),
                "chunks_ms": chunks,
            }
            for index, (role, chunks) in enumerate(requests)
        ]
        opening = {"minutes": 0.1, "roles": clients.load_roles(n), "python": "3.13"}
        opening |= {"turns": 32, "turn_tokens": 1000, "gap": 0.5}
        write_jsonl(
            self.directory / f"{label}-n{n}.events.jsonl",
            [
                {"kind": "start", "t": 0.0, "scenario": "load", "n": n}
                | {**opening, **start},
                *records,
                {"kind": "summary", "t": 7.0, "n": n, "seconds": 6.0},
                {"kind": "end", "t": 8.0},
            ],
        )
        meta = {"scenario": "load", "machine": "m5", "model": "m", **(meta or {})}
        meta["parts"] = level_parts(self.directory, label)
        (self.directory / f"{label}.meta.json").write_text(json.dumps(meta))
        return check.Run(self.directory, label)

    def test_a_scorecard_puts_each_level_beside_the_baselines(self):
        # Its level of 16 has no baseline.
        same = [("agent", [1000.0, 1100.0, 1200.0, 1300.0])]
        after = [
            ("agent", [800.0, 880.0, 960.0, 1040.0]),
            ("chat", [300.0, 360.0, 420.0]),
            ("chat", [100.0, 120.0, 140.0]),
        ]
        self.scored("b", 4, same)
        baseline = self.scored("b", 8, [*same, ("chat", [200.0, 250.0, 300.0])])
        self.scored("r", 16, after)
        busy = {"gpu_idle_check": {"ok": False, "max_percent": 40}}
        r = self.scored("r", 8, after, meta=busy)
        q = self.scored("q", 4, same)
        problems, lines = check.scorecard(baseline, [r, q])
        self.assertEqual(problems, [])
        four = lines.index("load n=4, changes against b")
        eight = lines.index("load n=8, changes against b")
        self.assertEqual(
            lines[four + 1 : four + 5],
            [
                "",
                "| | b | r | q |",
                "| --- | ---: | ---: | ---: |",
                "| output tokens/s | 0.7 | - | 0.7 (+0.0 %) |",
            ],
        )
        # Of all requests and of each role's, none judged.
        rows = lines[eight + 4 : lines.index("", eight + 2)]
        self.assertEqual(len(rows), 1 + 3 * (1 + 4 * 3 + 1))
        self.assertFalse(any("PASS" in line or "FAIL" in line for line in lines))
        for row in (
            "| output tokens/s | 1.2 | 1.7 (+41.7 %) | - |",
            "| all whole answers | 2 | 3 (+50.0 %) | - |",
            "| all first token p50 ms | 200.0 | 300.0 (+50.0 %) | - |",
            "| all TPOT p50 ms | 50.0 | 60.0 (+20.0 %) | - |",
            "| agent TPOT p99 ms | 100.0 | 80.0 (-20.0 %) | - |",
            "| chat ITL p95 ms | 50.0 | 60.0 (+20.0 %) | - |",
            "| chat event gap p50 ms | 50.0 | 20.0 (-60.0 %) | - |",
            "| chat event gap max ms | 50.0 | 60.0 (+20.0 %) | - |",
        ):
            self.assertIn(row, rows)
        self.assertNotIn("load n=16, changes against b", lines)
        self.assertEqual(
            lines[-1], "r: not quiet: the GPU was busy at the start (40 %)"
        )
        # The command prints it and exits 0.
        self.assertIn(
            "| all TPOT p50 ms | 50.0 | 60.0 (+20.0 %) |",
            self.printed("b", "r", code=0),
        )

    def printed(self, *labels, code):
        with mock.patch("sys.stdout", io.StringIO()) as printed:
            paths = [str(self.directory / label) for label in labels]
            self.assertEqual(check.main(["scorecard", *paths]), code)
        return printed.getvalue()

    def test_a_scorecard_refuses_runs_of_other_work(self):
        # Any run of other work than the baseline's at n=8 refuses the whole card.
        sent = [("agent", [100.0, 200.0])]
        baseline = self.scored("b", 8, sent)
        decode = {"roles": ["decode"] * 8, "decode_ask": clients.LOAD_DECODE_ASK}
        decode["decode_tokens"] = clients.LOAD_DECODE_TOKENS
        now = self.scored("n", 8, sent, **decode)
        same = self.scored("s", 8, sent, max_tokens=True)
        for against, fields, meta, names in (
            (baseline, {"roles": ["decode"] * 8}, {}, "roles"),
            (baseline, {"max_tokens": False}, {}, "max_tokens"),
            (baseline, {}, {"machine": "m6", "model": "m2"}, "machine, model"),
            (baseline, {"python": "3.12"}, {}, "python"),
            (baseline, {"minutes": 0.2}, {}, "minutes"),
            (
                baseline,
                {"turns": 16, "turn_tokens": 500, "gap": 1.0},
                {},
                "turns, turn_tokens, gap",
            ),
            # One recorded before the start named its ask and max_tokens.
            (now, {"roles": ["decode"] * 8}, {}, "decode_ask, decode_tokens"),
            (now, decode | {"decode_tokens": [2048, 4096, 389]}, {}, "decode_tokens"),
        ):
            with self.subTest(names):
                other = self.scored("o", 8, sent, meta=meta, **fields)
                self.assertEqual(
                    check.scorecard(against, [other, *[same] * (against is baseline)]),
                    (
                        [
                            f"o: its clients at n=8 sent other work than "
                            f"{against.label}'s ({names})"
                        ],
                        [],
                    ),
                )
        mixed = self.scored("m", 8, sent, decode_ask=None, decode_tokens=None)
        self.assertEqual(check.scorecard(baseline, [mixed])[0], [])
        agent = self.scored("g", 8, sent, meta={"scenario": "agent"})
        self.assertEqual(
            check.scorecard(baseline, [agent]), (["g: not a load run"], [])
        )
        self.scored("a", 16, sent)
        self.assertEqual(
            self.printed("b", "a", code=1), "INVALID no run has a level of b's\n"
        )


if __name__ == "__main__":
    unittest.main()
