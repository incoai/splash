import http.client
import http.server
import io
import json
import os
import re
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


def synthetic_corpus() -> str:
    return "\n".join(
        f"line {i}: " + "abcdefghij"[i % 10] * (i % 53) for i in range(40000)
    )


def write_jsonl(path: Path, records) -> None:
    path.write_text("".join(json.dumps(record) + "\n" for record in records))


# Real churn runs' answered requests (their tag, start, t, ttft, prompt and
# cached), one file a run.
CHURN_TRACES = Path(__file__).resolve().parents[1] / "fixtures" / "serving"


def status(t, rows=0, tokens=0, **fields):
    document = {
        "scheduler": {
            "prefill_rows": rows,
            "prefill_batches": 0,
        },
        "metrics": {"decode_output_tokens": tokens, "metal_failures": 0},
        "metal": {"healthy": True},
        "requests": {"failed": 0},
        "thermal_state": "nominal",
        "memory_pressure": "normal",
        "transport": {"restarts": 0},
    }
    for path, value in fields.items():
        node = document
        keys = path.split("__")
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = value
    return {"t": t, "status": document}


def churn_run(directory: Path, label: str, done, samples, events=(), meta=None):
    """A complete churn run's files: done records (tag, start, t), other `events`,
    /status samples, an end record at 960 s and meta."""
    events = [{"kind": "done", "out": 100, **record} for record in done] + [
        *events,
        {"kind": "end", "t": 960},
    ]
    write_jsonl(directory / f"{label}.events.jsonl", events)
    write_jsonl(directory / f"{label}.status.jsonl", samples)
    (directory / f"{label}.out").write_text("DONE\n")
    (directory / f"{label}.meta.json").write_text(
        json.dumps({"scenario": "churn", "build_id": "b1", **(meta or {})})
    )
    return check.Run(directory, label)


def level_parts(directory: Path, label: str) -> list[dict]:
    """The parts of a ttft or load run's meta, of its LABEL-nN files."""
    return [
        {"label": path.name.removesuffix(".events.jsonl"), "stop": check.CLEAN_STOP}
        for path in sorted(directory.glob(f"{label}-n[0-9]*.events.jsonl"))
    ]


class ClientRequestTests(unittest.TestCase):
    def test_idle_ignores_restore_points_waiting_for_a_copy(self):
        idle = {
            "requests": {"submitted": 2, "completed": 2},
            "disk": {"write_behind": {"waiting": 3}},
        }
        self.assertFalse(clients.busy(idle))
        self.assertTrue(
            clients.busy({**idle, "memory_governor": {"owed": {"transfers": 1}}})
        )
        self.assertTrue(
            clients.busy({**idle, "requests": {"submitted": 3, "completed": 2}})
        )
        # A request its deadline ended has ended.
        self.assertFalse(
            clients.busy(
                {**idle, "requests": {"submitted": 3, "completed": 2, "timed_out": 1}}
            )
        )

    def test_serve1_samples_its_idle_status_and_fails_on_an_error(self):
        # One /status before each request and one after the last, so that G8 sees a
        # restart or a Metal failure.
        statuses = iter({"n": i} for i in range(10))

        class FakeStream:
            def __init__(self, port, body, timeout):
                self.sent, self.arrivals, self.error_body = 0.0, [0.5, 0.6, 0.7], ""
                self.began = self.arrivals[0]
                self.status = 500 if "Log s2048" in body else 200
                self.ok = self.status == 200
                self.usage = {"completion_tokens": 3, "prompt_tokens": 300}

        def sampled(directory, label):
            with (Path(directory) / f"{label}.status.jsonl").open() as records:
                return [json.loads(line)["status"]["n"] for line in records]

        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.multiple(
                clients,
                served_model=lambda port: "m",
                wait_idle=lambda port, settle: next(statuses),
                Stream=FakeStream,
            ),
        ):
            clients.run_serve1(1, directory, "ok", samples=2, sizes=(300,))
            self.assertEqual(sampled(directory, "ok"), [0, 1, 2])
            with self.assertRaisesRegex(clients.RequestFailed, "serve1 2048: 500"):
                clients.run_serve1(1, directory, "bad", samples=1, sizes=(300, 2048))
            self.assertEqual(sampled(directory, "bad"), [3, 4])


# A request that fails after its stream began, as the OpenAI dialect's stream
# writes it (server/dialects/openai.py).
FAILED_EVENT = {
    "error": {
        "message": "internal server error",
        "type": "server_error",
        "code": "internal_server_error",
    }
}


def content_event(text):
    return {"choices": [{"index": 0, "delta": {"content": text}}]}


KEEPALIVE = object()
# The server closes the connection there, before the stream's end.
CLOSE = object()


def keepalives_forever():
    while True:
        yield KEEPALIVE


def finished(target, seconds=30):
    """target()'s outcome, ("returned", value) or ("raised", error), or
    ("running", None) if it has not ended within `seconds`."""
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
    """A line a message, `tokens` tokens of its hash but in the first `free` lines; as
    Qwen's, it renders no reasoning of replies before a user message."""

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
    """Streams each chat completion as server.py does: answer(body)'s events (KEEPALIVE,
    CLOSE), or a closed connection or a 503 where `dropped` or `refused` says so."""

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


class ErrorEventTests(unittest.TestCase):
    """A request the server fails after the role chunk went out answers 200
    and ends with an error event: every scenario records it as failed."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = temporary.name

    def events(self, label):
        path = Path(self.directory) / f"{label}.events.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()]

    def test_the_stream_records_the_error_event(self):
        with StreamingServer(lambda body: [content_event("1"), FAILED_EVENT]) as fake:
            stream = clients.Stream(fake.port, "{}")
        self.assertEqual((stream.status, stream.ok), (200, False))
        self.assertEqual(json.loads(stream.error_body), FAILED_EVENT["error"])

    def test_churn_records_an_http_error(self):
        # The engine fails each request during its
        # prefill, after the role chunk.
        def failing(body):
            time.sleep(0.1)
            return [FAILED_EVENT]

        with (
            StreamingServer(failing) as fake,
            mock.patch.object(clients, "CHURN_STAGGER_SECONDS", 0),
        ):
            clients.run_churn(
                fake.port, self.directory, "c", 0.01, [0, 1, 2], poll_seconds=0.05
            )
        kinds = [e["kind"] for e in self.events("c")]
        self.assertNotIn("done", kinds)
        errors = [e for e in self.events("c") if e["kind"] == "http_error"]
        self.assertGreaterEqual(len(errors), 3)
        self.assertTrue(
            all(
                e["code"] == 200 and "internal_server_error" in e["body"]
                for e in errors
            )
        )
        self.assertEqual(len(check.Run(Path(self.directory), "c").errors), len(errors))

    def test_ttft_fails_the_round(self):
        # At N=2 the engine refuses one lane's memory claim
        # in round 0 after the role chunk went out.
        usage = {
            "choices": [],
            "usage": {
                "prompt_tokens": 2000,
                "completion_tokens": 1,
                "prompt_tokens_details": {"cached_tokens": 1900},
            },
        }

        def answer(body):
            if "Round 0." in body and "Conversation 2.1." in body:
                return [FAILED_EVENT]
            return [content_event("OK"), usage]

        with StreamingServer(answer) as fake:
            summary = clients.run_ttft(
                fake.port,
                self.directory,
                "t-n2",
                2,
                rounds=1,
                settle=0,
                poll_seconds=0.05,
                text=synthetic_corpus(),
            )
        self.assertEqual(summary["rounds"], 0)
        (failed,) = [e for e in self.events("t-n2") if e["kind"] == "round_failed"]
        self.assertEqual(len(failed["failures"]), 1)
        self.assertTrue(failed["failures"][0].startswith("200 "))
        self.assertIn("internal_server_error", failed["failures"][0])

    def test_serve1_and_warm_end_on_it(self):
        # serve1's 300-token request fails after its first token; warm's
        # suffix request fails after its role chunk.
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


class TtftRoundTests(unittest.TestCase):
    def test_a_reply_of_reasoning_alone_begins_with_it(self):
        # Flint and Inkling reason with thinking off too; the reply's end is not its
        # first token.
        def answer(body):
            yield reasoning_event("Hm")
            time.sleep(0.2)
            yield usage_event(100, 0)

        with (
            StreamingServer(answer) as fake,
            tempfile.TemporaryDirectory() as directory,
        ):
            stream = clients.Stream(fake.port, "{}")
            recorder = clients.Recorder(directory, "r")
            record = clients.ttft_request_record(stream, recorder)
            recorder.close()
        self.assertLess(record["ttft_ms"], record["total_ms"] - 150)

    def test_each_round_records_the_largest_memory_claims_it_saw(self):
        # In round 0 the second start waits 0.3 s for memory; a tree before schema 7
        # reports none.
        usage = {
            "choices": [],
            "usage": {
                "prompt_tokens": 2000,
                "completion_tokens": 1,
                "prompt_tokens_details": {"cached_tokens": 1900},
            },
        }
        claims = {"waiting": 0, "bytes": 0, "oldest_ms": 0}

        def answer(body):
            if "Round 0." in body and "Conversation 2.1." in body:
                claims.update(waiting=1, bytes=3 << 30, oldest_ms=250)
                time.sleep(0.3)
                claims.update(waiting=0, bytes=0, oldest_ms=0)
            return [content_event("OK"), usage]

        def rounds(status):
            with (
                tempfile.TemporaryDirectory() as directory,
                StreamingServer(answer, status) as fake,
            ):
                clients.run_ttft(
                    fake.port,
                    directory,
                    "t-n2",
                    2,
                    rounds=2,
                    settle=0,
                    poll_seconds=0.02,
                    text=synthetic_corpus(),
                )
                events = (Path(directory) / "t-n2.events.jsonl").read_text()
            return [
                event["memory_governor.claims"]
                for event in map(json.loads, events.splitlines())
                if event["kind"] == "round"
            ]

        self.assertEqual(
            rounds(lambda: {"memory_governor": {"claims": dict(claims)}}),
            [
                {"waiting": 1, "bytes": 3 << 30, "oldest_ms": 250},
                {"waiting": 0, "bytes": 0, "oldest_ms": 0},
            ],
        )
        self.assertEqual(rounds(dict), [None, None])


class UnansweredTests(unittest.TestCase):
    """A request without a whole answer is the server's failure (G8): kept open past its
    time, or closed early."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = temporary.name

    def events(self, label):
        path = Path(self.directory) / f"{label}.events.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()]

    def churn(self, label, answer, dropped=lambda body: False, timeout=30):
        """A churn run of 0.01 min against StreamingServer(answer, dropped) on four
        lanes, and its check."""

        def status():
            return {"memory_plan": {"budget": {"maximum_batch_width": 4}}}

        with (
            StreamingServer(answer, status=status, dropped=dropped) as fake,
            mock.patch.object(clients, "CHURN_STAGGER_SECONDS", 0),
        ):
            outcome = finished(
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
        self.assertEqual(outcome, ("returned", None))
        directory = Path(self.directory)
        (directory / f"{label}.out").write_text("DONE\n")
        (directory / f"{label}.meta.json").write_text(json.dumps({"scenario": "churn"}))
        return self.events(label), check.check_run(check.Run(directory, label))

    def test_keepalives_do_not_hold_a_request_open(self):
        with StreamingServer(lambda body: keepalives_forever()) as fake:
            outcome = finished(lambda: clients.Stream(fake.port, "{}", timeout=0.5), 10)
        self.assertEqual(
            outcome[0], "raised", "keepalives held a request open past its time"
        )
        self.assertIsInstance(outcome[1], clients.Deadline)

    def test_a_stream_cut_before_its_end_raises(self):
        with StreamingServer(lambda body: [content_event("1"), CLOSE]) as fake:
            with self.assertRaisesRegex(ConnectionError, r"before its data: \[DONE\]"):
                clients.Stream(fake.port, "{}")

    def test_churn_records_requests_the_server_keeps_open(self):
        # Each record keeps its request's chunk times, for its gaps.
        usage = {
            "choices": [],
            "usage": {"prompt_tokens": 9000, "completion_tokens": 2},
        }

        def answer(body):
            if "Log 1-" in body:
                yield from keepalives_forever()
            if "Log 2-" in body:
                yield content_event("1")
                yield from keepalives_forever()
            time.sleep(0.2)
            yield from (content_event("1"), content_event("2"), usage)

        events, result = self.churn("c", answer, timeout=1)
        unanswered = {e["tag"]: e for e in events if e["kind"] == "unanswered"}
        self.assertEqual(sorted(unanswered), ["w1-r1", "w2-r1"])
        self.assertTrue(
            all(e["error"].startswith("Deadline: ") for e in unanswered.values())
        )
        self.assertEqual(unanswered["w1-r1"]["chunks_ms"], [])
        self.assertEqual(len(unanswered["w2-r1"]["chunks_ms"]), 1)
        self.assertLess(unanswered["w2-r1"]["chunks_ms"][0], 1000)
        done = {e["tag"].split("-")[0] for e in events if e["kind"] == "done"}
        self.assertEqual(done, {"w0"})
        (g8,) = [f for f in result["failures"] if f.startswith("G8")]
        self.assertTrue(g8.startswith("G8: 2 requests unanswered at the client: "))
        self.assertIn("w1-r1 (Deadline: ", g8)
        self.assertIn("w2-r1 (Deadline: ", g8)

    def test_churn_records_requests_whose_connection_closed(self):
        # w1's second request: its connection closes before any response,
        # or after five tokens, before the stream's end; w0 and w2 work on.
        tokens = [content_event(f"{i}\n") for i in range(30)]
        usage = {
            "choices": [],
            "usage": {"prompt_tokens": 100, "completion_tokens": 30},
        }

        def answer(body):
            return [*tokens[:5], CLOSE] if "Log 1-2:" in body else [*tokens, usage]

        for name, dropped, error in (
            ("no-response", lambda body: "Log 1-2:" in body, "RemoteDisconnected: "),
            (
                "cut",
                lambda body: False,
                "ConnectionError: the stream ended before its data: [DONE]",
            ),
        ):
            with self.subTest(name):
                events, result = self.churn(name, answer, dropped)
                (unanswered,) = [e for e in events if e["kind"] == "unanswered"]
                self.assertEqual(unanswered["tag"], "w1-r2")
                self.assertTrue(unanswered["error"].startswith(error), unanswered)
                done = {e["tag"] for e in events if e["kind"] == "done"}
                self.assertEqual(
                    ("w1-r1" in done, "w1-r2" in done, "w0-r2" in done),
                    (True, False, True),
                )
                self.assertIn(
                    f"G8: 1 requests unanswered at the client: w1-r2 ({error}",
                    "\n".join(result["failures"]),
                )

    def test_a_clients_own_exception_is_not_an_unanswered_request(self):
        # The worker ends with a traceback, and the run as the client's failure.
        usage = {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 2}}

        def answer(body):
            return [content_event("1"), content_event("2"), usage]

        for name, patched in (("body", "chat_body"), ("record", "token_count")):
            with (
                self.subTest(name),
                StreamingServer(answer) as fake,
                mock.patch.object(clients, "CHURN_STAGGER_SECONDS", 0),
                mock.patch.object(clients, patched, side_effect=ValueError("bug")),
                mock.patch.object(threading, "excepthook") as excepthook,
            ):
                outcome = finished(
                    lambda: clients.run_churn(
                        fake.port,
                        self.directory,
                        name,
                        0.01,
                        [0, 1, 2],
                        poll_seconds=0.05,
                    )
                )
                self.assertEqual(outcome[0], "raised", outcome)
                self.assertIsInstance(outcome[1], clients.ClientError)
                self.assertEqual(str(outcome[1]), "a client failed: ValueError: bug")
                self.assertEqual(
                    [call.args[0].exc_type for call in excepthook.call_args_list],
                    [ValueError] * clients.CHURN_WORKERS,
                )
                kinds = {e["kind"] for e in self.events(name)}
                self.assertFalse(kinds & {"done", "unanswered"}, kinds)

    def test_a_sender_that_cannot_connect_fails_alone(self):
        # At N=2 one sender of a round cannot connect, and the round says why.
        usage = {
            "choices": [],
            "usage": {"prompt_tokens": 2000, "completion_tokens": 1},
        }
        connect, lock, refused = (
            http.client.HTTPConnection.connect,
            threading.Lock(),
            [],
        )

        def refuse_one_sender(connection):
            with lock:
                refuse = (
                    threading.current_thread().name.endswith("(send)") and not refused
                )
                if refuse:
                    refused.append(threading.current_thread().name)
            if refuse:
                raise ConnectionRefusedError(61, "Connection refused")
            return connect(connection)

        with (
            StreamingServer(lambda body: [content_event("OK"), usage]) as fake,
            mock.patch.object(http.client.HTTPConnection, "connect", refuse_one_sender),
        ):
            outcome = finished(
                lambda: clients.run_ttft(
                    fake.port,
                    self.directory,
                    "t-n2",
                    2,
                    rounds=1,
                    settle=0,
                    poll_seconds=0.05,
                    text=synthetic_corpus(),
                )
            )
        self.assertEqual(outcome[0], "returned", outcome)
        self.assertEqual((len(refused), outcome[1]["rounds"]), (1, 0))
        (failed,) = [e for e in self.events("t-n2") if e["kind"] == "round_failed"]
        (failure,) = failed["failures"]
        self.assertIn("Connection refused", failure)


def store(t, size):
    """A sample whose only account, the experts', holds `size` bytes."""
    return status(
        t,
        memory_governor__accounts=[{"name": "experts", "current_bytes": size}],
        memory_governor__charged_bytes=size,
    )


class CheckTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def served(self, label="r", gaps=(0.05,) * 20, samples=None, ttft=1.0, **files):
        """A churn run in which every worker completed a request whose token
        events came `gaps` seconds apart."""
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
        return churn_run(self.directory, label, done, samples, **files)

    def test_a_healthy_run_passes(self):
        result = check.check_run(self.served(), minutes=15, build="b1")
        self.assertEqual(result["invalid"] + result["failures"], [])

    def test_g4_fails_a_freeze_and_frequent_stalls(self):
        for name, served in (
            ("freeze", self.served("freeze", gaps=(0.05,) * 500 + (12,))),
            # A request the client stopped waiting for 11 s after its last
            # token.
            (
                "open",
                self.served(
                    "open",
                    gaps=(0.05,) * 500,
                    events=[
                        {
                            "kind": "unanswered",
                            "tag": "w0-r2",
                            "start": 40.0,
                            "t": 52.0,
                            "chunks_ms": [0, 50, 1000],
                            "error": "Deadline: a request still streaming",
                        }
                    ],
                ),
            ),
            ("p99", self.served("p99", gaps=(0.05,) * 90 + (6,) * 10)),
            # Chunks of one token event are one event: they do not dilute
            # the p99 of the gaps between events.
            (
                "events",
                self.served("events", gaps=(0.001,) * 2000 + (0.05,) * 90 + (6,) * 10),
            ),
        ):
            with self.subTest(name):
                self.assertTrue(
                    any(f.startswith("G4") for f in check.check_run(served)["failures"])
                )
        stalled = check.check_run(self.served("stall", gaps=(0.05,) * 200 + (3,)))
        self.assertEqual(stalled["failures"], [])
        self.assertTrue(any("gap of 3.00 s" in note for note in stalled["notes"]))

    def test_g8_fails_the_servers_own_failures(self):
        failing = {
            "restart": [status(0), status(60, transport__restarts=1)],
            "restart before first sample": [
                status(0, transport__restarts=1),
                status(60, transport__restarts=1),
            ],
            "failed": [status(0), status(60, requests__failed=1)],
            "metal": [status(0), status(60, metal__healthy=False)],
            "tick": [status(0), status(60, loop__max_tick_ms=6000)],
        }
        for name, samples in failing.items():
            with self.subTest(name):
                run = self.served(name, samples=samples)
                self.assertTrue(
                    any(f.startswith("G8") for f in check.check_run(run)["failures"])
                )
        exited = self.served("exited", meta={"failure": "server", "error": "exited"})
        (self.directory / "exited.out").write_text("")
        result = check.check_run(exited)
        self.assertEqual(result["invalid"], [])
        self.assertIn("G8: exited", result["failures"])

    def test_g9_fails_a_starved_claim_unsummed_accounts_and_owed_memory(self):
        failing = {
            # 30 s into its resource wait limit: nothing ahead of it worked.
            "starved": [
                store(0, 8),
                status(
                    60,
                    memory_governor__claims__oldest_ms=30_000,
                    admission__stalled_wait_ms=30_000,
                ),
            ],
            "unsummed": [
                store(0, 8),
                status(
                    60,
                    memory_governor__charged_bytes=9,
                    memory_governor__accounts=[{"name": "experts", "current_bytes": 8}],
                ),
            ],
            "owed": [store(0, 8), status(60, memory_governor__owed__bytes=4096)],
        }
        for name, samples in failing.items():
            with self.subTest(name):
                run = self.served(name, samples=samples)
                self.assertTrue(
                    any(f.startswith("G9") for f in check.check_run(run)["failures"])
                )

    def test_g9_reports_a_wait_behind_progress_and_fails_nothing(self):
        # The limit restarts whenever a lane works.
        samples = [
            store(0, 8),
            status(
                30,
                memory_governor__claims__oldest_ms=20_000,
                admission__stalled_wait_ms=1_500,
            ),
            status(
                60,
                memory_governor__claims__oldest_ms=45_000,
                admission__stalled_wait_ms=2_000,
            ),
            status(90, admission__stalled_wait_ms=0),
        ]
        result = check.check_run(self.served("behind", samples=samples))
        self.assertFalse([f for f in result["failures"] if f.startswith("G9")])
        self.assertIn("G9: the longest wait for memory 45000 ms", result["notes"])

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

    def test_a_clients_own_last_request_is_not_in_flight(self):
        # Times round to 0.1 s, so w0's second request reads as sent before its first
        # was answered. Without lanes in /status the engine's four count.
        def samples(lanes, **fields):
            return [
                status(t, memory_plan__budget__maximum_batch_width=lanes, **fields)
                for t in range(0, 181, 60)
            ]

        short = samples(4, scheduler__decode_gap_target_ms=250)
        for name, observed, tokens, overtake in (
            ("long", samples(4), 9000, 120),
            ("turn", samples(4), 1000, 54),
            ("turn unnamed", [status(t) for t in range(0, 181, 60)], 1000, 54),
            ("turn unsampled", [], 1000, 54),
            ("turn eight", samples(8), 1000, 120),
            ("cached", samples(4), 20, 2.25),
            ("cached eight", samples(8), 20, 5.25),
            ("cached sixty-four", samples(64), 20, 5.25),
            ("cached short", short, 20, 3 * 20 / (9020 / 180.0)),
        ):
            with self.subTest(name):
                run = churn_run(
                    self.directory,
                    name,
                    [
                        {
                            "tag": "w0-r1",
                            "start": 0.0,
                            "t": 90.04,
                            "ttft": 15.0,
                            "prompt": 9000,
                            "cached": 0,
                        },
                        {
                            "tag": "w0-r2",
                            "start": 90.0,
                            "t": 180.0,
                            "ttft": 15.0,
                            "prompt": 9000,
                            "cached": 9000 - tokens,
                        },
                    ],
                    observed,
                )
                waits = dict(
                    (record["tag"], seconds)
                    for record, seconds in check.first_token_waits(run)
                )
                rate = (9000 + tokens) / 180.0
                self.assertAlmostEqual(waits["w0-r2"], tokens / rate + overtake)
                # The run's whole check reads that wait out.
                self.assertTrue(
                    [
                        note
                        for note in check.check_run(run)["notes"]
                        if note.startswith("first token: the longest wait")
                    ]
                )

    def test_a_starved_first_token_fails(self):
        # The work ahead of w2's request: what is in flight, its own tokens and what
        # later arrivals may take. A wait of 1.5 times it starves.
        def requests(ttft, prompt, cached):
            return [
                {
                    "tag": f"w{w}-r{r}",
                    "start": 90.0 * (r - 1),
                    "t": 90.0 * r,
                    "ttft": 15.0,
                    "prompt": 9000,
                    "cached": 0,
                }
                for w in (0, 1)
                for r in range(1, 11)
            ] + [
                {
                    "tag": "w2-r1",
                    "start": 0.0,
                    "t": 90.0,
                    "ttft": 15.0,
                    "prompt": 9000,
                    "cached": 0,
                },
                {
                    "tag": "w2-r2",
                    "start": 90.0,
                    "t": 150.0 + ttft,
                    "ttft": ttft,
                    "prompt": prompt,
                    "cached": cached,
                },
            ]

        for name, ttft, prompt, cached, ratio, seconds in (
            ("slow", 209.0, 3000, 0, 1.49, 141),
            ("starved", 212.0, 3000, 0, 1.51, 141),
            ("cache hit", 160.0, 18000, 17000, 1.54, 104),
        ):
            with self.subTest(name):
                run = churn_run(
                    self.directory,
                    name,
                    requests(ttft, prompt, cached),
                    [
                        status(t, memory_plan__budget__maximum_batch_width=4)
                        for t in range(0, 961, 60)
                    ],
                )
                result = check.check_run(run, minutes=15, build="b1")
                self.assertIn(
                    f"first token: the longest wait {ratio:.2f} x the prefill time "
                    f"of the work ahead of it (w2-r2, {ttft:g} s, {seconds} s)",
                    result["notes"],
                )
                self.assertEqual(
                    [f for f in result["failures"] if f.startswith("first token")],
                    []
                    if name == "slow"
                    else [
                        f"first token: w2-r2 waited {ttft:g} s, past 1.5 x {seconds} s, "
                        "the prefill time of the work ahead of it at the run's rate"
                    ],
                )

    def test_shorter_prompts_lead_a_long_one_within_the_share(self):
        # By the long-prompt share of 0.35 they count at most 1 / 0.35 - 1 times its
        # tokens, and those sent after its first token not at all.
        def requests(shorter):
            return [
                {"tag": "w0-r1", "start": 0.0, "t": 90.0, "ttft": 15.0, "prompt": 9000},
                {
                    "tag": "w0-r2",
                    "start": 90.0,
                    "t": 200.0,
                    "ttft": 60.0,
                    "prompt": 9000,
                },
            ] + [
                {
                    "tag": f"w1-r{r}",
                    "start": 90.0 + r,
                    "t": 90.5 + r,
                    "ttft": 0.1,
                    "prompt": 1000,
                }
                for r in (*range(1, shorter + 1), 70)
            ]

        samples = [
            status(t, memory_plan__budget__maximum_batch_width=4)
            for t in range(0, 181, 60)
        ]
        for name, shorter, counted in (
            ("four", 4, 4000),
            ("twenty", 20, 9000 / 0.35 - 9000),
        ):
            with self.subTest(name):
                run = churn_run(self.directory, name, requests(shorter), samples)
                waits = dict(
                    (record["tag"], seconds)
                    for record, seconds in check.first_token_waits(run)
                )
                rate = (18000 + 1000 * (shorter + 1)) / 200.0
                self.assertAlmostEqual(waits["w0-r2"], (9000 + counted) / rate + 120)

    def test_a_real_freeze_starves_and_a_real_run_does_not(self):
        # Two real churn runs (CHURN_TRACES): a freeze at 1.83 times the work ahead, and
        # a release check at most at 0.89.
        for name, longest, starved in (
            (
                "churn-freeze",
                "1.83 x",
                "w2-resend16 waited 1055.54 s, past 1.5 x 576 s",
            ),
            ("churn-studio", "0.89 x", None),
        ):
            with self.subTest(name):
                done = [
                    json.loads(line)
                    for line in (CHURN_TRACES / f"{name}.jsonl")
                    .read_text()
                    .splitlines()
                ]
                samples = [status(0, memory_plan__budget__maximum_batch_width=4)]
                result = check.check_run(churn_run(self.directory, name, done, samples))
                (note,) = [n for n in result["notes"] if n.startswith("first token")]
                self.assertTrue(
                    note.startswith(f"first token: the longest wait {longest} "), note
                )
                self.assertEqual(
                    [f for f in result["failures"] if f.startswith("first token")],
                    [
                        f"first token: {starved}, the prefill time of the work ahead "
                        "of it at the run's rate"
                    ]
                    if starved
                    else [],
                )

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
        other = self.served("build", meta={"build_id": "b2"})
        self.assertTrue(check.check_run(other, build="b1")["invalid"])
        self.served("cut")
        for incomplete in ("", "not DONE\n"):
            (self.directory / "cut.out").write_text(incomplete)
            self.assertTrue(
                check.check_run(check.Run(self.directory, "cut"))["invalid"]
            )
        self.assertTrue(
            check.check_run(self.served("resident"), streamed=True)["invalid"]
        )

    def test_only_a_comparison_needs_a_quiet_machine(self):
        # A run's own check notes what made its machine loud, and passes.
        windowserver = [[410, 36.6, 0.2, "WindowServer", False]]
        busy = {"gpu_idle_check": {"ok": False, "max_percent": 40, "waited_s": 600}}
        # On the M5 Pro: a touch within a sampling period, or a sleep
        # assertion of a process the run did not start other than powerd.
        powerd = "pid 351(powerd): PreventUserIdleSystemSleep named: display on"
        ours = "pid 7(python3): PreventUserIdleSystemSleep named: benchmark"
        cases = {
            "hot": ({"samples": [status(0), status(60, thermal_state="serious")]}, []),
            "display": ({"meta": {"ps": [{"rows": windowserver}]}}, []),
            "busy": ({"meta": busy}, []),
            "touched": ({}, [{"hid_idle_s": 3.0, "holders": [powerd]}]),
            "held": ({}, [{"hid_idle_s": 900.0, "holders": ["pid 8(Music): Prevent"]}]),
            "quiet": ({}, [{"hid_idle_s": 900.0, "holders": [powerd, ours]}]),
        }
        for name, (files, idle) in cases.items():
            with self.subTest(name):
                write_jsonl(self.directory / f"{name}.idle.jsonl", idle)
                meta = {"pids": [7], **files.pop("meta", {})}
                run = self.served(name, meta=meta, **files)
                result = check.check_run(run, minutes=15, build="b1")
                self.assertEqual(result["invalid"] + result["failures"], [])
                noted = [n for n in result["notes"] if n.startswith("not quiet: ")]
                self.assertEqual(bool(noted), name != "quiet", result["notes"])
                self.assertEqual(bool(check.not_quiet(run)), name != "quiet")
        display = self.served(
            "display-a", meta={"build_id": "a", "ps": [{"rows": windowserver}]}
        )
        rounds = [
            self.served(f"q{i}", meta={"build_id": build})
            for i, build in enumerate("abb")
        ]
        problems, _ = check.compare([*rounds, display])
        self.assertEqual(
            problems,
            [
                "display-a: a process this run did not start in the top five "
                "by CPU: WindowServer at 36.6 %"
            ],
        )

    def test_the_cli_exits_1_on_a_failed_run(self):
        self.served(
            "good", samples=[status(t, streamed_experts__cap_bytes=1) for t in (0, 960)]
        )
        self.served("bad", gaps=(12,))
        for label, code in (("good", 0), ("bad", 1)):
            with self.subTest(label), mock.patch("sys.stdout", io.StringIO()) as out:
                argv = [
                    "run",
                    str(self.directory),
                    label,
                    "--minutes",
                    "15",
                    "--streamed",
                ]
                self.assertEqual(check.main(argv), code, out.getvalue())

    def test_compare_judges_two_builds_in_abba_order(self):
        def rounds(name, builds, slower=1.0):
            return [
                self.served(
                    f"{name}{i}",
                    ttft=1.0 * (slower if build == "b" else 1.0),
                    meta={"build_id": build},
                )
                for i, build in enumerate(builds)
            ]

        problems, lines = check.compare(rounds("same", "abba"))
        self.assertEqual(problems, [])
        self.assertTrue(lines)
        problems, _ = check.compare(rounds("slow", "abba", slower=1.2))
        self.assertIn("churn_ttft_s: fail", problems)
        problems, _ = check.compare(rounds("one", "aaaa"))
        self.assertTrue(any("both builds" in p for p in problems))
        problems, _ = check.compare(rounds("mixed", "abab"))
        self.assertTrue(any("A B B A" in p for p in problems))

        def ttft_rounds(name, slower):
            for i, build in enumerate("abba"):
                label = f"{name}{i}"
                factor = slower if build == "b" else 1.0
                requests = [
                    {"kind": "request", "n": 2, "round": r, "conv": c}
                    | {"ttft_ms": (900 + 10 * r + c) * factor}
                    for r in range(3)
                    for c in range(2)
                ]
                write_jsonl(self.directory / f"{label}-n2.events.jsonl", requests)
                write_jsonl(self.directory / f"{label}-n2.status.jsonl", [status(0)])
                (self.directory / f"{label}.out").write_text("DONE\n")
                (self.directory / f"{label}.meta.json").write_text(
                    json.dumps(
                        {"scenario": "ttft", "build_id": build}
                        | {"parts": level_parts(self.directory, label)}
                    )
                )
                yield check.Run(self.directory, label)

        problems, lines = check.compare(list(ttft_rounds("ttft", 1.0)))
        self.assertEqual(problems, [])
        self.assertTrue(any(line.startswith("ttft_n2_ttft_ms") for line in lines))
        problems, _ = check.compare(list(ttft_rounds("ttftslow", 1.2)))
        self.assertIn("ttft_n2_ttft_ms: fail", problems)

    def test_compare_requires_the_same_work_in_all_four_rounds(self):
        def rounds():
            result = []
            for i, build in enumerate("abba"):
                run = self.served(
                    f"round{i}", meta={"build_id": build, "scenario": "ttft"}
                )
                run.done = []
                run.events = [
                    dict(kind="request", n=n, round=0, conv=c, ttft_ms=120)
                    for n in (1, 2)
                    for c in range(n)
                ]
                run.events.append(dict(kind="summary", n=2, prompts_sha256="abc"))
                result.append(run)
            return result

        for issue in (
            "level",
            "duplicate",
            "corpus",
            "metric",
            "nan",
            "machine",
            "build",
        ):
            with self.subTest(issue=issue):
                runs = rounds()
                target = runs[1]
                if issue == "level":
                    target.events = target.events[:1]
                elif issue == "duplicate":
                    target.events[2] = target.events[1]
                elif issue == "corpus":
                    target.events[-1]["prompts_sha256"] = "other"
                elif issue == "metric":
                    target.events[2]["ttft_ms"] = None
                elif issue == "nan":
                    target.events[2]["ttft_ms"] = float("nan")
                elif issue == "machine":
                    target.meta["machine"] = "studio"
                else:
                    runs[1].build = runs[2].build = None
                problems, _ = check.compare(runs)
                self.assertTrue(problems)

    def test_compare_allows_different_counts_for_a_timed_run(self):
        runs = [
            self.served(f"round{i}", meta={"build_id": build})
            for i, build in enumerate("abba")
        ]
        runs[1].done.append(dict(runs[1].done[-1], tag="w2-r2"))
        self.assertEqual(check.compare(runs)[0], [])
        runs[1].meta["minutes"] = 5
        self.assertTrue(check.compare(runs)[0])
        runs[1].meta["minutes"] = 30
        self.assertTrue(check.check_run(runs[1])["failures"])

    def test_compare_requires_decode_for_multi_token_answers(self):
        runs = [
            self.served(f"round{i}", meta={"build_id": build})
            for i, build in enumerate("abba")
        ]
        request = runs[1].done[0]
        for tps in (None, 0, True):
            request["decode_tps"] = tps
            self.assertIn(
                "churn_decode_ms_per_token: invalid timing sample",
                check.compare(runs)[0],
            )
        for out in (0, 1):
            request.update(out=out, decode_tps=None)
            self.assertEqual(check.compare(runs)[0], [])
        # A timed run may have fewer samples, but no request can lose its
        # count, even if a decode timing was recorded.
        for tps in (None, 20.0):
            request["decode_tps"] = tps
            del request["out"]
            self.assertTrue(check.compare(runs)[0])
            for out in (None, False, True, 0.0, 1.0, -1, "2"):
                request["out"] = out
                self.assertTrue(check.compare(runs)[0], (tps, out))

        for sample in runs:
            sample.meta["scenario"] = "serve1"
            sample.done = []
            sample.events = [
                dict(kind="request", size=2048, sample=0, out=100, ttft_ms=120)
            ]
        problems, _ = check.compare(runs)
        self.assertIn(
            "serve1_2048_decode_ms_per_token: invalid timing sample", problems
        )
        for sample in runs:
            sample.events[0]["out"] = 1
        self.assertEqual(check.compare(runs)[0], [])

    def test_serve1_workload_leaves_out_how_long_replies_were(self):
        runs = [
            self.served(f"round{i}", meta={"build_id": build, "scenario": "serve1"})
            for i, build in enumerate("abba")
        ]
        for served in runs:
            served.done = []
            served.events = [
                dict(
                    kind="request",
                    size=2048,
                    sample=sample,
                    out=100,
                    ttft_ms=120,
                    decode_ms_per_token=20.0,
                )
                for sample in range(2)
            ]
        # A one-token reply has no decode interval: the same request, but one
        # decode sample fewer.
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
            for out in (0, 1, 32, None, False, True, -1, 1.0, "2"):
                stream.usage = {} if out is None else {"completion_tokens": out}
                runs = []
                for i, build in enumerate("abba"):
                    label = f"round{i}"
                    clients.run_serve1(
                        1, self.directory, label, samples=1, sizes=(300,)
                    )
                    (self.directory / f"{label}.out").write_text("DONE\n")
                    (self.directory / f"{label}.meta.json").write_text(
                        json.dumps({"scenario": "serve1", "build_id": build})
                    )
                    runs.append(check.Run(self.directory, label))
                problems, lines = check.compare(runs)
                recorded = runs[0].events[0]["out"]
                if type(out) is int and out >= 0:
                    self.assertEqual(recorded, out)
                    self.assertEqual(problems, [])
                    self.assertEqual(len(lines), 2 if out > 1 else 1)
                else:
                    self.assertIsNone(recorded)
                    self.assertTrue(problems, out)

    def test_compare_uses_actual_settings_and_distinct_runs(self):
        runs = [
            self.served(
                f"round{i}",
                meta={
                    "build_id": build,
                    "server_args": f"--persistent-cache --cache-dir /tmp/run{i}",
                },
            )
            for i, build in enumerate("abba")
        ]
        runs[1].meta.update(
            server_args="--persistent-cache  --cache-dir='another cache'",
            env={"CHURN_BASE": clients.CHURN_DEFAULT_BASE},
        )
        self.assertEqual(check.compare(runs)[0], [])
        self.assertTrue(check.compare([runs[0], runs[1], runs[1], runs[0]])[0])
        runs[1].meta["server_args"] += " --max-memory 15G"
        self.assertTrue(check.compare(runs)[0])

    def test_missing_times_cannot_cancel_out_across_rounds(self):
        runs = []
        for i, build in enumerate("abba"):
            run = self.served(f"round{i}", meta={"build_id": build, "scenario": "ttft"})
            run.done = []
            run.events = [
                dict(
                    kind="request",
                    n=2,
                    round=0,
                    conv=c,
                    ttft_ms=5 if c == i % 2 else None,
                )
                for c in range(2)
            ]
            runs.append(run)
        self.assertTrue(check.compare(runs)[0])


class RunTests(unittest.TestCase):
    def test_outputs_resolving_into_models_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            models = root / "tree" / "install" / "models" / "blob"
            models.mkdir(parents=True)
            (root / "results").symlink_to(models)
            with self.assertRaisesRegex(run.RunError, "install/models"):
                run.refuse_protected(root / "results" / "run1")
            home = root / "home"
            (home / ".cache" / "huggingface" / "hub").mkdir(parents=True)
            (root / "cache").symlink_to(home / ".cache" / "huggingface" / "hub")
            with mock.patch.dict(os.environ, {"HOME": str(home)}):
                with self.assertRaisesRegex(run.RunError, "huggingface"):
                    run.refuse_protected(root / "cache")
                with self.assertRaisesRegex(run.RunError, "install/models"):
                    run.main(
                        [
                            "--tree",
                            directory,
                            "--machine",
                            "m6",
                            "--model",
                            "m",
                            "--scenario",
                            "churn",
                            "--label",
                            "x",
                            "--out",
                            str(root / "results"),
                        ]
                    )
            self.assertEqual(
                run.refuse_protected(root / "elsewhere"),
                Path(os.path.realpath(root / "elsewhere")),
            )

    def test_snapshots_are_taken_while_the_server_serves(self):
        # The process snapshots that void a run see its server and engine
        # among the run's own: none before it is ready or after it stopped.
        events = []

        class FakeServer:
            def __init__(self, tree, root, model, port, server_args, log):
                self.process = mock.Mock(pid=4242, **{"poll.return_value": None})

            def wait_ready(self):
                events.append("ready")
                return 1.0

            def processes(self):
                return {4242, 4243}

            def stop(self):
                events.append("stop")
                return {"signals": ["SIGINT"], "exit": 0, "left_running": []}

        def snapshot(ours):
            events.append(frozenset(ours))
            return {"at": 0.0, "rows": [], "therm": ""}

        with tempfile.TemporaryDirectory() as directory:
            tree = Path(directory)
            (tree / "build").mkdir()
            (tree / "build" / "splash").write_bytes(b"splash")
            with (
                mock.patch.multiple(
                    run,
                    Server=FakeServer,
                    ps_snapshot=snapshot,
                    port_answers=lambda port: False,
                    tree_build_id=lambda tree: "src-1",
                    host_memory=lambda: {},
                    check_identity=lambda port, server, build_id: {
                        "pid": 4242,
                        "build_id": build_id,
                        "thermal_state": "nominal",
                    },
                ),
                mock.patch.object(run.clients, "run_serve1", return_value=None),
            ):
                code = run.main(
                    [
                        "--tree",
                        directory,
                        "--machine",
                        "studio",
                        "--model",
                        "m",
                        "--model-root",
                        directory,
                        "--scenario",
                        "serve1",
                        "--label",
                        "s",
                        "--out",
                        f"{directory}/out",
                    ]
                )
            meta = json.loads((tree / "out" / "s.meta.json").read_text())
        self.assertEqual(code, 0)
        self.assertEqual(events[0], "ready")
        self.assertEqual(events[-1], "stop")
        snapshots = events[1:-1]
        self.assertEqual(len(snapshots), 2)
        self.assertTrue(all({4242, 4243} <= ours for ours in snapshots), snapshots)
        self.assertTrue({4242, 4243} <= set(meta["pids"]))

    def test_the_servers_own_failures_are_recorded_as_such(self):
        # But not a client's own failure; run.py's refusals have kinds of their own.
        exited = {}

        class FakeServer:
            def __init__(self, tree, root, model, port, server_args, log):
                self.process = mock.Mock(pid=4242, returncode=-9)
                self.process.poll = lambda: exited.get("code")

            def wait_ready(self):
                return 1.0

            def processes(self):
                return {4242}

            def stop(self):
                return {"signals": [], "exit": -9, "left_running": []}

        def recorded(label, serve1):
            with tempfile.TemporaryDirectory() as directory:
                tree = Path(directory)
                (tree / "build").mkdir()
                (tree / "build" / "splash").write_bytes(b"splash")
                with (
                    mock.patch.multiple(
                        run,
                        Server=FakeServer,
                        ps_snapshot=lambda ours: {"at": 0.0, "rows": [], "therm": ""},
                        port_answers=lambda port: False,
                        tree_build_id=lambda tree: "src-1",
                        host_memory=lambda: {},
                        check_identity=lambda port, server, build_id: {
                            "pid": 4242,
                            "build_id": build_id,
                            "thermal_state": "nominal",
                        },
                    ),
                    mock.patch.object(run.clients, "run_serve1", side_effect=serve1),
                ):
                    code = run.main(
                        [
                            "--tree",
                            directory,
                            "--machine",
                            "studio",
                            "--model",
                            "m",
                            "--model-root",
                            directory,
                            "--scenario",
                            "serve1",
                            "--label",
                            label,
                            "--out",
                            f"{directory}/out",
                        ]
                    )
                meta = json.loads((tree / "out" / f"{label}.meta.json").read_text())
            return code, meta.get("failure"), meta.get("error")

        def failed_request(*args, **kwargs):
            raise clients.RequestFailed("serve1 14336: 500 engine_execution_failed")

        self.assertEqual(
            recorded("request", failed_request),
            (1, "request", "serve1 14336: 500 engine_execution_failed"),
        )

        def server_gone(*args, **kwargs):
            exited["code"] = -9

        self.assertEqual(
            recorded("gone", server_gone),
            (1, "server", "the server exited -9 during the scenario"),
        )

        def connection_refused(*args, **kwargs):
            raise ConnectionRefusedError(61, "Connection refused")

        code, failure, error = recorded("refused", connection_refused)
        self.assertEqual((code, failure), (1, "server"))
        self.assertTrue(error.startswith("the server exited -9 during the scenario: "))
        # Alive on 127.0.0.1, the server refuses a request,
        # leaves its 14K request's stream to time out, or never goes idle.
        exited.clear()
        self.assertEqual(
            recorded("alive", connection_refused),
            (1, "server", "ConnectionRefusedError: [Errno 61] Connection refused"),
        )

        def wedged(*args, **kwargs):
            raise TimeoutError("timed out")

        self.assertEqual(
            recorded("wedged", wedged), (1, "server", "TimeoutError: timed out")
        )

        # A request it kept streaming past --request-seconds.
        def expired(*args, **kwargs):
            raise clients.Deadline("a request still streaming 2137 s after its send")

        self.assertEqual(
            recorded("expired", expired),
            (1, "server", "Deadline: a request still streaming 2137 s after its send"),
        )

        def owing(*args, **kwargs):
            raise RuntimeError("server did not go idle")

        self.assertEqual(
            recorded("owing", owing),
            (1, "server", "RuntimeError: server did not go idle"),
        )

        def client_failed(*args, **kwargs):
            raise clients.ClientError("a churn client failed: ValueError: bug")

        self.assertEqual(
            recorded("client", client_failed),
            (1, "client", "a churn client failed: ValueError: bug"),
        )

    def test_a_server_must_stop_on_sigint_with_exit_0_and_its_engine_gone(self):
        # G8 fails one that needs more than SIGINT, or leaves its engine running; a
        # child stands in for the engine.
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
        with tempfile.TemporaryDirectory() as directory:
            for name, setup in children.items():
                server = run.Server.__new__(run.Server)
                server.log = (Path(directory) / f"{name}.log").open("w")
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
                    stops[name] = server.stop()
        self.assertEqual(
            stops,
            {
                "clean": {"signals": ["SIGINT"], "exit": 0, "left_running": []},
                "deaf": {
                    "signals": ["SIGINT", "SIGTERM"],
                    "exit": -15,
                    "left_running": [engines["deaf"]],
                },
                "stray": {
                    "signals": ["SIGINT"],
                    "exit": 0,
                    "left_running": [engines["stray"]],
                },
                "gone": {"signals": [], "exit": 3, "left_running": []},
                "killed": {
                    "signals": [],
                    "exit": -9,
                    "left_running": [engines["killed"]],
                },
            },
        )
        # The engines left running were killed.
        deadline = time.monotonic() + 10
        listed = ["ps", "-o", "pid=", "-p", ",".join(map(str, engines.values()))]
        while run.command_output(listed) and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertEqual(run.command_output(listed), "")

        def stopped_by(stop):
            class FakeServer:
                def __init__(self, tree, root, model, port, server_args, log):
                    self.process = mock.Mock(pid=4242, **{"poll.return_value": None})

                def wait_ready(self):
                    return 1.0

                def processes(self):
                    return {4242}

                def stop(self):
                    return stop

            return FakeServer

        for name, failed in (
            ("clean", False),
            ("deaf", True),
            ("stray", True),
            ("gone", True),
        ):
            with self.subTest(name), tempfile.TemporaryDirectory() as directory:
                tree = Path(directory)
                (tree / "build").mkdir()
                (tree / "build" / "splash").write_bytes(b"splash")
                with (
                    mock.patch.multiple(
                        run,
                        Server=stopped_by(stops[name]),
                        ps_snapshot=lambda ours: {"at": 0.0, "rows": [], "therm": ""},
                        port_answers=lambda port: False,
                        tree_build_id=lambda tree: "src-1",
                        host_memory=lambda: {},
                        check_identity=lambda port, server, build_id: {
                            "pid": 4242,
                            "build_id": build_id,
                            "thermal_state": "nominal",
                        },
                    ),
                    mock.patch.object(run.clients, "run_serve1", return_value=None),
                ):
                    code = run.main(
                        [
                            *("--tree", directory, "--machine", "other"),
                            *("--model", "m", "--model-root", directory),
                            *("--scenario", "serve1", "--label", "s"),
                            *("--out", f"{directory}/out"),
                        ]
                    )
                meta = json.loads((tree / "out" / "s.meta.json").read_text())
                self.assertEqual(code, 0)
                self.assertEqual(meta["parts"][0]["stop"], stops[name])
                result = check.check_run(check.Run(tree / "out", "s"))
                stopped = [f for f in result["failures"] if "did not stop" in f]
                self.assertEqual(bool(stopped), failed, result)

    def test_gpu_utilization_reads_ioreg(self):
        line = (
            '  | "PerformanceStatistics" = {"In use system memory"=1,'
            '"Device Utilization %"=37,"Renderer Utilization %"=12}'
        )
        with mock.patch.object(run, "command_output", return_value=line):
            self.assertEqual(run.gpu_utilization(), 37)

    def test_a_persistent_cache_needs_a_directory_of_its_own(self):
        def parsed(server_args):
            return run.parse_args(
                ["--tree", ".", "--machine", "m5", "--model", "m", "--label", "l"]
                + ["--out", "o", "--scenario", "load", f"--server-args={server_args}"]
            )

        # Each option whole or by a prefix, as the server's parser takes it.
        for refused in (
            "--persistent-cache",
            "--max-memory 26G --persistent-cache",
            "--persistent",
        ):
            with (
                mock.patch("sys.stderr", io.StringIO()) as error,
                self.assertRaises(SystemExit),
            ):
                parsed(refused)
            self.assertIn("needs a --cache-dir of its own", error.getvalue())
        for allowed in (
            "",
            "--ple-memory 198M",
            "--persistent-cache --cache-dir /tmp/c",
            "--cache-dir=/tmp/c --persistent-cache",
            "--persistent --cache-d /tmp/c",
        ):
            self.assertEqual(parsed(allowed).server_args, allowed)

    def test_a_port_that_answers_is_refused(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            port = listener.getsockname()[1]
            self.assertTrue(run.port_answers(port))
            with tempfile.TemporaryDirectory() as directory:
                code = run.main(
                    [
                        "--tree",
                        directory,
                        "--machine",
                        "m6",
                        "--model",
                        "m",
                        "--scenario",
                        "churn",
                        "--label",
                        "busy",
                        "--out",
                        directory,
                        "--port",
                        str(port),
                    ]
                )
                self.assertEqual(code, 1)
                self.assertIn(
                    "already answers", (Path(directory) / "busy.out").read_text()
                )
                meta = json.loads((Path(directory) / "busy.meta.json").read_text())
                self.assertEqual((meta["complete"], meta["failure"]), (False, "port"))
        self.assertFalse(run.port_answers(port))


if __name__ == "__main__":
    unittest.main()


MIB = 1 << 20


def reasoning_event(text):
    return {"choices": [{"index": 0, "delta": {"reasoning_content": text}}]}


def call_events(call_id, name, arguments):
    """A tool call as server.py streams it: a delta that names it, then its
    arguments' JSON text in two pieces."""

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


def usage_event(prompt, cached, deduplicated=0):
    return {
        "choices": [],
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": 20,
            "prompt_tokens_details": {"cached_tokens": cached},
            "completion_tokens_details": {"reasoning_tokens": 5},
        },
        "metrics": {
            "cache": {"status": "hit", "deduplicated_tokens": deduplicated},
            "prefill": {"tokens": prompt - cached},
        },
    }


class FakeCachingServer:
    """Answers each request with reasoning, a sentence and a call where calls(number)
    holds; /status counts 10 MiB a request, and 1 MiB more a read up to `late`."""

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


class ConversationScenarioTests(unittest.TestCase):
    """The agent, edit and drift scenarios: what their turns send, and what
    they record of the cache's writes and of the drift's comparisons."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = temporary.name
        # The tail ends once the cache has written nothing for 0.2 s.
        for name, seconds in (
            ("TAIL_QUIET_SECONDS", 0.2),
            ("TAIL_LIMIT_SECONDS", 5.0),
            ("TAIL_POLL_SECONDS", 0.02),
        ):
            patch = mock.patch.object(clients, name, seconds)
            patch.start()
            self.addCleanup(patch.stop)

    def events(self, label, kind):
        path = Path(self.directory) / f"{label}.events.jsonl"
        return [
            event
            for event in map(json.loads, path.read_text().splitlines())
            if event["kind"] == kind
        ]

    def run_scenario(self, scenario, fake, label, **options):
        with StreamingServer(
            fake.answer, fake.status, template=fake.template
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
        # A reply of a reasoning and a tool call alone began with its
        # reasoning, though it has no content chunk.
        events = [
            reasoning_event("Read "),
            reasoning_event("it."),
            *call_events("call_7", "read_file", '{"part": 3}'),
        ]
        with StreamingServer(lambda body: events) as fake:
            stream = clients.Stream(fake.port, "{}")
        self.assertEqual(
            stream.message(),
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Read it.",
                "tool_calls": [
                    {
                        "id": "call_7",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"part": 3}'},
                    }
                ],
            },
        )
        self.assertEqual(len(stream.arrivals), len(events))
        self.assertTrue(stream.sent <= stream.began <= stream.ended)
        with StreamingServer(lambda body: [content_event("OK")]) as fake:
            plain = clients.Stream(fake.port, "{}")
        self.assertEqual(plain.message(), {"role": "assistant", "content": "OK"})

    def test_an_agent_turn_sends_the_reply_and_the_tools_result_after_it(self):
        fake = FakeCachingServer()
        self.run_scenario(clients.run_agent, fake, "a", conversations=2, turns=3)
        self.assertEqual(len(fake.bodies), 6)
        self.assertTrue(all(body["tools"] for body in fake.bodies))
        first, second = fake.of(0), fake.of(1)
        self.assertEqual((len(first), len(second)), (3, 3))
        # The conversations share their system prompt and differ from their
        # tasks on.
        self.assertEqual(first[0][0], second[0][0])
        self.assertEqual(first[0][0]["role"], "system")
        self.assertNotEqual(first[0][1], second[0][1])
        for conversation, requests in enumerate((first, second)):
            for turn, (before, after) in enumerate(zip(requests, requests[1:])):
                # Each turn only adds to the conversation: the reply as the
                # server streamed it, then the result of its call.
                self.assertEqual(after[: len(before)], before)
                reply, result = after[len(before) :]
                number = fake.bodies.index(
                    next(b for b in fake.bodies if b["messages"] == before)
                )
                self.assertEqual(
                    reply,
                    {
                        "role": "assistant",
                        "content": f"Reply {number + 1}.",
                        "reasoning_content": f"Thought {number + 1}.",
                        "tool_calls": [
                            {
                                "id": f"call_{number + 1}",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": '{"part": %d}' % (number + 1),
                                },
                            }
                        ],
                    },
                )
                self.assertEqual(
                    (result["role"], result["tool_call_id"]),
                    ("tool", f"call_{number + 1}"),
                )
                head = f"# module {conversation}, part {turn}\n"
                self.assertTrue(result["content"].startswith(head))
                # About 200 tokens of the corpus, whole lines of it.
                size = len(result["content"]) - len(head)
                self.assertTrue(600 <= size <= 200 * 4.08, size)
        results = [request[-1]["content"] for request in first[1:] + second[1:]]
        self.assertEqual(len(set(results)), 4)
        requests = self.events("a", "request")
        self.assertEqual(
            [(r["turn"], r["turn_kind"], r["conv"]) for r in requests],
            [(0, "first", 0), (0, "first", 1), (1, "loop", 0), (1, "loop", 1)]
            + [(2, "loop", 0), (2, "loop", 1)],
        )
        self.assertTrue(all(r["calls"] == 1 and r["reasoning"] == 5 for r in requests))
        self.assertTrue(all(r["deduplicated"] == 32 for r in requests))
        # Each prompt, as the server tokenizes it, extends the previous one.
        self.assertEqual(
            [(r["prompt"], r["tokenized"], r["shared"]) for r in requests],
            [(1000, 1000, None)] * 2
            + [(3000, 3000, 1000)] * 2
            + [(5000, 5000, 3000)] * 2,
        )

    def test_a_turn_records_what_its_prompt_shares_with_the_previous(self):
        # Reply 2 calls no tool, so turn 2's prompt changes from reply 1 on: it shares
        # the task's 1,000 tokens.
        fake = FakeCachingServer(calls=lambda number: number != 2)
        self.run_scenario(clients.run_agent, fake, "a", conversations=1, turns=4)
        self.assertEqual(
            [
                (r["prompt"], r["tokenized"], r["shared"])
                for r in self.events("a", "request")
            ],
            [(1000, 1000, None), (3000, 3000, 1000), (5000, 5000, 1000)]
            + [(7000, 7000, 5000)],
        )

    def test_a_reply_without_a_call_gets_its_part_as_the_users_message(self):
        fake = FakeCachingServer(calls=lambda number: False)
        self.run_scenario(clients.run_agent, fake, "a", conversations=1, turns=2)
        before, after = fake.of(0)
        reply, part = after[len(before) :]
        self.assertEqual(
            reply,
            {
                "role": "assistant",
                "content": "Reply 1.",
                "reasoning_content": "Thought 1.",
            },
        )
        self.assertEqual(part["role"], "user")
        self.assertTrue(part["content"].startswith("# module 0, part 0\n"))
        self.assertEqual(self.events("a", "request")[0]["calls"], 0)

    def test_each_turn_reports_what_the_cache_wrote_and_the_summary_sums_it(self):
        # Two KV pages of each request's 10 MiB are copied ahead; two more states follow
        # the last turn.
        fake = FakeCachingServer(requests=6, late=2)
        summary = self.run_scenario(
            clients.run_agent, fake, "a", conversations=2, turns=3
        )
        turns = self.events("a", "turn")
        self.assertEqual([t["requests"] for t in turns], [2, 2, 2])
        self.assertEqual(
            [t["disk.written_bytes"] for t in turns], [20 * MIB, 20 * MIB, 20 * MIB]
        )
        self.assertEqual([t["disk.kv_copies"] for t in turns], [4, 4, 4])
        self.assertEqual([t["state.offloads"] for t in turns], [2, 2, 2])
        # Prompts of 1,000, 3,000 and 5,000 tokens, all but 1,000 cached.
        self.assertEqual([t["prompt"] for t in turns], [2000, 6000, 10000])
        self.assertEqual([t["cached"] for t in turns], [0, 4000, 8000])
        (tail,) = self.events("a", "tail")
        self.assertEqual(
            (tail["disk.written_bytes"], tail["state.offloads"]), (2 * MIB, 2)
        )
        self.assertEqual(self.events("a", "summary")[0]["requests"], 6)
        self.assertEqual(
            {
                key: summary[key]
                for key in (
                    "turns",
                    "requests",
                    "prompt_tokens",
                    "cached_tokens",
                    "deduplicated_tokens",
                    "reuse_rate",
                    "written_bytes",
                    "written_bytes_per_request",
                    "written_bytes_per_1k_prompt_tokens",
                    "written_by_cause",
                    "tail_written_bytes",
                    "tail_written_by_cause",
                )
            },
            {
                "turns": 3,
                "requests": 6,
                "prompt_tokens": 18000,
                "cached_tokens": 12000,
                "deduplicated_tokens": 192,
                "reuse_rate": 0.6667,
                "written_bytes": 60 * MIB,
                "written_bytes_per_request": 10 * MIB,
                "written_bytes_per_1k_prompt_tokens": round(60 * MIB / 18),
                "written_by_cause": {
                    "states": 48 * MIB,
                    "kv_demotions": 0,
                    "kv_copies": 12 * MIB,
                    "kv_spill": 0,
                },
                "tail_written_bytes": 2 * MIB,
                "tail_written_by_cause": {
                    "states": 2 * MIB,
                    "kv_demotions": 0,
                    "kv_copies": 0,
                    "kv_spill": 0,
                },
            },
        )
        self.assertEqual(summary["counters"]["disk.write_behind.durable"], 6)
        self.assertEqual(
            {kind: times["n"] for kind, times in summary["ttft_ms"].items()},
            {"first": 2, "loop": 4},
        )
        # The /status at each turn's start, and the one after the tail.
        samples = (Path(self.directory) / "a.status.jsonl").read_text().splitlines()
        self.assertEqual(
            [json.loads(line).get("turn") for line in samples], [0, 1, 2, 3, None]
        )

    def test_an_edit_run_branches_from_the_middle_and_returns(self):
        fake = FakeCachingServer()
        self.run_scenario(clients.run_edit, fake, "e", conversations=2, turns=4)
        kinds = [r["turn_kind"] for r in self.events("e", "request")]
        after_build = ["regenerate", "edit", "follow", "return"]
        self.assertEqual(
            kinds,
            ["build"] * 8 + [kind for kind in after_build for _ in range(2)] * 3,
        )
        # One request at a time, each a turn of its own.
        self.assertEqual(
            [t["requests"] for t in self.events("e", "turn")], [1] * len(kinds)
        )
        self.assertTrue(all("tools" not in body for body in fake.bodies))
        for conversation in (0, 1):
            requests = fake.of(conversation, marker="Chat")
            build, later = requests[:4], requests[4:]
            for before, after in zip(build, build[1:]):
                self.assertEqual(after[: len(before)], before)
                self.assertEqual(
                    [m["role"] for m in after[len(before) :]], ["assistant", "user"]
                )
            whole = build[-1]
            # At the turns a quarter, half and three quarters in.
            for depth, (again, edit, follow, back) in zip(
                (1, 2, 3), zip(*[iter(later)] * 4)
            ):
                self.assertEqual(again, build[depth])
                self.assertEqual(edit[:-1], build[depth][:-1])
                self.assertNotEqual(edit[-1], build[depth][-1])
                self.assertIn(f"part {depth}, revised", edit[-1]["content"])
                self.assertEqual(follow[: len(edit)], edit)
                self.assertEqual(
                    [m["role"] for m in follow[len(edit) :]], ["assistant", "user"]
                )
                # The original conversation, whole, goes on by one turn.
                self.assertEqual(back[: len(whole)], whole)
                self.assertEqual(
                    [m["role"] for m in back[len(whole) :]], ["assistant", "user"]
                )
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

        with StreamingServer(answer, fake.status) as server:
            with self.assertRaisesRegex(
                clients.RequestFailed,
                "loop turn 1, conversation [01]: 200 .*internal_server_error",
            ):
                clients.run_agent(
                    server.port,
                    self.directory,
                    "f",
                    conversations=2,
                    turns=3,
                    turn_tokens=200,
                    gap=0,
                    text=synthetic_corpus(),
                )
        self.assertEqual(len(self.events("f", "turn")), 1)

    def test_a_conversation_that_lost_its_cache_fails(self):
        """An agent run whose conversation 1 found nothing of its previous
        prompt cached at turn 2, and waited for its whole prompt's prefill."""
        directory = Path(self.directory)

        def request(turn, conv, prompt, cached, ttft_ms):
            return {
                "kind": "request",
                "turn": turn,
                "turn_kind": "first" if turn == 0 else "loop",
                "conv": conv,
                "prompt": prompt,
                "tokenized": prompt,
                "shared": None if turn == 0 else prompt - 2000,
                "cached": cached,
                "ttft_ms": ttft_ms,
            }

        def events(lost):
            for turn in range(4):
                for conv in range(2):
                    prompt = 4000 + 2000 * turn
                    cached = 0 if turn == 0 else prompt - 1000
                    ttft_ms = 3000 + 1000 * turn
                    if lost and (turn, conv) == (2, 1):
                        cached, ttft_ms = 0, 60_000
                    yield request(turn, conv, prompt, cached, ttft_ms)
            yield {"kind": "end", "t": 100}

        # A request answered without usage makes the run invalid: neither it
        # nor its conversation's next turn can be judged.
        unmeasured = [
            {**record, "prompt": None, "cached": None}
            if (record.get("turn"), record.get("conv")) == (1, 0)
            else record
            for record in events(False)
        ]
        write_jsonl(directory / "nousage.events.jsonl", unmeasured)
        write_jsonl(directory / "nousage.status.jsonl", [])
        (directory / "nousage.out").write_text("DONE\n")
        (directory / "nousage.meta.json").write_text(
            json.dumps({"scenario": "agent", "build_id": "b1"})
        )
        result = check.check_run(check.Run(directory, "nousage"))
        self.assertEqual(result["failures"], [])
        self.assertTrue(any("usage" in reason for reason in result["invalid"]))
        for lost in (False, True):
            label = f"lost{int(lost)}"
            write_jsonl(directory / f"{label}.events.jsonl", list(events(lost)))
            write_jsonl(directory / f"{label}.status.jsonl", [])
            (directory / f"{label}.out").write_text("DONE\n")
            (directory / f"{label}.meta.json").write_text(
                json.dumps({"scenario": "agent", "build_id": "b1"})
            )
            failures = check.check_run(check.Run(directory, label))["failures"]
            with self.subTest(lost=lost):
                if not lost:
                    self.assertEqual(failures, [])
                    continue
                self.assertEqual(
                    failures,
                    [
                        "conversation: turn 2, conversation 1 found 0 of the 6000 "
                        "tokens its prompt shares with its previous one of 6000 "
                        "cached, under 90%",
                        "conversation: turn 2's first tokens took 60.0 s, past "
                        "3 x 6.0 s, its 4000 new tokens at the run's median pace",
                    ],
                )

    def test_a_short_prompt_s_whole_pages_are_what_its_cache_holds(self):
        """128 of the first prompt's 143 tokens fill KV pages of 32."""
        directory = Path(self.directory)
        for cached, failures in (
            (128, []),
            (
                96,
                [
                    "conversation: turn 1, conversation 0 found 96 of the 143 tokens "
                    "its prompt shares with its previous one of 143 cached, under 90%"
                ],
            ),
        ):
            turns = [
                {
                    "kind": "request",
                    "turn": turn,
                    "turn_kind": kind,
                    "conv": 0,
                    "prompt": prompt,
                    "tokenized": prompt,
                    "shared": shared,
                    "cached": found,
                    "ttft_ms": 100,
                }
                for turn, (kind, prompt, shared, found) in enumerate(
                    (("first", 143, None, 0), ("loop", 317, 143, cached))
                )
            ]
            label = f"short{cached}"
            write_jsonl(directory / f"{label}.events.jsonl", turns)
            write_jsonl(
                directory / f"{label}.status.jsonl",
                [{"t": 0, "status": {"kv": {"block_tokens": 32}}}],
            )
            (directory / f"{label}.meta.json").write_text(
                json.dumps({"scenario": "agent", "build_id": "b1"})
            )
            with self.subTest(cached=cached):
                self.assertEqual(
                    check.conversation_failures(check.Run(directory, label)), failures
                )

    def test_a_turn_is_judged_by_what_its_prompt_shares_with_the_previous(self):
        """By the whole KV pages of the shared tokens, not of the previous prompt;
        counts the client and the server disagree on cannot be judged."""
        directory = Path(self.directory)
        turns = (
            (1300, None, 0),
            (2408, 1300, 1280),
            (11961, 1298, 1280),
            (13200, 11961, 10720),
        )

        def requests(changes=None):
            for turn, (prompt, shared, cached) in enumerate(turns):
                yield {
                    "kind": "request",
                    "turn": turn,
                    "turn_kind": "first" if turn == 0 else "loop",
                    "conv": 10,
                    "prompt": prompt,
                    "tokenized": prompt,
                    "shared": shared,
                    "cached": cached,
                    "ttft_ms": 1000,
                    **(changes or {}).get(turn, {}),
                }
            yield {"kind": "end", "t": 100}

        def checked(label, records):
            write_jsonl(directory / f"{label}.events.jsonl", list(records))
            write_jsonl(
                directory / f"{label}.status.jsonl",
                [{"t": 0, "status": {"kv": {"block_tokens": 32}}}],
            )
            (directory / f"{label}.out").write_text("DONE\n")
            (directory / f"{label}.meta.json").write_text(
                json.dumps({"scenario": "agent", "build_id": "b1"})
            )
            result = check.check_run(check.Run(directory, label))
            return result["invalid"], result["failures"]

        self.assertEqual(
            checked("shared", requests()),
            (
                [],
                [
                    "conversation: turn 3, conversation 10 found 10720 of the 11961 "
                    "tokens its prompt shares with its previous one of 11961 "
                    "cached, under 90%"
                ],
            ),
        )
        self.assertEqual(
            checked("tokenized", requests({2: {"tokenized": 11958}})),
            (
                [
                    "conversation: turn 2, conversation 10's prompt tokenized to "
                    "11958 tokens, not the server's 11961"
                ],
                [],
            ),
        )
        unshared = (
            {key: value for key, value in record.items() if key != "shared"}
            for record in requests()
        )
        self.assertEqual(
            checked("unshared", unshared),
            (
                [
                    "conversation: growing requests without the tokens their "
                    "prompts share with their previous ones"
                ],
                [],
            ),
        )

    def test_a_tag_a_reply_spelled_counts_as_the_server_counted_it(self):
        """The first reply spelled a tag, which the server counts as 2 tokens more
        than the client in each later prompt; other differences are not judged."""
        directory = Path(self.directory)
        turns = (
            (3025, 3025, None, 2976),
            (5808, 5806, 3025, 3008),
            (8985, 8983, 5806, 5792),
            (11935, 11933, 8983, 8960),
        )

        def run(label, changes=None):
            records = [
                {
                    "kind": "request",
                    "turn": turn,
                    "turn_kind": "first" if turn == 0 else "loop",
                    "conv": 0,
                    "prompt": prompt,
                    "tokenized": tokenized,
                    "shared": shared,
                    "cached": cached,
                    "ttft_ms": 1000,
                    **(changes or {}).get(turn, {}),
                }
                for turn, (prompt, tokenized, shared, cached) in enumerate(turns)
            ]
            write_jsonl(directory / f"{label}.events.jsonl", records)
            write_jsonl(
                directory / f"{label}.status.jsonl",
                [{"t": 0, "status": {"kv": {"block_tokens": 32}}}],
            )
            (directory / f"{label}.out").write_text("DONE\n")
            (directory / f"{label}.meta.json").write_text(
                json.dumps({"scenario": "agent", "build_id": "b1"})
            )
            return check.Run(directory, label)

        judged = check.growing_turns(run("judged"))
        self.assertEqual(
            [
                (turn["requests"][0]["shared"], turn["new"])
                for _, turn in sorted(judged.items())
            ],
            [(3025, 2783), (5808, 3177), (8985, 2950)],
        )
        prompt = "conversation: turn {}, conversation 0's prompt"
        unknown = [
            f"{prompt.format(3)} does not hold all of its previous one, which "
            "tokenized to 8983 tokens, not the server's 8985: the tokens they "
            "share are unknown"
        ]
        for label, changes, invalid, failures in (
            ("spelled", None, [], []),
            (
                "lost",
                {2: {"cached": 2976}},
                [],
                [
                    "conversation: turn 2, conversation 0 found 2976 of the 5808 "
                    "tokens its prompt shares with its previous one of 5808 "
                    "cached, under 90%"
                ],
            ),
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
                result = check.check_run(run(label, changes))
                self.assertEqual(
                    (result["invalid"], result["failures"]), (invalid, failures)
                )

    def test_the_check_notes_what_a_run_measured(self):
        fake = FakeCachingServer(requests=6, late=2)
        self.run_scenario(clients.run_agent, fake, "a", conversations=2, turns=3)
        directory = Path(self.directory)
        (directory / "a.out").write_text("DONE\n")
        (directory / "a.meta.json").write_text(
            json.dumps({"scenario": "agent", "build_id": "b1"})
        )
        ran = check.Run(directory, "a")
        result = check.check_run(ran)
        self.assertEqual((result["invalid"], result["failures"]), ([], []))
        notes = result["notes"]
        self.assertIn(
            "written: 60.0 MiB over 6 requests, 10.0 MiB a request, 3.3 MiB per "
            "1,000 prompt tokens: states 48.0 MiB in 6 writes, KV copied ahead "
            "12.0 MiB, KV demoted 0.0 MiB, KV spilled 0.0 MiB",
            notes,
        )
        self.assertIn(
            "written after the last turn: 2.0 MiB: states 2.0 MiB in 2 writes, "
            "KV copied ahead 0.0 MiB, KV demoted 0.0 MiB, KV spilled 0.0 MiB",
            notes,
        )
        self.assertIn(
            "reuse: 66.7% of 18000 prompt tokens cached, 192 more read from "
            "cached KV; 3 states and 0 KV pages from the SSD (0.0 MiB read), "
            "0 lookups past a lost state",
            notes,
        )
        self.assertEqual(
            sum(note.startswith("first token, ") for note in notes), 2, notes
        )
        self.assertFalse(any("Slim" in note for note in notes), notes)
        samples = check.metrics(ran)
        self.assertEqual(
            {name: len(values) for name, values in samples.items()},
            {"agent_first_ttft_ms": 2, "agent_loop_ttft_ms": 4},
        )

    def test_a_drift_run_compares_turns_with_fresh_prefills(self):
        # Turns 1 and 4, against the same request under a salt of its own; the replies
        # agree on their first chunk alone.
        status = FakeCachingServer().status
        sent = []

        def answer(text):
            body = json.loads(text)
            sent.append(body)
            messages, salt = body["messages"], body.get("cache_salt")
            words = ["It", " reads", f" part {len(messages) // 2}", "."]
            if salt == "drift 4":
                words[1] = " says"
            prompt = 100 * len(messages)
            return [
                *map(content_event, words),
                usage_event(prompt, 0 if salt else max(0, prompt - 200)),
            ]

        with mock.patch.object(clients, "DRIFT_EVERY", 3):
            fake = mock.Mock(answer=answer, status=status, template=FakeTemplate(100))
            self.run_scenario(clients.run_drift, fake, "d", turns=7)
        self.assertEqual(
            [r["turn_kind"] for r in self.events("d", "request")],
            ["first", "loop", "fresh", "loop", "loop", "loop", "fresh", "loop", "loop"],
        )
        # Fresh prefills count in none of the run's reuse.
        (summary,) = self.events("d", "summary")
        self.assertEqual(
            (
                summary["requests"],
                summary["prompt_tokens"],
                summary["cached_tokens"],
                summary["reuse_rate"],
                summary["ttft_ms"]["fresh"]["n"],
            ),
            (9, 4900, 3600, 0.7347, 2),
        )
        # The fresh prefill sends the turn's request under its salt; the next
        # turn sends the chat with the turn's reply.
        self.assertEqual(sent[2], {**sent[1], "cache_salt": "drift 1"})
        self.assertEqual(
            sent[3]["messages"][: len(sent[1]["messages"])], sent[1]["messages"]
        )
        self.assertEqual(
            sent[3]["messages"][len(sent[1]["messages"])],
            {"role": "assistant", "content": "It reads part 1."},
        )
        self.assertEqual(
            [
                {
                    key: c[key]
                    for key in ("turn", "prompt", "cached", "tokens", "agreed")
                }
                for c in self.events("d", "drift")
            ],
            [
                {
                    "turn": 1,
                    "prompt": 300,
                    "cached": [100, 0],
                    "tokens": [4, 4],
                    "agreed": 4,
                },
                {
                    "turn": 4,
                    "prompt": 900,
                    "cached": [700, 0],
                    "tokens": [4, 4],
                    "agreed": 1,
                },
            ],
        )
        directory = Path(self.directory)
        (directory / "d.out").write_text("DONE\n")
        (directory / "d.meta.json").write_text(
            json.dumps({"scenario": "drift", "build_id": "b1"})
        )
        result = check.check_run(check.Run(directory, "d"))
        self.assertEqual((result["invalid"], result["failures"]), ([], []))
        self.assertIn(
            "drift: tokens agreeing with a fresh prefill's, by turn: 1 4/4 at 300, "
            "4 1/4 at 900",
            result["notes"],
        )
        self.assertIn(
            "drift: agreeing on average 1.00 of the tokens over the first 1 "
            "comparisons, 0.25 over the last 1",
            result["notes"],
        )
        # A fresh prefill the cache served voids its comparison.
        events = (directory / "d.events.jsonl").read_text()
        (directory / "d.events.jsonl").write_text(
            events.replace('"cached": [700, 0]', '"cached": [700, 600]')
        )
        self.assertEqual(
            check.check_run(check.Run(directory, "d"))["invalid"],
            ["drift: turn 4's fresh prefill found 600 prompt tokens cached"],
        )
        # Two empty replies agree.
        (directory / "d.events.jsonl").write_text(
            events.replace(
                '"tokens": [4, 4], "agreed": 1', '"tokens": [0, 0], "agreed": 0'
            )
        )
        self.assertIn(
            "drift: agreeing on average 1.00 of the tokens over the first 1 "
            "comparisons, 1.00 over the last 1",
            check.check_run(check.Run(directory, "d"))["notes"],
        )

    def test_a_run_passes_the_scenarios_options(self):
        class FakeServer:
            def __init__(self, tree, root, model, port, server_args, log):
                self.process = mock.Mock(pid=4242, **{"poll.return_value": None})

            def wait_ready(self):
                return 1.0

            def processes(self):
                return {4242}

            def stop(self):
                return {"signals": ["SIGINT"], "exit": 0, "left_running": []}

        def ran(scenario, *options, part="s"):
            tree = Path(self.directory).resolve() / scenario
            (tree / "build").mkdir(parents=True)
            (tree / "build" / "splash").write_bytes(b"splash")
            with (
                mock.patch.multiple(
                    run,
                    Server=FakeServer,
                    ps_snapshot=lambda ours: {"at": 0.0, "rows": [], "therm": ""},
                    port_answers=lambda port: False,
                    tree_build_id=lambda tree: "src-1",
                    host_memory=lambda: {},
                    check_identity=lambda port, server, build_id: {"pid": 4242},
                ),
                mock.patch.object(
                    run.clients, f"run_{scenario}", return_value={"requests": 6}
                ) as client,
            ):
                code = run.main(
                    ["--tree", str(tree), "--machine", "studio", "--model", "m"]
                    + ["--model-root", str(tree), "--scenario", scenario]
                    + ["--label", "s", "--out", str(tree / "out"), *options]
                )
            self.assertEqual(code, 0)
            self.assertIn(
                f'{part} summary {{"requests": 6}}', (tree / "out/s.out").read_text()
            )
            self.assertEqual(client.call_args.args, (8594, str(tree / "out"), part))
            return client.call_args

        # An option left out is the scenario's own default.
        self.assertEqual(
            ran("agent", "--conversations", "3", "--turns", "5").kwargs,
            {"timeout": clients.REQUEST_SECONDS, "conversations": 3, "turns": 5},
        )
        self.assertEqual(
            ran("edit", "--turn-tokens", "500", "--gap", "0.5").kwargs,
            {"timeout": clients.REQUEST_SECONDS, "turn_tokens": 500, "gap": 0.5},
        )
        self.assertEqual(
            ran("drift", "--turns", "400").kwargs,
            {"timeout": clients.REQUEST_SECONDS, "turns": 400},
        )
        # A load run takes each concurrency and its window, on a server each,
        # and its own options.
        load = ran(
            "load",
            *("--n", "8", "--minutes", "3", "--turns", "6", "--mix", "decode"),
            *("--no-max-tokens", "--release", "--soak"),
            part="s-n8",
        )
        self.assertEqual(
            load.kwargs,
            {
                "timeout": clients.REQUEST_SECONDS,
                "n": 8,
                "minutes": 3.0,
                "turns": 6,
                "mix": "decode",
                "max_tokens": False,
                "release": True,
                "soak": True,
            },
        )
        for scenario, options, part, kwargs in (
            (
                "churn",
                ("--minutes", "2", "--order", "1,0,2", "--env", "CHURN_BASE=7"),
                "s",
                {"minutes": 2.0, "order": [1, 0, 2], "base": 7},
            ),
            ("ttft", ("--n", "2", "--rounds", "5"), "s-n2", {"n": 2, "rounds": 5}),
            (
                "serve1",
                ("--samples", "2", "--sizes", "300"),
                "s",
                {"samples": 2, "sizes": [300]},
            ),
            (
                "warm",
                ("--sizes", "300", "--trial", "4"),
                "s",
                {"depths": [300], "trial": 4},
            ),
        ):
            self.assertEqual(
                ran(scenario, *options, part=part).kwargs,
                {"timeout": clients.REQUEST_SECONDS, **kwargs},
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


def load_sample(t, pressure="normal", **values):
    """A load run's /status sample at `t`: `values` by path, "__" for "."."""
    document = {"memory_pressure": pressure}
    for path, value in values.items():
        node = document
        keys = path.split("__")
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = value
    return t, clients.load_values(document)


def level_summary(n, seconds, records, samples, after=None):
    """A load level's summary event, as run_load emits it, of `records` and `samples`
    over `seconds`, and the recovery to `after`."""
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


class LoadScenarioTests(unittest.TestCase):
    """The load scenario: its traffic mix, what its clients send and record,
    and its summary."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        for name, seconds in (
            ("LOAD_RAMP_SECONDS", 0.5),
            ("POOL_TRIM_SECONDS", 0.1),
            ("TAIL_QUIET_SECONDS", 0.05),
            ("TAIL_POLL_SECONDS", 0.01),
        ):
            patch = mock.patch.object(clients, name, seconds)
            patch.start()
            self.addCleanup(patch.stop)

    def load(self, answer, label, seconds, n=5, options=None, status=dict, **server):
        """A load run of `n` clients for `seconds` on two lanes: its requests, its
        summary and its check."""

        def served():
            return {"memory_plan": {"budget": {"maximum_batch_width": 2}}, **status()}

        with StreamingServer(answer, status=served, **server) as fake:
            outcome = finished(
                lambda: clients.run_load(
                    fake.port,
                    str(self.directory),
                    label,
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
        (self.directory / f"{label}.out").write_text("DONE\n")
        (self.directory / f"{label}.meta.json").write_text(
            json.dumps({"scenario": "load", "build_id": "b1"})
        )
        events = [
            json.loads(line)
            for line in (self.directory / f"{label}.events.jsonl")
            .read_text()
            .splitlines()
        ]
        requests = [e for e in events if e["kind"] in clients.LOAD_OUTCOMES]
        requests.sort(key=lambda e: e["client"])
        (summary,) = [e for e in events if e["kind"] == "summary"]
        self.assertEqual(outcome[1]["outcomes"], summary["outcomes"])
        return requests, summary, check.check_run(check.Run(self.directory, label))

    def test_of_five_clients_two_run_agents_two_chat_and_one_sends_cold_prompts(self):
        shares = {
            n: [clients.load_roles(n).count(role) for role in ("agent", "chat", "cold")]
            for n in (4, 8, 16, 32, 64)
        }
        self.assertEqual(
            shares,
            {
                4: [2, 1, 1],
                8: [3, 3, 2],
                16: [7, 6, 3],
                32: [13, 13, 6],
                64: [26, 25, 13],
            },
        )

    def test_a_session_goes_on_from_a_whole_answer_only(self):
        text = synthetic_corpus()
        guide = clients.material(text, 0, 200)
        agent = clients.agent_session("m", text, guide, 7, 2, 200)
        tag, body = next(agent)
        self.assertEqual(tag, "agent7-t0")
        start = json.loads(body)["messages"]
        self.assertEqual(start, clients.agent_conversation(guide, 7))
        # Given up on or refused, the turn is sent again.
        self.assertEqual(clients.next_request(agent, None), (tag, body))
        tag, body = clients.next_request(agent, FakeReply())
        self.assertEqual(tag, "agent7-t1")
        grown = json.loads(body)["messages"]
        self.assertEqual(grown[: len(start)], start)
        self.assertEqual(grown[len(start)], FakeReply().message())
        self.assertTrue(grown[-1]["content"].startswith("# module 7, part 0\n"))
        self.assertIsNone(clients.next_request(agent, FakeReply()))
        with mock.patch.object(clients, "LOAD_CHAT_TURNS", 2):
            chat = clients.chat_session("m", text, 4)
            tag, body = next(chat)
            self.assertEqual(clients.next_request(chat, None), (tag, body))
            tag, body = clients.next_request(chat, FakeReply())
            asked = json.loads(body)["messages"]
            self.assertEqual(tag, "chat4-t1")
            self.assertEqual([m["role"] for m in asked], ["user", "assistant", "user"])
            self.assertIn("Chat 4, part 1.", asked[-1]["content"])
            self.assertIsNone(clients.next_request(chat, FakeReply()))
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

    def test_the_clients_send_the_mix_spread_and_give_some_requests_up(self):
        # Every answer has five chunks, so that a client that gives up after 0 to 2
        # always cuts it.
        fake = FakeCachingServer()
        with (
            mock.patch.object(clients, "LOAD_CUT_SHARE", 0.3),
            mock.patch.object(clients, "LOAD_CUT_CHUNKS", 3),
        ):
            requests, summary, result = self.load(fake.answer, "l", 2.0)
        self.assertEqual({r["kind"] for r in requests}, {"done", "cut"})
        self.assertEqual(
            {r["client"]: r["role"] for r in requests},
            dict(enumerate(clients.load_roles(5))),
        )
        # The clients' first requests went out over the ramp: client c's not
        # before c x 0.1 s into the run (its records' times are to 0.01 s).
        for c in range(5):
            first = min(r["start"] for r in requests if r["client"] == c)
            self.assertGreaterEqual(first, c * 0.1 - 0.01)
        # Their sessions are numbered for N = 5, apart from other levels'.
        level = 5 * clients.LOAD_LEVEL_SESSIONS
        self.assertEqual(
            [next(r["tag"] for r in requests if r["client"] == c) for c in range(5)],
            [
                f"agent{level}-t0",
                f"chat{level + 1}-t0",
                f"cold{level + 2}",
                f"agent{level + 3}-t0",
                f"chat{level + 4}-t0",
            ],
        )
        for c in range(5):
            mine = [r for r in requests if r["client"] == c]
            for record, following in zip(mine, mine[1:]):
                session, _, turn = record["tag"].partition("-t")
                if record["role"] == "cold":
                    self.assertNotEqual(following["tag"], record["tag"])
                elif record["kind"] == "cut":
                    self.assertEqual(following["tag"], record["tag"])
                elif int(turn) + 1 < (3 if record["role"] == "agent" else 4):
                    self.assertEqual(following["tag"], f"{session}-t{int(turn) + 1}")
                else:
                    number = int(session.removeprefix(record["role"]))
                    self.assertEqual(
                        following["tag"], f"{record['role']}{number + 5}-t0"
                    )
        cut = [r for r in requests if r["kind"] == "cut"]
        self.assertTrue(cut)
        self.assertTrue(all(len(r["chunks_ms"]) < 3 for r in cut))
        self.assertTrue(
            all(r["ttft_ms"] is None for r in cut if not r["chunks_ms"]), cut
        )
        done = [r for r in requests if r["kind"] == "done"]
        self.assertTrue(all(len(r["chunks_ms"]) == 5 for r in done))
        self.assertEqual(summary["outcomes"], {"cut": len(cut), "done": len(done)})
        self.assertEqual((summary["n"], summary["errors"]), (5, {}))
        self.assertEqual(set(summary["roles"]), {"agent", "chat", "cold"})
        self.assertEqual(len(summary["windows"]), clients.LOAD_WINDOWS)
        self.assertEqual(
            sum(w["requests"] for w in summary["windows"]),
            sum(r["start"] < 2.0 for r in requests),
        )
        # The /status the run waited idle for before its load and after it.
        samples = [
            json.loads(line)
            for line in (self.directory / "l.status.jsonl").read_text().splitlines()
        ]
        self.assertEqual(samples[0]["t"], 0)
        self.assertEqual(len([s for s in samples if s.get("recovery")]), 1)
        self.assertGreater(len(samples), 10)
        self.assertEqual(result["invalid"] + result["failures"], [])
        (note,) = [n for n in result["notes"] if n.startswith("load n=5: ")]
        self.assertTrue(note.startswith("load n=5: first token p50 "), note)
        self.assertIn(f"requests {summary['outcomes']}, not answered none", note)
        # Every answer's usage counts a prompt of 1,000 tokens a message past
        # the first, all but the last 1,000 cached.
        self.assertEqual(
            summary["prefilled"], 1000 * sum(r["kind"] == "done" for r in requests)
        )
        self.assertAlmostEqual(
            sum(m["prefill_share"] for m in summary["roles"].values()), 1, places=2
        )

    def test_refused_requests_are_sent_again_and_failed_ones_end_their_session(self):
        # One past the server's capacity, one as its engine stopped; cold prompts fail
        # after a token, and one is cut.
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

        with mock.patch.object(clients, "LOAD_CUT_SHARE", 0):
            requests, summary, result = self.load(answer, "f", 3.0, refused=refuse)

        def following(record):
            after = requests[requests.index(record) + 1]
            self.assertEqual(after["client"], record["client"])
            return after

        (no,) = [r for r in requests if r["kind"] == "refused"]
        self.assertEqual(
            (no["code"], no["error"], no["tag"].endswith("-t1")),
            (503, "frontend_overloaded", True),
        )
        again = following(no)
        self.assertEqual((again["tag"], again["kind"]), (no["tag"], "done"))
        self.assertGreaterEqual(round(again["start"] - no["start"], 3), 1.0)
        # Any other 503 is a failure, which ends its session.
        failed = [r for r in requests if r["kind"] == "http_error"]
        (stopped,) = [r for r in failed if r["code"] == 503]
        self.assertEqual(
            (stopped["tag"], stopped["error"]),
            (f"chat{level + 4}-t0", "runtime_unavailable"),
        )
        self.assertEqual(following(stopped)["tag"], f"chat{level + 9}-t0")
        cold = [r for r in failed if r["code"] == 200]
        self.assertTrue(cold)
        self.assertTrue(all(r["role"] == "cold" for r in cold))
        self.assertEqual(len({r["tag"] for r in cold}), len(cold))
        (lost,) = [r for r in requests if r["kind"] == "unanswered"]
        self.assertEqual(lost["tag"], f"chat{level + 1}-t0")
        self.assertTrue(lost["error"].startswith("ConnectionError: "))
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
        # A refusal past the server's capacity is the server's to make; a
        # failed or unanswered request is its failure.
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

    def test_the_summary_measures_the_load_window(self):
        records = [
            # Two token events after the first, of three chunks and one; its
            # nine tokens, as its usage counts them, came in five chunks.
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
            {
                "kind": "cut",
                "role": "chat",
                "start": 5.0,
                "ttft_ms": None,
                "chunks_ms": [],
            },
            {
                "kind": "refused",
                "role": "chat",
                "start": 6.0,
                "code": 503,
                "error": "frontend_overloaded",
            },
            # Its second chunk's event may have lost tokens to its end; its
            # client stopped waiting for it 5 s after its send.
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
            load_sample(0, kv__active_bytes=0, disk__written_bytes=0),
            load_sample(10, kv__active_bytes=5, disk__written_bytes=100),
            load_sample(20, "warning", kv__active_bytes=7, disk__written_bytes=250),
            load_sample(35, kv__active_bytes=3, disk__written_bytes=400),
            load_sample(70, kv__active_bytes=0, disk__written_bytes=900),
        ]
        totals = clients.LoadSummary(60, windows=2)
        for record in records:
            totals.add(record)
        summary = totals.summary(samples)
        self.assertEqual(
            (summary["requests"], summary["outcomes"], summary["errors"]),
            (
                5,
                {"cut": 1, "done": 2, "refused": 1, "unanswered": 1},
                {"refused 503 frontend_overloaded": 1, "unanswered Deadline": 1},
            ),
        )
        # Nearest rank: the lower of two.
        self.assertEqual(
            summary["ttft_ms"],
            {"n": 2, "p50": 100.0, "p95": 300.0, "p99": 300.0, "max": 300.0},
        )
        self.assertEqual(summary["queue_ms"]["p50"], 0.0)
        self.assertEqual(
            (clients.percentile([1, 2], 50), clients.percentile(range(1, 101), 99)),
            (1, 99),
        )
        # An unanswered request's gaps count too: the 2.9 s until its client stopped
        # waiting.
        self.assertEqual(
            summary["itl_ms"],
            {"n": 6, "p50": 16.7, "p95": 98.0, "p99": 98.0, "max": 98.0},
        )
        self.assertEqual(
            summary["gap_ms"],
            {"n": 6, "p50": 50.0, "p95": 2900.0, "p99": 2900.0, "max": 2900.0},
        )
        self.assertEqual(
            clients.event_gaps(records[3]), [(2000.0, 2100.0), (2100.0, 5000.0)]
        )
        self.assertEqual(summary["untimed"], {"requests": 1, "tokens": 1})

        def intervals(kind, chunks_ms):
            return clients.decode_intervals({"kind": kind, "chunks_ms": chunks_ms})

        self.assertEqual(
            intervals("done", [100.0, 150.0, 151.0, 152.0, 250.0])[1],
            [50 / 3] * 3 + [98.0],
        )
        self.assertEqual(
            intervals("cut", [0.0, 20.0, 40.0, 41.0]), ([20.0, 20.0], [20.0])
        )
        # Chunks of one event time nothing.
        self.assertEqual(intervals("done", [0.0, 5.0, 8.0]), ([], []))
        # By the usage's tokens, or a chunk a token without.
        self.assertEqual(
            (summary["output_tokens"], summary["tokens_per_second"]), (14, 0.2)
        )
        self.assertEqual(
            summary["tpot_ms"],
            {"n": 2, "p50": 18.8, "p95": 40.0, "p99": 40.0, "max": 40.0},
        )
        self.assertEqual(summary["roles"]["agent"]["tpot_ms"]["p50"], 18.8)
        # The tokens prefilled, prompt less cached, of the answers whose
        # usage counts them, and each role's share of them.
        self.assertEqual(
            {
                role: (m["requests"], m["ttft_ms"]["n"], m["prefill_share"])
                for role, m in summary["roles"].items()
            },
            {"agent": (1, 1, 0.4), "chat": (3, 1, 0.6), "cold": (1, 0, 0.0)},
        )
        self.assertEqual(summary["prefilled"], 500)
        # Gauges at their least, mean and largest.
        self.assertEqual(summary["gauges"]["kv.active_bytes"], [0, 3.0, 7])
        self.assertEqual(summary["gauges"]["memory_pressure"], [0, 0.2, 1])
        first, second = summary["windows"]
        self.assertEqual(
            {key: first[key] for key in ("t", "outcomes", "tokens_per_second")},
            {
                "t": [0, 30.0],
                "outcomes": {"cut": 1, "done": 1, "refused": 1, "unanswered": 1},
                "tokens_per_second": 0.4,
            },
        )
        self.assertEqual(
            {key: second[key] for key in ("t", "outcomes", "tokens_per_second")},
            {"t": [30.0, 60], "outcomes": {"done": 1}, "tokens_per_second": 0.1},
        )
        self.assertEqual(
            (first["ttft_ms"]["p50"], second["ttft_ms"]["p99"]), (100.0, 300.0)
        )
        # Gauges at their least, mean and largest in the window, counters by
        # their rise.
        self.assertEqual(
            [
                (w["kv.active_bytes"], w["memory_pressure"], w["disk.written_bytes"])
                for w in (first, second)
            ],
            [([0, 4.0, 7], [0, 0.33, 1], 250), ([3, 3.0, 3], [0, 0.0, 0], 150)],
        )
        self.assertEqual(first["kv_spill.write_through.bytes"], None)

    def test_the_samples_tell_the_lanes_in_use_and_the_gpu_time(self):
        def lanes(used, queued, **values):
            return load_sample(
                0,
                memory_plan__budget__maximum_batch_width=8,
                state__active_lanes=used,
                scheduler__queued=queued,
                **values,
            )[1]

        # A request waited in the queue while a lane was free, or did not.
        self.assertEqual(lanes(5, 2)[clients.QUEUED_LANE_FREE], 1)
        self.assertEqual(lanes(8, 2)[clients.QUEUED_LANE_FREE], 0)
        self.assertEqual(lanes(5, 0)[clients.QUEUED_LANE_FREE], 0)
        self.assertIsNone(load_sample(0)[1][clients.QUEUED_LANE_FREE])
        samples = [
            (0, lanes(0, 0, model_timing__prefill__total_wall_ms=100.0)),
            (10, lanes(6, 3, admission__held_behind_refusal=1)),
            (20, lanes(8, 1)),
            (25, lanes(4, 1, model_timing__prefill__total_wall_ms=7600.0)),
        ]
        summary = clients.LoadSummary(30, windows=1).summary(samples)
        # The mean of the samples' 1 and 0 is the share that saw one.
        self.assertEqual(summary["gauges"][clients.QUEUED_LANE_FREE], [0, 0.5, 1])
        self.assertEqual(summary["gauges"]["state.active_lanes"], [0, 4.5, 8])
        (window,) = summary["windows"]
        self.assertEqual(window["admission.held_behind_refusal"], [1, 1.0, 1])
        self.assertEqual(window["model_timing.prefill.total_wall_ms"], 7500.0)
        # The check reads them out on average and at most.
        self.level(8, [0.0, 100.0], events=[level_summary(8, 30, (), samples)])
        (line,) = [n for n in self.judged()["notes"] if n.startswith("load n=8 lanes")]
        self.assertTrue(
            line.startswith(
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

        # Three quarters of the cache's bytes are states', 800 KV tokens a state; with
        # nothing cached neither is known.
        held, empty = cache(300, 4, 100), cache(0, 0, 0)
        self.assertEqual(
            (held[clients.STATE_SHARE], held[clients.STATE_TOKENS]), (0.75, 800.0)
        )
        self.assertEqual(
            (empty[clients.STATE_SHARE], empty[clients.STATE_TOKENS]), (None, None)
        )
        # The check reads them out on average: beside a sample of two states
        # of 100 MiB, half the bytes and 1,600 tokens a state.
        samples = [(0, held), (10, cache(100, 2, 100))]
        self.level(8, [0.0, 100.0], events=[level_summary(8, 30, (), samples)])
        (line,) = [n for n in self.judged()["notes"] if n.startswith("load n=8 cache")]
        self.assertEqual(
            line,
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

        # Of 900 more bytes, 300 are the KV pool's and 500 the state buffers', so 100
        # are nobody's; the footprint grew 40 more.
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

    def test_the_idle_after_the_load_is_read_past_the_pools_trim(self):
        # The server gives its pool's idle bytes back 0.3 s after its last answer, and
        # the idle is read 0.6 s after.
        fake, ended = FakeCachingServer(), [0.0]

        def answer(body):
            yield from fake.answer(body)
            ended[0] = time.time()

        def status():
            pooled = 0 if time.time() - ended[0] > 0.3 else 2048
            return {
                "state": {
                    "bytes": 4096,
                    "allocated_bytes": 4096 + pooled,
                    "idle_gdn_cells": pooled // 1024,
                }
            }

        with (
            mock.patch.object(clients, "LOAD_CUT_SHARE", 0),
            mock.patch.object(clients, "POOL_TRIM_SECONDS", 0.6),
        ):
            requests, summary, result = self.load(answer, "t", 1.0, status=status)
        recovery = summary["recovery"]
        self.assertEqual(
            (
                recovery["idle_pool"]["bytes"],
                recovery["idle_pool"]["state.idle_gdn_cells"],
            ),
            (0, 0),
        )
        samples = [
            json.loads(line)
            for line in (self.directory / "t.status.jsonl").read_text().splitlines()
        ]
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
        # The first burst's starts allocate state buffers for 300 ms; the second takes
        # them from the pool in 4 ms.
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
            yield {
                "choices": [],
                "usage": {"prompt_tokens": 300, "completion_tokens": 1},
                "metrics": {
                    "request_latency": {"queue_to_start_ms": 300.0 if trimmed else 4.0}
                },
            }

        def status():
            states = MIB + sum(cached)
            return {
                "state": {"bytes": states, "allocated_bytes": states + sum(allocated)},
                "disk": {"written_bytes": int(1000 * min(time.time(), ended[0] + 0.3))},
            }

        with mock.patch.object(clients, "LOAD_CUT_SHARE", 0):
            requests, summary, result = self.load(
                answer, "b", 1.0, n=3, options={"max_tokens": False}, status=status
            )
        bursts = summary["recovery"]["bursts"]
        self.assertEqual(
            [
                (
                    b["requests"],
                    b["queue_ms"]["p50"],
                    b["queue_ms"]["max"],
                    b["pool"],
                    b["written"],
                )
                for b in (bursts["trimmed"], bursts["warm"])
            ],
            [(2, 300.0, 300.0, 2 * MIB, 0), (2, 4.0, 4.0, 0, 0)],
        )
        # Each request recorded, none with a max_tokens, as none of the
        # level's; none counts in the load's.
        recorded = [
            json.loads(line)
            for line in (self.directory / "b.events.jsonl").read_text().splitlines()
            if '"kind": "burst"' in line
        ]
        self.assertEqual([r["burst"] for r in recorded], ["trimmed"] * 2 + ["warm"] * 2)
        self.assertEqual(len(sent), 4)
        self.assertFalse([body for body in sent if "max_tokens" in body])
        self.assertEqual(len(requests), sum(summary["outcomes"].values()))
        # The run's last sample is the idle after the bursts, its pool
        # holding what the first allocated beside the four cached states.
        last = json.loads(
            (self.directory / "b.status.jsonl").read_text().splitlines()[-1]
        )
        self.assertEqual(last["status"]["state"]["allocated_bytes"], 5 * MIB)
        (line,) = [n for n in result["notes"] if n.startswith("load n=3 bursts")]
        self.assertTrue(
            line.startswith(
                "load n=3 bursts after its idle: past the state pool's trim, 2 "
                "requests, start waits p50 300.0 ms, max 300.0 ms, first tokens p50 "
            ),
            line,
        )
        self.assertIn(
            "the pool rising 2.0 MiB, the cache writing 0.0 MiB; again at once, "
            "the pool's buffers held, 2 requests, start waits p50 4.0 ms, max 4.0 ms",
            line,
        )
        self.assertTrue(
            line.endswith("the pool rising 0.0 MiB, the cache writing 0.0 MiB"), line
        )

    def level(self, n, chunks_ms, middle=None, events=(), **last):
        """Concurrency `n` of load run l: a request cut after chunks at `chunks_ms`,
        `events`, and its server's idle, middle and last samples."""
        write_jsonl(
            self.directory / f"l-n{n}.events.jsonl",
            [
                {
                    "kind": "cut",
                    "t": 30.0,
                    "start": 1.0,
                    "client": 0,
                    "role": "agent",
                    "tag": f"agent{n}-t0",
                    "chunks_ms": chunks_ms,
                },
                *events,
                {"kind": "end", "t": 70.0},
            ],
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
        (self.directory / "l.out").write_text("DONE\n")
        (self.directory / "l.meta.json").write_text(
            json.dumps(
                {"scenario": "load", "build_id": "b1"}
                | {"parts": level_parts(self.directory, "l")}
            )
        )
        return check.check_run(check.Run(self.directory, "l"))

    def test_a_load_run_is_judged_on_freezes_and_each_servers_end(self):
        # At N=8 a request froze for 12 s; at N=16 the server still owed bytes at its
        # idle.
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

    def test_an_unanswered_requests_open_gap_reads_alike_everywhere(self):
        # Nothing came for 11.85 s before its client stopped waiting.
        self.level(
            8,
            [0.0, 100.0],
            events=[
                {
                    "kind": "unanswered",
                    "t": 13.0,
                    "start": 1.0,
                    "client": 0,
                    "role": "agent",
                    "tag": "agent8-t1",
                    "chunks_ms": [100.0, 150.0],
                    "error": "Deadline: a request still streaming",
                }
            ],
        )
        self.assertIn(
            "G4: a client gap of 11.85 s, past 10 s", self.judged()["failures"]
        )
        events = check.Run(self.directory, "l").servers["l-n8"]["events"]
        self.assertEqual(check.summarized(events, 60, 1)["gap_ms"]["max"], 11850.0)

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

        # N=8's 2 MiB are outside its KV pool and state buffers but in the governor's
        # accounts; N=16's 300 are in them, and its footprint grew 3.
        before = held(1000, 1100, 1500, 100, 200)
        for n, after in (
            (8, held(1002, 1102, 1502, 100, 200)),
            (16, held(1300, 1400, 1803, 200, 400)),
        ):
            self.level(
                n, [0.0, 100.0], events=[level_summary(n, 60, (), [(0, before)], after)]
            )
        result = self.judged()
        self.assertEqual(
            [f for f in result["failures"] if f.startswith("G9")],
            [
                "G9: l-n8's Metal memory held by nothing rose 2.0 MiB from the idle "
                "before its load to the idle after it"
            ],
        )
        for n, metal, footprint, host in ((8, 2, 2, 0), (16, 0, 3, 3)):
            (line,) = [x for x in result["notes"] if x.startswith(f"load n={n} memory")]
            self.assertTrue(
                line.startswith(
                    f"load n={n} memory beyond the idle before the load: held by "
                    f"nothing, Metal {metal}.0 MiB, footprint {footprint}.0 MiB; "
                )
            )
            self.assertTrue(
                line.endswith(
                    "Metal outside the accounts 0.0 MiB; footprint outside Metal "
                    f"{host}.0 MiB"
                )
            )

    def soaked(self, requests, footprints, events=()):
        """Load run l's check, its N=1 a soak of a minute: `requests` as (start,
        ttft_ms, output tokens), `footprints` in MiB by time, and `events`."""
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
        return self.judged()

    def test_a_soak_reads_out_its_windows_and_is_judged_on_its_drift(self):
        # Its last third's first tokens took over 10 % longer than its second's; its
        # gaps, output and footprint held.
        result = self.soaked(
            [(at, 100.0, 3) for at in (5.0, 25.0, 30.0)]
            + [(at, 130.0, 3) for at in (45.0, 50.0)],
            {0: 1400, 10: 1450, 30: 1500, 50: 1540},
        )
        self.assertEqual(result["invalid"], [])
        self.assertEqual(
            [f for f in result["failures"] if f.startswith("Soak")],
            [
                f"Soak: l-n1's first token {p} went from 100.0 to 130.0 ms from its "
                "load window's second third to its last, more than 10 % worse"
                for p in ("p50", "p99")
            ],
        )
        self.assertIn(
            "l-n1 soak, its load window's second third then its last: first token "
            "p50 100.0 then 130.0 ms; first token p99 100.0 then 130.0 ms; decode "
            "gap p99 50.0 then 50.0 ms; output 0.3 then 0.3 tokens/s; footprint "
            "outside Metal 500.0 then 540.0 MiB",
            result["notes"],
        )
        # The first window sent no request.
        windows = [n for n in result["notes"] if n.startswith("l-n1 soak ")]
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
        def drifted(last, footprints):
            """The soak's drift failures, its second third's two requests
            writing 20 tokens each and its last's 20 and `last`."""
            result = self.soaked(
                [(at, 100.0, 20) for at in (25.0, 30.0, 45.0)] + [(50.0, 100.0, last)],
                footprints,
            )
            self.assertEqual(result["invalid"], [])
            return [f for f in result["failures"] if f.startswith("Soak")]

        failed = (
            "Soak: l-n1's {} from its load window's second third to its last, more "
            "than 10 % worse"
        )
        level = {0: 1400, 30: 1500, 50: 1540}
        # Output is the measure a fall of is worse: 40 tokens in the second
        # third's 20 s, then 34, 15 % fewer, where 38 are within 10 %.
        self.assertEqual(
            drifted(14, level), [failed.format("output went from 2.0 to 1.7 tokens/s")]
        )
        self.assertEqual(drifted(18, level), [])
        # 10 % of a negative footprint would make any small fall a failure.
        self.assertEqual(drifted(20, {0: 900, 30: 900, 50: 895}), [])
        self.assertEqual(
            drifted(20, {0: 900, 30: 900, 50: 915}),
            [failed.format("footprint outside Metal went from -100.0 to -85.0 MiB")],
        )

    def test_a_soak_measure_a_third_did_not_sample_is_not_judged(self):
        requests = [(at, 100.0, 3) for at in (25.0, 30.0, 45.0, 50.0)]
        unsampled = "soak: l-n1's {} has no sample in its load window's {}"
        # Its /status polls failed from 40 s on.
        result = self.soaked(
            requests,
            {0: 1400, 10: 1450, 30: 1500},
            events=[
                {"kind": "status_error", "t": t, "error": "timed out"}
                for t in (45.0, 50.0)
            ],
        )
        self.assertEqual(
            result["invalid"],
            [unsampled.format("footprint outside Metal", "last third")],
        )
        self.assertIn(
            "l-n1 soak: 2 /status polls failed, the first at 45 s: timed out",
            result["notes"],
        )
        self.assertIn(
            "l-n1 soak, its load window's second third then its last: first token "
            "p50 100.0 then 100.0 ms; first token p99 100.0 then 100.0 ms; decode "
            "gap p99 50.0 then 50.0 ms; output 0.3 then 0.3 tokens/s",
            result["notes"],
        )
        # Sampled in neither third.
        result = self.soaked(requests, {0: 1400, 10: 1450})
        self.assertEqual(
            result["invalid"],
            [
                unsampled.format(
                    "footprint outside Metal", "second third and last third"
                )
            ],
        )
        # No request of its last third had a first token.
        result = self.soaked(requests[:2], {0: 1400, 10: 1450, 30: 1500, 50: 1540})
        self.assertEqual(
            result["invalid"],
            [
                unsampled.format(measure, "last third")
                for measure in ("first token p50", "first token p99", "decode gap p99")
            ],
        )
        self.assertEqual(
            [f for f in result["failures"] if f.startswith("Soak")],
            [
                "Soak: l-n1's output went from 0.3 to 0.0 tokens/s from its load "
                "window's second third to its last, more than 10 % worse"
            ],
        )

    def test_a_soak_names_itself_and_samples_its_leak_lines(self):
        def status():
            return {
                "memory_actual": {"current_bytes": 3 << 20},
                "memory_governor": {
                    "charged_bytes": 2 << 20,
                    "host_telemetry": {"phys_footprint_bytes": 7 << 20},
                },
            }

        with mock.patch.object(clients, "LOAD_CUT_SHARE", 0):
            requests, summary, result = self.load(
                FakeCachingServer().answer,
                "s",
                1.0,
                n=2,
                options={"soak": True},
                status=status,
            )
        (start,) = [
            json.loads(line)
            for line in (self.directory / "s.events.jsonl").read_text().splitlines()
            if '"kind": "start"' in line
        ]
        # A soak names itself one; of mixed clients, its start names no
        # decode ask or max_tokens.
        self.assertEqual(
            (start["soak"], start["decode_ask"], start["decode_tokens"]),
            (True, None, None),
        )
        # Each sample's leak lines, which each window reports.
        self.assertEqual(
            (summary["gauges"]["metal_unaccounted"], summary["gauges"]["host"]),
            ([1 << 20, float(1 << 20), 1 << 20], [4 << 20, float(4 << 20), 4 << 20]),
        )
        self.assertEqual(
            len([n for n in result["notes"] if n.startswith("s soak ")]),
            clients.LOAD_WINDOWS,
        )

    def test_each_levels_gap_p99_is_noted_against_its_units_and_the_widths_cycle(
        self,
    ):
        # A load run's latency is a trade-off: gaps and units past their targets are
        # noted, and only the stall guard fails a gap past 10 s.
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
        # Over 200 spans of a decode command each, of 80 ms but two of 110
        # and one of 300, the cycle is their p99, 110 ms, not their largest.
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
        # The split's floor's where the Neural Engine split takes 517 rows and more
        # (N=8), the floor's without it (N=4).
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

    def scored(self, label, n, requests, meta=None, **start):
        """Load run `label`'s level `n` as it stands: its start, the requests (role,
        ttft_ms, chunks_ms), an earlier harness's summary and the meta."""
        records = [
            {
                "kind": "done",
                "t": 2.0,
                "client": index,
                "role": role,
                "tag": f"{role}{index}",
                "start": 1.0,
                "ttft_ms": ttft,
                "queue_ms": 0.0,
                "prompt": 100,
                "cached": 0,
                "out": len(chunks),
                "chunks_ms": chunks,
            }
            for index, (role, ttft, chunks) in enumerate(requests)
        ]
        opening = {"minutes": 0.1, "roles": clients.load_roles(n), "python": "3.13"}
        write_jsonl(
            self.directory / f"{label}-n{n}.events.jsonl",
            [
                {"kind": "start", "t": 0.0, "scenario": "load", "n": n, **opening}
                | {"turns": 32, "turn_tokens": 1000, "gap": 0.5, **start},
                *records,
                {"kind": "summary", "t": 7.0, "n": n, "seconds": 6.0},
                {"kind": "end", "t": 8.0},
            ],
        )
        (self.directory / f"{label}.meta.json").write_text(
            json.dumps(
                {"scenario": "load", "machine": "m5", "model": "m"}
                | {"parts": level_parts(self.directory, label)}
                | (meta or {})
            )
        )
        return check.Run(self.directory, label)

    def test_a_scorecard_puts_each_level_beside_the_baselines(self):
        # Run r answered three where the baseline answered two; its level of 16 has no
        # baseline.
        same = [("agent", 1000.0, [1000.0, 1100.0, 1200.0, 1300.0])]
        before = same + [("chat", 200.0, [200.0, 250.0, 300.0])]
        after = [
            ("agent", 800.0, [800.0, 880.0, 960.0, 1040.0]),
            ("chat", 300.0, [300.0, 360.0, 420.0]),
            ("chat", 100.0, [100.0, 120.0, 140.0]),
        ]
        self.scored("b", 4, same)
        baseline = self.scored("b", 8, before)
        self.scored("r", 16, after)
        busy = {"gpu_idle_check": {"ok": False, "max_percent": 40}}
        r = self.scored("r", 8, after, meta=busy)
        q = self.scored("q", 4, same)
        problems, lines = check.scorecard(baseline, [r, q])
        self.assertEqual(problems, [])
        four = lines.index("load n=4, changes against b")
        eight = lines.index("load n=8, changes against b")
        self.assertEqual(
            lines[four : four + 5],
            [
                "load n=4, changes against b",
                "",
                "| | b | r | q |",
                "| --- | ---: | ---: | ---: |",
                "| output tokens/s | 0.7 | - | 0.7 (+0.0 %) |",
            ],
        )
        # Every row of all requests and of each role's, the event gaps'
        # largest among them, none judged.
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
        with mock.patch("sys.stdout", io.StringIO()) as printed:
            code = check.main(
                ["scorecard", str(self.directory / "b"), str(self.directory / "r")]
            )
        self.assertEqual(code, 0)
        self.assertIn("| all TPOT p50 ms | 50.0 | 60.0 (+20.0 %) |", printed.getvalue())

    def test_a_scorecard_refuses_runs_of_other_work(self):
        # Each run but s sent other work than the baseline's at n=8, which its
        # line names; any of them refuses the whole card, s's column too.
        requests = [("agent", 100.0, [100.0, 200.0])]
        baseline = self.scored("b", 8, requests)
        other = {
            "roles": self.scored("d", 8, requests, roles=["decode"] * 8),
            "max_tokens": self.scored("u", 8, requests, max_tokens=False),
            "machine, model": self.scored(
                "e", 8, requests, meta={"machine": "m6", "model": "m2"}
            ),
            "python": self.scored("y", 8, requests, python="3.12"),
            "minutes": self.scored("w", 8, requests, minutes=0.2),
            "turns, turn_tokens, gap": self.scored(
                "t", 8, requests, turns=16, turn_tokens=500, gap=1.0
            ),
        }
        same = self.scored("s", 8, requests, max_tokens=True)
        # One recorded before the start named its ask and max_tokens is refused beside
        # one that does.
        decode = {"roles": ["decode"] * 8}
        before = self.scored("o", 8, requests, **decode)
        decode |= {
            "decode_ask": clients.LOAD_DECODE_ASK,
            "decode_tokens": clients.LOAD_DECODE_TOKENS,
        }
        now = self.scored("n", 8, requests, **decode)
        longer = self.scored(
            "l", 8, requests, **(decode | {"decode_tokens": [2048, 4096, 389]})
        )
        mixed = self.scored("m", 8, requests, decode_ask=None, decode_tokens=None)
        apart = self.scored("a", 16, requests)
        agent = self.scored("g", 8, requests, meta={"scenario": "agent"})
        self.assertEqual(
            check.scorecard(baseline, [*other.values(), same]),
            (
                [
                    f"{run.label}: its clients at n=8 sent other work than b's "
                    f"({names})"
                    for names, run in other.items()
                ],
                [],
            ),
        )
        self.assertEqual(
            check.scorecard(now, [before, longer])[0],
            [
                "o: its clients at n=8 sent other work than n's "
                "(decode_ask, decode_tokens)",
                "l: its clients at n=8 sent other work than n's (decode_tokens)",
            ],
        )
        self.assertEqual(check.scorecard(baseline, [mixed])[0], [])
        self.assertEqual(
            check.scorecard(baseline, [apart]), (["no run has a level of b's"], [])
        )
        self.assertEqual(
            check.scorecard(baseline, [agent]), (["g: not a load run"], [])
        )
        with mock.patch("sys.stdout", io.StringIO()) as printed:
            code = check.main(
                ["scorecard", str(self.directory / "b"), str(self.directory / "a")]
            )
        self.assertEqual(
            (code, printed.getvalue()), (1, "INVALID no run has a level of b's\n")
        )

    def test_a_release_after_the_load_reports_what_it_gave_back(self):
        # The server holds its cached states until the second /status read
        # after the release asked for, as while it writes them to the SSD.
        released = []

        def status():
            if released:
                released[0] -= 1
            held = 0 if released and released[0] <= 0 else 4096
            return {"state": {"bytes": held, "allocated_bytes": held + 1024}}

        def release():
            released.append(2)
            return {"released": True}

        with mock.patch.object(clients, "LOAD_CUT_SHARE", 0):
            requests, summary, result = self.load(
                FakeCachingServer().answer,
                "r",
                1.0,
                options={"release": True},
                status=status,
                release=release,
            )
        self.assertEqual(len(released), 1)
        recovery = summary["recovery"]
        self.assertEqual(
            (
                recovery["after"]["state.bytes"],
                recovery["released"]["state.bytes"],
                recovery["released"]["state.allocated_bytes"],
            ),
            (4096, 0, 1024),
        )
        self.assertGreaterEqual(recovery["release_s"], 0.25)
        # The release's /status is the run's last sample, after the idle's.
        samples = [
            json.loads(line)
            for line in (self.directory / "r.status.jsonl").read_text().splitlines()
        ]
        marked = [(s.get("recovery"), s.get("released")) for s in samples]
        self.assertEqual(marked[-1], (None, True))
        self.assertLess(marked.index((True, None)), len(marked) - 2)
        self.assertEqual(result["invalid"] + result["failures"], [])
        (memory,) = [n for n in result["notes"] if n.startswith("load n=5 memory")]
        self.assertIn(
            "s after a release: Metal unknown, state buffers 0.0 MiB (cached "
            "0.0 MiB), KV unknown",
            memory,
        )

    def test_the_decode_mix_asks_for_long_replies_after_a_cached_prefix(self):
        guide = clients.material(synthetic_corpus(), 0, 200)
        self.assertEqual(clients.load_roles(3, "decode"), ["decode"] * 3)
        session = clients.decode_session("m", guide, 7)
        tag, body = next(session)
        asked = json.loads(body)
        # Its tag and the ask after the guide.
        self.assertEqual(tag, "decode7")
        (message,) = asked["messages"]
        self.assertEqual(
            message["content"], f"{guide}\n\nRequest 7. {clients.LOAD_DECODE_ASK}"
        )

        def tokens(n, place):
            number = n * clients.LOAD_LEVEL_SESSIONS + place
            _, request = next(clients.decode_session("m", guide, number))
            return json.loads(request)["max_tokens"]

        # From 1,024 in steps of 389 below 2,048, each once in 1,024 sessions.
        self.assertEqual(
            [tokens(n, place) for n in (2, 16) for place in range(4)],
            [1024, 1413, 1802, 1167] * 2,
        )
        self.assertEqual(
            sorted(tokens(8, place) for place in range(1024)), list(range(1024, 2048))
        )
        # Given up on or refused, it is sent again; answered whole, it ends.
        self.assertEqual(clients.next_request(session, None), (tag, body))
        self.assertIsNone(clients.next_request(session, FakeReply()))

    def test_a_run_without_max_tokens_sends_none(self):
        fake = FakeCachingServer(calls=lambda number: False)
        with mock.patch.object(clients, "LOAD_CUT_SHARE", 0):
            requests, summary, result = self.load(
                fake.answer,
                "d",
                1.0,
                n=3,
                options={"mix": "decode", "max_tokens": False},
            )
        self.assertEqual(set(summary["roles"]), {"decode"})
        (start,) = [
            json.loads(line)
            for line in (self.directory / "d.events.jsonl").read_text().splitlines()
            if '"kind": "start"' in line
        ]
        self.assertEqual(
            (start["decode_ask"], start["decode_tokens"]),
            (clients.LOAD_DECODE_ASK, list(clients.LOAD_DECODE_TOKENS)),
        )
        (line,) = [note for note in result["notes"] if note.startswith("load n=3:")]
        self.assertIn(
            f"; TPOT p50 {summary['tpot_ms']['p50']} ms, p99 "
            f"{summary['tpot_ms']['p99']} ms; ",
            line,
        )
        self.assertTrue(fake.bodies)
        self.assertFalse(any("max_tokens" in body for body in fake.bodies))
        self.assertTrue(all(body["temperature"] == 0 for body in fake.bodies))
        # Each answered whole, a client starts its next session.
        level = 3 * clients.LOAD_LEVEL_SESSIONS
        self.assertEqual(
            [r["tag"] for r in requests if r["client"] == 0][:2],
            [f"decode{level}", f"decode{level + 3}"],
        )
        self.assertEqual(result["invalid"] + result["failures"], [])
