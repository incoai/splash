import contextlib
import http.server
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from dev.benchmarks import speed

ROOT = Path(__file__).resolve().parents[3]


def chunk(content="", reasoning="", finish=None):
    delta = {"content": content} if content else {}
    if reasoning:
        delta["reasoning_content"] = reasoning
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


USAGE = {
    "choices": [],
    "usage": {
        "prompt_tokens": 100,
        "completion_tokens": 9,
        "prompt_tokens_details": {"cached_tokens": 40},
    },
}


class FakeServer:
    """An OpenAI-compatible server that streams `script`, a list of (seconds to wait,
    line or event), and keeps the request bodies."""

    def __init__(self, script, status=200):
        self.script, self.status, self.bodies, self.keys = script, status, [], set()
        server = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self.reply(200, json.dumps({"data": [{"id": "fake-model"}]}).encode())

            def do_POST(self):
                length = int(self.headers["Content-Length"])
                server.bodies.append(json.loads(self.rfile.read(length)))
                server.keys.add(self.headers.get("Authorization"))
                if server.status != 200:
                    self.reply(
                        server.status, b'{"error": "bad request: no such model"}'
                    )
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for wait, item in server.script:
                    time.sleep(wait)
                    line = (
                        item if isinstance(item, str) else "data: " + json.dumps(item)
                    )
                    self.wfile.write(line.encode() + b"\n\n")
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")

            def reply(self, status, data):
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/v1"
        threading.Thread(
            target=self.httpd.serve_forever, args=(0.05,), daemon=True
        ).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def arguments(**changes):
    args = speed.parse_args(["--engine", "fake", "http://unused"])
    for key, value in changes.items():
        setattr(args, key, value)
    return args


class ArgumentTests(unittest.TestCase):
    def test_independent_runs_cannot_share_a_summary_key(self):
        for extra in (["--engine", "e", "http://another"], ["--concurrency", "2,2"]):
            with (
                self.subTest(extra=extra),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                speed.parse_args(["--engine", "e", "http://unused", *extra])

    def test_extra_body_requires_a_json_object(self):
        for value in ("null", '[["temperature", 1]]'):
            with self.subTest(value=value):
                with (
                    contextlib.redirect_stderr(io.StringIO()) as printed,
                    self.assertRaises(SystemExit) as error,
                ):
                    speed.parse_args(
                        ["--engine", "e", "http://test", "--extra-body", value]
                    )
                self.assertEqual(error.exception.code, 2)
                self.assertIn("--extra-body takes a JSON object", printed.getvalue())

    def test_a_concurrency_below_1_is_refused_before_any_request(self):
        for concurrency in ("0", "1,0", "-2"):
            with self.subTest(concurrency=concurrency):
                argv = ["--engine", "e", "http://unused", "--concurrency", concurrency]
                with (
                    contextlib.redirect_stderr(io.StringIO()) as printed,
                    self.assertRaises(SystemExit),
                ):
                    speed.parse_args(argv)
                self.assertIn(
                    "--concurrency takes counts of 1 or more", printed.getvalue()
                )


class StreamTests(unittest.TestCase):
    def serve(self, script, status=200):
        server = FakeServer(script, status)
        self.addCleanup(server.close)
        return server

    def request(self, server, **changes):
        body = speed.request_body("fake-model", "hi", 16, arguments(**changes))
        return speed.measure(speed.stream(server.url, None, body, 10))

    def test_draft_yield_counts_verified_proposals_and_cycles_separately(self):
        counts = {"drafted_tokens": 30, "accepted_draft_tokens": 12, "cycles": 3}
        frame = USAGE | {"metrics": {"speculation": counts}}
        row = self.request(self.serve([(0, chunk("a")), (0, frame)]))
        self.assertEqual(row["speculation"], counts)
        other = {"drafted_tokens": 6, "accepted_draft_tokens": 2, "cycles": 1}
        rows = [
            dict(row, engine="e", case="long", concurrency=1, speculation=values)
            for values in (counts, other)
        ]
        (line,) = speed.summarize(rows)
        self.assertEqual(line["tokens_per_cycle"], 4.5)
        self.assertEqual(line["proposals_per_cycle"], 9)
        self.assertEqual(line["acceptance"], 14 / 36)
        self.assertIn("38.9%", speed.table([line]))

    def test_times_and_rates_follow_the_stream_and_its_usage(self):
        # Script the arrival times. A role, keepalive and usage frame do
        # not set or extend the interval from reasoning to the last text.
        frames = [
            (0.125, {"choices": [{"delta": {"role": "assistant"}}]}),
            (0.25, ": keepalive"),
            (0.5, chunk(reasoning="Think")),
            (0.75, "data:" + json.dumps(chunk("a"))),
            (1.0, chunk("b")),
            (1.25, chunk("c", finish="stop")),
            (1.5, USAGE),
            (2.0, "data: [DONE]"),
        ]
        now = 0.0

        def stream():
            nonlocal now
            for now, event in frames:
                line = event if isinstance(event, str) else "data: " + json.dumps(event)
                yield line.encode() + b"\n"

        with (
            mock.patch.object(speed, "time") as clock,
            mock.patch.object(speed.DIRECT, "open") as opened,
        ):
            opened.return_value.__iter__.return_value = stream()
            clock.perf_counter.side_effect = lambda: now
            row = speed.measure(speed.stream("http://unused", None, {}, 10))
        self.assertEqual(row["tokens_from"], "usage")
        self.assertEqual(row["completion_tokens"], 9)
        self.assertEqual((row["prompt_tokens"], row["cached_tokens"]), (100, 40))
        self.assertEqual((row["chunks"], row["reasoning_chunks"]), (4, 1))
        self.assertEqual(row["finish"], "stop")
        self.assertEqual(
            (row["ttft_s"], row["decode_s"], row["e2e_s"]), (0.5, 0.75, 2.0)
        )
        # The tokens after the first over the time after it; the prompt
        # tokens no cache held over TTFT.
        self.assertAlmostEqual(row["decode_tps"], 8 / row["decode_s"])
        self.assertAlmostEqual(row["prefill_tps"], 60 / row["ttft_s"])

    def test_one_content_event_has_no_decode_interval(self):
        server = self.serve([(0, chunk("all", finish="stop")), (0, USAGE)])
        row = self.request(server)
        self.assertEqual(row["completion_tokens"], 9)
        self.assertIsNone(row["decode_tps"])
        self.assertGreater(row["e2e_s"], 0)

    def test_eof_without_a_finish_reason_or_done_is_incomplete(self):
        for finish in (None, "stop"):
            event = "data: " + json.dumps(chunk("partial", finish=finish)) + "\n\n"
            with mock.patch.object(
                speed.DIRECT, "open", return_value=io.BytesIO(event.encode())
            ):
                if finish is None:
                    with self.assertRaisesRegex(RuntimeError, "incomplete"):
                        speed.stream("http://unused", None, {}, 10)
                else:
                    self.assertEqual(
                        speed.stream("http://unused", None, {}, 10)["finish"], finish
                    )

    def test_a_stream_without_usage_is_counted_by_chunks_and_marked(self):
        server = self.serve([(0, chunk("a")), (0.01, chunk("b")), (0.01, chunk("c"))])
        row = self.request(server)
        self.assertEqual(row["tokens_from"], "chunks")
        self.assertEqual(row["completion_tokens"], 3)
        self.assertIsNone(row["prefill_tps"])
        row.update(engine="fake", case="short", concurrency=1)
        lines = speed.summarize([row])
        self.assertTrue(lines[0]["counted"])
        self.assertIn("| ~3 |", speed.table(lines))
        self.assertIn("fake sent no usage", speed.notes(lines, "off")[0])

    def test_failures_name_their_cause(self):
        server = self.serve([], status=400)
        with self.assertRaisesRegex(RuntimeError, "HTTP 400: .*no such model"):
            self.request(server)
        server = self.serve(
            [(0, chunk("a")), (0, {"error": {"message": "out of memory"}})]
        )
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            self.request(server)
        server = self.serve([(0, USAGE)])
        with self.assertRaisesRegex(RuntimeError, "no text"):
            self.request(server)

    def test_request_bodies(self):
        args = arguments(extra_body={"reasoning_effort": "none", "top_k": 1})
        body = speed.request_body("m", "hi", 64, args)
        self.assertEqual(body["messages"], [{"role": "user", "content": "hi"}])
        self.assertEqual((body["max_tokens"], body["temperature"]), (64, 0.0))
        self.assertEqual(body["stream_options"], {"include_usage": True})
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual((body["reasoning_effort"], body["top_k"]), ("none", 1))
        self.assertNotIn("top_p", body)
        on = speed.request_body("m", "hi", 64, arguments(thinking="on", top_p=0.9))
        self.assertEqual(on["chat_template_kwargs"], {"enable_thinking": True})
        self.assertEqual(on["top_p"], 0.9)
        server = speed.request_body("m", "hi", 64, arguments(thinking="server"))
        self.assertNotIn("chat_template_kwargs", server)


class SummaryTests(unittest.TestCase):
    def row(self, start, first, last, end, tokens, **fields):
        row = {"engine": "e", "case": "short", "concurrency": 2, "chunks": tokens}
        row.update(start=start, first=first, last=last, end=end, reasoning_chunks=0)
        row["usage"] = {"prompt_tokens": 50, "completion_tokens": tokens}
        return speed.measure({**row, **fields})

    def test_concurrent_aggregate_and_decode_spread(self):
        rows = [
            self.row(10.0, 10.5, 12.5, 12.6, 201),  # 100 tok/s
            self.row(10.2, 10.6, 11.6, 11.7, 101),  # 100 tok/s
            self.row(11.0, 11.2, 13.2, 14.0, 401),  # 200 tok/s
            {"engine": "e", "case": "short", "concurrency": 2, "error": "boom"},
        ]
        (line,) = speed.summarize(rows)
        self.assertEqual((line["ok"], line["requests"]), (3, 4))
        self.assertAlmostEqual(line["decode_tps"], 400 / 3)
        self.assertAlmostEqual(line["decode_se"], (100**2 / 3) ** 0.5 / 3**0.5)
        # 703 tokens from the first start (10.0) to the last end (14.0).
        self.assertAlmostEqual(line["aggregate_tps"], 703 / 4.0)
        self.assertAlmostEqual(line["ttft_s"], 0.4)
        self.assertEqual(line["prompt_tokens"], 50)
        self.assertIn("e short: 1 requests failed", speed.notes([line], "off"))

    def test_reasoning_with_thinking_off_is_noted(self):
        row = self.row(0, 1, 2, 2, 11, reasoning_chunks=3)
        (line,) = speed.summarize([row])
        self.assertEqual(line["reasoning"], 1)
        self.assertIn("ignores chat_template_kwargs", speed.notes([line], "off")[0])
        self.assertEqual(speed.notes([line], "on"), [])

    def test_long_prompt_reaches_its_length_and_numbers_its_tasks(self):
        text = speed.long_prompt(["abc", "defgh"], 100)
        self.assertGreaterEqual(len(text), 100 * speed.LONG_CHARS_PER_TOKEN)
        self.assertTrue(text.startswith("### Task 1\nabc\n### Task 2\ndefgh\n"))
        tasks = text.count("### Task ")
        self.assertIn(f"### Task {tasks}\n", text)
        self.assertIn(f"Which of the {tasks} tasks above", text)


class MainTests(unittest.TestCase):
    def directory(self) -> Path:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        return Path(temporary.name)

    def test_an_api_key_is_sent_and_not_recorded(self):
        server = FakeServer([(0, chunk("a")), (0, USAGE)])
        self.addCleanup(server.close)
        out = self.directory() / "run.json"
        argv = [
            "--engine",
            "fake",
            server.url,
            "named-model",
            "key-123",
            "--warmup",
            "0",
        ]
        argv += ["--long-tokens", "0", "--out", str(out)]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(speed.main(argv), 0)
        self.assertEqual(server.keys, {"Bearer key-123"})
        self.assertEqual({body["model"] for body in server.bodies}, {"named-model"})
        self.assertNotIn("key-123", out.read_text())

    def test_requests_pass_no_proxy(self):
        server = FakeServer([(0, chunk("a")), (0, USAGE)])
        self.addCleanup(server.close)
        with socket.socket() as closed:  # a port nothing listens on
            closed.bind(("127.0.0.1", 0))
            proxy = f"http://127.0.0.1:{closed.getsockname()[1]}"
        environment = dict(os.environ, http_proxy=proxy, no_proxy="", NO_PROXY="")
        out = self.directory() / "run.json"
        argv = ["--engine", "fake", server.url, "--warmup", "0", "--long-tokens", "0"]
        done = subprocess.run(
            [sys.executable, "-m", "dev.benchmarks.speed", *argv, "--out", str(out)],
            cwd=ROOT,
            env=environment,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        rows = json.loads(out.read_text())["requests"]
        self.assertEqual([row.get("error") for row in rows], [None] * len(rows))

    def test_all_measured_requests_failing_keeps_the_errors_and_fails(self):
        bad = FakeServer([], status=400)
        good = FakeServer([(0, chunk("ok")), (0, USAGE)])
        self.addCleanup(bad.close)
        self.addCleanup(good.close)
        out = self.directory() / "run.json"
        args = ["--warmup", "0", "--long-tokens", "0", "--out", str(out)]
        args += ["--engine", "bad", bad.url, "named"]
        for partial in (False, True):
            if partial:
                args += ["--engine", "good", good.url, "named"]
            with (
                self.subTest(partial=partial),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                status = speed.main(args)
                rows = json.loads(out.read_text())["requests"]
                errors = [r["error"] for r in rows if r["engine"] == "bad"]
                self.assertTrue(errors)
                self.assertTrue(all("HTTP 400" in error for error in errors))
                self.assertEqual(any("error" not in r for r in rows), partial)
                self.assertEqual(status, 0 if partial else 1)

    def test_an_engine_that_fails_keeps_the_engines_measured_before_it(self):
        # Or that Ctrl-C stops: --out keeps the first engine's requests.
        server = FakeServer([(0, chunk("a")), (0, USAGE)])
        self.addCleanup(server.close)
        refusing = FakeServer([], status=400)
        self.addCleanup(refusing.close)
        with socket.socket() as closed:  # a port nothing listens on
            closed.bind(("127.0.0.1", 0))
            gone = f"http://127.0.0.1:{closed.getsockname()[1]}/v1"
        directory = self.directory()
        prompts = directory / "prompts.json"
        prompts.write_text(json.dumps({"prompts": [{"text": "one"}, {"text": "two"}]}))
        measured = speed.run_engine

        def interrupted(engine, *arguments):
            if engine["label"] == "stopped":
                raise KeyboardInterrupt
            return measured(engine, *arguments)

        for second, failure in (
            (["gone", gone], "gone: no model from"),
            (["refusing", refusing.url], "refusing: warmup failed: .*HTTP 400"),
            (["stopped", server.url], "stopped: interrupted"),
        ):
            with self.subTest(second=second[0]):
                out = directory / f"{second[0]}.json"
                argv = ["--engine", "fake", server.url, "--engine", *second]
                argv += ["--prompts", str(prompts), "--long-tokens", "0"]
                argv += ["--warmup", "1", "--out", str(out)]
                with (
                    contextlib.redirect_stdout(io.StringIO()),
                    mock.patch.object(speed, "run_engine", interrupted),
                    self.assertRaisesRegex(SystemExit, failure),
                ):
                    speed.main(argv)
                run = json.loads(out.read_text())
                self.assertEqual([each["label"] for each in run["engines"]], ["fake"])
                self.assertEqual({row["engine"] for row in run["requests"]}, {"fake"})
                self.assertEqual([line["ok"] for line in run["summary"]], [2])

    def test_a_long_prompt_the_server_counted_far_shorter_is_noted(self):
        # A server that cuts a prompt to its context counts fewer tokens than were sent.
        server = FakeServer([(0, chunk("a")), (0, USAGE)])
        self.addCleanup(server.close)
        directory = self.directory()
        out = directory / "run.json"
        argv = ["--engine", "fake", server.url, "--warmup", "0", "--long-repeats", "1"]
        for tokens, noted in ((1000, True), (150, False)):
            with self.subTest(long_tokens=tokens):
                more = ["--long-tokens", str(tokens), "--out", str(out)]
                with contextlib.redirect_stdout(io.StringIO()) as printed:
                    self.assertEqual(speed.main(argv + more), 0)
                with contextlib.redirect_stdout(io.StringIO()) as reported:
                    self.assertEqual(speed.main(["--report", str(out)]), 0)
                note = (
                    f"fake long: the server counted 100 prompt tokens of about "
                    f"{tokens:,} sent"
                )
                for output in (printed.getvalue(), reported.getvalue()):
                    self.assertEqual(note in output, noted, output)
                    self.assertNotIn("fake short: the server counted", output)

    def test_each_concurrency_sends_prompts_no_earlier_pass_sent(self):
        # Without --nonce, the run at 2 does not send the prompts the run at 1
        # left in the server's prefix cache, nor a second pass the first's.
        server = FakeServer([(0, chunk("a")), (0, USAGE)])
        self.addCleanup(server.close)
        directory = self.directory()
        prompts = directory / "prompts.json"
        prompts.write_text(json.dumps({"prompts": [{"text": "one"}, {"text": "two"}]}))
        argv = ["--engine", "fake", server.url, "--prompts", str(prompts)]
        argv += ["--concurrency", "1,2", "--repeats", "2", "--long-tokens", "0"]
        argv += ["--warmup", "0", "--out", str(directory / "run.json")]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(speed.main(argv), 0)
        texts = [body["messages"][0]["content"] for body in server.bodies]
        self.assertEqual(len(texts), 8)
        self.assertEqual(len(set(texts)), 8, texts)
        self.assertEqual(texts[:2], ["[1-0-0]\n\none", "[1-0-1]\n\ntwo"])

    def test_a_run_writes_its_json_and_reports_it(self):
        server = FakeServer([(0, chunk("a")), (0.01, chunk("b")), (0, USAGE)])
        self.addCleanup(server.close)
        directory = self.directory()
        prompts = directory / "prompts.json"
        prompts.write_text(json.dumps({"prompts": [{"text": "one"}, {"text": "two"}]}))
        out = directory / "run.json"
        argv = [
            "--engine",
            "fake",
            server.url.removesuffix("/v1"),
            "--prompts",
            str(prompts),
        ]
        argv += ["--concurrency", "1,2", "--long-tokens", "50", "--long-repeats", "2"]
        argv += ["--warmup", "1", "--nonce", "s1", "--out", str(out)]
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            self.assertEqual(speed.main(argv), 0)
        self.assertIn(speed.RULE, printed.getvalue())
        run = json.loads(out.read_text())
        self.assertEqual(
            run["engines"],
            [{"label": "fake", "url": server.url, "model": "fake-model"}],
        )
        self.assertEqual(run["settings"]["nonce"], "s1")
        self.assertNotIn("timeout", run["settings"])
        cases = [
            (line["case"], line["concurrency"], line["ok"]) for line in run["summary"]
        ]
        self.assertEqual(
            cases,
            [("short", 1, 2), ("short", 2, 2), ("long", 1, 2), ("long replay", 1, 2)],
        )
        prefill = [line["prefill_tps"] for line in run["summary"]]
        self.assertEqual([each is None for each in prefill], [True, True, False, True])
        texts = [body["messages"][0]["content"] for body in server.bodies]
        self.assertEqual(texts[0], speed.WARMUP_TEXT)
        self.assertEqual(texts[1:3], ["[s1-1-0-0]\n\none", "[s1-1-0-1]\n\ntwo"])
        self.assertEqual(sorted(texts[3:5]), ["[s1-2-0-0]\n\none", "[s1-2-0-1]\n\ntwo"])
        # Each cold long prompt has a tag of its own; its replay repeats it.
        longs = texts[5:]
        self.assertEqual((longs[0], longs[2]), (longs[1], longs[3]))
        self.assertNotEqual(longs[0], longs[2])
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            self.assertEqual(speed.main(["--report", str(out), str(out)]), 0)
        self.assertEqual(
            printed.getvalue().count("| fake | long replay | 1 | 2/2 |"), 2
        )
        self.assertNotIn("the runs differ", printed.getvalue())
        other = json.loads(out.read_text())
        other["settings"]["max_tokens"] = 512
        (directory / "other.json").write_text(json.dumps(other))
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            speed.main(["--report", str(out), str(directory / "other.json")])
        self.assertIn("the runs differ in their settings", printed.getvalue())


if __name__ == "__main__":
    unittest.main()
