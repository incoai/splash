"""POST /v1/gpu-share over HTTP: a whole percent from 50 to 100, answered with the
engine's report."""

import concurrent.futures
import http.client
import json
import queue
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from dev.tests.server_fixtures import FakeRuntime, HarnessTestCase, Plan, chat_body
from server import runtime as engine_runtime
from server.protocol import AdapterCommandKind


class GpuShareTests(HarnessTestCase):
    def post(self, harness, body, headers=None):
        """A POST of `body` as JSON, and its status and body."""
        connection = harness.connection()
        self.addCleanup(connection.close)
        connection.request(
            "POST",
            "/v1/gpu-share",
            json.dumps(body),
            {"Content-Type": "application/json", **(headers or {})},
        )
        response = connection.getresponse()
        return response.status, json.loads(response.read())

    def test_a_share_reaches_the_engine_and_its_report_answers(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        for percent in (50, 75, 100, 60):
            with self.subTest(percent=percent):
                self.assertEqual(
                    self.post(harness, {"percent": percent}),
                    (200, {"gpu_share": {"percent": percent, "paused_ms": 0.0}}),
                )
        self.assertEqual(runtime.gpu_shares, [50, 75, 100, 60])

    def test_a_share_outside_the_range_or_another_field_is_refused_first(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        for body in (
            {},
            {"percent": 49},
            {"percent": 10},
            {"percent": 101},
            {"percent": 60.5},
            {"percent": "60"},
            {"percent": True},
            {"percent": 60, "fan": "quiet"},
        ):
            with self.subTest(body=body):
                status, payload = self.post(harness, body)
                self.assertEqual(
                    (status, payload["error"]["type"]), (400, "invalid_request_error")
                )
        self.assertEqual(runtime.gpu_shares, [])

    def test_a_share_below_half_is_refused_with_the_range(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        status, payload = self.post(harness, {"percent": 49})
        self.assertEqual(
            (status, payload["error"]["message"]),
            (400, "percent must be a whole number from 50 to 100"),
        )
        self.assertEqual(runtime.gpu_shares, [])

    def test_an_engine_that_does_not_answer_or_fails_is_unavailable(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        for error, code in (
            (TimeoutError("native status response timed out"), "engine_busy"),
            (
                engine_runtime.EngineUnhealthy("native loop failed"),
                "runtime_unavailable",
            ),
        ):
            with self.subTest(code=code):
                with mock.patch.object(runtime, "set_gpu_share", side_effect=error):
                    status, payload = self.post(harness, {"percent": 50})
                self.assertEqual((status, payload["error"]["code"]), (503, code))

    def test_a_share_the_engine_has_not_answered_yet_is_accepted(self):
        # Written to an engine in a long command, which takes it once the
        # command ends: 202, with the share it takes.
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        with mock.patch.object(runtime, "set_gpu_share", return_value=None):
            self.assertEqual(
                self.post(harness, {"percent": 75}),
                (202, {"gpu_share": {"percent": 75}}),
            )

    def test_a_share_needs_the_api_key(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime, api_key="test-server-key")
        self.assertEqual(self.post(harness, {"percent": 50})[0], 401)
        self.assertEqual(
            self.post(
                harness, {"percent": 50}, {"Authorization": "Bearer test-server-key"}
            )[0],
            200,
        )
        self.assertEqual(runtime.gpu_shares, [50])


class AdapterManagementTests(HarnessTestCase):
    def test_control_admission_is_bounded_and_independent_of_streams(self):
        blocking = Plan([[4]], block=True)
        harness = self.harness(FakeRuntime(blocking), queue_size=1)
        connection, response = harness.open_stream(
            "/v1/chat/completions", chat_body(stream=True)
        )
        self.addCleanup(connection.close)
        self.addCleanup(response.close)
        self.assertTrue(blocking.started.wait(1))
        self.assertEqual(response.status, 200)

        entered = queue.Queue()
        release = threading.Event()

        def command(*args, **kwargs):
            entered.put(None)
            if not release.wait(10):
                raise TimeoutError("test command was not released")
            return {}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "adapter").mkdir()
            harness.server.lora_root = root.resolve()
            paths = (
                ("/v1/adapters", {"name": "example", "path": "adapter"}),
                ("/v1/adapters/unload", {"name": "example"}),
            )
            with mock.patch.object(
                harness.backend, "adapter_command", side_effect=command
            ):
                capacity = harness.server.adapter_control_capacity
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=capacity
                ) as pool:
                    futures = [
                        pool.submit(harness.request, "POST", *paths[i % 2])
                        for i in range(capacity)
                    ]
                    try:
                        for _ in futures:
                            entered.get(timeout=2)
                        for path, body in paths:
                            status, _, payload = harness.request("POST", path, body)
                            self.assertEqual(status, 503)
                            self.assertEqual(
                                json.loads(payload)["error"]["code"],
                                "frontend_overloaded",
                            )
                        self.assertEqual(
                            harness.request(
                                "POST", "/v1/chat/completions", chat_body()
                            )[0],
                            503,
                        )
                    finally:
                        release.set()
                    for future in futures:
                        self.assertEqual(future.result(timeout=2)[0], 200)
                self._wait_for_http_active(harness.server.adapter_controls, 0)
                for path, body in paths:
                    self.assertEqual(harness.request("POST", path, body)[0], 200)
            self.assertEqual(harness.request("POST", "/v1/adapters/unload", {})[0], 400)
            with mock.patch.object(harness.backend, "adapter_command", return_value={}):
                self.assertEqual(
                    harness.request("POST", "/v1/adapters/unload", {"name": "example"})[
                        0
                    ],
                    200,
                )

    def test_control_admission_preserves_auth_and_body_limits(self):
        harness = self.harness(api_key="test-server-key", max_request_bytes=128)
        headers = {
            "Authorization": "Bearer test-server-key",
            "Content-Type": "application/json",
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "adapter").mkdir()
            harness.server.lora_root = root.resolve()
            paths = (
                ("/v1/adapters", {"name": "example", "path": "adapter"}),
                ("/v1/adapters/unload", {"name": "example"}),
            )
            with mock.patch.object(
                harness.backend, "adapter_command", return_value={}
            ) as command:
                for path, body in paths:
                    with self.subTest(path=path):
                        self.assertEqual(harness.request("POST", path, body)[0], 401)
                        self.assertEqual(
                            harness.request(
                                "POST", path, {"padding": "x" * 129}, headers
                            )[0],
                            413,
                        )
                        self.assertEqual(
                            harness.request("POST", path, body, headers)[0], 200
                        )
                self.assertEqual(command.call_count, 2)

    def test_management_authentication_and_canonical_paths(self):
        harness = self.harness(api_key="test-server-key")
        headers = {
            "Authorization": "Bearer test-server-key",
            "Content-Type": "application/json",
        }
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            root = parent / "root"
            root.mkdir()
            adapter = root / "adapter"
            adapter.mkdir()
            outside = parent / "outside"
            outside.mkdir()
            (root / "escape").symlink_to(outside, target_is_directory=True)
            harness.server.lora_root = root.resolve()
            with mock.patch.object(
                harness.backend,
                "adapter_command",
                return_value={"name": "example", "version": "v1"},
            ) as command:
                status, _, _ = harness.request(
                    "POST",
                    "/v1/adapters",
                    {"name": "example", "path": "adapter"},
                )
                self.assertEqual(status, 401)
                for path in ("../outside", "escape", str(outside), "missing"):
                    status, _, _ = harness.request(
                        "POST",
                        "/v1/adapters",
                        {"name": "example", "path": path},
                        headers,
                    )
                    self.assertEqual(status, 400, path)
                status, _, _ = harness.request(
                    "POST",
                    "/v1/adapters",
                    {"name": "base", "path": "adapter"},
                    headers,
                )
                self.assertEqual(status, 400)
                command.assert_not_called()
                status, _, payload = harness.request(
                    "POST",
                    "/v1/adapters",
                    {"name": "example", "path": "adapter"},
                    headers,
                )
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(payload)["version"], "v1")
                self.assertEqual(command.call_args.args[2], str(adapter.resolve()))

    def test_tokenizer_must_be_usable_before_replacement(self):
        harness = self.harness()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "adapter").mkdir()
            harness.server.lora_root = root.resolve()
            current = "initial"
            pending = {}

            def command(operation, *args, lease, **kwargs):
                nonlocal current
                if operation == AdapterCommandKind.REGISTER:
                    pending[lease] = "replacement"
                    return {
                        "first_added_token": 100,
                        "added_tokens": ["assistant to=self"],
                    }
                if operation == AdapterCommandKind.ABORT:
                    pending.pop(lease)
                    return {}
                if operation == AdapterCommandKind.COMMIT:
                    current = pending.pop(lease)
                    return {"name": "example", "version": current}
                self.fail(operation)

            body = {"name": "example", "path": "adapter"}
            with (
                mock.patch.object(
                    harness.backend, "adapter_command", side_effect=command
                ),
                mock.patch.object(
                    harness.app,
                    "for_adapter_tokens",
                    side_effect=[ValueError("header encoding"), harness.app],
                ),
            ):
                status, _, payload = harness.request("POST", "/v1/adapters", body)
                self.assertEqual(status, 400)
                self.assertIn(
                    "header encoding", json.loads(payload)["error"]["message"]
                )
                self.assertEqual((current, pending), ("initial", {}))
                status, _, payload = harness.request("POST", "/v1/adapters", body)
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(payload)["version"], "replacement")
                self.assertEqual((current, pending), ("replacement", {}))

    def test_mutation_timeout_reports_unknown_outcome(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        with tempfile.TemporaryDirectory() as directory:
            harness.server.lora_root = Path(directory).resolve()
            with mock.patch.object(
                runtime, "adapter_command", side_effect=TimeoutError, create=True
            ):
                connection = http.client.HTTPConnection(
                    *harness.server.server_address, timeout=3
                )
                self.addCleanup(connection.close)
                connection.request(
                    "POST",
                    "/v1/adapters/unload",
                    json.dumps({"name": "example"}),
                    {"Content-Type": "application/json"},
                )
                response = connection.getresponse()
                payload = json.loads(response.read())
        self.assertEqual(response.status, 503)
        self.assertEqual(payload["error"]["code"], "adapter_outcome_unknown")
        self.assertIn("outcome is unknown", payload["error"]["message"])
        self.assertIsNone(response.getheader("Retry-After"))

    def test_mutation_engine_failure_is_not_reported_as_unknown_timeout(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        with tempfile.TemporaryDirectory() as directory:
            harness.server.lora_root = Path(directory).resolve()
            with mock.patch.object(
                runtime,
                "adapter_command",
                side_effect=engine_runtime.EngineUnhealthy("native loop failed"),
                create=True,
            ):
                status, _, payload = harness.request(
                    "POST", "/v1/adapters/unload", {"name": "example"}
                )
        self.assertEqual(
            (status, json.loads(payload)["error"]["code"]),
            (503, "runtime_unavailable"),
        )

    def test_disabled_and_native_error(self):
        harness = self.harness()
        status, _, _ = harness.request("GET", "/v1/adapters")
        self.assertEqual(status, 404)
        with tempfile.TemporaryDirectory() as directory:
            harness.server.lora_root = Path(directory).resolve()
            with mock.patch.object(
                harness.backend, "adapter_command", return_value={"error": "unknown"}
            ):
                status, _, payload = harness.request(
                    "POST", "/v1/adapters/unload", {"name": "missing"}
                )
                self.assertEqual(status, 400)
                self.assertEqual(json.loads(payload)["error"]["message"], "unknown")


if __name__ == "__main__":
    unittest.main()
