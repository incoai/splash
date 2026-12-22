"""POST /v1/gpu-share over HTTP: a request sets the share of the time the
engine keeps the GPU at work, a whole percent from 50 to 100, and the answer
is the engine's report of it."""

import http.client
import json
import unittest
from unittest import mock

from dev.tests.server_fixtures import FakeRuntime, HarnessTestCase
from server import runtime as engine_runtime


class GpuShareTests(HarnessTestCase):
    def post(self, harness, body, headers=None):
        """A POST of `body` as JSON, and its status and body."""
        connection = http.client.HTTPConnection(
            *harness.server.server_address, timeout=3
        )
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


if __name__ == "__main__":
    unittest.main()
